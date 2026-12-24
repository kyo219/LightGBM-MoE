"""Grow Gaussian regression mixtures by splitting existing experts and pruning them."""

from dataclasses import dataclass, replace

import numpy as np
from scipy.special import logsumexp

from . import _regime_compact, _regime_refit
from ._regime_calibration import _Scale
from ._regime_filter import forward, smooth
from ._regime_model import AdaptiveRegimeRegressor, _Branch, _Dynamic, _Intervals, _Mixture
from ._regime_selection import select as _select
from ._regimes import _regress, fit_regimes
from ._switching import _gate, _log_density, _rms
from .basic import Dataset
from .engine import train as fit_trees
from .local_growth import pred, trees
from .residual import _prepare, fit_experts


@dataclass
class _State:
    model: _Mixture
    membership: np.ndarray
    errors: np.ndarray
    score: np.ndarray


def _partition(values, weights):
    """Two contiguous groups with the largest weighted between-group sum of squares."""
    order = np.argsort(values)
    w, v = weights[order], values[order]
    mass = w.cumsum()
    other = mass[-1] - mass
    valid = (mass >= 48) & (other >= 48) & (v < np.roll(v, -1))
    if not valid.any():
        return None
    gain = np.cumsum(w * (v - np.average(v, weights=w))) ** 2
    i = np.argmax(np.where(valid, gain / np.maximum(mass * other, 1e-10), -1))
    return values > v[i]


def _window(x):
    # Local sums excluding the center, for training only.
    t = np.arange(len(x))
    sums = np.concatenate([np.zeros_like(x[:1]), np.cumsum(x, axis=0)])
    return sums[np.minimum(t + 9, len(x))] - sums[np.maximum(t - 8, 0)] - x


def _split_weights(r, j, side):
    w = r[:, j]
    child = w * np.where(side, 0.985, 0.015)
    result = np.column_stack([r, child])
    result[:, j] -= child
    return result


def _shrink_weights(r, i, j):
    """Merge i into j, or remove i and renormalize the remaining odds."""
    kept = np.arange(r.shape[1]) != i
    result = r[:, kept].copy()
    if j is not None:
        result[:, j - int(j > i)] += r[:, i]
    else:
        mass = result.sum(axis=1, keepdims=True)
        result = np.divide(result, mass, out=np.full_like(result, 1 / result.shape[1]), where=mass > 1e-12)
    return result


def _robust(logp, scale):
    # Common broad background during selection only. A single distant
    # observation should not outweigh a repeated advantage in the bulk.
    return np.logaddexp(logp, np.log(1e-5 / scale))


def _wins(current, new, penalty):
    delta = new - current
    return delta.sum() > max(penalty, delta.max(), 1.5 * np.sqrt(len(delta)) * delta.std())


def _memberships(emissions, initial, transition):
    prior, filtered, _ = forward(initial, transition, emissions)
    return smooth(prior, filtered, transition)


def _transition(counts):
    """Pool poorly supported transition probabilities using a BIC penalty."""
    k = len(counts)
    full = counts + 0.5
    full /= full.sum(1, keepdims=True)
    jumps = counts.copy()
    np.fill_diagonal(jumps, 0)
    rate = (jumps.sum() + 0.5) / (counts.sum() + 1)
    tied = np.full_like(full, rate / (k - 1))
    np.fill_diagonal(tied, 1 - rate)
    gain = (counts * np.log(full / tied)).sum()
    if 2 * gain > (k * (k - 1) - 1) * np.log1p(counts.sum()):
        return full, False
    return tied, True


class _Search:
    def __init__(self, x, y, c, target):
        self.x, self.y, self.c, self.target = x, y, c, target
        self.center = x.mean(0)
        self.scale = x.std(0)
        self.scale[self.scale == 0] = 1
        self.z = np.column_stack([np.ones(len(y)), (x - self.center) / self.scale])
        self.floor = 1e-3 * _rms(y - y.mean())
        self.normalizer = _rms(target - target.mean())
        self.history = []
        # A compact nonlinear basis for measuring changes in conditional
        # relationships. A large local noise variance alone has zero signed score.
        a = np.clip(self.z[:, 1:], -3, 3)
        self.features = np.column_stack([self.z[:, 0], a, (a**2 - 1) * 0.7, np.sign(a)])
        self.order = np.argsort(x, axis=0, kind="stable").T

    def split(self, state, j, mode):
        w = state.membership[:, j]
        if w.sum() < 100:
            return None
        e = state.errors[:, j]
        scaled = np.clip(e / state.model.scales[j], -4, 4) * w
        if mode == "input":
            # Search feature thresholds by change of the regression score,
            # even when both sides have the same unconditional target mean.
            # Remove pooled main effects before looking for effect modifiers.
            baseline = self.features @ _regress(self.features, self.y, w)
            error = self.y - baseline
            norm = np.sqrt(w @ error**2 / w.sum())
            score = w[:, None] * np.clip(error[:, None] / max(self.floor, norm), -4, 4) * self.features
            score -= w[:, None] * score.sum(axis=0) / w.sum()
            best, side = 0, None
            for col, ix in enumerate(self.order):
                m = w[ix].cumsum()
                valid = (m >= 48) & (m[-1] - m >= 48) & (self.x[ix, col] < np.roll(self.x[ix, col], -1))
                if not valid.any():
                    continue
                f = (m / m[-1])[:, None]
                left = np.cumsum(score[ix], axis=0)
                squares = np.cumsum(score[ix] ** 2, axis=0)
                variance = (1 - f) ** 2 * squares + f**2 * np.maximum(squares[-1] - squares, 0)
                gain = left**2 / np.maximum(variance, 1e-8)
                gain[:, 1 + col :: self.x.shape[1]] = 0
                # A single change in the level can be the shape of a
                # response. Prefer a boundary changing several relationships.
                strength = (gain[:, 0] * 0.2 + np.maximum(gain[:, 1:] - 5, 0).sum(axis=1)) * valid
                # Prefer abrupt changes. A smooth interaction can otherwise
                # make either of the two variables look like a switch.
                radius = max(32, m[-1] / 12)
                low = np.searchsorted(m, m - radius).clip(0, len(w) - 1)
                high = np.searchsorted(m, m + radius).clip(0, len(w) - 1)
                jump = (2 * left - left[low] - left[high]) ** 2
                local = jump / np.maximum(squares[high] - squares[low], 1e-8)
                local[:, 1 + col :: self.x.shape[1]] = 0
                strength *= np.where(
                    strength > 3 * np.log(len(w) * self.x.shape[1]), 1 + np.maximum(local[:, 1:] - 4, 0).sum(axis=1), 1
                )
                cut = strength.argmax()
                if strength[cut] > best:
                    best = strength[cut]
                    side = self.x[:, col] > self.x[ix[cut], col]
            return side if best > 3 * np.log(len(w) * self.x.shape[1]) else None
        if mode == "markov":
            s = scaled[:, None] * self.features
            s -= w[:, None] * s.sum(axis=0) / w.sum()
            delayed = _window(s)
            products = s * delayed
            significance = products.sum(axis=0) / np.sqrt((products**2).sum(axis=0) + 1e-12)
            if significance.max() < 4:
                return None
            cross = s.T @ delayed
            signal = s @ np.linalg.eigh(cross + cross.T)[1][:, -1]
            direction = (signal + _window(signal)) / np.maximum(1, w + _window(w))
        else:
            s = scaled[:, None] * self.z
            z = self.z @ np.linalg.eigh(s.T @ s)[1][:, -1]
            direction = e * z / (z**2 + 0.1)
        return _partition(direction, w)

    def _intervals(self, r):
        # When a single input almost perfectly separates the experts,
        # estimate its cuts at full resolution instead of using tree bins.
        centers = (r.T @ self.z[:, 1:]) / r.sum(0)[:, None]
        axis = int(np.argmax(np.var(centers, axis=0)))
        columns = np.argsort(centers[:, axis])
        ix = self.order[axis]
        values = self.x[ix, axis]
        difference = -np.diff(r[ix][:, columns], axis=1)
        cumulative = np.cumsum(difference, axis=0)[:-1]
        cumulative[values[:-1] == values[1:]] = -np.inf
        index = cumulative.argmax(axis=0)
        if (np.diff(index) <= 0).any():
            return None
        a, b = values[index], values[index + 1]
        cuts = np.where(0.5 * a + 0.5 * b < b, 0.5 * a + 0.5 * b, a)
        result = _Intervals(axis, cuts, columns)
        agreement = (result.probabilities(self.x) * r).sum(0) / r.sum(0)
        return result if agreement.min() > 0.90 else None

    def _nonlinear(self, error, w):
        # Screen for reproducible departures from a linear fit using binned
        # first moments. Avoid fitting forests to pure state noise.
        var = w @ (error**2)
        if var == 0:
            return False
        for code in self.codes:
            mass = np.bincount(code, weights=w)
            sums = np.bincount(code, weights=w * error)
            if ((sums**2) / np.maximum(mass, 1)).sum() * w.sum() > max(42, 0.012 * w.sum()) * var:
                return True
        return False

    def _coefficients(self, z, y, w):
        return _regress(z, y, w)

    def fit(self, r, mode, rounds):
        k = r.shape[1]
        counts = None
        for step in range(rounds):
            mass = r.sum(0)
            if mass.min() < max(28, self.z.shape[1] + 2):
                return None
            beta = np.column_stack([self._coefficients(self.z, self.y, w) for w in r.T])
            errors = self.y[:, None] - self.z @ beta
            forests = [None] * k
            for i, w in enumerate(r.T):
                if self._nonlinear(errors[:, i], w):
                    forest = trees(self.x, errors[:, i], 48, leaves=7, weight=w)
                    errors[:, i] -= pred(forest, self.x)
                    forests[i] = forest
            scales = np.maximum(np.sqrt((r * errors**2).sum(0) / mass), self.floor)
            initial = (mass + 0.5) / (mass.sum() + 0.5 * k)
            transition = gate = intervals = None
            ll = _log_density(errors, scales)
            if mode == "markov" and k > 1:
                if counts is None:
                    counts = r[:-1].T @ r[1:]
                transition = counts + 0.5
                transition /= transition.sum(1, keepdims=True)
                prior, filtered, _ = forward(initial, transition, ll)
                updated, counts = smooth(prior, filtered, transition)
            else:
                intervals = self._intervals(r) if mode == "input" and k > 1 else None
                if intervals is not None:
                    p = intervals.probabilities(self.x)
                elif mode == "input" and k > 1:
                    gate = tuple(_gate(self.x, np.clip(w, 0, 1)) for w in r.T)
                    p = np.clip(np.column_stack([pred(m, self.x) for m in gate]), 1e-6, 1 - 1e-6)
                else:
                    p = initial
                joint = ll + np.log(p)
                updated = np.exp(joint - logsumexp(joint, axis=1, keepdims=True))
            if step > 0 and np.mean(np.abs(updated - r)) < 2e-4:
                break
            r = updated
        ix = np.argsort(scales, kind="stable")
        mixture = _Mixture(
            self.center,
            self.scale,
            beta[:, ix],
            tuple(forests[i] for i in ix),
            scales[ix],
            initial[ix],
            None if transition is None else transition[np.ix_(ix, ix)],
            None if gate is None else tuple(gate[i] for i in ix),
            None if intervals is None else replace(intervals, columns=np.argsort(ix)[intervals.columns]),
        )
        d = mixture.distribution(self.c, self.target)[0]
        score = _robust(d.logpdf(self.target), self.normalizer) - 0.5 * ((self.target - d.mean) / self.normalizer) ** 2
        return _State(mixture, updated[:, ix], errors[:, ix], score)

    def _proposal(self, s, mode, action, i, j, *, r, rounds):
        candidate = self.fit(r, mode, rounds)
        event = {"mode": mode, "action": action, "count": s.membership.shape[1], "state": int(i), "accepted": False}
        if j is not None:
            event["into"] = int(j)
        if candidate is not None:
            event["gain"] = float((candidate.score - s.score).mean())
        self.history.append(event)
        return candidate, event

    def _prune(self, s, mode):
        # Compare a refit of the two most similar functions and removal of
        # the least supported state. Both operations re-estimate all gates.
        m = s.model
        means = m.means(self.c)
        k = len(m.scales)
        if k <= 1:
            return None
        a, b = np.triu_indices(k, k=1)
        dist = ((means[:, a] - means[:, b]) ** 2).mean(0) + (m.scales[a] - m.scales[b]) ** 2
        pair = dist.argmin()
        proposals = []
        for action, i, j in (("merge", a[pair], b[pair]), ("delete", s.membership.sum(0).argmin(), None)):
            r = _shrink_weights(s.membership, i, j)
            child, event = self._proposal(s, mode, action, i, j, r=r, rounds=4)
            if child is not None:
                proposals.append((child, event))
        return max(proposals, key=lambda p: p[0].score.sum(), default=None)

    def grow(self, root, mode):
        current = root
        penalty = 2 * np.log(len(self.c))
        while len(current.model.scales) < 8:
            proposals = []
            # Spend branch trials on the states carrying most unexplained energy.
            priority = (current.membership * current.errors**2).sum(0)
            for j in np.argsort(-priority)[:3]:
                side = self.split(current, j, mode)
                if side is None:
                    continue
                candidate, event = self._proposal(
                    current, mode, "split", j, None, r=_split_weights(current.membership, j, side), rounds=6
                )
                if candidate is not None:
                    proposals.append((candidate, event))
            if not proposals:
                break
            best, event = max(proposals, key=lambda p: p[0].score.sum())
            if not _wins(current.score, best.score, penalty):
                if len(current.model.scales) == 1:
                    break
                # An overcomplete proposal can still improve the current
                # partition through a split followed by a merge or deletion.
                compact = self._prune(best, mode)
                if compact and _wins(current.score, compact[0].score, penalty):
                    current, shrink = compact
                    event["accepted"] = shrink["accepted"] = True
                break
            event["accepted"] = True
            current = best
        while len(current.model.scales) > 1:
            compact = self._prune(current, mode)
            if not compact or _wins(compact[0].score, current.score, penalty):
                break
            current, event = compact
            event["accepted"] = True
        return current

    def _refit(self, model):
        """Keep the discovered structure and use the screening rows in a final linear EM fit."""
        if model.gate is not None or any(m is not None for m in model.forests):
            return model
        z = np.vstack([self.z, np.column_stack([np.ones(len(self.c)), (self.c - self.center) / self.scale])])
        y = np.r_[self.y, self.target]
        beta, scales = model.beta, model.scales
        initial, transition = model.initial, model.transition
        fixed = None
        if model.intervals is not None:
            fixed = model.intervals.probabilities(np.vstack([self.x, self.c]))
        for _ in range(4):
            ll = _log_density(y[:, None] - z @ beta, scales)
            tied = False
            if transition is None:
                joint = ll + np.log(initial if fixed is None else fixed)
                r = np.exp(joint - logsumexp(joint, axis=1, keepdims=True))
            else:
                # Neither the initial state nor the lag crosses the split.
                train, left = _memberships(ll[: len(self.y)], initial, transition)
                screen, right = _memberships(ll[len(self.y) :], initial, transition)
                r = np.vstack([train, screen])
                transition, tied = _transition(left + right)
            mass = r.sum(0)
            if mass.min() < max(28, z.shape[1] + 2):
                return model
            initial = np.full_like(mass, 1 / len(mass)) if tied else (mass + 0.5) / (len(y) + 0.5 * len(mass))
            beta = np.column_stack([self._coefficients(z, y, w) for w in r.T])
            scales = np.maximum(np.sqrt((r * (y[:, None] - z @ beta) ** 2).sum(0) / mass), self.floor)
        order = np.argsort(scales, kind="stable")
        intervals = model.intervals
        if intervals is not None:
            intervals = replace(intervals, columns=np.argsort(order)[intervals.columns])
        return replace(
            model,
            initial=initial[order],
            beta=beta[:, order],
            scales=scales[order],
            intervals=intervals,
            transition=None if transition is None else transition[np.ix_(order, order)],
        )

    def paths(self):
        cuts = np.quantile(self.x, np.arange(1, 16) / 16, axis=0)
        self.codes = [np.searchsorted(cuts[:, i], col) for i, col in enumerate(self.x.T)]
        root = self.fit(np.ones((len(self.x), 1)), "constant", 1)
        yield "single", root.model
        found = False
        for mode in ("input", "markov", "constant"):
            if mode == "constant" and found:
                break
            state = self.grow(root, mode)
            if state is not root and len(state.model.scales) > 1:
                found = True
                fitted = self._refit(state.model)
                yield mode, fitted
                if mode == "markov":
                    yield "marginal", replace(fitted, transition=None)


class _DynamicSearch(_Search):
    """Grow Markov-switching ARX regressions on observed one-step lags."""

    def __init__(self, x, y, c, target):
        self.center_y = float(y.mean())
        design = np.column_stack([x[1:], x[:-1], y[:-1] - self.center_y])
        calibration = np.column_stack([c, np.vstack([c[:1], c[:-1]]), np.r_[0, target[:-1] - self.center_y]])
        super().__init__(design, y[1:], calibration, target)
        self.reference = _regress(self.z, self.y, np.ones(len(self.y)))
        self.reference[-1] = np.clip(self.reference[-1], -0.995 * self.scale[-1], 0.995 * self.scale[-1])

    def _coefficients(self, z, y, w):
        # Ridge toward the pooled dynamics. When the unconstrained lag
        # would be unstable, fit the other coefficients at its nearest bound.
        gram = z.T @ (w[:, None] * z)
        rhs = z.T @ (w * y)
        ridge = np.sqrt(z.shape[1]) * (1 - w.mean()) + 1e-5 * w.sum()
        gram.flat[:: len(gram) + 1] += ridge
        rhs += ridge * self.reference
        beta = np.linalg.solve(gram, rhs)
        limit = 0.995 * self.scale[-1]
        if abs(beta[-1]) > limit:
            beta[-1] = np.clip(beta[-1], -limit, limit)
            beta[:-1] = np.linalg.solve(gram[:-1, :-1], rhs[:-1] - gram[:-1, -1] * beta[-1])
        return beta

    def _nonlinear(self, error, w):
        return False

    def split(self, state, j, mode):
        # Look for persistent changes in slope and in the lag coefficient.
        # If the signed scores do not persist, try a pure volatility break.
        side = super().split(state, j, mode)
        if side is not None:
            return side
        w = state.membership[:, j]
        if w.sum() < 100:
            return None
        noise = np.clip(np.abs(state.errors[:, j]) / state.model.scales[j], 0, 4)
        centered = w * (noise - np.average(noise, weights=w))
        lagged = _window(centered)
        products = centered * lagged
        if products.sum() < 4 * np.linalg.norm(products):
            return None
        return _partition((centered + lagged) / np.maximum(w + _window(w), 1), w)

    def candidates(self):
        root = self.fit(np.ones((len(self.y), 1)), "markov", 1)
        yield _Dynamic("arx", root.model, self.center_y)
        state = self.grow(root, "markov")
        if len(state.model.scales) > 1:
            yield _Dynamic("arx_markov", self._refit(state.model), self.center_y)
        for event in self.history:
            event["mode"] = "arx_markov"


def _linear_ar(search):
    """Estimate regression and AR(1) residuals together by feasible GLS."""
    z, y = search.z, search.y
    beta = _regress(z, y, np.ones(len(y)))
    for _ in range(5):
        residual = y - z @ beta
        a, b = residual[:-1], residual[1:]
        lag = float(np.clip((a @ b) / max(a @ a, 1e-24), -0.995, 0.995))
        if abs(lag) < 2 / np.sqrt(len(a)):
            return None
        design = z[1:] - lag * z[:-1]
        design[:, 0] = 1
        target = y[1:] - lag * y[:-1]
        beta = _regress(design, target, np.ones(len(target)))
        beta[0] /= 1 - lag
    errors = search.target - beta[0] - ((search.c - search.center) / search.scale) @ beta[1:]
    scale = _rms(errors[1:] - lag * errors[:-1])
    linear = _Mixture(search.center, search.scale, beta[:, None], (None,), np.array([scale]), np.ones(1))
    return _Branch("linear_ar", linear, lag=lag)


def _lag(base, x, y):
    """Train the residual predictor only on a reserved contiguous prefix."""
    error = y - base.predict(x)
    a, b = error[:-1], error[1:]
    coefficient = float(np.clip((a @ b) / max(a @ a, 1e-24), -0.995, 0.995))
    if abs(coefficient) < 2 / np.sqrt(len(a)):
        return None
    innovations = base.fit_switching(x[1:], y[1:] - coefficient * a)
    return _Branch("autoregressive", innovations, lag=coefficient)


def _additional(train, y, options):
    # A low-variance intercept for weak signals, and a direct tree fit
    # for relationships with no persistent state changes.
    intercept = float(y.mean())
    center = np.zeros(train.shape[1])
    beta = np.r_[intercept, center][:, None]
    params = {
        "objective": "regression",
        "extra_trees": True,
        "num_leaves": 32,
        "min_data_in_leaf": 24,
        "lambda_l2": 2.0,
        "learning_rate": 0.09,
        "num_threads": 1,
        "force_col_wise": True,
        "verbosity": -1,
        "boost_from_average": False,
    }
    randomized = fit_trees(params, Dataset(train, label=y - intercept), num_boost_round=220)
    for name, forest in (
        ("intercept", None),
        ("direct", trees(train, y - intercept, 120, leaves=16, rate=0.08)),
        ("randomized", randomized),
    ):
        errors = options.target - intercept
        if forest is not None:
            errors = errors - pred(forest, options.c)
        model = _Mixture(center, center + 1, beta, (forest,), np.array([_rms(errors)]), np.ones(1))
        yield _Branch(name, model)


def _combine(static, ordered, c, target, history, *, audit):
    def model(first, second, log):
        independent = _select(first, c, target, log, "static")
        sequential = _select(second, c, target, log, "ordered")
        return AdaptiveRegimeRegressor(independent, sequential, log)

    full = model(static, ordered, history)
    if not audit:
        return full
    without_ar_em = [b for b in ordered if b.source != "arx_markov"]
    blocked = {"smooth", "input", "markov", "marginal", "constant", "arx_markov"}
    without_growth = model(
        [b for b in static if b.source not in blocked], [b for b in ordered if b.source not in blocked], []
    )
    return full, model(static, without_ar_em, []), without_growth


def _extend(static, ordered, options, train, response):
    for branch in _additional(train, response, options):
        static.append(branch)
        ordered.append(branch)
    if len(options.y) > 2 * options.x.shape[1] + 32:
        dynamic = _DynamicSearch(options.x, options.y, options.c, options.target)
        ordered.extend(dynamic.candidates())
        options.history.extend(dynamic.history)


def _fit_guarded(x, y, *, validation, calibration, audit=False):
    data = _prepare(x, y, validation, calibration)
    x, y = data.x, data.y
    v, labels = data.validation
    c, target = data.calibration
    train, response = np.vstack([x, v]), np.r_[y, labels]
    search = len(c) >= 240 and len(train) >= max(240, 4 * x.shape[1]) and np.ptp(response) > 0
    cut = 3 * len(c) // 5 if search else len(c)
    incumbent = fit_regimes(x, y, validation=(v, labels), calibration=(c[:cut], target[:cut]))
    static = [_Branch("previous", incumbent)]
    ordered = [_Branch("previous", incumbent, ordered=True)]
    if not search:
        fallback = AdaptiveRegimeRegressor(static[0], ordered[0], [])
        return (fallback, fallback, fallback) if audit else fallback
    # Bound repeated EM fits while preserving contiguous transitions.
    span = max(6144, 4 * x.shape[1])
    options = _Search(train[-span:], response[-span:], c[:cut], target[:cut])
    for name, mixture in options.paths():
        branch = _Branch(name, mixture)
        if mixture.transition is None:
            static.append(branch)
        ordered.append(branch)
    linear = _linear_ar(options)
    if linear is not None:
        ordered.append(linear)
    shared = incumbent._model
    if static[0].count > 1 or ordered[0].count > 1:
        common = shared.fit_switching(c[:cut], target[:cut])
        static.append(_Branch("pooled", common))
        ordered.append(_Branch("pooled", common, ordered=True))
    lag = _lag(shared, c[:cut], target[:cut])
    if lag is not None:
        ordered.append(lag)
    half = cut // 2
    additive = fit_experts(x, y, validation=(v, labels), calibration=(c[:half], target[:half]))
    alternative = additive.fit_switching(c[half:cut], target[half:cut])
    static.append(_Branch("additive", alternative))
    ordered.append(_Branch("additive", alternative, ordered=True))
    lag = _lag(additive, c[half:cut], target[half:cut])
    if lag is not None:
        ordered.append(replace(lag, source="additive_ar"))
    _extend(static, ordered, options, train, response)
    for candidate in list(_regime_refit.candidates(train, response, options, static)):
        static.append(candidate)
        ordered.append(candidate)
    _regime_refit.extend_persistent(train, response, options, static, ordered)
    result = _combine(static, ordered, c[cut:], target[cut:], options.history, audit=audit)
    features, labels = np.vstack([train, c]), np.r_[response, target]

    def finish(m, candidates):
        # Compare before any candidate has been refit on the confirmation labels.
        choice = _regime_compact.select(
            candidates, m._ordered, features, labels, train=len(train), cut=len(train) + cut
        )
        fitted = _regime_refit.finish(m, features, labels, len(c), len(c) - cut)
        if choice is not None:
            fitted._opening, details = choice
            fitted.history.append(
                {"mode": "ordered", "action": "compact", "count": fitted._opening.count, "accepted": True, **details}
            )
        else:
            predicted = m._ordered.distribution(c[cut:], target[cut:])[0]
            fitted._calibration = _Scale.estimate(predicted, target[cut:])
            if fitted._calibration:
                fitted.history.append({"mode": "ordered", "action": "calibrate", "accepted": True})
        return fitted

    if audit:
        full, without_ar_em, without_growth = result
        # Do not reintroduce the removed mixture seeds in the ablation.
        single = [b for b in ordered if b.source == "single"]
        return finish(full, ordered), finish(without_ar_em, ordered), finish(without_growth, single)
    return finish(result, ordered)


def fit_adaptive_regimes(x, y, *, validation, calibration):
    """Choose separate regressions by growing and pruning mixtures from one state.

    Pass disjoint numeric training, validation and calibration blocks in
    chronological order. Independent and sequential predictions are selected
    separately. Ordered candidates include Markov regressions with a
    different autoregressive coefficient for each state. If several
    predictors are retained, their weights can change with feedback.
    Keep final test rows separate from all three blocks.
    """
    return _fit_guarded(x, y, validation=validation, calibration=calibration)
