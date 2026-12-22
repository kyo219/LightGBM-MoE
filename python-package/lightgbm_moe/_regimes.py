"""Discover two distinct conditional regressions by reassigning rows between experts."""

from dataclasses import dataclass, replace

import numpy as np
from scipy.special import logsumexp

from ._switching import _better, _forward, _gate, _Law, _likelihood, _log_density, _rms
from .basic import Booster
from .local_growth import pred, trees
from .residual import _prepare, fit_experts


@dataclass(frozen=True)
class _ExpertPair:
    center: np.ndarray
    scale: np.ndarray
    beta: np.ndarray
    forests: tuple
    start: str
    reassigned: float

    @property
    def kinds(self):
        return ["linear" if model is None else "boosted" for model in self.forests]

    def predict(self, x):
        means = self.beta[0] + ((x - self.center) / self.scale) @ self.beta[1:]
        if len(x):
            for k, model in enumerate(self.forests):
                if model is not None:
                    means[:, k] += pred(model, x)
        return means

    def record(self):
        return {
            "center": self.center.tolist(),
            "scale": self.scale.tolist(),
            "beta": self.beta.tolist(),
            "start": self.start,
            "reassigned": self.reassigned,
            "forests": [None if m is None else m.model_to_string() for m in self.forests],
        }

    @classmethod
    def restore(cls, obj, width):
        center, scale, beta = (np.asarray(obj[k], dtype=float) for k in ("center", "scale", "beta"))
        start = obj["start"]
        reassigned = float(obj["reassigned"])
        if (
            start not in ("direction", "level", "magnitude", "temporal")
            or not 0 <= reassigned <= 1
            or center.shape != (width,)
            or scale.shape != (width,)
            or beta.shape != (width + 1, 2)
            or not all(np.isfinite(v).all() for v in (center, scale, beta))
            or (scale <= 0).any()
            or len(obj["forests"]) != 2
        ):
            raise ValueError("Invalid expert parameters")
        forests = tuple(None if s is None else Booster(model_str=s) for s in obj["forests"])
        if any(m is not None and m.num_feature() != width for m in forests):
            raise ValueError("Invalid expert tree width")
        return cls(center, scale, beta, forests, start, reassigned)


def _smooth(prior, posterior, gate, rho):
    """Smooth only training memberships and count draws from the gate versus copies."""
    # P(S[t]=1 | S[t+1]=k, y[:t+1]) for k=0 and k=1.
    if_one = posterior[:-1] * (rho + (1 - rho) * gate) / prior[1:]
    if_zero = posterior[:-1] * (1 - rho) * (1 - gate) / (1 - prior[1:])
    r = posterior.copy()
    for t in range(len(r) - 2, -1, -1):
        r[t] = if_zero[t] + (if_one[t] - if_zero[t]) * r[t + 1]
    r = np.clip(r, 0, 1)
    # A redraw can select the previous state again. Count only actual copies.
    new_one = (1 - rho) * gate * (r[1:] / prior[1:]).sum()
    new_zero = (1 - rho) * (1 - gate) * ((1 - r[1:]) / (1 - prior[1:])).sum()
    resets = new_one + new_zero
    next_gate = (new_one + r[0] + 0.5) / (resets + 2)
    next_rho = np.clip(1 - (resets + 0.5) / len(r), 0, 0.9999)
    return r, float(next_gate), float(next_rho)


def _regress(z, y, weights):
    gram = z.T @ (weights[:, None] * z)
    gram.flat[:: len(gram) + 1] += 1e-5 * weights.sum()
    gram[0, 0] = weights.sum()
    return np.linalg.solve(gram, z.T @ (weights * y))


def _neighbours(signal):
    # Cross-products at nonzero lags separate persistent differences in
    # conditional means from a large, independent observation variance.
    sums = np.r_[0.0, np.cumsum(signal)]
    t = np.arange(len(signal))
    return sums[np.minimum(t + 9, len(signal))] - sums[np.maximum(t - 8, 0)] - signal


def _temporal_start(x, y):
    """Find a persistent regression contrast before assigning either expert."""
    n, d = x.shape
    baseline = trees(x, y - y.mean(), 32, leaves=6)
    e = y - y.mean() - pred(baseline, x)
    e = np.clip(e / _rms(e), -4, 4)
    # Each column supplies a piecewise-constant basis. Multiply by the
    # signed residual. Apply the lagged covariance by implicit products,
    # without constructing a dense (n, 12*d) design.
    codes = np.empty((d, n), dtype=np.int32)
    cuts = np.quantile(x, np.arange(1, 12) / 12, axis=0)
    for j in range(d):
        codes[j] = 12 * j + np.searchsorted(cuts[:, j], x[:, j])

    def product(vector):
        return e * (vector[codes].sum(axis=0) / np.sqrt(d))

    def transpose(values):
        weights = e * values
        return np.bincount(codes.ravel(), weights=np.tile(weights, d), minlength=12 * d)

    vector = np.cos(np.arange(12 * d))
    for _ in range(12):
        score = product(vector)
        vector = transpose(_neighbours(score - score.mean()))
        vector /= max(np.linalg.norm(vector), 1e-12)
    score = product(vector)
    score -= score.mean()
    signal = score + _neighbours(score)
    return np.where(signal > np.median(signal), 0.95, 0.05)


@dataclass(frozen=True)
class _Fit:
    x: np.ndarray
    y: np.ndarray
    center: np.ndarray
    scale: np.ndarray
    z: np.ndarray
    floor: float

    def starts(self):
        # Equal and opposite slopes can have zero marginal correlation with y.
        # Find a direction along which large residuals are concentrated.
        e = self.y - self.z @ _regress(self.z, self.y, np.ones(len(self.y)))
        e = e / _rms(e)
        contrast = self.z[:, 1:] * np.clip(e[:, None], -4, 4)
        direction = np.linalg.eigh(contrast.T @ contrast)[1][:, -1]
        for name, signal in (("direction", contrast @ direction), ("level", e), ("magnitude", np.abs(e))):
            yield name, np.where(signal > np.median(signal), 0.9, 0.1)

    def step(self, r, boosted):
        weights = np.column_stack([1 - r, r])
        mass = weights.sum(axis=0)
        if mass.min() < max(24, self.z.shape[1] + 2):
            return None
        beta = np.column_stack([_regress(self.z, self.y, w) for w in weights.T])
        error = self.y[:, None] - self.z @ beta
        forests = [None, None]
        for k, use_tree in enumerate(boosted):
            if use_tree:
                forests[k] = trees(self.x, error[:, k], 32, leaves=6, weight=weights[:, k])
                error[:, k] -= pred(forests[k], self.x)
        scales = np.maximum(np.sqrt((weights * error**2).sum(axis=0) / mass), self.floor)
        return beta, forests, scales, error

    def refine(self, r, *, seed, rounds, routing="constant", boosted=(False, False)):
        """Refit each conditional mean, its scale and the gate after each E-step."""
        gate = float(r.mean())
        rho = 0.85 if routing == "sequence" else 0.0
        for iteration in range(rounds):
            fit = self.step(r, boosted)
            if fit is None:
                return None
            beta, forests, scales, error = fit
            if routing == "input":
                gate = _gate(self.x, r)
                prior = np.clip(pred(gate, self.x), 1e-6, 1 - 1e-6)
            else:
                prior = np.full(len(r), gate)
            likelihood = _likelihood(error, scales)
            if rho:
                prior, _ = _forward(prior, likelihood, rho, None)
            numerator = prior * likelihood[:, 1]
            posterior = numerator / (numerator + (1 - prior) * likelihood[:, 0])
            if routing == "sequence":
                updated, next_gate, next_rho = _smooth(prior, posterior, gate, rho)
            else:
                updated, next_gate, next_rho = posterior, float(posterior.mean()), 0.0
            stable = routing != "sequence" or max(abs(next_rho - rho), abs(next_gate - gate)) < 1e-5
            if iteration + 1 == rounds or (stable and np.mean(np.abs(updated - r)) < 1e-5):
                break
            r, gate, rho = updated, next_gate, next_rho
        logp = _log_density(error, scales)
        score = logsumexp(logp, b=np.column_stack([1 - prior, prior]), axis=1).sum()
        # Canonicalize labels only at the end. A gate for state 1 must also
        # switch sides if the expert with the smaller scale changes.
        order = np.argsort(scales, kind="stable")
        flipped = bool(order[0] == 1 and routing == "input")
        if order[0] == 1 and not flipped:
            gate = 1 - gate
        name, initial = seed
        changed = float(np.mean((initial > 0.5) != (updated > 0.5)))
        experts = _ExpertPair(self.center, self.scale, beta[:, order], tuple(forests[j] for j in order), name, changed)
        law = _Law("tree" if routing == "input" else "mixture", scales[order], gate, rho, experts, flipped)
        return score, updated, law

    def candidates(self):
        best = None
        for seed in self.starts():
            trial = self.refine(seed[1], seed=seed, rounds=18)
            if trial is not None and (best is None or trial[0] > best[0]):
                best, origin = trial, seed
        if best is not None:
            for mode in ("constant", "input", "sequence"):
                linear = best if mode == "constant" else self.refine(best[1], seed=origin, routing=mode, rounds=8)
                if linear is None:
                    continue
                yield linear[2]
                for pattern in ((True, False), (False, True), (True, True)):
                    result = self.refine(linear[1], seed=origin, routing=mode, boosted=pattern, rounds=4)
                    if result is not None:
                        yield result[2]
        # The nonlinear search has its own starting point even if no
        # two-linear-expert model could be fitted.
        temporal = ("temporal", _temporal_start(self.x, self.y))
        for pattern in ((False, False), (True, False), (False, True), (True, True)):
            result = self.refine(temporal[1], seed=temporal, routing="sequence", boosted=pattern, rounds=5)
            if result is not None:
                yield result[2]


def _admit(reference, law, x, y):
    forecast = law.forecast(x, None, target=y)[0]
    logp = forecast.logpdf(y)
    if not _better(reference.logpdf(y), logp):
        return False
    error = y - reference.mean
    scale = _rms(error)
    if _better((error / scale) ** 2, ((forecast.mean - y) / scale) ** 2):
        return False
    # Force either regression to serve both states. Re-filter with the
    # restricted emissions so that this control cannot see the full posterior.
    shared = replace(law, experts=None)
    for mean in forecast.component_means.T:
        control = shared.forecast(x, mean, target=y)[0]
        if not _better(control.logpdf(y), logp):
            return False
    return True


def fit_regimes(x, y, *, validation, calibration):
    """Learn state-specific regressions and noise scales with no tuning arguments.

    Supply disjoint training, validation (at least 8 rows) and calibration
    (at least 4 rows) pairs in order. Reserve a separate test set. The pooled
    model uses the halves of validation for its two selection sets. Independent
    experts fit the training and validation rows together. Calibration selects
    the shared-mean fallback or separate regressions for each prediction mode.
    Use filter() for one chronological series with observed past outcomes.
    """
    data = _prepare(x, y, validation, calibration)
    x, y = data.x, data.y
    v, labels = data.validation
    c, target = data.calibration
    if len(v) < 8:
        raise ValueError("Expected at least 8 validation rows")
    mid = len(v) // 2
    base = fit_experts(x, y, validation=(v[:mid], labels[:mid]), calibration=(v[mid:], labels[mid:]))
    if len(c) < 192 or len(x) + len(v) < max(192, 4 * x.shape[1]):
        return base.fit_switching(c, target)

    train, response = np.vstack([x, v]), np.r_[y, labels]
    center = train.mean(axis=0)
    scale = train.std(axis=0)
    scale[scale == 0] = 1
    z = np.column_stack([np.ones(len(train)), (train - center) / scale])
    rms = _rms(response - response.mean())
    if rms <= 1e-12:
        return base.fit_switching(c, target)
    fit = _Fit(train, response, center, scale, z, rms * 1e-3)
    accepted = _choose(base, c, target, fit.candidates())
    model = base.fit_switching(c, target)
    model._static = accepted.get("static", model._static)
    model._ordered = accepted.get("ordered", model._ordered)
    return model


def _choose(base, c, target, candidates):
    cut = 2 * len(c) // 3
    a, b = slice(0, cut), slice(cut, None)
    # Screen on earlier rows. No contender, including the pooled reference,
    # sees a confirmation outcome before issuing its prediction for that row.
    winners = {}
    for law in candidates:
        forecast = law.forecast(c[a], None, target=target[a])[0]
        logp = forecast.logpdf(target[a])
        for mode in ("static", "ordered"):
            if mode == "static" and law.persistence:
                continue
            if mode not in winners or _better(winners[mode][0], logp):
                winners[mode] = logp, law
    accepted = {}
    if winners:
        reference = base.fit_switching(c[a], target[a])
        for mode, (_, law) in winners.items():
            if mode == "static":
                ref = reference.predict_distribution(c[b])
            else:
                ref = reference.filter().predict_then_observe(c[b], target[b])
            if _admit(ref, law, c[b], target[b]):
                accepted[mode] = law
    return accepted
