"""Discover new emission laws alongside the original forecast on a labeled stream."""

from dataclasses import dataclass, replace
from typing import NamedTuple

import numpy as np

from ._regime_filter import forecast, forward, project, smooth
from ._regime_tree import _grow, _predictive_scale, _Tree
from ._switching import PredictiveDistribution, _log_density

_BLOCK = 64
_WINDOW = 3 * _BLOCK
_MAX = 3
_FEATURES = 16


class _Window(NamedTuple):
    """Columns following X in the stream buffer. The base model keeps learning in parallel."""

    target: np.ndarray
    base_mean: np.ndarray
    base_logp: np.ndarray
    base_std: np.ndarray
    issued_mean: np.ndarray
    issued_logp: np.ndarray

    @classmethod
    def unpack(cls, rows):
        return rows[:, : -len(cls._fields)], cls(*rows[:, -len(cls._fields) :].T)


@dataclass(frozen=True, eq=False)
class _Law:
    """An immutable emission version. The same instance can survive several edits."""

    created_at: int
    scale: float
    beta: np.ndarray | None = None
    gate: tuple | None = None
    tree: _Tree | None = None

    @property
    def kind(self):
        if self.tree is not None:
            return "tree"
        return "scale" if self.beta is None else "regression"

    def active(self, x):
        if self.gate is None:
            return np.ones(len(x), dtype=bool)
        axis, cut, right = self.gate
        return (x[:, axis] > cut) == right

    def mean(self, x, base):
        if self.tree is not None:
            return self.tree.predict(x)
        if self.beta is None:
            return base
        return self.beta[0] + project(x, self.beta[1:])

    def _fields(self):
        return {
            "created_at": self.created_at,
            "scale": self.scale,
            "gate": self.gate,
            "beta": None if self.beta is None else self.beta.tolist(),
        }

    def info(self):
        info = self._fields()
        if self.tree is not None:
            info.update(n_trees=self.tree.model.num_trees(), split=self.tree.split)
        return info

    def record(self):
        info = self._fields()
        if self.tree is not None:
            info["tree"] = self.tree.record()
        return info


def _emissions(laws, x, y, base, logp):
    means = np.column_stack([base, *(law.mean(x, base) for law in laws)])
    emission = np.empty_like(means)
    emission[:, 0] = logp
    for j, law in enumerate(laws, 1):
        density = _log_density(y - means[:, j], np.array([law.scale]))[:, 0]
        emission[:, j] = np.where(law.active(x), density, logp)
    return means, emission


def _gate(x, error):
    """Search for a one-sided change in mean squared innovation."""
    order = x.argsort(axis=0, kind="stable")
    values = np.take_along_axis(x, order, axis=0)
    cuts = np.arange(1, len(x))[:, None]
    energy = np.minimum(error**2, 25)
    sums = energy[order].cumsum(0)[:-1]
    gain = (sums - cuts * energy.mean()) ** 2 / (cuts * (len(x) - cuts))
    valid = (cuts >= 16) & (cuts <= len(x) - 16) & (values[:-1] < values[1:])
    gain = np.where(valid, gain, 0)
    row, axis = np.unravel_index(gain.argmax(), gain.shape)
    if gain[row, axis] == 0:
        return None
    a, b = values[row : row + 2, axis]
    cut = a * 0.5 + b * 0.5
    right = sums[row, axis] / (row + 1) < energy.mean()
    return int(axis), float(cut if cut < b else a), bool(right)


def _regress(x, y, w):
    """Fit on standardized columns and return coefficients in original units."""
    center, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale == 0] = 1
    standardized = (x - center) / scale
    # Bound the solve on wide inputs. Screen within this state's weighted fit.
    if x.shape[1] > _FEATURES:
        signal = standardized.T @ (w * (y - np.average(y, weights=w)))
        keep = np.argsort(abs(signal), kind="stable")[-_FEATURES:]
        standardized = standardized[:, keep]
    design = np.column_stack([np.ones(len(x)), standardized])
    gram = design.T @ (w[:, None] * design)
    gram.flat[:: len(gram) + 1] += 0.25
    gram[0, 0] -= 0.25
    beta = np.linalg.solve(gram, design.T @ (w * y))
    if x.shape[1] > _FEATURES:
        sparse = np.zeros(x.shape[1] + 1)
        sparse[0], sparse[keep + 1] = beta[0], beta[1:]
        beta = sparse
    beta[1:] /= scale
    beta[0] -= center @ beta[1:]
    return beta


def _tree_scale(x, y, m, w):
    # Be conservative: even out of fold, beat a linear fit and an offset
    # allowed to see all these responses. The next block remains untouched.
    beta = _regress(x, y, w)
    residual = y - beta[0] - x @ beta[1:]
    shifted = y - m - np.average(y - m, weights=w)
    return _predictive_scale(x, y, w, limit=min(w @ residual**2, w @ shifted**2))


def _estimate(law, x, y, m, weights, *, floor, step=0):
    w = weights * law.active(x)
    if w.sum() < 8:
        return None
    if law.tree is not None:
        # Refresh the mean twice. Between fits keep updating the Markov chain.
        if step not in (0, 3):
            return law
        if w.sum() < 32:
            return None
        if step == 0:
            scale = _tree_scale(x, y, m, w)
            if scale is None:
                return None
            law = replace(law, scale=max(floor, scale))
        return replace(law, tree=_grow(x, y, w))
    if law.beta is not None:
        law = replace(law, beta=_regress(x, y, w))
    energy = w @ (y - law.mean(x, m)) ** 2 / w.sum()
    return replace(law, scale=float(max(floor, np.sqrt(energy))))


def _fit(laws, seeds, rows):
    """EM updates the transition matrix and only the newly proposed emissions."""
    x, window = _Window.unpack(rows)
    y, m, scale = window.target, window.base_mean, window.base_std
    floor = 0.05 * np.median(scale)
    added = []
    for law, w in seeds:
        law = _estimate(law, x, y, m, w, floor=floor)
        if law is None:
            return None
        added.append(law)
    return _iterate(laws, added, rows)


def _iterate(laws, added, rows):
    x, window = _Window.unpack(rows)
    y, m, logp, scale = window[:4]
    floor = 0.05 * np.median(scale)
    k = 1 + len(laws) + len(added)
    start = np.full(k, 1 / k)
    pseudo = 8 * np.eye(k) + 0.25
    trans = pseudo / pseudo.sum(1, keepdims=True)
    _, fixed = _emissions(laws, x, y, m, logp)
    for step in range(8):
        _, updated_emission = _emissions(added, x, y, m, logp)
        emission = np.column_stack([fixed, updated_emission[:, 1:]])
        prior, post, _ = forward(start, trans, emission)
        gamma, counts = smooth(prior, post, trans)
        trans = counts + pseudo
        trans /= trans.sum(1, keepdims=True)
        for i, law in enumerate(added):
            updated = _estimate(law, x, y, m, gamma[:, 1 + len(laws) + i], floor=floor, step=step)
            if updated is None:
                return None
            added[i] = updated
    # Correct the in-sample regression scale for lost degrees of freedom.
    # Keep the adjustment bounded when only a few rows belong to a state.
    for i, law in enumerate(added):
        if law.beta is not None:
            mass = gamma[:, 1 + len(laws) + i].sum()
            ratio = min(min(len(law.beta), _FEATURES + 1) / mass, 0.25)
            added[i] = replace(law, scale=float(law.scale * np.sqrt((1 + ratio) / (1 - ratio))))
    return (*laws, *added), trans


def _seeds(rows, seen, slots, allow_regression):
    x, window = _Window.unpack(rows)
    y, m, scale = window.target, window.base_mean, window.base_std
    z = (y - m) / scale
    all_rows = np.ones(len(y))
    yield ((_Law(seen, 1.0), all_rows),)
    gate = _gate(x, z)
    if gate is not None:
        yield ((_Law(seen, 1.0, gate=gate), all_rows),)
    if not allow_regression:
        return
    # Different time spans can have opposite slopes even with an identical marginal mean.
    reg = _Law(seen, 1.0, beta=np.zeros(x.shape[1] + 1))
    yield ((reg, all_rows),)
    first, second = _contrasting_spans(x, y, m)
    yield ((reg, first),)
    if slots >= 2:
        yield ((reg, first), (reg, second))


def _contrasting_spans(x, y, m):
    spans = np.repeat(np.eye(4), len(y) // 4, axis=1)
    blocks = np.stack([_regress(x, y, w) for w in spans])
    prediction = blocks[:, :1] + blocks[:, 1:] @ x.T
    first = np.argmax(np.sum((prediction - m) ** 2, axis=1))
    second = np.argmax(np.sum((prediction - prediction[first]) ** 2, axis=1))
    return spans[first], spans[second]


def _candidates(laws, train_rows, seen, allow_regression):
    seeds_for_trees = []
    for seeds in _seeds(train_rows, seen, _MAX - len(laws), allow_regression):
        fitted = _fit(laws, seeds, train_rows)
        if fitted is not None:
            first = seeds[0][0]
            if allow_regression and ((first.kind == "scale" and first.gate is None) or len(seeds) == 2):
                seeds_for_trees.append(fitted)
            yield fitted
    # A high-noise state can hide one new function. Two different slopes
    # provide a second initialization when the functions alternate.
    for fitted in seeds_for_trees:
        candidate = _upgrade(laws, fitted, train_rows)
        if candidate is not None:
            yield candidate


def _upgrade(laws, fitted, train_rows):
    roster, trans = fitted
    x, window = _Window.unpack(train_rows)
    _, emission = _emissions(roster, x, window.target, window.base_mean, window.base_logp)
    prior, post, _ = forward(np.full(len(trans), 1 / len(trans)), trans, emission)
    gamma, _ = smooth(prior, post, trans)
    added = []
    for i, law in enumerate(roster[len(laws) :], len(laws) + 1):
        w = gamma[:, i]
        if w.sum() >= 32 and (law.beta is None or _tree_scale(x, window.target, window.base_mean, w) is not None):
            law = replace(law, beta=None, tree=_grow(x, window.target, w))
        added.append(law)
    if any(law.tree is not None for law in added):
        return _iterate(laws, added, train_rows)
    return None


def _search(laws, rows, seen, revision=None):
    """Build candidates on past rows and compare causal densities on the following block."""
    train = rows[:-_BLOCK]
    x, window = _Window.unpack(rows)
    y, m, base_logp, scale, issued, old = window
    z2 = np.minimum(((y - m) / scale) ** 2, 16)
    fit, check = z2[:-_BLOCK].mean(), z2[-_BLOCK:].mean()
    if 0.55 < fit < 1.6 or 0.6 < check < 1.4:
        return None
    if revision is not None:
        # Do not duplicate a freshly adopted correction that already explains
        # the innovation. This veto cannot promote any candidate.
        remaining = ((y - m)[-_BLOCK:] - revision) / scale[-_BLOCK:]
        if np.minimum(remaining**2, 16).mean() <= 2:
            return None
    allow_regression = fit > 2 and check > 2
    half = _BLOCK // 2
    result = None
    incumbent = old[-_BLOCK:]
    scale_score = incumbent
    best_error = (y - issued)[-_BLOCK:] ** 2
    for roster, trans in _candidates(laws, train, seen, allow_regression):
        means, emission = _emissions(roster, x, y, m, base_logp)
        prior, post, logp = forward(np.full(len(trans), 1 / len(trans)), trans, emission)
        density = logp[-_BLOCK:]
        gain = np.clip(density - old[-_BLOCK:], -4, 4)
        if gain.sum() <= 3 * np.log(_BLOCK) or min(gain[:half].sum(), gain[half:].sum()) <= 0:
            continue
        advantage = np.clip(density - incumbent, -4, 4).sum()
        if advantage <= 0:
            continue
        if roster[-1].kind != "scale":
            # An independent mean must buy evidence beyond a wider interval.
            if np.clip(density - scale_score, -4, 4).sum() < 3 * np.log(_BLOCK):
                continue
            error = (y - issued)[-_BLOCK:]
            pred = (means[-_BLOCK:] * prior[-_BLOCK:]).sum(1)
            loss = (y[-_BLOCK:] - pred) ** 2
            saving = error**2 - loss
            if (
                saving.sum() - saving.max() <= 0.2 * (error @ error)
                or min(saving[:half].sum(), saving[half:].sum()) <= 0
            ):
                continue
            if any(law.tree is not None for law in roster[len(laws) :]):
                improvement = best_error - loss
                if advantage < 3 * np.log(_BLOCK) or (improvement.sum() - improvement.max() <= 0.15 * best_error.sum()):
                    continue
            best_error = loss
        else:
            scale_score = density
        incumbent = density
        result = (roster, trans, post[-1].copy())
    if result is None:
        return None
    # Only the winning proposal may revisit the check block. Refilter with
    # those final parameters before issuing the first live prior.
    fitted = _iterate(laws, list(result[0][len(laws) :]), rows)
    if fitted is None:
        return result
    roster, trans = fitted
    _, emission = _emissions(roster, x, y, m, base_logp)
    _, post, _ = forward(np.full(len(trans), 1 / len(trans)), trans, emission)
    return roster, trans, post[-1].copy()


class _Updates(NamedTuple):
    refit: int = 0
    split: int = 0
    merge: int = 0
    replace: int = 0


@dataclass(frozen=True)
class _Tracker:
    laws: tuple = ()
    transition: np.ndarray | None = None
    previous: np.ndarray | None = None
    rows: np.ndarray | None = None
    updates: _Updates = _Updates()

    @property
    def revised(self):
        return any(self.updates) or (len(self.laws) == _MAX and self.rows is not None)

    def record(self):
        return {
            **({"updates": self.updates._asdict()} if self.revised else {}),
            "laws": [law.record() for law in self.laws],
            "transition": self.transition,
            "previous": self.previous,
            "rows": self.rows,
        }

    def predict(self, x, base):
        if not self.laws:
            return base
        mass = forecast(self.previous, self.transition, len(x), previous=self.previous)
        return _combine(base, x, self.laws, mass[:, 1:])

    def advance(self, x, y, base, seen, changes):
        if not len(y):
            return self.predict(x, base), self, 0
        state = self
        # The first admission can be retired later in the same call.
        first_change = min(changes, default=len(y))
        lp = base.logpdf(y)
        stdev = base.std
        # A batch can span multiple generations. Preserve the probabilities
        # and emission parameters that were live when each forecast was made.
        weights = {law: np.zeros(len(x)) for law in state.laws}
        start = 0
        # The incumbent can change its own corrections between predictions.
        # Start a fresh search after each such change until the first birth.
        for end in [*changes, len(y)]:
            while start < end:
                used = 0 if state.rows is None else len(state.rows)
                stop = min(start + _WINDOW - used, end)
                part = slice(start, stop)
                m = base.mean[part]
                issued, score = m, lp[part]
                if state.laws:
                    means, emission = _emissions(state.laws, x[part], y[part], m, lp[part])
                    prior, post, score = forward(state.previous, state.transition, emission, previous=state.previous)
                    for j, law in enumerate(state.laws, 1):
                        weights[law][part] = prior[:, j]
                    issued = (means * prior).sum(1)
                    state = replace(state, previous=post[-1].copy())
                block = np.column_stack([x[part], y[part], m, lp[part], stdev[part], issued, score])
                if not np.isfinite(block).all() or np.any(stdev[part] <= 0):
                    raise ValueError("Invalid online state feedback")
                rows = block if state.rows is None else np.vstack([state.rows, block])
                reset = stop in changes and not state.laws
                if len(rows) == _WINDOW:
                    state = state._review(rows, seen + stop, changes[stop] if reset else None)
                    if state.laws:
                        first_change = min(first_change, stop)
                    for law in state.laws:
                        if law not in weights:
                            weights[law] = np.zeros(len(x))
                elif reset:
                    state = replace(state, rows=None)
                else:
                    state = replace(state, rows=rows)
                start = stop
        if not weights:
            return base, state, first_change
        return _combine(base, x, tuple(weights), np.column_stack(list(weights.values()))), state, first_change

    def _review(self, rows, seen, revision):
        if len(self.laws) < _MAX:
            found = _search(self.laws, rows, seen, revision)
            if found and (revision is None or any(law.tree is not None for law in found[0])):
                return _Tracker(*found, updates=self.updates)
        if self.laws:
            from ._regime_revision import revise  # noqa: PLC0415

            edited = revise(self.laws, self.transition, rows, seen)
            if edited:
                action, roster, trans, previous = edited
                updates = self.updates._replace(**{action: getattr(self.updates, action) + 1})
                return _Tracker(roster, trans, previous, updates=updates)
        # Once a state exists, wait for disjoint evidence before changing it.
        return replace(self, rows=None if self.laws or revision is not None else rows[_BLOCK:].copy())


def _combine(base, x, laws, mass):
    if not laws:
        return base
    active = mass * np.column_stack([law.active(x) for law in laws])
    p = np.column_stack([base.probabilities * (np.maximum(0, 1 - active.sum(1, keepdims=True))), active])
    # A column can start or end inside this batch. Evaluate each version
    # only where it was active and leave placeholders everywhere else.
    added = np.repeat(base.mean[:, None], len(laws), axis=1)
    for j, law in enumerate(laws):
        used = active[:, j] > 0
        if law.kind != "scale" and np.any(used):
            added[used, j] = law.mean(x[used], base.mean[used])
    means = np.column_stack([base.component_means, added])
    scales = np.r_[base.scales, [law.scale for law in laws]]
    order = scales.argsort(kind="stable")
    mean = base.mean.copy()
    for j, law in enumerate(laws):
        if law.kind != "scale":
            mean += active[:, j] * (means[:, len(base.scales) + j] - base.mean)
    return PredictiveDistribution(mean, p[:, order], scales[order], means[:, order])


def _probability(value, shape, *, positive=False):
    p = np.asarray(value, dtype=float)
    if (
        p.shape != shape
        or not np.isfinite(p).all()
        or np.any(p < 0)
        or (positive and np.any(p == 0))
        or not np.allclose(p.sum(-1), 1.0, atol=1e-10, rtol=0)
    ):
        raise ValueError("Invalid online state probabilities")
    return p


def restore(obj, width, seen, *, trees=False, revised=False):
    """Validate learned emissions, posterior, transition and pending rows together."""
    fields = {"laws", "transition", "previous", "rows"}
    if revised:
        fields.add("updates")
    if not isinstance(obj, dict) or set(obj) != fields:
        raise ValueError("Missing online regime state")
    if not isinstance(obj["laws"], list) or len(obj["laws"]) > _MAX:
        raise ValueError("Invalid online state count")
    laws = []
    last = 0
    for item in obj["laws"]:
        if not isinstance(item, dict):
            raise ValueError("Invalid online state")
        fields = {"created_at", "scale", "beta", "gate"}
        if (trees is not False or revised) and "tree" in item:
            fields.add("tree")
        if set(item) != fields:
            raise ValueError("Invalid online state")
        created, scale = item["created_at"], item["scale"]
        if (
            type(created) is not int
            or not (last + _WINDOW <= created <= seen or 0 < created == last)
            or (len(laws) >= 2 and laws[-2].created_at == created)
            or type(scale) not in (int, float)
            or not np.isfinite(scale)
            or scale <= 0
        ):
            raise ValueError("Invalid online state parameters")
        last = created
        beta, gate = item["beta"], item["gate"]
        if beta is not None:
            beta = np.asarray(beta, dtype=float)
            if beta.shape != (1 + width,) or not np.isfinite(beta).all() or gate is not None:
                raise ValueError("Invalid online regression")
        if gate is not None:
            if (
                not isinstance(gate, list)
                or len(gate) != 3
                or type(gate[0]) is not int
                or not 0 <= gate[0] < width
                or type(gate[1]) not in (int, float)
                or not np.isfinite(gate[1])
                or type(gate[2]) is not bool
            ):
                raise ValueError("Invalid online state gate")
            gate = tuple(gate)
        tree = None
        if "tree" in item:
            if beta is not None or gate is not None:
                raise ValueError("Invalid online state tree")
            tree = _Tree.restore(item["tree"], width)
        laws.append(_Law(created, scale, beta, gate, tree))
    if trees and not any(law.tree is not None for law in laws):
        raise ValueError("Missing online state tree")
    k = 1 + len(laws)
    transition = previous = rows = None
    if laws:
        transition = _probability(obj["transition"], (k, k), positive=True)
        previous = _probability(obj["previous"], (k,))
    elif obj["transition"] is not None or obj["previous"] is not None:
        raise ValueError("Unexpected online state probabilities")
    if obj["rows"] is not None:
        rows = np.asarray(obj["rows"], dtype=float)
        if (
            rows.ndim != 2
            or rows.shape[1] != width + len(_Window._fields)
            or not 0 < len(rows) < _WINDOW
            or (len(laws) == _MAX and not revised)
            or len(rows) > seen - last
            or not np.isfinite(rows).all()
            or np.any(rows[:, -3] <= 0)
        ):
            raise ValueError("Invalid online state window")
    updates = _Updates()
    if revised:
        values = obj["updates"]
        if (
            not isinstance(values, dict)
            or set(values) != set(_Updates._fields)
            or any(type(v) is not int or v < 0 for v in values.values())
            or sum(values.values()) > last // _WINDOW - 1
        ):
            raise ValueError("Invalid online state updates")
        updates = _Updates(**values)
        if not any(updates) and (len(laws) < _MAX or rows is None):
            raise ValueError("Missing online state updates")
    # A full v4/v5 filter stopped buffering at capacity. Its first review
    # may therefore be out of phase until a new version has been accepted.
    if laws and (len(laws) < _MAX or any(updates)) and (seen - last) % _WINDOW != (0 if rows is None else len(rows)):
        raise ValueError("Inconsistent online state window")
    return _Tracker(tuple(laws), transition, previous, rows, updates)
