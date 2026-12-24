"""Bounded, chronological discovery of changes to the fitted regime means."""

from dataclasses import dataclass, replace
from itertools import combinations
from typing import NamedTuple

import numpy as np
from scipy.special import logsumexp, softmax

from ._agreement import _learn
from ._regime_filter import project
from ._switching import PredictiveDistribution, _log_density
from .basic import Booster
from .local_growth import pred

_BLOCK = 64
_WINDOW = 3 * _BLOCK
_CAPACITY = 4
_CHECK = 16


class _Slope(NamedTuple):
    axis: int
    cut: float
    right: bool
    feature: int
    beta: float
    intercept: float
    low: float
    high: float


class _Region(NamedTuple):
    axis: int
    cut: float
    right: bool
    second_axis: int
    second_cut: float
    second_right: bool


@dataclass(frozen=True)
class _Correction:
    created_at: int
    rule: _Region | _Slope | Booster | None
    weight: float = 1.0

    def effect(self, x):
        if self.rule is None:
            return np.ones(len(x))
        if isinstance(self.rule, Booster):
            return pred(self.rule, x) if len(x) else np.empty(0)
        if isinstance(self.rule, _Region):
            a, cut, right, b, other, side = self.rule
            return ((x[:, a] > cut) == right) & ((x[:, b] > other) == side)
        axis, cut, right, feature, beta, intercept, low, high = self.rule
        active = (x[:, axis] > cut) == right
        return active * (beta * np.clip(x[:, feature], low, high) + intercept)

    def info(self):
        kind = "offset" if self.rule is None else "tree"
        record = {"created_at": self.created_at, "weight": self.weight, "kind": kind}
        if isinstance(self.rule, (_Slope, _Region)):
            record["kind"] = "slope" if isinstance(self.rule, _Slope) else "region"
            record.update(self.rule._asdict())
        return record


def _slope(x, error):
    """Search both sides of each candidate split for one local affine change."""
    n, width = x.shape
    center, scale = x.mean(0), x.std(0)
    scale[scale == 0] = 1
    z = (x - center) / scale
    best, result = 0.0, None
    # Bound the quadratic part of the search on wide inputs. Rank gates by
    # first and second moments of errors on each side of each split.
    axes = np.arange(width)
    if width > 24:
        order = x.argsort(axis=0, kind="stable")
        mass = np.arange(1, n)[:, None]

        def strength(y):
            sums = (y - y.mean())[order].cumsum(0)[:-1]
            return (sums**2 / (mass * (n - mass))).max(0) / max(y.var(), 1e-12)

        axes = np.argsort(strength(error) + strength(error**2))[-24:]
    for axis in axes:
        order = np.argsort(x[:, axis], kind="stable")
        values = x[order, axis]
        cuts = np.flatnonzero(values[1:] > values[:-1]) + 1
        cuts = cuts[(cuts >= 8) & (cuts <= n - 8)]
        if not len(cuts):
            continue
        u, v = z[order], error[order, None]
        stats = [a.cumsum(axis=0) for a in (u, v, u**2, u * v)]
        for right in (True, False):
            m = (n - cuts if right else cuts)[:, None]
            sx, sy, xx, xy = (a[-1] - a[cuts - 1] if right else a[cuts - 1] for a in stats)
            cross = xy - sx * sy / m
            slope = cross / (xx - sx**2 / m + 0.5)
            gain = cross * slope + sy**2 / m
            i, j = np.unravel_index(gain.argmax(), gain.shape)
            if gain[i, j] <= best:
                continue
            best = gain[i, j]
            a, b = values[cuts[i] - 1], values[cuts[i]]
            cut = 0.5 * a + 0.5 * b
            if cut >= b:
                cut = a
            beta = slope[i, j] / scale[j]
            bias = (sy[i, 0] - sx[i, j] * slope[i, j]) / m[i, 0] - beta * center[j]
            result = _Slope(
                int(axis),
                float(cut),
                right,
                int(j),
                float(beta),
                float(bias),
                float(x[:, j].min()),
                float(x[:, j].max()),
            )
    return result


def _regions(x, error, seen):
    """Look for both signs of a plateau. Refine cuts conditional on the other side."""
    order = x.argsort(axis=0, kind="stable")
    values = np.take_along_axis(x, order, axis=0)
    valid = values[:-1] < values[1:]
    n = len(x)

    def splits(mask, sign):
        counts = mask[order].cumsum(0)
        sums = (error * mask)[order].cumsum(0)
        size = np.stack([counts[:-1], counts[-1] - counts[:-1]])
        total = np.stack([sums[:-1], sums[-1] - sums[:-1]])
        return np.where(valid & (size >= 8), np.maximum(sign * total, 0) ** 2 / (size + 0.5), 0)

    def cut_at(side, row, col):
        lo, hi = values[row : row + 2, col]
        cut = 0.5 * lo + 0.5 * hi
        cut = float(cut if cut < hi else lo)
        return (int(col), cut, bool(side)), (x[:, col] > cut) == side

    for sign in (1, -1):
        start = splits(np.ones(n, dtype=bool), sign)
        top = start.max(axis=1).argsort(axis=None)[-4:]
        best, result = 0, None
        for side, col in zip(*np.unravel_index(top, (2, x.shape[1])), strict=True):
            row = start[side, :, col].argmax()
            if start[side, row, col] <= 0:
                continue
            first, a = cut_at(side, row, col)
            for _ in range(3):
                gain = splits(a, sign)
                if gain.max() <= 0:
                    break
                second, b = cut_at(*np.unravel_index(gain.argmax(), gain.shape))
                if gain.max() > best:
                    best = gain.max()
                    result = _Correction(seen, _Region(*first, *second), float(error[a & b].mean()))
                first, a = second, b
        if result is not None:
            yield result


def _effects(experts, x):
    return np.column_stack([e.effect(x) for e in experts]) if experts else np.empty((len(x), 0))


def _em(design, residuals, probabilities, scales, initial):
    """Conditional EM with the issued state priors and a shared shift within each row."""
    beta = np.asarray(initial, dtype=float)
    precision = (scales.min() / scales) ** 2
    with np.errstate(divide="ignore"):
        logp = np.log(probabilities)
    inactive = ~design.any(axis=0)
    for _ in range(6):
        error = residuals - (design @ beta)[:, None]
        responsibility = softmax(logp + _log_density(error, scales), axis=1)
        weights = responsibility * precision
        gram = design.T @ (weights.sum(axis=1)[:, None] * design)
        gram.flat[:: len(beta) + 1] += 1e-6
        rhs = design.T @ np.sum(weights * residuals, axis=1)
        updated = np.linalg.solve(gram, rhs)
        # A dormant rule has no identification in this window.
        updated[inactive] = beta[inactive]
        if np.max(np.abs(design @ (updated - beta))) < 1e-5 * scales.min():
            return updated
        beta = updated
    return beta


def _confirm(error, change, lag):
    """Require gains across the later block, robust to an isolated shock."""
    gain = (2 * error - change) * change
    if gain.sum() - gain.max() <= 2.5 * np.log(len(error)) * np.mean(error**2):
        return False
    if np.minimum(gain, 0).sum() < -gain.sum() or min(gain[: len(gain) // 2].sum(), gain[len(gain) // 2 :].sum()) <= 0:
        return False
    if np.ptp(change) == 0:
        return gain.mean() > 0.5 * np.mean(error**2)

    # Challenge a local rule with a reactive null: allow a different bias per
    # half and the best common lag coefficient, even estimated in hindsight.
    def demean(v):
        halves = v.reshape(2, -1)
        return (halves - halves.mean(axis=1, keepdims=True)).ravel()

    y, x = demean(error), demean(lag)
    if x @ x:
        y = y - (x @ y) / (x @ x) * x
    return np.sum((error - change) ** 2) < y @ y - 2.5 * np.log(len(error)) * np.mean(y**2)


def _candidates(x, error, seen):
    yield (_Correction(seen, None, float(error.mean())),)
    if np.ptp(error) == 0:
        return
    slope = _slope(x, error)
    if slope is not None:
        yield (_Correction(seen, slope),)
    regions = tuple(_regions(x, error, seen))
    for r in regions:
        yield (r,)
    if len(regions) == 2:
        yield regions
    yield (_Correction(seen, _learn(x, error)),)


def _propose(experts, seen, x, residuals, prob, *, scales):
    """Fit on two blocks and validate on a third, before any refit."""
    train, check = slice(None, -_BLOCK), slice(-_BLOCK, None)
    effects = _effects(experts, x)
    weights = np.array([e.weight for e in experts])
    prediction = effects @ weights
    error = np.sum(residuals * prob, axis=1) - prediction
    # Skip the search when almost all responses remain close to a fitted component.
    deviations = np.abs(residuals - prediction[:, None]) / scales
    plausible = (prob > 0.01) | (prob == prob.max(axis=1, keepdims=True))
    surprise = np.min(np.where(plausible, deviations, np.inf), axis=1) > 2.5
    if surprise.sum() < 6 or surprise[train].sum() < 3:
        return None

    def confirms(delta):
        if not _confirm(error[check], delta, error[-_BLOCK - 1 : -1]):
            return False
        before = residuals[check] - prediction[check, None]

        def score(r):
            return logsumexp(_log_density(r, scales), b=prob[check], axis=1)

        return np.clip(score(before - delta[:, None]) - score(before), -4, 4).sum() > 2 * np.log(_BLOCK)

    best, selected = 0.0, None
    for candidate in _candidates(x[train], error[train], seen):
        effect = _effects(candidate, x[check]) * [e.weight for e in candidate]
        change = effect.sum(1)
        gain = (2 * error[check] - change) @ change
        if len(candidate) > 1 and np.any((2 * (error[check] - change)[:, None] * effect + effect**2).sum(0) <= 0):
            continue
        if gain > best and confirms(change):
            best, selected = gain, candidate
    if selected is None:
        return None
    roster = (*experts, *selected)
    design = np.column_stack([effects, _effects(selected, x)])
    beta = _em(design, residuals, prob, scales, [e.weight for e in roster])
    while len(roster) > _CAPACITY:
        j = int(np.argmin(np.sum((design * beta) ** 2, axis=0)))
        if roster[j].created_at == seen:
            return None
        roster = roster[:j] + roster[j + 1 :]
        design = np.delete(design, j, axis=1)
        beta = _em(design, residuals, prob, scales, np.delete(beta, j))
    if not confirms(design[check] @ beta - prediction[check]):
        return None
    return tuple(replace(e, weight=float(b)) for e, b in zip(roster, beta, strict=True))


def _revisions(experts, x, error, effects):
    """Challenge individual slots and pairs with a single simpler local law."""
    for size in (1, 2):
        for slots in combinations(range(len(experts)), size):
            removed = effects[:, slots].sum(axis=1)
            if not removed.any():
                continue
            partial = error + removed
            first = slots[0]
            created = experts[first].created_at
            fit = _slope(x, partial)
            if fit is not None:
                yield slots, _Correction(created, fit)
            if size == 1:
                for candidate in _regions(x, partial, created):
                    yield slots, candidate


def _refine(experts, x, residuals, prob, *, scales):
    """Replace or consolidate rules when a later block supports the change."""
    effects = _effects(experts, x) * [e.weight for e in experts]
    shift = effects.sum(axis=1)
    error = np.sum(residuals * prob, axis=1) - shift
    train, check = slice(None, -_BLOCK), slice(-_BLOCK, None)
    best, updated = np.log(_BLOCK) * np.mean(error[check] ** 2), None
    for slots, candidate in _revisions(experts, x[train], error[train], effects[train]):
        delta = candidate.effect(x) * candidate.weight - effects[:, slots].sum(axis=1)
        gain = (2 * error - delta) * delta
        if gain[check].sum() <= best or gain[train].sum() <= 0:
            continue
        proposal = tuple(candidate if j == slots[0] else e for j, e in enumerate(experts) if j not in slots[1:])
        features = _effects(proposal, x)
        beta = _em(features, residuals, prob, scales, [e.weight for e in proposal])
        change = features @ beta - shift
        if ((2 * error - change) * change)[check].sum() <= 0:
            continue
        best = gain[check].sum()
        updated = tuple(replace(e, weight=float(b)) for e, b in zip(proposal, beta, strict=True))
    return updated


@dataclass(frozen=True)
class _Discovery:
    seen: int = 0
    discoveries: int = 0
    experts: tuple = ()
    rows: np.ndarray | None = None

    def shift(self, x):
        if not self.experts:
            return np.zeros(len(x))
        return project(_effects(self.experts, x), np.array([e.weight for e in self.experts]))

    def observe(self, x, y, base):
        n = self.seen + len(y)
        width, k = x.shape[1], len(base.scales)
        block = np.column_stack([x, y[:, None] - base.component_means, base.probabilities])
        if not np.isfinite(block).all():
            raise ValueError("Invalid regime feedback")
        rows = block if self.rows is None else np.vstack([self.rows, block])
        state = replace(self, seen=n, rows=rows)
        if len(rows) % _CHECK:
            return state
        features, residuals, prob = np.split(rows, [width, width + k], axis=1)
        if self.experts:
            effect = _effects(self.experts, features[-_CHECK:]) * [e.weight for e in self.experts]
            error = (prob[-_CHECK:] * residuals[-_CHECK:]).sum(1) - effect.sum(1)
            # Challenge a stale effect with its absence and its opposite.
            for j, delta in enumerate(effect.T):
                energy = delta @ delta
                if not energy:
                    continue
                gain = -(2 * error + delta) * delta
                if (
                    gain.sum() > 0.5 * energy
                    and gain.sum() - gain.max() > 7 * np.mean((error + delta) ** 2)
                    and (np.count_nonzero(delta) >= 4 or gain.sum() > energy)
                ):
                    experts = list(self.experts)
                    if -(error @ delta) > 1.5 * energy:
                        experts[j] = replace(experts[j], weight=-experts[j].weight)
                    else:
                        experts.pop(j)
                    return replace(state, experts=tuple(experts), rows=None)
        if len(rows) == _WINDOW:
            if self.experts:
                updated = _refine(self.experts, features, residuals, prob, scales=base.scales)
                if updated is not None:
                    return replace(state, experts=updated, rows=None)
            found = _propose(self.experts, n, features, residuals, prob, scales=base.scales)
            if found is not None:
                return _Discovery(n, self.discoveries + sum(e.created_at == n for e in found), found)
            state = replace(state, rows=rows[_BLOCK:].copy())
        return state

    def record(self):
        return {
            "seen": self.seen,
            "discoveries": self.discoveries,
            "rows": self.rows,
            "experts": [
                {
                    "created_at": e.created_at,
                    "weight": e.weight,
                    "rule": e.rule.model_to_string() if isinstance(e.rule, Booster) else e.rule,
                }
                for e in self.experts
            ],
        }


def restore(obj, branch):
    """Validate the roster and the partial window before resuming a trusted checkpoint."""
    if not isinstance(obj, dict):
        raise ValueError("Missing regime discovery state")
    seen, count, items = obj.get("seen"), obj.get("discoveries"), obj.get("experts")
    if (
        type(seen) is not int
        or type(count) is not int
        or not 0 <= count <= 2 * (seen // _WINDOW)
        or not isinstance(items, list)
        or len(items) > min(count, _CAPACITY)
        or "rows" not in obj
    ):
        raise ValueError("Invalid regime discovery counts")
    width = branch.width
    experts = []
    last = 0
    for item in items:
        if not isinstance(item, dict) or "rule" not in item:
            raise ValueError("Invalid online expert")
        rule, created, weight = item["rule"], item.get("created_at"), item.get("weight")
        if (
            type(created) is not int
            or not (last + _WINDOW <= created <= seen or last == created > 0)
            or (len(experts) >= 2 and experts[-2].created_at == created)
            or created % _CHECK
            or type(weight) not in (int, float)
            or not np.isfinite(weight)
        ):
            raise ValueError("Invalid online expert state")
        last = created
        if isinstance(rule, str):
            rule = Booster(model_str=rule)
            if rule.num_feature() != width or rule.num_model_per_iteration() != 1:
                raise ValueError("Invalid online tree")
        elif isinstance(rule, list) and len(rule) == 6:
            if (
                any(type(i) is not int or not 0 <= i < width for i in rule[::3])
                or any(type(r) is not bool for r in rule[2::3])
                or any(type(v) not in (int, float) or not np.isfinite(v) for v in rule[1::3])
            ):
                raise ValueError("Invalid online region")
            rule = _Region(*rule)
        elif rule is not None:
            if not isinstance(rule, list) or len(rule) != 8:
                raise ValueError("Invalid online slope")
            axis, cut, right, feature, beta, bias, low, high = rule
            if (
                any(type(i) is not int or not 0 <= i < width for i in (axis, feature))
                or type(right) is not bool
                or not all(type(a) in (int, float) and np.isfinite(a) for a in (cut, beta, bias, low, high))
                or low > high
            ):
                raise ValueError("Invalid online slope")
            rule = _Slope(*rule)
        experts.append(_Correction(created, rule, weight))
    rows = None
    if obj["rows"] is not None:
        rows = np.asarray(obj["rows"], dtype=float)
        k = len(branch.distribution(np.empty((0, width)))[0].scales)
        if (
            rows.ndim != 2
            or rows.shape[1] != width + 2 * k
            or not 0 < len(rows) < _WINDOW
            or not np.isfinite(rows).all()
            or (rows[:, -k:] < 0).any()
            or not np.allclose(rows[:, -k:].sum(1), 1, rtol=0, atol=1e-10)
        ):
            raise ValueError("Invalid regime discovery window")
    length = len(rows) if rows is not None else 0
    expected = seen if seen < _WINDOW else _WINDOW - _BLOCK + seen % _BLOCK
    if (
        seen - length < max((count + 1) // 2 * _WINDOW, last)
        or (seen - length) % _CHECK
        or (not count and length != expected)
    ):
        raise ValueError("Inconsistent regime discovery window")
    return _Discovery(seen, count, tuple(experts), rows)


def shifted(base, delta):
    if not np.any(delta):
        return base
    means = base.component_means + delta[:, None]
    return PredictiveDistribution((base.probabilities * means).sum(1), base.probabilities, base.scales, means)


def advance(branch, x, y, previous, state):
    """Publish neither state if any observed block is invalid."""
    if not len(y):
        result, previous = branch.distribution(x, y, previous)
        return result, previous, state, {}
    chunks, changes = [], {}
    start = 0
    while start < len(y):
        used = 0 if state.rows is None else len(state.rows)
        size = _CHECK - used % _CHECK if state.experts else _WINDOW - used
        part = slice(start, start + size)
        # Feed the residualized observation back through the original filter.
        # Its priors therefore track the same shifted density that was issued.
        shift = state.shift(x[part])
        base, previous = branch.distribution(x[part], y[part] - shift, previous)
        chunks.append(shifted(base, shift))
        before = state
        state = state.observe(x[part], y[part], base)
        start += len(y[part])
        if state.rows is None:
            # The independent state search may end on the same row. Give it
            # the change on the last block, including rows from earlier calls.
            recent = x[part]
            if len(recent) < _BLOCK and before.rows is not None:
                recent = np.vstack([before.rows[-_BLOCK:, : x.shape[1]], recent])
            recent = recent[-_BLOCK:]
            changes[start] = state.shift(recent) - before.shift(recent)
    result = (
        chunks[0]
        if len(chunks) == 1
        else PredictiveDistribution(
            np.concatenate([b.mean for b in chunks]),
            np.vstack([b.probabilities for b in chunks]),
            chunks[0].scales,
            np.vstack([b.component_means for b in chunks]),
        )
    )
    return result, previous, state, changes
