"""Look for individual slope changes left behind by jointly fitted experts."""

from dataclasses import dataclass, field
from itertools import pairwise

import numpy as np

from ._additive import _design, _Gate, _ridge
from ._evolution import _gain


def _directions(x, z, error, used):
    """Rank a split by the best single change in slope across it."""
    n, d = x.shape
    minimum = max(32, 3 * d)
    if n < 2 * minimum or d < 2:
        return
    # Omit the intercept. Each feature must explain a change in a different one.
    features = z[:, :-1]
    products = features * error[:, None]
    candidates = []
    for axis in range(d):
        order = np.argsort(x[:, axis], kind="stable")
        values = x[order, axis]
        cuts = np.flatnonzero(values[1:] > values[:-1]) + 1
        cuts = cuts[(cuts >= minimum) & (cuts <= n - minimum)]
        if not len(cuts):
            continue
        squares = np.cumsum(features[order] ** 2, axis=0)
        dots = np.cumsum(products[order], axis=0)
        gram, xy = squares[cuts - 1], dots[cuts - 1]
        # Improvement in the ridge objective from two slopes versus one.
        gain = xy**2 / (gram + 0.5) + (dots[-1] - xy) ** 2 / (squares[-1] - gram + 0.5)
        gain -= dots[-1] ** 2 / (squares[-1] + 0.5)
        gain[:, axis] = 0
        for j, k in used:
            if axis == j:
                gain[:, k] = 0
        row, k = np.unravel_index(gain.argmax(), gain.shape)
        if gain[row, k] <= 0:
            continue
        i = cuts[row]
        cut = 0.5 * values[i - 1] + 0.5 * values[i]
        if cut >= values[i]:
            cut = values[i - 1]
        candidates.append((gain[row, k], axis, float(cut), bool(i >= n - i), int(k)))
    # As in the dense search, try the top two axes. Fit the less frequent side.
    for _, axis, cut, right, k in sorted(candidates, reverse=True)[:2]:
        yield (axis, cut, right), k


def _transfer(before, after):
    # One extra slope. Charge log(n) times the current mean squared error
    # against the total saving, in addition to the single-row check.
    gain = _gain(before, after)
    if gain * len(before) <= np.mean(before**2) * np.log(len(before)):
        return 0.0
    return gain


@dataclass
class _Fit:
    design: np.ndarray
    cross: np.ndarray
    error: np.ndarray
    beta: np.ndarray
    score: float = 0.0
    gains: dict = field(default_factory=dict)


def _evaluate(current, target, design, *, start, split):
    a, b = design[start : start + split], design[start + split :]
    fit_a = _ridge(a, target[start : start + split])
    fit_b = _ridge(b, target[start + split :])
    cross = target[start:] - np.concatenate([a @ fit_b, b @ fit_a])
    # Removing an earlier expert costs no new slope.
    gain = _transfer if design.shape[1] > current.design.shape[1] else _gain
    v = gain(current.cross[:split], cross[:split])
    c = gain(current.cross[split:], cross[split:])
    if not v or not c:
        return None
    # Tree residuals are often smaller in sample. Estimate the final
    # amplitude on all three sets and check both sources of residuals.
    beta = _ridge(design, target)
    error = target - design @ beta
    saving = current.error**2 - error**2
    train = float(saving[:start].mean())
    selection = float(saving[start:].mean())
    if min(train, selection) <= 0:
        return None
    gains = {
        "validation_mse_gain": v,
        "calibration_mse_gain": c,
        "training_mse_gain": train,
        "pooled_mse_gain": selection,
    }
    return _Fit(design, cross, error, beta, v * len(a) + c * len(b), gains)


def _discover(model, x, z, initial, *, start, split):
    """Propose on training rows, exchange the two selection sets, then pool."""
    fit = _Fit(np.empty((len(x), 0)), initial[start:], initial, np.empty(0))
    terms = []
    used = set()
    first = len(model.history)
    while len(terms) < min(split, len(fit.cross) - split):
        best = None
        for rule, feature in _directions(x[:start], z[:start], fit.error[:start], used):
            axis, cut, right = rule
            column = z[:, feature] * ((x[:, axis] > cut) == right)
            design = np.column_stack([fit.design, column])
            candidate = _evaluate(fit, initial, design, start=start, split=split)
            if candidate and (best is None or candidate.score > best.score):
                best = candidate
                chosen = (rule, feature)
        if best is None:
            break
        fit = best
        rule, feature = chosen
        used.add((rule[0], feature))
        terms.append(feature)
        index = len(model.history)
        model.gates.append(_Gate("region", ((rule,), False)))
        model.history.append(
            {"gate": "region", "retained": True, "rule": list(rule), "slope": feature, "residual_fit": fit.gains}
        )
        model.evolution.append(
            {
                "action": "sparse",
                "added": index,
                "count": len(model.gates),
                "refitted": list(range(first, index + 1)),
                **fit.gains,
            }
        )
    if terms:
        extra = np.zeros((len(terms), z.shape[1]))
        extra[np.arange(len(terms)), terms] = fit.beta
        model.coefficients = np.vstack([model.coefficients, extra])
    return fit


def _absorb(model, fit, initial, effects, *, start, split):
    """Let the new slopes take over one older contribution at a time."""
    if not len(fit.beta):
        return fit
    ids = [i for i, h in enumerate(model.history) if h["retained"]]
    columns = [model.history[i]["slope"] for i in ids[-len(fit.beta) :]]
    target = initial
    while effects:
        best = None
        for j, term in enumerate(effects):
            candidate = _evaluate(fit, target + term, fit.design, start=start, split=split)
            if candidate and (best is None or candidate.score > best.score):
                best = candidate
                removed = j
        if best is None:
            break
        fit = best
        target = target + effects.pop(removed)
        index = ids.pop(removed)
        model.history[index]["retained"] = False
        del model.gates[removed]
        model.coefficients = np.delete(model.coefficients, removed + 1, axis=0)
        model.coefficients[np.arange(-len(columns), 0), columns] = fit.beta
        model.evolution.append(
            {"action": "absorb", "removed": index, "count": len(ids), "refitted": ids[-len(columns) :], **fit.gains}
        )
    return fit


def _step(gate):
    if gate.kind not in ("region", "axis") or gate.curves or gate.strength:
        return None
    conditions, invert = gate.conditions()
    if len(conditions) != 1:
        return None
    axis, cut, right = conditions[0]
    return axis, cut, right != invert


def _merge(model, x, z, error, *, start, split):
    """Combine neighboring steps on one feature without changing either outer region."""
    ids = [i for i, h in enumerate(model.history) if h["retained"]]
    sections = (slice(None, start), slice(start, start + split), slice(start + split, None))
    while True:
        ordered = sorted((*rule, i) for i, gate in enumerate(model.gates) if (rule := _step(gate)) is not None)
        for first, second in pairwise(ordered):
            axis, lo, right, i = first
            other, hi, side, j = second
            if axis != other:
                continue
            # For opposite sides, absorb the common linear function into
            # the shared coefficients. Only the interval (lo, hi] can differ.
            u, v = model.coefficients[i + 1], model.coefficients[j + 1]
            left = (0 if right else u) + (0 if side else v)
            high = (u if right else 0) + (v if side else 0)
            cut = lo
            if lo != hi:
                middle = (x[:, axis] > lo) & (x[:, axis] <= hi)
                # Moving the higher step left changes just its contribution
                # in the gap. Moving the lower one right changes the other.
                for candidate, change in ((lo, v if side else -v), (hi, -u if right else u)):
                    trial = error - middle * (z @ change)
                    if all(_gain(error[s], trial[s]) for s in sections):
                        cut = candidate
                        error = trial
                        break
                else:
                    continue
            keep_right = right if right == side else bool(np.count_nonzero(x[:start, axis] > cut) * 2 <= start)
            baseline, active = (left, high) if keep_right else (high, left)
            model.coefficients[0] += baseline
            model.coefficients[i + 1] = active - baseline
            rule = (int(axis), float(cut), bool(keep_right))
            model.gates[i] = _Gate("region", ((rule,), False))
            model.history[ids[i]]["merged_rule"] = list(rule)
            model.history[ids[j]]["retained"] = False
            model.evolution.append(
                {
                    "action": "merge",
                    "kept": ids[i],
                    "removed": ids[j],
                    "rule": list(rule),
                    "exact": bool(lo == hi),
                    "count": len(ids) - 1,
                }
            )
            model.coefficients = np.delete(model.coefficients, j + 1, axis=0)
            del model.gates[j], ids[j]
            break
        else:
            return


def _finish(model, x, y, validation, calibration):
    """Continue from the dense search without changing the training interface."""
    if model.evolution[-1]["reason"] != "no_improving_move":
        return
    stop = model.evolution.pop()
    features = np.vstack([x, validation[0], calibration[0]]).astype(float, copy=False)
    target = np.concatenate([y, validation[1], calibration[1]]).astype(float, copy=False)
    z = _design(features, model.center, model.scale)
    parts = model.contributions(features)
    error = target - parts.sum(axis=1)
    sizes = {"start": len(x), "split": len(validation[0])}
    fit = _discover(model, features, z, error, **sizes)
    fit = _absorb(model, fit, error, list(parts.T[1:]), **sizes)
    _merge(model, features, z, fit.error, **sizes)
    stop["count"] = len(model.gates)
    model.evolution.append(stop)
