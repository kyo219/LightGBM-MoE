"""Structural generalized EM for one growing conditional mixture of tree ensembles."""

from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp

from ._growing_chain import Gate, Model, cells, expectation, maximize
from ._switching import _log_density, _rms
from .basic import Booster, Dataset
from .callback import early_stopping
from .engine import train

LIMIT = 5
WINDOW = 384
_COMMON = {"verbosity": -1, "num_threads": 1, "force_col_wise": True, "lambda_l2": 0.1}


def _params(n):
    return dict(
        _COMMON,
        objective="regression",
        num_leaves=31,
        learning_rate=0.08,
        min_data_in_leaf=min(20, max(4, n // 100)),
    )


def _root(x, y, v, t):
    params = _params(len(x))
    a = Dataset(x, label=y)
    b = train(
        params,
        a,
        num_boost_round=400,
        valid_sets=[Dataset(v, label=t, reference=a)],
        callbacks=[early_stopping(35, verbose=False)],
    )
    sigma = _rms(t - b.predict(v, num_threads=1))
    return Model((b,), np.array([sigma]), Gate((), np.ones((1, 1)), 0.0))


def _score(gate, q, residual, scales, reference, *, ordered=False):
    """Predictive density and squared error, normalized against a fixed scale."""
    emissions = _log_density(residual, scales)
    p, _, lp = gate.infer(q, emissions)

    def utility(weights, logp):
        error = (weights * residual).sum(1) / reference
        return np.logaddexp(logp + np.log(reference), -16) - 0.5 * error**2

    causal = utility(p, lp)
    if ordered or not gate.stay:
        return causal
    static = utility(q, logsumexp(emissions + np.log(q), axis=1))
    return (static + causal) / 2


def _evaluate(model, x, y, reference, *, ordered=False):
    return _score(
        model.gate, model.gate.probabilities(x), y[:, None] - model.means(x), model.scales, reference, ordered=ordered
    )


def _groups(values, weights):
    """Separate the two strongest clusters of a one-dimensional residual score."""
    order = np.argsort(values, kind="stable")
    v, w = values[order], weights[order]
    total = w.cumsum()
    tail = total[-1] - total
    legal = (total >= 40) & (tail >= 40) & (v < np.roll(v, -1))
    if not legal.any():
        return None
    moment = (w * (v - np.average(v, weights=w))).cumsum()
    i = np.argmax(np.where(legal, moment**2 / np.maximum(total * tail, 1e-10), -1))
    return values > v[i]


def _neighbors(z):
    prefix = np.vstack([np.zeros_like(z[:1]), z.cumsum(0)])
    i = np.arange(len(z))
    return prefix[np.minimum(i + 9, len(z))] - prefix[np.maximum(i - 8, 0)] - z


def _seeds(x, error, w, *, allow_cut):
    """Find directions along which residual means or scales disagree within a parent."""
    z = np.clip((x - x.mean(0)) / np.maximum(x.std(0), 1e-10), -3, 3)
    r = np.clip(error / np.sqrt(max(np.average(error**2, weights=w), 1e-24)), -4, 4)
    axes = np.arange(x.shape[1])
    if len(axes) > 32:
        # Cap the cost of the pairwise scan, but keep all inputs available to the trees.
        importance = np.abs(z.T @ (w * r)) + np.abs(z.T @ (w * (r**2 - 1))) + np.abs((z**2 - 1).T @ (w * (r**2 - 1)))
        axes = np.argsort(-importance, kind="stable")[:32]
        z = z[:, axes]
    # Include scale and nonlinear scores even when all conditional means coincide.
    basis = np.column_stack([np.ones(len(x)), z, np.sign(z), np.abs(z)])
    scores = np.column_stack([r[:, None] * basis, r**2])
    scores = w[:, None] * (scores - np.average(scores, axis=0, weights=w))
    if allow_cut:
        best = 0
        feature = None
        for j in axes.tolist():
            column = x[:, j]
            order = np.argsort(column, kind="stable")
            mass = np.cumsum(w[order])
            legal = (mass >= 40) & (mass[-1] - mass >= 40) & (column[order] < np.roll(column[order], -1))
            if not legal.any():
                continue
            left = np.cumsum(scores[order], axis=0)
            second = np.cumsum(scores[order] ** 2, axis=0)
            fraction = (mass / mass[-1])[:, None]
            var = second * (1 - fraction) ** 2 + np.maximum(0, second[-1] - second) * fraction**2
            strength = (left**2 / np.maximum(var, 1e-10)).max(1) * legal
            i = strength.argmax()
            if strength[i] > best:
                best = strength[i]
                cut = float(0.5 * column[order[i]] + 0.5 * column[order[i + 1]])
                feature = (j, cut)
        if feature is not None and best > 2 * np.log(len(x) * x.shape[1]):
            yield "input", x[:, feature[0]] > feature[1], feature

    local = _neighbors(scores)
    products = scores * local
    signal = products.sum(0) / np.sqrt((products**2).sum(0) + 1e-12)
    if signal.max() > 3:
        # The leading cross-time direction may describe a slope or only the noise scale.
        cross = scores.T @ local
        projection = (scores + local) @ np.linalg.eigh(cross + cross.T)[1][:, -1]
        side = _groups(projection / np.maximum(1, w + _neighbors(w[:, None])[:, 0]), w)
        if side is not None:
            yield "persistent", side, None

    # Under independent switching, high residual variance along a feature direction
    # can expose opposing regressions whose conditional mean is nearly flat.
    centered = r**2 - np.average(r**2, weights=w)
    cov = (basis.T * (w * centered)) @ basis
    direction = basis @ np.linalg.eigh(cov)[1][:, -1]
    side = _groups(r * direction / (0.1 + direction**2), w)
    if side is not None:
        yield "slope", side, None
    if np.average(r**4, weights=w) > 3.6:
        side = _groups(abs(r), w)
        if side is not None:
            yield "scale", side, None


def _split(gamma, j, side):
    child = gamma[:, j] * np.where(side, 0.97, 0.03)
    result = np.column_stack([gamma, child])
    result[:, j] -= child
    return result


@dataclass
class _Edit:
    action: str
    seed: str
    parent: int
    trees: tuple
    weights: np.ndarray
    cuts: tuple
    stay: float
    partner: int | None = None


def _edits(model, x, y):
    residual = y[:, None] - model.means(x)
    gate = model.gate
    gamma, _ = expectation(gate, cells(gate.cuts, x), residual, model.scales)
    if model.size < LIMIT:
        priority = (gamma * residual**2).sum(0)
        for j in map(int, np.argsort(-priority)[:2]):
            if gamma[:, j].sum() < 100 or priority[j] <= 1e-18:
                continue
            for seed, side, cut in _seeds(x, residual[:, j], gamma[:, j], allow_cut=len(gate.cuts) < LIMIT - 1):
                cuts = gate.cuts if cut is None or cut in gate.cuts else gate.cuts + (cut,)
                stay = max(gate.stay, 0.85) if seed == "persistent" else gate.stay
                yield _Edit("split", seed, j, model.trees + (model.trees[j],), _split(gamma, j, side), cuts, stay)
    if model.size > 1:
        # A merge transfers the whole posterior to the closest remaining expert.
        # Deletion redistributes the removed mass among all remaining experts.
        a, b = np.triu_indices(model.size, 1)
        distance = ((residual[:, a] - residual[:, b]) ** 2).mean(0) + (model.scales[a] - model.scales[b]) ** 2
        i = int(distance.argmin())
        mass = gamma.sum(0)
        small, big = sorted([int(a[i]), int(b[i])], key=lambda j: mass[j])
        for source, dest in ((small, big), (int(mass.argmin()), None)):
            keep = np.arange(model.size) != source
            weights = gamma[:, keep].copy()
            if dest is None:
                weights += 1e-12
                weights /= weights.sum(1, keepdims=True)
            else:
                weights[:, dest - int(dest > source)] += gamma[:, source]
            cuts = gate.cuts if model.size > 2 else ()
            stay = gate.stay if model.size > 2 else 0.0
            trees = tuple(b for j, b in enumerate(model.trees) if j != source)
            yield _Edit("delete" if dest is None else "merge", "prune", source, trees, weights, cuts, stay, dest)


def _scales(errors, weights, floor):
    mass = weights.sum(0)
    return np.sqrt(np.maximum((weights * errors**2).sum(0) / np.maximum(mass, 1e-10), floor**2))


def _extend(tree, x, y, w, first):
    # All trees in a round use the SAME E-step. LightGBM updates one
    # expert by one weighted Newton tree before the next E-step.
    def objective(pred, _):
        return w * (pred - y), w

    if first:
        params = dict(_COMMON, objective=objective, learning_rate=0.23, num_leaves=9, min_data_in_leaf=8)
        return train(params, Dataset(x, label=y), num_boost_round=1, init_model=tree, keep_training_booster=True)
    tree.update(fobj=objective)
    return tree


def _advance(trees, j, x, y, weights, *, first, data):
    """Append at most one tree. Return only its contribution on the working rows."""
    start = trees[j].current_iteration()
    trees[j] = _extend(trees[j], x, y, weights, first)
    if trees[j].current_iteration() == start:
        return 0.0
    return trees[j].predict(data, start_iteration=start, num_iteration=1, num_threads=1)


def _freeze(trees, counts):
    return tuple(Booster(model_str=b.model_to_string(num_iteration=n)) for b, n in zip(trees, counts, strict=True))


def _proposal(edit, x, y, v, t, *, reference, online=None):
    """Follow one structural edit and retain a single prefix of its tree path."""
    gamma = edit.weights
    index = cells(edit.cuts, x)
    vi = cells(edit.cuts, v)
    trees = list(edit.trees)
    data = np.vstack([x, v])
    errors = np.r_[y, t][:, None] - np.column_stack([b.predict(data, num_threads=1) for b in trees])
    a, b = errors[: len(x)], errors[len(x) :]
    floor = reference * 0.015
    start = len(trees) - 1 if online is not None else 0
    steps = np.array([tree.current_iteration() for tree in trees])
    gate = maximize(edit.cuts, index, gamma, np.zeros_like(gamma))
    if online is not None:
        table = online.gate.table
        gate = Gate(gate.cuts, np.column_stack([0.92 * table, np.full(len(table), 0.08)]), edit.stay)
    else:
        gate = Gate(gate.cuts, gate.table, edit.stay)
    scales = _scales(a, gamma, floor)
    movements = []
    best = -np.inf
    snapshot = None
    for iteration in range(81):
        if iteration:
            for j in range(start, len(trees)):
                errors[:, j] -= _advance(trees, j, x, y, gamma[:, j], first=iteration == 1, data=data)
                steps[j] = trees[j].current_iteration()
            scales = _scales(a, gamma, floor)
        if online is not None:
            scales[:start] = online.scales
        if iteration:
            updated, copy = expectation(gate, index, a, scales)
            movements.append(float(np.abs(updated - gamma).sum() / len(x) / 2))
            if updated[:, start:].sum(0).min() < 12:
                break
            if online is None:
                gate = maximize(edit.cuts, index, updated, copy)
            gamma = updated
        if iteration % 4 == 0:
            # In-sample tree residuals are optimistic. Estimate the predictive
            # scales with the held-out block before scoring the checkpoint.
            predictive = scales.copy()
            if online is None:
                for _ in range(3):
                    held, _ = expectation(gate, vi, b, predictive)
                    mass = held.sum(0)
                    predictive = np.sqrt(((held * b**2).sum(0) + 10 * scales**2) / (mass + 10))
            else:
                predictive[-1] = _rms(b[:, -1])
            score = _score(gate, gate.table[vi], b, predictive, reference, ordered=online is not None)
            # Require evidence before giving cloned means distinct trees.
            objective = score.sum() - 0.25 * np.log1p(iteration) * len(trees)
            if objective > best:
                best = objective
                snapshot = (iteration, steps.copy(), predictive, gate, score, gamma)
            if iteration - snapshot[0] >= 16:
                break
    event = {
        "action": edit.action,
        "seed": edit.seed,
        "parent": edit.parent,
        "partner": edit.partner,
        "accepted": False,
    }
    if snapshot is None:
        return None, None, event
    n, counts, scales, gate, score, membership = snapshot
    event.update(
        rounds=n,
        movement=movements[:n],
        moved=float(abs(membership - edit.weights).sum() / len(x) / 2),
        reassigned=float((membership.argmax(1) != edit.weights.argmax(1)).mean()),
        mass=membership.sum(0).tolist(),
    )
    return Model(_freeze(trees, counts), scales, gate), score, event


def _gain(delta):
    # Avoid admitting a split based on a single outlying observation.
    return float(delta.sum() - max(0.0, delta.max(), 1.5 * np.sqrt(len(delta)) * delta.std()))


def _search(x, y, validation, calibration):
    """Grow a single path on training and validation. Confirm it once on fresh calibration rows."""
    v, t = validation
    c, target = calibration
    root = _root(x, y, v, t)
    history = [{"action": "root", "trees": root.trees[0].current_iteration(), "accepted": True}]
    if len(y) < 100 or np.ptp(y) == 0:
        return root, history
    reference = _rms(y - y.mean())
    current = root
    scores = _evaluate(current, v, t, reference)
    for step in range(2 * LIMIT):
        winner = None
        best = 0
        for edit in _edits(current, x, y):
            trial, score, event = _proposal(edit, x, y, v, t, reference=reference)
            event.update(step=step, count=current.size)
            history.append(event)
            if trial is None:
                continue
            diff = score - scores
            margin = _gain(diff) - 2 * (trial.size - current.size) * np.log1p(len(t))
            event["gain"] = float(diff.sum())
            if margin > best:
                best = margin
                winner = trial, score, event
        if winner is None:
            break
        current, scores, event = winner
        event["accepted"] = True
        if current.size == 1:
            break
    if current is root:
        return current, history
    diff = _evaluate(current, c, target, reference) - _evaluate(root, c, target, reference)
    keep = bool(_gain(diff) > 0)
    history.append({"action": "confirm", "count": current.size, "gain": float(diff.sum()), "accepted": keep})
    return (current if keep else root), history


def _finalize(model, x, y, *, train_size, length):
    """Refit the selected structure on the three fitting blocks, with the same tree budget."""
    root = train(_params(train_size), Dataset(x, label=y), num_boost_round=length)
    gate = model.gate
    counts = [tree.current_iteration() - length for tree in model.trees]
    if max(counts) == 0:
        return Model((root,) * model.size, model.scales, gate), []
    gamma = model.posterior(x, y)
    index = cells(gate.cuts, x)
    trees = [root] * model.size
    errors = y[:, None] - np.tile(root.predict(x, num_threads=1)[:, None], (1, model.size))
    movements = []
    for n in range(max(counts)):
        for j, count in enumerate(counts):
            if n >= count:
                continue
            errors[:, j] -= _advance(trees, j, x, y, gamma[:, j], first=n == 0, data=x)
        # A partially rebuilt expert can have more unexplained variation
        # than the completed one. Do not treat it as certain too early.
        scales = np.maximum(_scales(errors, gamma, 1e-12), model.scales)
        updated, copy = expectation(gate, index, errors, scales)
        gate = maximize(gate.cuts, index, updated, copy)
        movements.append(float(np.abs(updated - gamma).sum() / len(x) / 2))
        gamma = updated
    return Model(_freeze(trees, [b.current_iteration() for b in trees]), model.scales, gate), movements


def discover(x, y, validation, calibration):
    """Select one structure, then relearn its trees using all labelled blocks."""
    model, history = _search(x, y, validation, calibration)
    v, t = validation
    c, target = calibration
    model, movement = _finalize(
        model, np.vstack([x, v, c]), np.concatenate([y, t, target]), train_size=len(x), length=history[0]["trees"]
    )
    history.append(
        {
            "action": "refit",
            "count": model.size,
            "accepted": True,
            "movement": movement,
            "trees": [b.current_iteration() for b in model.trees],
        }
    )
    return model, history


def revise(model, x, y):
    """Try a persistent child on a sustained sequence of surprising forecasts."""
    gate = model.gate
    error = y[:, None] - model.means(x)
    surprise = np.min(np.abs(error / model.scales), axis=1)
    event = {"action": "review", "accepted": False, "count": model.size}
    if model.size == LIMIT or np.mean(np.minimum(surprise, 4) ** 2) < 1.8:
        return None, event
    # Only the prefix grows trees, the last two consecutive blocks must
    # independently support the change in one-step predictive quality.
    cut = WINDOW * 2 // 3
    gamma = model.posterior(x[:cut], y[:cut])
    j = int(gamma.sum(0).argmax())
    weights = np.column_stack([gamma * 0.08, np.full(cut, 0.92)])
    edit = _Edit("split", "online", j, model.trees + (model.trees[j],), weights, gate.cuts, 0.97)
    scale = _rms(y[:cut] - y[:cut].mean())
    trial, _, event = _proposal(
        edit, x[:cut], y[:cut], x[cut : cut + 64], y[cut : cut + 64], reference=scale, online=model
    )
    event["count"] = model.size
    if trial is None:
        return None, event
    diff = _evaluate(trial, x[cut:], y[cut:], scale, ordered=True) - _evaluate(
        model, x[cut:], y[cut:], scale, ordered=True
    )
    event.update(gain=float(diff.sum()), accepted=bool(min(_gain(block) for block in np.split(diff, 2)) > 3))
    return trial if event["accepted"] else None, event
