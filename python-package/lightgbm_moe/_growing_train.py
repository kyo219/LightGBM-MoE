"""Structural generalized EM for one growing conditional mixture of tree ensembles."""

from dataclasses import dataclass, replace

import numpy as np
from scipy.special import logsumexp

from . import _growing_path as path
from ._growing_chain import Gate, Model, affine, cells, directional, expectation, maximize
from ._growing_duration import attach, duration_split
from ._growing_innovation import _clone_lag, _innovations, _lag_split
from ._growing_memory import has_history, lag_column, original, paired
from ._growing_prior import prior_shift, shifted
from ._growing_response import response
from ._growing_scores import _gain, _groups, _interaction, _neighbors, _paired_cut, _split
from ._growing_variance import conditional, estimate, grow, partitions, precision
from ._switching import _log_density, _rms
from .basic import Booster, Dataset
from .callback import early_stopping
from .engine import train

LIMIT = 5
WINDOW = 64
_COMMON = {"verbosity": -1, "num_threads": 1, "force_col_wise": True, "lambda_l2": 0.1}


def _params(n, *, memory=False):
    # Estimating leaf slopes needs more observations than a constant.
    minimum = min(20, max(4, n // 100))
    if memory:
        return dict(
            _COMMON,
            objective="regression",
            num_leaves=31,
            learning_rate=0.08,
            min_data_in_leaf=minimum,
            extra_trees=True,
        )
    linear = minimum >= 16
    return dict(
        _COMMON,
        objective="regression",
        num_leaves=15 if linear else 31,
        linear_tree=linear,
        linear_lambda=1.0,
        bagging_fraction=1.0 if linear else 0.8,
        bagging_freq=0 if linear else 1,
        feature_fraction_bynode=1.0 if linear else 0.5,
        learning_rate=0.08,
        min_data_in_leaf=minimum,
    )


def _root(x, y, v, t):
    params = _params(len(x), memory=has_history(x))
    features, labels, weights = paired(x, y)
    a = Dataset(features, label=labels, weight=weights)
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
    if ordered or not gate.temporal:
        return causal
    static = utility(q, logsumexp(emissions + np.log(q), axis=1))
    return (static + causal) / 2


def _evaluate(model, x, y, reference, *, ordered=False):
    return _score(model.gate, model.gate.sequence(x)[0], *model.errors(x, y), reference, ordered=ordered)


def _seeds(x, error, w, *, allow_cut):
    """Find directions along which residual means or scales disagree within a parent."""
    if has_history(x):
        # The memory columns are unavailable after a cold start. Keep
        # structural cuts and state discovery on the original inputs.
        x = x[:, : original(x.shape[1])]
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

    # Neighbourhood sums cancel when adjacent slopes oppose each other.
    # Seed by the sign of the most negatively correlated residual score.
    product = scores[:-1] * scores[1:]
    strength = product.sum(0) / np.sqrt((product**2).sum(0) + 1e-12)
    axis = int(strength.argmin())
    if strength[axis] < -np.sqrt(2 * np.log(scores.size)):
        side = scores[:, axis] > 0
        if min(w[side].sum(), w[~side].sum()) >= 40:
            yield "transition", side, None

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

    if np.all(w == 1):
        side = _interaction(x, r)
        if side is not None:
            yield "interaction", side, None

    # A reversal of the conditional variance can leave both the mean and
    # the marginal variance unchanged. Look for persistent *interactions*.
    energy = (r**2 - 1)[:, None] * basis[:, 1:]
    energy = w[:, None] * (energy - np.average(energy, axis=0, weights=w))
    neighbors = _neighbors(energy)
    products = energy * neighbors
    signal = products.sum(0) / np.sqrt((products**2).sum(0) + 1e-12)
    if signal.max() > max(3, np.sqrt(2 * np.log(energy.shape[1]))):
        j = int(signal.argmax())
        side = _groups((energy[:, j] + neighbors[:, j]) / np.maximum(1, w + _neighbors(w[:, None])[:, 0]), w)
        if side is not None:
            yield "volatility", side, None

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
    sigma = model.sigma(x)
    gamma, _ = expectation(gate, cells(gate.cuts, x), residual, sigma)
    standardized = residual / sigma if model.noise else residual
    if model.size < LIMIT:
        if model.size == 1 and not has_history(x):
            joint = _paired_cut(x, standardized[:, 0])
            if joint is not None:
                cuts, side = joint
                yield _Edit("split", "paired", 0, model.trees * 2, _split(gamma, 0, side), cuts, 0.0)
        priority = (gamma * residual**2).sum(0)
        for j in map(int, np.argsort(-priority)[:2]):
            if gamma[:, j].sum() < 100 or priority[j] <= 1e-18:
                continue
            for seed, side, cut in _seeds(x, standardized[:, j], gamma[:, j], allow_cut=len(gate.cuts) < LIMIT - 1):
                cuts = gate.cuts if cut is None or cut in gate.cuts else gate.cuts + (cut,)
                stay = max(gate.stay, 0.85) if seed in ("persistent", "volatility", "interaction") else gate.stay
                yield _Edit("split", seed, j, model.trees + (model.trees[j],), _split(gamma, j, side), cuts, stay)
    if model.size > 1:
        # A merge transfers the whole posterior to the closest remaining expert.
        # Deletion redistributes the removed mass among all remaining experts.
        a, b = np.triu_indices(model.size, 1)
        distance = ((residual[:, a] - residual[:, b]) ** 2 + (sigma[..., a] - sigma[..., b]) ** 2).mean(0)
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
    memory = has_history(x)
    if first:
        x, y, _ = paired(x, y)
    elif memory:
        y = np.tile(y, 2)
    if memory:
        w = np.tile(0.5 * w, 2)

    def objective(pred, _):
        return w * (pred - y), w

    if first:
        params = dict(
            _COMMON,
            objective=objective,
            learning_rate=0.23,
            num_leaves=9,
            min_data_in_leaf=8,
            linear_tree=not memory,
            linear_lambda=1.0,
        )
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


def _can_split(x, minimum):
    if len(x) < 2 * minimum:
        return False
    # Check for a legal partition without sorting the full matrix.
    for col in x.T:
        values = np.partition(col, (minimum - 1, len(x) - minimum))
        if values[minimum - 1] < values[-minimum]:
            return True
    return False


def _proposal(edit, x, y, v, t, *, reference):
    """Follow one structural edit and retain a single prefix of its tree path."""
    gamma = edit.weights
    index = cells(edit.cuts, x)
    vi = cells(edit.cuts, v)
    trees = list(edit.trees)
    data = np.vstack([x, v])
    errors = np.r_[y, t][:, None] - np.column_stack([b.predict(data, num_threads=1) for b in trees])
    a, b = errors[: len(x)], errors[len(x) :]
    floor = reference * 0.015
    steps = np.array([tree.current_iteration() for tree in trees])
    gate = maximize(edit.cuts, index, gamma, np.zeros_like(gamma))
    gate = Gate(gate.cuts, gate.table, edit.stay)
    if not gate.cuts and gamma.shape[1] > 1:
        gate = directional(gate, gamma, gamma[:-1].T @ gamma[1:])
    if edit.seed == "volatility":
        # The new state is initially distinguished by its conditional
        # noise alone. Let the E-step move observations before growing means.
        trial = Model(tuple(trees), _scales(a, gamma, floor), gate)
        proposal, score, motion = _fit_noise(trial, gamma, x, y, (v, t), reference=reference)
        event = {
            "action": edit.action,
            "seed": edit.seed,
            "parent": edit.parent,
            "partner": None,
            "accepted": False,
            "rounds": 0,
            "movement": [],
            "variance_movement": motion,
        }
        if proposal is not None:
            membership = proposal.posterior(x, y)
            event.update(
                moved=float(abs(membership - gamma).sum() / (2 * len(y))),
                reassigned=float((membership.argmax(1) != gamma.argmax(1)).mean()),
                mass=membership.sum(0).tolist(),
            )
        return proposal, score, event
    scales = _scales(a, gamma, floor)
    movements = []
    best = -np.inf
    snapshot = None
    # A constant design can still separate noise levels. It cannot
    # supply a feature to LightGBM's custom Newton objective.
    limit = 80 if _can_split(x, 8) else 0
    for iteration in range(limit + 1):
        if iteration:
            for j in range(len(trees)):
                errors[:, j] -= _advance(trees, j, x, y, gamma[:, j], first=iteration == 1, data=data)
                steps[j] = trees[j].current_iteration()
            scales = _scales(a, gamma, floor)
        if iteration:
            updated, copy = expectation(gate, index, a, scales)
            movements.append(float(np.abs(updated - gamma).sum() / len(x) / 2))
            if updated.sum(0).min() < 12:
                break
            gate = maximize(edit.cuts, index, updated, copy)
            gamma = updated
        if iteration % 4 == 0:
            # In-sample tree residuals are optimistic. Estimate the predictive
            # scales with the held-out block before scoring the checkpoint.
            predictive = _predictive(gate, vi, b, scales)
            score = _score(gate, gate.table[vi], b, predictive, reference)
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


def _predictive(gate, index, errors, scales):
    predictive = scales
    for _ in range(3):
        held, _ = expectation(gate, index, errors, predictive)
        mass = held.sum(0)
        predictive = np.sqrt(((held * errors**2).sum(0) + 10 * scales**2) / (mass + 10))
    return predictive


def _fit_noise(model, gamma, x, y, validation, *, reference):
    """One structural M step for the variances, then alternate leaf and state updates."""
    v, t = validation
    gate = model.gate
    index, vi = cells(gate.cuts, x), cells(gate.cuts, v)
    a, b = y[:, None] - model.means(x), t[:, None] - model.means(v)
    floor = 0.015 * reference
    leaves = grow(x, a, gamma, floor)
    if not leaves:
        return None, None, []
    motion = []
    for _ in range(8):
        scales, noise = estimate(a, gamma, floor, leaves)
        updated, copy = expectation(gate, index, a, conditional(x, scales, noise))
        if updated.sum(0).min() < 12:
            return None, None, []
        motion.append(float(abs(updated - gamma).sum() / (2 * len(x))))
        gate = maximize(gate.cuts, index, updated, copy)
        gamma = updated
        if motion[-1] < 1e-6:
            break
    # Validation can recalibrate leaf values, never move their thresholds.
    val = partitions(v, noise)
    predictive = scales, noise
    for _ in range(3):
        held, _ = expectation(gate, vi, b, conditional(v, *predictive))
        predictive = estimate(b, held, floor, val, prior=(scales, noise))
    candidate = replace(model, gate=gate, scales=predictive[0], noise=predictive[1])
    return candidate, _score(gate, gate.table[vi], b, candidate.sigma(v), reference), motion


def _specialize(model, scores, x, y, validation, *, reference, history):
    candidate, score, motion = _fit_noise(model, model.posterior(x, y), x, y, validation, reference=reference)
    if candidate is None:
        return model, scores
    # One additional calibrated variance parameter per accepted split.
    extra = sum(len(tree.rules) for tree in candidate.noise if tree is not None)
    gain = float(_gain(score - scores) - 0.5 * extra * np.log1p(len(scores)))
    history.append({"action": "variance", "accepted": gain > 0, "movement": motion, "gain": gain})
    return (candidate, score) if gain > 0 else (model, scores)


def _trend(z, y, gamma, center, scale):
    # One weighted Newton step over an affine leaf per state. Ridge is in
    # standardized units and never penalizes a state's intercept.
    coef = np.empty((z.shape[1] + 1, gamma.shape[1]))
    for j, w in enumerate(gamma.T):
        origin = np.average(z, weights=w, axis=0)
        features = z - origin
        rhs = features.T * w
        gram = rhs @ features
        gram.flat[:: len(gram) + 1] += 1.0
        coef[1:, j] = np.linalg.solve(gram, rhs @ (y - np.average(y, weights=w))) / scale
        coef[0, j] = np.average(y, weights=w) - (center + origin * scale) @ coef[1:, j]
    return coef


def _rebuild(gate, gamma, x, y, validation, *, reference, rounds=None, sigma=None, compete=None, mass=None):
    """Remove inherited trees, then grow from state-specific affine leaves.

    During replay the selected tree count is fixed and validation is empty.
    Each tree uses the previous round's smoothing weights.
    """

    def reassign(gate, error, scale):
        if compete is not None:
            # Other states are frozen for a local online refit. Their
            # likelihoods still compete for every row of this M step.
            return compete(error, scale), gate
        updated, copy = expectation(gate, index, error, scale)
        if mass is not None:
            updated *= mass
        return updated, maximize(gate.cuts, index, updated, copy)

    v, t = validation
    # On short, wide blocks grow from an intercept alone. The trees
    # still have access to every coordinate.
    cols, z, center, scale = _basis(x, history=compete is None)
    predictive = bool(len(cols) and has_history(x) and compete is None)
    index, vi = cells(gate.cuts, x), cells(gate.cuts, v)
    floor = 0.015 * reference
    for _ in range(6):
        if gamma.sum(0).min() < 2:
            return None, None, []
        trend = np.zeros((x.shape[1] + 1, gamma.shape[1]))
        weights = gamma if sigma is None else precision(gamma, sigma)
        trend[np.r_[0, 1 + cols]] = _trend(z, y, weights, center, scale)
        residual = y[:, None] - affine(x, trend)
        scales = _scales(residual, gamma, floor) if sigma is None else sigma
        gamma, gate = reassign(gate, residual, scales)
    if gamma.sum(0).min() < 2:
        return None, None, []
    trees = [None] * gamma.shape[1]
    data = np.vstack([x, v])
    errors = np.vstack([residual, t[:, None] - affine(v, trend)])
    a, b = errors[: len(y)], errors[len(y) :]
    limit = 96 if rounds is None else rounds
    if not _can_split(x, 12):
        limit = 0
    best, snapshot = -np.inf, None
    movement = []
    for n in range(limit + 1):
        if n:
            weights = gamma if sigma is None else precision(gamma, sigma)
            for j in range(len(trees)):
                trees[j], change = _step(trees[j], x, residual[:, j], weights[:, j], data)
                errors[:, j] -= change
            scales = _scales(a, gamma, floor) if sigma is None else np.maximum(_scales(a, gamma, floor), sigma)
            updated, gate = reassign(gate, a, scales)
            movement.append(float(abs(updated - gamma).sum() / len(y) / 2))
            if updated.sum(0).min() < 2:
                return None, None, []
            gamma = updated
        if rounds is not None:
            continue
        if n % 4 == 0:
            calibrated = _predictive(gate, vi, b, scales)
            score = _score(gate, gate.table[vi], b, calibrated, reference, ordered=predictive)
            value = score.sum() - np.log1p(n) * len(trees)
            if value > best:
                best = value
                snapshot = (n, gate, calibrated, score)
            if n - snapshot[0] >= 16:
                break
    if rounds is None:
        length, gate, scales, score = snapshot
    else:
        length, score = limit, None
    frozen = _freeze(trees, [length] * len(trees)) if length else (None,) * len(trees)
    return (
        Model(frozen, _scales(a, gamma, floor) if sigma is not None else scales, gate, trend),
        score,
        movement[:length],
    )


def _step(tree, x, y, weights, data):
    def objective(pred, _):
        return weights * (pred - y), weights

    if tree is None:
        params = dict(_COMMON, objective=objective, num_leaves=8, min_data_in_leaf=12, learning_rate=0.12)
        tree = train(params, Dataset(x, label=y), num_boost_round=1, keep_training_booster=True)
        start = 0
    else:
        start = tree.current_iteration()
        tree.update(fobj=objective)
    if tree.current_iteration() == start:
        return tree, 0.0
    return tree, tree.predict(data, start_iteration=start, num_iteration=1, num_threads=1)


def _refine(current, x, y, validation, history):
    v, t = validation
    if current.size < 2 or has_history(x) or x.shape[1] > 64 or len(x) < 4 * x.shape[1]:
        return current
    # Avoid extrapolating slopes that the training design cannot identify.
    z = x - x.mean(axis=0)
    if np.linalg.matrix_rank(z) < x.shape[1]:
        return current
    gamma = current.posterior(x, y)
    # Require enough observations per coefficient in each new leaf.
    if gamma.sum(0).min() < 4 * (x.shape[1] + 1):
        return current
    ref = _rms(y - y.mean())
    trial, score, motion = _rebuild(current.gate, gamma, x, y, (v, t), reference=ref)
    if trial is None:
        return current
    trial, score = _specialize(trial, score, x, y, validation, reference=ref, history=history)
    delta = score - _evaluate(current, v, t, ref)

    # A density improvement alone cannot justify replacing the means.
    def loss(model):
        residual = t[:, None] - model.means(v)
        q = model.gate.probabilities(v)
        prior, _, _ = model.gate.infer(q, _log_density(residual, model.sigma(v)))
        return ((residual * q).sum(1)) ** 2 + ((residual * prior).sum(1)) ** 2

    reduction = float((loss(current) - loss(trial)).mean())
    keep = bool(_gain(delta) > 0 and reduction >= 0)
    history.append(
        {
            "action": "rebuild",
            "gain": float(delta.sum()),
            "reduction": reduction,
            "accepted": keep,
            "rounds": len(motion),
            "movement": motion,
        }
    )
    return trial if keep else current


def _rediscover(current, x, y, validation, history):
    """Reopen the binary partition after the shared trees have absorbed interactions."""
    # A larger mixture may already have meaningful subgroups. Only reopen
    # it when every row gets the same prior and no transition is in use.
    if current.size > 2 and (current.gate.cuts or current.gate.temporal):
        return current
    if has_history(x) or not 2 <= x.shape[1] <= 32 or len(x) < 160:
        return current
    # Test for incompatible regression laws at the same affine baseline
    # used by the M-step. Residuals of inherited trees can hide a reversal.
    _, z, center, scale = _basis(x, history=False)
    weights = np.ones((len(x), 1))
    pooled = _trend(z, y, weights, center, scale)
    joint = _paired_cut(x, y - affine(x, pooled)[:, 0])
    if joint is None:
        return current
    cuts, side = joint
    seed = _split(weights, 0, side)
    gate = maximize(cuts, cells(cuts, x), seed, np.zeros_like(seed))
    ref = _rms(y - y.mean())
    trial, score, movement = _rebuild(gate, seed, x, y, validation, reference=ref)
    if trial is None:
        return current
    v, t = validation
    delta = score - _evaluate(current, v, t, ref)
    margin = _gain(delta) - 2 * max(0, 2 - current.size) * np.log1p(len(t))

    def loss(model):
        error = t[:, None] - model.means(v)
        return np.mean((model.gate.probabilities(v) * error).sum(1) ** 2)

    reduction = float(loss(current) - loss(trial))
    if current.size > 2:
        # Constant priors can still encode multiple modes. Protect density
        # separately from the squared-error term in the joint score.
        def logp(model):
            residual, sigma = model.errors(v, t)
            return logsumexp(_log_density(residual, sigma) + np.log(model.gate.probabilities(v)), axis=1)

        margin = min(margin, _gain(logp(trial) - logp(current)))
    keep = bool(margin > 0 and reduction >= 0)
    history.append(
        {
            "action": "rediscover",
            "accepted": keep,
            "gain": float(margin),
            "reduction": reduction,
            "movement": movement,
            "count": current.size,
            "cuts": cuts,
            "rounds": len(movement),
        }
    )
    return trial if keep else current


@dataclass
class _Branch:
    parent: int
    children: Model
    routing: Gate

    def attach(self, model):
        """Restrict the two children to their parent's routing region."""
        j, children = self.parent, self.children
        cuts = tuple(dict.fromkeys(model.gate.cuts + self.routing.cuts + children.gate.cuts))
        indices = np.arange(1 << len(cuts))

        def expand(gate):
            cells = np.zeros(len(indices), dtype=int)
            for bit, cut in enumerate(gate.cuts):
                cells |= ((indices >> cuts.index(cut)) & 1) << bit
            return gate.table[cells]

        original = expand(model.gate)
        prior = expand(self.routing)
        selected = prior.argmax(1) == j
        table = np.where(selected[:, None], prior, original)
        pair = np.zeros((len(table), 2))
        pair[selected] = prior[selected, j, None] * expand(children.gate)[selected]
        table[selected, j] = 0
        # Log density and saved gates require strictly positive entries.
        gate = Gate(cuts, np.maximum(np.column_stack([table, pair]), np.finfo(float).tiny), 0.0)
        base = np.zeros((model.width + 1, model.size)) if model.trend is None else model.trend
        noise = model.noise + (None, None) if model.noise else ()
        return Model(
            model.trees + children.trees,
            np.r_[model.scales, children.scales],
            gate,
            np.column_stack([base, children.trend]),
            noise,
        )

    def replay(self, model, all_x, all_y):
        """Refit only the two children on the selected parent's rows."""
        prob = self.routing.probabilities(all_x)
        rows = prob.argmax(1) == self.parent
        mass = prob[rows, self.parent, None]
        children = self.children
        updated, _, motion = _rebuild(
            children.gate,
            children.posterior(all_x[rows], all_y[rows]) * mass,
            all_x[rows],
            all_y[rows],
            (all_x[:0], all_y[:0]),
            reference=_rms(all_y - all_y.mean()),
            rounds=max(children.lengths()),
            mass=mass,
        )
        branch = self if updated is None else replace(self, children=replace(updated, scales=children.scales))
        model = branch.attach(model)
        return model, motion


def _boundary(gate, x, y):
    """Recheck a single inherited boundary using the same affine basis as the children."""
    if len(gate.cuts) != 1:
        return gate
    ((axis, cut),) = gate.cuts
    order = np.argsort(x[:, axis], kind="stable")
    values = x[order, axis]
    legal = values[:-1] < values[1:]
    if not legal.any():
        return gate
    _, z, center, scale = _basis(x, history=False)
    for _ in range(2):
        right = x[:, axis] > cut
        if min(right.sum(), (~right).sum()) < 40:
            return gate
        trend = _trend(z, y, np.column_stack([~right, right]).astype(float), center, scale)
        error = (y[:, None] - affine(x, trend)) ** 2
        delta = (error[:, 0] - error[:, 1])[order].cumsum()[:-1]
        delta[:39] = np.inf
        delta[len(x) - 40 :] = np.inf
        at = np.argmin(np.where(legal, delta, np.inf))
        if not np.isfinite(delta[at]):
            return gate
        cut = float(0.5 * values[at] + 0.5 * values[at + 1])
    return replace(gate, cuts=((axis, cut),))


def _local_seed(x, y, mass):
    """Check whether a single slope change explains a sign reversal."""
    _, z, center, scale = _basis(x, history=False)
    pooled = _trend(z, y, mass, center, scale)
    joint = _paired_cut(x, y - affine(x, pooled)[:, 0])
    if joint is None:
        return None
    cuts, side = joint
    # Distinguish an interaction from a single change in a regression
    # coefficient before committing gate capacity to the second cut.
    best = np.inf
    result = None
    for candidate, rows in [(cuts, side)] + [(((j, t),), x[:, j] > t) for j, t in cuts]:
        seed = _split(mass, 0, rows)
        trend = _trend(z, y, seed, center, scale)
        error = y[:, None] - affine(x, trend)
        loss = np.sum(seed * error**2)
        if loss < best:
            best = loss
            result = candidate, seed
    return result


def _local_partition(model, x, y, validation, history):
    """Search inside a feature-routed parent, without reassigning its neighbours."""
    gate = model.gate
    if (
        has_history(x)
        or gate.temporal
        or not gate.cuts
        or len(gate.cuts) + 2 >= LIMIT
        or model.size + 2 > LIMIT
        or not 2 <= x.shape[1] <= 32
    ):
        return None
    v, t = validation
    gate = _boundary(gate, x, y)
    p = gate.probabilities(x)
    q = gate.probabilities(v)
    owner = p.argmax(1)
    ref = _rms(y - y.mean())
    before = _evaluate(model, v, t, ref)
    best = 0.0
    branch = None
    for parent in np.unique(owner).tolist():
        rows = owner == parent
        held = q.argmax(1) == parent
        if rows.sum() < 160 or held.sum() < 40:
            continue
        a, b = x[rows], y[rows]
        mass = p[rows, parent, None]
        proposal = _local_seed(a, b, mass)
        if proposal is None:
            continue
        cuts, seed = proposal
        local = maximize(cuts, cells(cuts, a), seed, np.zeros_like(seed))
        children, _, motion = _rebuild(local, seed, a, b, (v[held], t[held]), reference=ref, mass=mass)
        if children is None:
            continue
        candidate = _Branch(parent, children, gate)
        trial = candidate.attach(model)
        delta = _evaluate(trial, v, t, ref) - before
        margin = _gain(delta) - 4 * np.log1p(len(t))
        reduction = _reduction(model, trial, v, t)
        history.append(
            {
                "action": "local",
                "parent": parent,
                "gain": margin,
                "reduction": reduction,
                "rounds": len(motion),
                "movement": motion,
                "accepted": False,
            }
        )
        if margin > best and reduction >= 0:
            branch, best = candidate, margin
    return branch


def _reduction(model, trial, x, y):
    def mse(m):
        return np.mean(((m.means(x) * m.gate.probabilities(x)).sum(1) - y) ** 2)

    return float(mse(model) - mse(trial))


def _prune_gate(model, x, y, validation, *, reference, history):
    """Drop input cells if, after specialization, they no longer explain redraws."""
    gate = model.gate
    if not gate.cuts:
        return model
    index = cells(gate.cuts, x)
    residual = y[:, None] - model.means(x)
    sigma = model.sigma(x)
    gamma, copy = expectation(gate, index, residual, sigma)
    redraw = np.maximum(0, gamma - copy)
    marginal = (redraw.sum(0) + 0.5) / (redraw.sum() + 0.5 * model.size)
    gate = Gate((), marginal[None], gate.stay)
    index = np.zeros(len(y), dtype=int)
    for _ in range(6):
        gamma, flow = expectation(gate, index, residual, sigma)
        gate = maximize((), index, gamma, flow)
    trial = replace(model, gate=gate)
    v, t = validation
    diff = _evaluate(trial, v, t, reference) - _evaluate(model, v, t, reference)
    keep = _gain(diff) > 0
    history.append({"action": "prune_gate", "accepted": keep, "gain": float(diff.sum())})
    return trial if keep else model


def _search(x, y, validation, calibration):
    return _select(x, y, validation, calibration)[:2]


def _select(x, y, validation, calibration):
    """Grow a single path on training and validation. Confirm it once on fresh calibration rows."""
    v, t = validation
    c, target = calibration
    root = _root(x, y, v, t)
    history = [{"action": "root", "trees": root.trees[0].current_iteration(), "accepted": True}]
    if len(y) < 100 or np.ptp(y) == 0:
        return root, history, None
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
            # Let a difference in regression functions explain the residual
            # before a flexible one-state variance can absorb it. A split
            # based on a changing variance law still competes from step one.
            if current is root:
                current, scores = _specialize(current, scores, x, y, validation, reference=reference, history=history)
            break
        current, scores, event = winner
        event["accepted"] = True
        current, scores = _specialize(current, scores, x, y, validation, reference=reference, history=history)
        if current.size == 1:
            break
    if has_history(x) and current.size > 1:
        # With a lag-aware trunk, density can strongly prefer splitting
        # volatility alone. Only unshare the mean when past observations
        # improve its held-out one-step squared error beyond sampling noise.
        gate = current.gate
        vi = cells(gate.cuts, v)
        errors = t[:, None] - current.means(v)
        prior, _, _ = gate.infer(gate.table[vi], _log_density(errors, current.sigma(v)))
        common = t[:, None] - root.means(v)
        reduction = common[:, 0] ** 2 - (prior * errors).sum(1) ** 2
        share = bool(_gain(reduction) <= 0)
        history.append({"action": "share_mean", "gain": float(reduction.sum()), "accepted": share})
        if share:
            scales = _predictive(gate, vi, common, current.scales)
            current = Model(root.trees * current.size, scales, gate)
            current, _ = _specialize(
                current, _evaluate(current, v, t, reference), x, y, validation, reference=reference, history=history
            )
    else:
        current = _refine(current, x, y, validation, history)
        current = _rediscover(current, x, y, validation, history)
    if current is root:
        return _contrast(current, root, x, y, validation, calibration=calibration, history=history), history, None
    current = _prune_gate(current, x, y, validation, reference=reference, history=history)
    branch = _local_partition(current, x, y, validation, history)
    diff = _evaluate(current, c, target, reference) - _evaluate(root, c, target, reference)
    keep = bool(_gain(diff) > 0)
    history.append({"action": "confirm", "count": current.size, "gain": float(diff.sum()), "accepted": keep})
    if keep and branch is not None:
        trial = branch.attach(current)
        delta = _evaluate(trial, c, target, reference) - _evaluate(current, c, target, reference)
        if _gain(delta) > 0 and _reduction(current, trial, c, target) >= 0:
            for event in history:
                if event["action"] == "local" and event["parent"] == branch.parent:
                    event["accepted"] = True
            return trial, history, (current, branch)
    selected = current if keep else root
    return _contrast(selected, root, x, y, validation, calibration=calibration, history=history), history, None


def _finalize(model, x, y, *, train_size, length):
    """Refit the selected structure on the three fitting blocks, with the same tree budget."""
    if model.trend is not None:
        updated, _, movement = _rebuild(
            model.gate,
            model.posterior(x, y),
            x,
            y,
            (x[:0], y[:0]),
            reference=_rms(y - y.mean()),
            rounds=max(model.lengths()),
            sigma=model.sigma(x) if model.noise else None,
        )
        if updated is None:
            return model, []
        return replace(updated, scales=model.scales, noise=model.noise), movement
    features, labels, weights = paired(x, y)
    root = train(
        _params(train_size, memory=weights is not None),
        Dataset(features, label=labels, weight=weights),
        num_boost_round=length,
    )
    gate = model.gate
    counts = [tree.current_iteration() - length for tree in model.trees]
    if max(counts) == 0:
        return replace(model, trees=(root,) * model.size), []
    gamma = model.posterior(x, y)
    index = cells(gate.cuts, x)
    trees = [root] * model.size
    errors = y[:, None] - np.tile(root.predict(x, num_threads=1)[:, None], (1, model.size))
    movements = []
    calibrated = model.sigma(x)
    for n in range(max(counts)):
        weights = precision(gamma, calibrated)
        for j, count in enumerate(counts):
            if n >= count:
                continue
            errors[:, j] -= _advance(trees, j, x, y, weights[:, j], first=n == 0, data=x)
        # A partially rebuilt expert can have more unexplained variation
        # than the completed one. Do not treat it as certain too early.
        scales = np.maximum(_scales(errors, gamma, 1e-12), calibrated)
        updated, copy = expectation(gate, index, errors, scales)
        gate = maximize(gate.cuts, index, updated, copy)
        movements.append(float(np.abs(updated - gamma).sum() / len(x) / 2))
        gamma = updated
    return replace(model, trees=_freeze(trees, [b.current_iteration() for b in trees]), gate=gate), movements


def _offset_column(x, y):
    """Use a supplied previous level when persistence explains training variation."""
    if has_history(x):
        x = x[:, : original(x.shape[1])]
    col = lag_column(x, y, 1)
    if col is not None and np.mean((y - x[:, col]) ** 2) < np.var(y):
        return col
    return None


def _level(model, col):
    """Put the previous level back once, before fitting residual dynamics."""
    if col is None:
        return model
    trend = np.zeros((model.width + 1, model.size)) if model.trend is None else model.trend.copy()
    trend[col + 1] += 1
    return replace(model, trend=trend)


def _ordered(model, x, y):
    """Check on later rows whether remembering the previous state improves the issued density."""
    if not model.gate.temporal:
        return False
    error, sigma = model.errors(x, y)
    emissions = _log_density(error, sigma)
    q = model.gate.probabilities(x)
    _, _, causal = model.gate.infer(q, emissions)
    return _gain(causal - logsumexp(emissions + np.log(q), axis=1)) > 0


# Relearning independent rows with _growing_path is a research option. It improved the predictive density on
# unseen tables but added experts to a population that only has smoothly varying noise, so it stays off.
RELEARN = False


def _independent(model, x, y, calibration, *, temporal):
    """Rows are treated as independent unless history, a recurring state or lagged errors helped."""
    if temporal or has_history(x) or _offset_column(x, y) is not None or _ordered(model, *calibration):
        return False
    return np.ptp(y) > 0


def discover(x, y, validation, calibration):
    """Select one structure, then relearn its trees using all labelled blocks."""
    col = _offset_column(x, y)
    v, t = validation
    c, target = calibration

    def labels(z, values):
        return values if col is None else values - z[:, col]

    # History features remain in the original coordinates. All tree growing,
    # structural checks and refits use the same target, including the root.
    a, b, d = labels(x, y), labels(v, t), labels(c, target)
    structure, history, local = _select(x, a, (v, b), (c, d))
    if col is not None:
        history[0]["offset_column"] = col
    model = _level(structure, col)
    innovation = _innovations(model, validation, calibration, history)
    split = _lag_split(model, innovation, x, y, validation=validation, calibration=calibration, history=history)
    fitted = _clone_lag(model, *split) if split is not None else replace(model, innovation=innovation)
    law = response(fitted, x, y, validation, calibration, history=history)
    fitted = replace(fitted, response=law)
    shift = None if structure.trend is not None else prior_shift(fitted, validation, calibration, history=history)
    duration = duration_split(shifted(fitted, shift), x, y, validation, calibration, history=history, limit=LIMIT)
    temporal = any(item is not None for item in (innovation, split, law, shift, duration))
    # The three blocks serve as folds, so only their total size matters.
    if RELEARN and len(y) + len(t) + len(target) >= 100 and _independent(structure, x, y, (c, d), temporal=temporal):
        model, steps = path.fit(x, y, validation, calibration, root=_params(len(y) + len(t) + len(target)))
        return model, [dict(event, stage="order") for event in history] + steps
    all_x, all_y = np.vstack([x, v, c]), np.concatenate([a, b, d])
    incumbent = structure if local is None else local[0]
    model, movement = _finalize(incumbent, all_x, all_y, train_size=len(x), length=history[0]["trees"])
    if local is not None:
        model, changes = local[1].replay(model, all_x, all_y)
        movement.extend(changes)
    model = _level(model, col)
    model = _clone_lag(model, *split) if split is not None else replace(model, innovation=innovation)
    model = attach(shifted(replace(model, response=law), shift), duration)
    history.append(
        {
            "action": "refit",
            "count": model.size,
            "accepted": True,
            "movement": movement,
            "trees": model.lengths(),
            "variance_splits": [0 if tree is None else len(tree.rules) for tree in model.noise] or [0] * model.size,
        }
    )
    return model, history


def _basis(x, *, history):
    width = x.shape[1] if x.shape[1] <= min(64, len(x) // 2) and np.isfinite(x).all() else 0
    cols = np.arange(width)
    if history and has_history(x):
        d = original(x.shape[1])
        if d <= min(32, len(x) // 8):
            # With unknown history, a missing difference contributes zero.
            cols = np.r_[0:d, 2 * d + 1 : 3 * d + 1]
    basis = np.nan_to_num(x[:, cols])
    center, scale = basis.mean(0), basis.std(0)
    scale[scale < 1e-10] = 1
    return cols, (basis - center) / scale, center, scale


def _direction(z, error):
    """Whiten levels and observed changes, then find a persistent slope score."""
    n = len(z)
    h = np.column_stack([np.ones(n), np.clip(z, -4, 4)])
    val, vectors = np.linalg.eigh(h.T @ h / n)
    h = h @ (vectors / np.sqrt(np.maximum(val, 0.05)))
    score = h * np.clip(error / max(error.std(), 1e-10), -4, 4)[:, None]
    score -= score.mean(0)
    neighbors = _neighbors(score)
    cross = score.T @ neighbors
    axis = np.linalg.eigh(cross + cross.T)[1][:, -1]
    a, b = score @ axis, neighbors @ axis
    product = a * b
    strength = product.sum() / np.sqrt(product @ product + 1e-9)
    if strength < np.sqrt(2 * np.log(z.size)):
        return None
    energy = (h @ axis) ** 2
    local = (a + b) / (1 + energy + _neighbors(energy[:, None])[:, 0])
    return _groups(local, np.ones(n))


def _contrast(current, root, x, y, validation, *, calibration, history):
    """Keep a slope split only if memory improves the issued mean in both later blocks."""
    if not has_history(x) or min(len(validation[1]), len(calibration[1])) < 40:
        return current
    _, z, _, _ = _basis(x, history=True)
    if not z.size:
        return current
    side = _direction(z, y - root.means(x)[:, 0])
    if side is None:
        return current
    seed = _split(np.ones((len(x), 1)), 0, side)
    gate = Gate((), seed.mean(0, keepdims=True), 0.9)
    trial, _, motion = _rebuild(gate, seed, x, y, validation, reference=_rms(y - y.mean()))
    if trial is None:
        return current

    def loss(model, v, t):
        error, scales = model.errors(v, t)
        q = model.gate.probabilities(v)
        p, _, _ = model.gate.infer(q, _log_density(error, scales))
        return (p * error).sum(1) ** 2, (q * error).sum(1) ** 2

    def improvement(v, t):
        full, reset = loss(trial, v, t)
        return min(_gain(reset - full), _gain(loss(root, v, t)[0] - full), _gain(loss(current, v, t)[0] - full))

    gain = min(improvement(*validation), improvement(*calibration))
    history.append(
        {
            "action": "rebuild",
            "seed": "contrast",
            "rounds": len(motion),
            "movement": motion,
            "gain": gain,
            "accepted": bool(gain > 0),
        }
    )
    return trial if gain > 0 else current
