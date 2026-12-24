"""Residual experts for numeric regression with explicit model selection rows."""

import json
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, nnls
from scipy.special import expit

from ._boundary_noise import transition
from ._evolution import _residual_specialist
from ._regime_filter import project
from .basic import Booster, Dataset
from .engine import train
from .local_growth import _learn_gates, linear, pred, regions

__all__ = ["ExpertRegressor", "fit_experts"]


def _design(x, center, scale):
    return np.column_stack([(x - center) / scale, np.ones(len(x))])


def _cross(z):
    # Do not multiply the intercept back into every column.
    i, j = np.triu_indices(z.shape[1] - 1, 1)
    return np.column_stack([z, z[:, i] * z[:, j]])


def _ridge(x, y):
    gram = x.T @ x
    gram.flat[:: len(gram) + 1] += 0.5
    return np.linalg.solve(gram, x.T @ y)


def _project(z, features, design, y, initial):
    """Learn a soft gate, solving for all linear effects at every trial point."""

    def objective(direction):
        p = expit(features @ direction)
        joint = np.column_stack([design, z * p[:, None]])
        beta = _ridge(joint, y)
        error = joint @ beta - y
        # The coefficient gradient vanishes at the conditional ridge optimum.
        effect = z @ beta[-z.shape[1] :]
        gradient = features.T @ (error * effect * p * (1 - p))
        loss = error @ error + 0.5 * (beta @ beta) + 1e-4 * (direction @ direction)
        return 0.5 * loss, gradient + 1e-4 * direction

    return minimize(objective, initial, method="L-BFGS-B", jac=True, options={"maxiter": 50}).x


def _subsets(effects):
    """All possible sums of at most four local contributions, including the empty set."""
    totals = np.zeros((len(effects), 1))
    for effect in effects.T:
        totals = np.column_stack([totals, totals + effect[:, None]])
    return totals


def _credit(off, on, others):
    """Credit a decision only to the extent it beats every opposing subset.

    off and on are residuals with the other experts left in place. Removing
    another contribution adds it back to both residuals. Abstain when neither
    decision beats the other side's best explanation.
    """
    if not others.shape[1]:
        return (off - on) * (off + on)
    removed = _subsets(others)
    best_off = np.min((off[:, None] + removed) ** 2, axis=1)
    best_on = np.min((on[:, None] + removed) ** 2, axis=1)
    return np.maximum(0, best_off - on**2) - np.maximum(0, best_on - off**2)


def _term_rows(conditions, index, x):
    """Rows on which changing just this term could change the rule."""
    rows = np.ones(len(x), dtype=bool)
    for k, (col, cut, right) in enumerate(conditions):
        if k != index:
            rows &= (x[:, col] > cut) == right
    return rows


def _wide_gap(train, cut):
    """Compare the empty interval with 16 distinct spacings on either side."""
    values = np.unique(train)
    i = np.searchsorted(values, cut, side="right")
    if min(i, len(values) - i) < 17:
        return False
    left = values[i - 1] - values[i - 17]
    right = values[i + 16] - values[i]
    return values[i] - values[i - 1] > 8 * ((left + right) / 32)


def _boundary(train, cut, values, gain, sigma):
    """Integrate over cuts that give exactly the same partition of the training rows."""
    lo = train[train <= cut].max(initial=-np.inf)
    hi = train[train > cut].min(initial=np.inf)
    if not np.isfinite([lo, hi]).all():
        return None
    inside = (lo < values) & (values < hi)
    # Moving the cut past a selection row forfeits the gain of assigning
    # it to the right. Tied coordinates must all change sides together.
    knots, group = np.unique(values[inside], return_inverse=True)
    score = np.r_[0.0, -np.cumsum(np.bincount(group, weights=gain[inside]))]
    log_weight = (score - score.max()) / (2 * sigma**2)
    # A wide hole may reflect how rows were sampled. Keep the original
    # decision unless the selection rows strongly favor moving it.
    original = np.searchsorted(knots, cut, side="right")
    if log_weight[original] >= -np.log(100) and _wide_gap(train, cut):
        return None
    knots = np.r_[lo, knots, hi]
    mass = np.diff(knots) * np.exp(log_weight)
    cdf = np.r_[0.0, np.cumsum(mass)]
    return knots.tolist(), (cdf / cdf[-1]).tolist()


def _bend(p):
    # A unit step preserves 0, 1/2 and 1 and is monotone in either direction.
    return p * (1 - p) * (2 * p - 1)


def _strength(delta, error, split, *, others=None):
    """Shrink a bounded least-squares step using the blended residual scale."""
    if others is None or not others.shape[1]:
        score = delta * error
    else:
        # The squared-loss contrast between opposite steps is 4 * delta * error.
        score = _credit(error + delta, error - delta, others) / 4
    first = score[:split].sum()
    last = score[split:].sum()
    if not (first > 0 and last > 0 or first < 0 and last < 0):
        return 0.0
    energy = delta @ delta
    penalty = 4 * max(1e-12, np.mean(error**2))
    return float(np.clip(first + last, -energy, energy) / (energy + penalty))


@dataclass
class _Gate:
    kind: str
    rule: tuple | Booster | np.ndarray
    curves: tuple = ()
    strength: float = 0.0

    def conditions(self):
        if self.kind == "axis":
            j, cut = self.rule
            return ((j, cut, True),), False
        return self.rule

    def agreement(self, x):
        first, second = (pred(model, x) for model in self.rule)
        # The shared part of the two signed corrections is the one
        # closest to zero. Opposite signs or a zero prediction abstain.
        same = ((first > 0) & (second > 0)) | ((first < 0) & (second < 0))
        return same, np.where(same, np.sign(first) * np.minimum(np.abs(first), np.abs(second)), 0.0)

    def weight(self, x, z, *, calibrated=False):
        if self.kind == "agreement":
            return self.agreement(x)[0]
        if self.kind in ("axis", "region"):
            conditions, invert = self.conditions()
            smooth = calibrated and bool(self.curves)
            mask = np.ones(len(x), dtype=float if smooth else bool)
            for i, (j, cut, right) in enumerate(conditions):
                if smooth and self.curves[i] is not None:
                    p = np.interp(x[:, j], *self.curves[i])
                    mask *= p if right else 1 - p
                else:
                    mask *= (x[:, j] > cut) == right
            if invert:
                return 1 - mask if smooth else ~mask
            return mask
        if self.kind == "tree":
            p = np.clip(pred(self.rule, x), 0.0, 1.0)
        else:
            p = expit(project(_cross(z) if self.kind == "interaction" else z, self.rule))
        return p + self.strength * _bend(p) if calibrated and self.strength else p

    def fit_boundaries(self, x, valid, gain, sigma):
        conditions, invert = self.conditions()
        curves = []
        for i, (j, cut, right) in enumerate(conditions):
            train = _term_rows(conditions, i, x)
            check = _term_rows(conditions, i, valid)
            benefit = gain[check] if right != invert else -gain[check]
            curves.append(_boundary(x[train, j], cut, valid[check, j], benefit, sigma))
        self.curves = tuple(curves)

    def record(self):
        if self.kind == "tree":
            rule = self.rule.model_to_string()
        elif self.kind == "agreement":
            rule = [model.model_to_string() for model in self.rule]
        elif self.kind in ("axis", "region"):
            rule = list(self.rule)
        else:
            rule = self.rule.tolist()
        record = {"kind": self.kind, "rule": rule}
        if self.curves:
            record["curves"] = self.curves
        if self.strength:
            record["strength"] = self.strength
        return record

    @classmethod
    def restore(cls, record):
        kind, rule = record["kind"], record["rule"]
        if kind == "tree":
            rule = Booster(model_str=rule)
        elif kind == "agreement":
            first, second = rule
            rule = (Booster(model_str=first), Booster(model_str=second))
        elif kind in ("axis", "region"):
            rule = tuple(rule)
        elif kind in ("projection", "interaction"):
            rule = np.asarray(rule, dtype=float)
        else:
            raise ValueError("Unknown gate type")
        return cls(kind, rule, tuple(record.get("curves", ())), record.get("strength", 0.0))


def _loss(design, z, y, activation):
    joint = np.column_stack([design, z * activation[:, None]])
    err = y - joint @ _ridge(joint, y)
    return err @ err


def _best_tail(x, order, distinct, benefit):
    # Remove the prefix or suffix with the most negative total gain.
    cumulative = np.cumsum(benefit[order], axis=0)
    left = cumulative[:-1]
    right = cumulative[-1] - left
    improvement = -np.minimum(left, right)
    improvement[~distinct] = -np.inf
    i, j = np.unravel_index(np.argmax(improvement), improvement.shape)
    keep_right = bool(left[i, j] < right[i, j])
    low, high = x[order[i : i + 2, j], j]
    cut = 0.5 * low + 0.5 * high
    if cut >= high:
        cut = low
    return improvement[i, j], int(j), float(cut), keep_right


def _regions(x, z, design, y, seeds):
    """Find short rules by the loss of applying a correction on each row."""
    order = np.argsort(x, axis=0, kind="stable")
    distinct = np.diff(np.take_along_axis(x, order, axis=0), axis=0) > 0
    minimum = max(32, 3 * x.shape[1])
    for seed in seeds:
        joint = np.column_stack([design, z * seed.weight(x)[:, None]])
        coef = _ridge(joint, y)
        error = y - design @ coef[: -z.shape[1]]
        effect = z @ coef[-z.shape[1] :]
        gain = effect * (2 * error - effect)
        # The complement of a box can describe several disjoint tails.
        for benefit in (gain, -gain):
            active = np.ones(len(x), dtype=bool)
            rule = []
            for _ in range(3):
                saving, j, cut, keep_right = _best_tail(x, order, distinct, benefit * active)
                if saving <= 0:
                    break
                before = active.sum()
                active &= (x[:, j] > cut) == keep_right
                count = active.sum()
                if min(count, before - count) < minimum:
                    break
                rule.append((j, cut, keep_right))
                # Assign the local correction to the smaller side, so that
                # overlapping rare regions are visible in gate_weights().
                yield _Gate("region", (tuple(rule), bool(count > len(x) / 2)))


def _sparse_starts(z, cross, design, y, residual):
    """Separate the variable defining a boundary from the one changing slope."""
    d = z.shape[1] - 1
    scores = z * residual[:, None]
    # A dominant singular vector can mix two nearly equal directions.
    # Screen each slope's direction separately using only training errors.
    directions = scores.T @ z
    directions[:, d] = 0
    directions /= np.maximum(np.linalg.norm(directions, axis=1, keepdims=True), 1e-10)
    start = min(directions, key=lambda u: _loss(design, z, y, z @ u > 0))
    coef = _project(z, z, design, y, 3 * start)
    yield _Gate("projection", coef)
    # Refit sharp boundaries without their small nuisance coefficients.
    keep = np.abs(coef) > 0.08 * np.max(np.abs(coef[:d]))
    keep[d] = True
    if 2 <= keep.sum() < len(coef) and np.linalg.norm(coef) > 10:
        sparse = np.zeros_like(coef)
        sparse[keep] = _project(z, z[:, keep], design, y, coef[keep])
        yield _Gate("projection", sparse)

    # A change of sign on a pair can leave both marginal scores near zero.
    i, j = np.triu_indices(d, 1)
    positive = (cross[:, d + 1 :] > 0).astype(float)
    count = positive.sum(axis=0)
    gain = np.sum((positive.T @ scores) ** 2, axis=1)
    k = np.argmax(gain / np.maximum(count * (len(z) - count), 1))
    columns = [i[k], j[k], d, d + 1 + k]
    pair = np.zeros(cross.shape[1])
    pair[columns] = _project(z, cross[:, columns], design, y, np.array([0.0, 0.0, 0.0, 3.0]))
    yield _Gate("interaction", pair)


def _propose(x, z, design, y, residual, *, stage):
    seeds = list(regions(x, residual))
    # With a shared intercept and slopes, only one side of a split is needed.
    for seed in seeds[::2]:
        yield _Gate("axis", (seed.axis, float(seed.cut)))
    for expert in _learn_gates(x, residual, seeds):
        yield _Gate("tree", expert.gate)
    if x.size >= 120_000:
        return
    # Screen the additional shape searches on training loss before validation.
    energy = residual @ residual
    if seeds:
        best = 0.75 * energy
        region = None
        for gate in _regions(x, z, design, y, seeds[::2]):
            loss = _loss(design, z, y, gate.weight(x, z))
            if loss < best:
                best, region = loss, gate
        if region is not None:
            yield region
    if stage >= 2:
        return
    for kind in ("projection", "interaction"):
        if kind == "interaction" and not 1 < x.shape[1] <= 32:
            break
        features = z if kind == "projection" else _cross(z)
        moment = features.T @ (z * residual[:, None])
        moment[z.shape[1] - 1] = 0.0
        start = np.linalg.svd(moment, full_matrices=False)[0][:, 0] * 3
        dense = _Gate(kind, _project(z, features, design, y, start))
        yield dense
        if kind == "interaction" and x.shape[1] <= 16:
            # Avoid replacing a good dense fit with an underfit sparse gate
            # on the strength of an unusually favorable validation window.
            loss = _loss(design, z, y, dense.weight(x, z))
            bound = min(0.90 * energy, loss + 0.10 * energy)
            for gate in _sparse_starts(z, features, design, y, residual):
                if _loss(design, z, y, gate.weight(x, z)) < bound:
                    yield gate


def _best_cut(values, cut, gains, *, minimum):
    """Find a split supported by both the current fit and competing routes."""
    order = np.argsort(values, kind="stable")
    sorted_values = values[order]
    old = np.searchsorted(sorted_values, cut, side="right")
    if len(order) < 2 * minimum or old in (0, len(order)):
        return None
    prefix = np.cumsum(gains[order], axis=0)
    # Raising the threshold gives up the benefit of assigning rows to the right.
    saving = np.min(prefix[old - 1] - prefix[:-1], axis=1)
    saving[sorted_values[:-1] == sorted_values[1:]] = -np.inf
    saving[: minimum - 1] = -np.inf
    saving[len(order) - minimum :] = -np.inf
    k = int(saving.argmax())
    if saving[k] <= 0:
        return None
    lo, hi = sorted_values[k : k + 2]
    middle = 0.5 * lo + 0.5 * hi
    return saving[k], float(lo if middle >= hi else middle)


def _revisit(gates, x, z, y, beta):
    """Revisit old cuts with the complete rules and jointly refit after each move."""
    hard = [i for i, gate in enumerate(gates) if gate.kind in ("axis", "region")]
    if not hard:
        return gates, beta
    gates = gates.copy()
    p = np.column_stack([gate.weight(x, z) for gate in gates]).astype(float)
    for _ in range(4):
        coef = beta.reshape(len(gates) + 1, -1)
        target = y - z @ coef[0]
        effects = z @ coef[1:].T
        residual = target - (p * effects).sum(axis=1)
        # Profile the loss over alternative assignments of every hard gate.
        # A continuous correction may be retained at its current value or omitted.
        candidates = effects * p
        candidates[:, hard] = effects[:, hard]
        losses = (target[:, None] - _subsets(candidates)) ** 2
        routes = np.arange(losses.shape[1])
        sigma = np.median(np.abs(residual)) / 0.67449
        best = max(1e-9 * (residual @ residual), sigma**2 * np.log(len(y)))
        move = None
        for i in hard:
            enabled = (routes & (1 << i)) != 0
            profile = losses[:, ~enabled].min(axis=1) - losses[:, enabled].min(axis=1)
            f = effects[:, i]
            current = f * (2 * (residual + p[:, i] * f) - f)
            gains = np.column_stack([current, profile])
            terms, invert = gates[i].conditions()
            for k, (col, cut, right) in enumerate(terms):
                rows = _term_rows(terms, k, x)
                benefit = gains[rows] if right != invert else -gains[rows]
                candidate = _best_cut(x[rows, col], cut, benefit, minimum=max(32, 3 * x.shape[1]))
                if candidate is not None and candidate[0] > best:
                    best, threshold = candidate
                    updated = list(terms)
                    updated[k] = (col, threshold, right)
                    rule = (tuple(updated), invert) if gates[i].kind == "region" else (col, threshold)
                    move = i, _Gate(gates[i].kind, rule)
        if move is None:
            break
        i, replacement = move
        gates[i] = replacement
        p[:, i] = replacement.weight(x, z)
        beta = _ridge(np.column_stack([z, *(z * q[:, None] for q in p.T)]), y)
    return gates, beta


@dataclass
class _Step:
    gate: _Gate
    train_weight: np.ndarray
    valid_weight: np.ndarray
    beta: np.ndarray
    errors: np.ndarray
    mse: float


def _alternative(openings):
    """Skip nearly identical activations, including the opposite side of a cut."""
    p = openings[0].train_weight.astype(float, copy=False)
    for step in openings[1:]:
        q = step.train_weight
        if min(np.mean((p - q) ** 2), np.mean((p + q - 1) ** 2)) >= 0.05**2:
            return step
    return None


def _paired_gain(current, challenger):
    """Mean improvement and its estimated standard error on the same rows."""
    gain = current[-1].errors - challenger[-1].errors
    return gain.mean(), gain.std(ddof=1) / np.sqrt(len(gain))


def _continue_both(gain, uncertainty):
    # The first gate led at step one. Retain both paths on a reversal or a tie.
    return gain >= -uncertainty


def _grow(x, z, target, valid, zv, *, initial, errors, lookahead):
    """Explore at most two openings. Only growth rows may rank continuations."""

    def candidates(steps):
        if steps:
            a = np.column_stack([z, *(z * s.train_weight[:, None] for s in steps)])
            b = np.column_stack([zv, *(zv * s.valid_weight[:, None] for s in steps)])
            beta, loss = steps[-1].beta, steps[-1].mse
        else:
            a, b, beta = z, zv, initial
            loss = errors(zv @ initial).mean()
        residual = target - a @ beta
        for gate in _propose(x, z, a, target, residual, stage=len(steps)):
            p = gate.weight(x, z)
            q = gate.weight(valid, zv)
            coef = _ridge(np.column_stack([a, z * p[:, None]]), target)
            squared = errors(np.column_stack([b, zv * q[:, None]]) @ coef)
            mse = squared.mean()
            if mse < 0.995 * loss:
                yield _Step(gate, p, q, coef, squared, mse)

    def advance(steps):
        best = min(candidates(steps), key=lambda s: s.mse, default=None)
        if best is not None:
            steps.append(best)

    def finish(path):
        # A stopped path cannot try again without a new residual.
        for stage in (2, 3):
            if len(path) != stage:
                break
            advance(path)

    def summary(path):
        return {"gate": path[0].gate.kind, "rmse": [float(np.sqrt(s.mse)) for s in path]}

    openings = sorted(candidates([]), key=lambda s: s.mse)
    if not openings:
        return [[]], None
    steps = [openings[0]]
    other = _alternative(openings) if lookahead else None
    del openings
    advance(steps)
    if other is None:
        finish(steps)
        return [steps], None

    alternative = [other]
    advance(alternative)
    gain, se = _paired_gain(steps, alternative)
    switched = bool(gain > se)
    winner, runner = (alternative, steps) if switched else (steps, alternative)
    comparison = {"greedy": summary(steps), "alternative": summary(alternative), "switched": switched}
    finish(winner)
    reconsider = lookahead != "two_step" and len(runner) == 2 and _continue_both(gain, se)
    if not reconsider and lookahead != "blend":
        return [winner], comparison
    finish(runner)
    if reconsider:
        # Returning to the original leader requires one standard error of
        # evidence. A second attempt by the alternative needs a larger margin.
        gain, se = _paired_gain(winner, runner)
        if gain > (1 if switched else 2) * se:
            winner, runner = runner, winner
            comparison["switched"] = not switched
    comparison["continuation"] = {
        "initial_switch": switched,
        "greedy": summary(steps),
        "alternative": summary(alternative),
    }
    # Both finalists are fixed before seeing a calibration label. The first
    # is exactly the path that adaptive growth would have returned on its own.
    return ([winner, runner] if lookahead == "blend" else [winner]), comparison


def _rule_candidates(gates, x, z):
    """Try short rules for continuous gates with nearly binary regions."""
    order = None
    for gate in gates:
        if gate.kind not in ("axis", "region"):
            if order is None:
                order = np.argsort(x, axis=0, kind="stable")
                distinct = np.diff(np.take_along_axis(x, order, axis=0), axis=0) > 0
            mask = gate.weight(x, z) > 0.5
            if mask.mean() > 0.5:
                mask = ~mask
            # Excluding a member saves one error. Excluding a nonmember costs one.
            benefit = np.where(mask, -1.0, 1.0)
            active = np.ones(len(x), dtype=bool)
            terms = []
            for _ in range(3):
                saving, j, cut, right = _best_tail(x, order, distinct, benefit * active)
                if saving < 12:
                    break
                terms.append((j, cut, right))
                active &= (x[:, j] > cut) == right
            if terms and np.count_nonzero(mask != ~active) <= 0.12 * mask.sum():
                yield _Gate("region", (tuple(terms), True))
                continue
        yield _Gate(gate.kind, gate.rule)


def _robust_fit(design, y):
    """Limit leverage of large residuals from uncertain assignments."""
    beta = _ridge(design, y)
    for _ in range(3):
        error = np.abs(y - design @ beta)
        cutoff = 2.5 * max(1e-9, np.median(error) / 0.67449)
        weight = np.sqrt(cutoff / np.maximum(cutoff, error))
        beta = _ridge(design * weight[:, None], y * weight)
    return beta


def _supported_rule(original, curves):
    # An existing threshold can keep its old cut. For a continuous gate
    # the proposed cut is only an approximation to its training mask.
    # Do not turn it into a hard decision when width estimation abstains.
    return original.kind in ("axis", "region") or all(curve is not None for curve in curves)


def _noisy_fit(gates, x, z, y):
    """Try a joint fit using inferred probabilities of crossing each threshold."""
    if not gates or len(x) < 64 or x.size >= 120_000:
        return None
    rules = list(_rule_candidates(gates, x, z))
    if all(g.kind not in ("axis", "region") for g in rules):
        return None

    def design():
        return np.column_stack([z, *(z * g.weight(x, z, calibrated=True)[:, None] for g in rules)])

    hard = design()
    initial = _robust_fit(hard, y)
    error = y - hard @ initial
    sigma = max(1e-9, np.median(np.abs(error)) / 0.67449)
    evidence = {}
    total_gain = 0.0
    for i, gate in enumerate(rules):
        if gate.kind not in ("axis", "region"):
            continue
        effect = z @ initial.reshape(-1, z.shape[1])[i + 1]
        off = error + gate.weight(x, z) * effect
        odds = effect * (2 * off - effect) / (2 * sigma**2)
        conditions, invert = gate.conditions()
        curves = []
        gains = []
        for k, (j, cut, right) in enumerate(conditions):
            rows = _term_rows(conditions, k, x)
            fit = transition(x[rows, j], cut, odds[rows] if right != invert else -odds[rows])
            curves.append(None if fit is None else fit[0])
            gains.append(None if fit is None else fit[1])
        # A sharp term can still need a new cut when its neighbors are noisy.
        gain = sum(g for g in gains if g is not None)
        if gain >= 1 and _supported_rule(gates[i], curves):
            total_gain += gain
            gate.curves = tuple(curves)
            evidence[i] = {"gate": gate.kind, "log_gains": gains}
        else:
            rules[i] = gates[i]
    if total_gain < np.log(1000):
        return None
    return rules, _robust_fit(design(), y), evidence


def _joint(x, y, z, valid, labels, *, zv, growth_rows, lookahead=True, boundary_noise=False):
    """Discover on the current residual. Refit the entire basis after each addition."""
    offset = y.mean()
    scale = max(y.std(), 1e-8)
    normalized = (y - offset) / scale
    initial = _ridge(z, normalized)

    def errors(prediction):
        return (offset + scale * prediction - labels[:growth_rows]) ** 2

    paths, comparison = _grow(
        x, z, normalized, valid[:growth_rows], zv[:growth_rows], initial=initial, errors=errors, lookahead=lookahead
    )

    def select(steps):
        return _select_prefix(
            steps,
            x,
            z,
            valid,
            labels,
            normalized=normalized,
            zv=zv,
            growth_rows=growth_rows,
            boundary_noise=boundary_noise,
            offset=offset,
            scale=scale,
            initial=initial,
        )

    return [select(steps) for steps in paths], comparison


def _select_prefix(steps, x, z, valid, labels, *, normalized, zv, growth_rows, boundary_noise, offset, scale, initial):
    """Confirm and revise one fixed path independently of any competitor."""
    gates = [s.gate for s in steps]
    history = [{"gate": s.gate.kind, "growth_rmse": float(np.sqrt(s.mse))} for s in steps]
    check = np.column_stack([zv, *(zv * gate.weight(valid, zv)[:, None] for gate in gates)])
    path = []
    for coef in [initial, *(s.beta for s in steps)]:
        error = offset + scale * (check[:, : len(coef)] @ coef) - labels
        path.append((np.mean(error**2), coef))
    end = min(range(len(path)), key=lambda i: path[i][0])
    beta = path[end][1]
    gates = gates[:end]
    if end:
        # Revisit the selected structure using training rows only. Never
        # mutate a candidate shared by other prefixes.
        target = labels[growth_rows:]
        ungated = offset + scale * (zv[growth_rows:] @ path[0][1])

        def confirmed(prediction):
            delta = (target - ungated) ** 2 - (target - prediction[growth_rows:]) ** 2
            return delta.mean() > delta.std(ddof=1) / np.sqrt(len(delta))

        chosen = offset + scale * (check[:, : len(beta)] @ beta)
        if not confirmed(chosen):
            gates, beta = [], path[0][1]
        else:
            updated, fitted = _revisit(gates, x, z, normalized, beta)
            if fitted is not beta:
                matrix = np.column_stack([zv, *(zv * g.weight(valid, zv)[:, None] for g in updated)])
                revised = offset + scale * (matrix @ fitted)
                if np.mean((labels - revised) ** 2) < path[end][0] and confirmed(revised):
                    for i, gate in enumerate(updated):
                        if gate is not gates[i]:
                            history[i]["previous_cuts"] = [cut for _, cut, _ in gates[i].conditions()[0]]
                    gates, beta = updated, fitted
                    chosen = revised
            if boundary_noise:
                candidate = _noisy_fit(gates, x, z, normalized)
                if candidate is not None:
                    updated, fitted, info = candidate
                    soft = np.column_stack([zv, *(zv * g.weight(valid, zv, calibrated=True)[:, None] for g in updated)])
                    prediction = offset + scale * (soft @ fitted)
                    difference = np.abs(prediction - labels) - np.abs(chosen - labels)
                    if confirmed(prediction) and difference.mean() <= difference.std(ddof=1) / np.sqrt(len(labels)):
                        gates, beta = updated, fitted
                        for i, record in info.items():
                            history[i]["boundary_noise"] = record
    coefficients = scale * beta.reshape(len(gates) + 1, -1)
    coefficients[0, -1] += offset
    return gates, coefficients, history


def _stack(predictions, labels, *, gated_index=None, consensus=None):
    """Simplex least squares with an L2 penalty scaled by the best component MSE."""
    error = predictions - labels
    # Bound the influence of a surprise shared by most candidates. Give
    # small selection sets a higher floor so a few rows cannot disappear.
    if consensus is None:
        consensus = np.median(predictions, axis=0)
    surprise = np.abs(consensus - labels)
    cutoff = 2.5 * np.median(surprise) / 0.67449
    if cutoff > 0:
        influence = cutoff / np.maximum(surprise, cutoff)
        error *= np.sqrt(np.clip(influence, 30.0 / len(labels), 1.0))
    cov = error @ error.T / len(labels)
    diagonal = np.diag(cov)
    if not np.isfinite(cov).all():
        raise ValueError("Non-finite selection loss, check feature and target scales")
    # Near an exact fit the ridge term can round away next to a much
    # worse, duplicated candidate. Do not factor a rank-deficient matrix.
    if diagonal.min() <= 100 * np.finfo(float).eps * diagonal.max():
        best = diagonal == diagonal.min()
        return best / best.sum()
    penalty = 0.05 * diagonal.min()
    cov.flat[:: len(cov) + 1] += penalty
    if gated_index is not None:
        # The local path searched both gate shapes and prefixes on these
        # rows. Charge a second penalty for the extra selection step.
        cov[gated_index, gated_index] += penalty
    # Minimize w' C w - 2 sum(w) on the nonnegative orthant. Normalizing the
    # solution gives the minimizer of w' C w subject to sum(w) = 1.
    lower = np.linalg.cholesky(cov)
    weights, _ = nnls(lower.T, np.linalg.solve(lower, np.ones(len(cov))))
    return weights / weights.sum()


# Total leaf limits include up to four 24 x 5 gates. Linear coefficients are extra.
_TREES = {
    "linear_leaves": (512, 8, 0.1, 30, 1.0, 1.0),
    "subsampled": (512, 16, 0.15, 2, 0.7, 0.8),
    "random_splits": (512, 24, 0.12, 5, 1.0, 1.0),
    "deep": (2048, 48, 0.25, 5, 0.9, 1.0),
}


def _forest(x, y, name, config):
    limit, leaves, rate, minimum, bag, feature = config
    params = {
        "objective": "regression",
        "num_threads": 1,
        "num_leaves": leaves,
        "learning_rate": rate,
        "min_data_in_leaf": minimum,
        "seed": 917,
        "verbosity": -1,
        "force_col_wise": True,
        "lambda_l2": 0.1,
        "feature_fraction": feature,
        "bagging_fraction": bag,
        "bagging_freq": 1,
        "linear_tree": name == "linear_leaves",
        "linear_lambda": 3.0,
        "extra_trees": name == "random_splits",
    }
    return train(params, Dataset(x, label=y), num_boost_round=limit // leaves)


def _prefix(model, limit, leaves, valid, labels):
    rounds = [n // leaves for n in (128, 256, 512, 1024, 2048) if n <= limit]

    def mse(n):
        p = model.predict(valid, num_iteration=n, num_threads=1)
        return np.mean((p - labels) ** 2)

    return Booster(model_str=model.model_to_string(num_iteration=min(rounds, key=mse)))


def _shared_forests(x, y, valid, labels):
    """Share fitted prefixes and selection predictions within one fit only."""

    @cache
    def get(name, config, *, truncate=True):
        model = _forest(x, y, name, config)
        if not truncate:
            return model, None
        model = _prefix(model, *config[:2], valid, labels)
        return model, pred(model, valid)

    return get


def _blend(x, y, valid, labels, choices, *, gated, shared=None):
    """Reassign shared tree capacity, reserving 480 leaves for the gates."""
    if shared is None:
        shared = _shared_forests(x, y, valid, labels)
    trees = {}
    for name, config in _TREES.items():
        trees[name], choices[name] = shared(name, config)

    def score(candidates, consensus=None):
        values = np.stack(list(candidates.values()))
        gated_index = list(candidates).index("joint") if gated else None
        weights = _stack(values, labels, gated_index=gated_index, consensus=consensus)
        mse = np.mean((weights @ values - labels) ** 2)
        return mse, dict(zip(candidates, weights.tolist(), strict=True))

    best, weights = score(choices)
    limit, leaves, *params = _TREES["deep"]
    if trees["deep"].current_iteration() == limit // leaves and weights["deep"] > 0.5:
        # When the biggest forest hits its cap and dominates, trade smaller
        # forests for longer prefixes, weakest first. Always keep the joint fit.
        longer, _ = shared("deep", (3584, leaves, *params), truncate=False)
        small = sorted((k for k in trees if k != "deep"), key=weights.get)
        candidates = choices.copy()
        for k, cap in zip(small, (2560, 3072, 3584), strict=True):
            del candidates[k]
            n = cap // leaves
            candidates["deep"] = longer.predict(valid, num_iteration=n, num_threads=1)
            loss, alternative = score(candidates)
            if loss < best:
                best, weights = loss, alternative
                trees["deep"] = Booster(model_str=longer.model_to_string(num_iteration=n))
    elif trees["deep"].current_iteration() <= 1024 // leaves and weights.get("joint", 0) <= 0.5:
        # An early stop leaves room for another short path. Hold the original
        # consensus fixed so a discarded proposal cannot change row weights.
        config = (512, 32, 0.25, 2, 1.0, 1.0)
        extra, prediction = shared("extra", config)
        consensus = np.median(np.stack(list(choices.values())), axis=0)
        loss, alternative = score({**choices, "extra": prediction}, consensus)
        if loss < best and alternative["extra"] > 0:
            weights = alternative
            trees["extra"] = extra
    return {k: tree for k, tree in trees.items() if weights.get(k, 0) > 0}, weights


def _shallow(x, y):
    for extra in (False, True):
        for leaves in (2, 4, 8):
            params = {
                "objective": "regression",
                "num_threads": 1,
                "num_leaves": leaves,
                "learning_rate": 0.1,
                "extra_trees": extra,
                "min_data_in_leaf": 8,
                "seed": 917,
                "verbosity": -1,
            }
            name = ("random" if extra else "ordinary") + str(leaves)
            yield name, train(params, Dataset(x, label=y), num_boost_round=16)


@dataclass
class ExpertRegressor:
    """Shared trees and jointly fitted residual experts for numeric regression."""

    center: np.ndarray
    scale: np.ndarray
    coefficients: np.ndarray
    gates: list[_Gate]
    trees: dict[str, Booster]
    history: list[dict]
    weights: dict[str, float]
    evolution: list[dict] = field(default_factory=list, init=False)
    selection: dict = field(default_factory=dict, init=False)

    def _features(self, x):
        x = np.asarray(x, dtype=float)
        if x.ndim != 2 or x.shape[1] != len(self.center) or not np.isfinite(x).all():
            raise ValueError("Expected finite features in training column order")
        return x

    def gate_weights(self, x, *, calibrated=True):
        """Return overlapping activations. Use calibrated=False for the original gates."""
        x = self._features(x)
        if not len(x) or not self.gates:
            return np.empty((len(x), len(self.gates)))
        z = _design(x, self.center, self.scale)
        return np.column_stack([gate.weight(x, z, calibrated=calibrated) for gate in self.gates])

    def contributions(self, x, *, calibrated=True):
        """Return the shared prediction and each correction, optionally before gate calibration."""
        x = self._features(x)
        z = _design(x, self.center, self.scale)
        result = np.empty((len(x), len(self.gates) + 1))
        if not len(x):
            return result
        result[:, 0] = project(z, self.coefficients[0])
        for name, model in self.trees.items():
            result[:, 0] += self.weights[name] * pred(model, x)
        for i, gate in enumerate(self.gates, 1):
            if gate.kind == "agreement":
                result[:, i] = gate.agreement(x)[1]
            else:
                result[:, i] = gate.weight(x, z, calibrated=calibrated) * project(z, self.coefficients[i])
        return result

    def predict(self, x, *, calibrated=True):
        """Predict the conditional mean. Set calibrated=False to isolate the effect of gate calibration."""
        return self.contributions(x, calibrated=calibrated).sum(axis=1)

    def fit_switching(self, x, y):
        """Fit residual scales on new labeled rows disjoint from training and both selection sets.

        Supply a single chronological sequence to enable filtering. Reserve
        another independent set of rows for evaluating the distributions.
        """
        from ._switching import SwitchingRegressor  # noqa: PLC0415

        return SwitchingRegressor(self, x, y)

    def adaptive_stream(self):
        """Start online discovery with a bounded window of labeled features and residuals."""
        from ._adaptive import AdaptiveStream  # noqa: PLC0415

        return AdaptiveStream(self)

    def monitor(self):
        """Start an independent ExpertMonitor for a stream with feedback."""
        from ._monitor import ExpertMonitor  # noqa: PLC0415

        return ExpertMonitor(self)

    def save_model(self, filename):
        """Write the fitted coefficients, gates and LightGBM models to JSON."""
        Path(filename).write_text(json.dumps(self._record(), allow_nan=False), encoding="utf-8")

    def _record(self):
        version = 2 if any(g.curves or g.strength for g in self.gates) else 1
        if any(g.kind == "agreement" for g in self.gates):
            version = 3
        return {
            "format": f"residual-experts-v{version}",
            "center": self.center.tolist(),
            "scale": self.scale.tolist(),
            "coefficients": self.coefficients.tolist(),
            "gates": [gate.record() for gate in self.gates],
            "trees": {k: b.model_to_string() for k, b in self.trees.items()},
            "history": self.history,
            "evolution": self.evolution,
            "selection": self.selection,
            "weights": self.weights,
        }

    @classmethod
    def load_model(cls, filename):
        """Read a trusted model saved with save_model."""
        return cls._restore(json.loads(Path(filename).read_text(encoding="utf-8")))

    @classmethod
    def _restore(cls, obj):
        if obj.get("format") not in ("residual-experts-v1", "residual-experts-v2", "residual-experts-v3"):
            raise ValueError("Unsupported residual expert format")
        if obj["format"] != "residual-experts-v3" and any(g["kind"] == "agreement" for g in obj["gates"]):
            raise ValueError("Agreement gates require residual-experts-v3")
        model = cls(
            np.asarray(obj["center"]),
            np.asarray(obj["scale"]),
            np.asarray(obj["coefficients"]),
            [_Gate.restore(gate) for gate in obj["gates"]],
            {name: Booster(model_str=text) for name, text in obj["trees"].items()},
            obj["history"],
            obj["weights"],
        )
        model.evolution = obj.get("evolution", [])
        model.selection = obj.get("selection", {})
        return model


def _calibrate(model, x, y, valid, labels, *, z, zv, split, coefficients, joint):
    """Compare each adjustment with alternatives that omit other experts."""
    hard = [g.kind in ("axis", "region") for g in model.gates]
    p = model.gate_weights(valid)
    effects = zv @ coefficients[1:].T
    contributions = p * effects
    if any(hard):
        residual = y - z @ coefficients[0]
        for gate, effect in zip(model.gates, coefficients[1:], strict=True):
            residual -= gate.weight(x, z, calibrated=True) * (z @ effect)
        sigma = max(np.median(np.abs(residual)) / 0.67449, 1e-9)
    if not all(hard):
        error = labels - model.predict(valid)
    for i, gate in enumerate(model.gates):
        others = np.delete(contributions, i, axis=1)
        if hard[i]:
            # Compare the joint fit with this expert switched off vs on.
            off = labels - joint + contributions[:, i]
            gain = _credit(off, off - effects[:, i], others)
            learned = gate.curves
            gate.fit_boundaries(x, valid, gain, sigma)
            if learned:
                gate.curves = tuple(a or b for a, b in zip(learned, gate.curves, strict=True))
        else:
            delta = _bend(p[:, i]) * (zv @ model.coefficients[i + 1])
            gate.strength = _strength(delta, error, split, others=model.weights["joint"] * others)


def _rows(x, y, minimum, columns=None):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if (
        x.ndim != 2
        or not x.shape[1]
        or len(x) < minimum
        or y.shape != (len(x),)
        or (columns is not None and x.shape[1] != columns)
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError(f"Expected at least {minimum} finite numeric rows and matching 1D targets")
    return x, y


def _compare_blends(current, challenger, split):
    """Score calibrated predictions on the two selection partitions."""

    def scores(error):
        return {
            "rmse": float(np.sqrt(np.mean(error**2))),
            "calibration_rmse": float(np.sqrt(np.mean(error[split:] ** 2))),
            "calibration_mae": float(np.mean(np.abs(error[split:]))),
        }

    a, b = scores(current), scores(challenger)
    gain = np.abs(current) - np.abs(challenger)
    se = gain.std(ddof=1) / np.sqrt(len(gain))
    # Ignore tiny differences and improvements driven by one large miss.
    # Calibration rows do not participate in the preceding gate search.
    replace = (
        b["rmse"] < 0.99 * a["rmse"]
        and gain.mean() > se
        and b["calibration_rmse"] < a["calibration_rmse"]
        and b["calibration_mae"] < a["calibration_mae"]
    )
    return {
        "incumbent": a,
        "challenger": b,
        "mae_gain": float(gain.mean()),
        "mae_se": float(se),
        "replaced": bool(replace),
    }


@dataclass
class _Training:
    x: np.ndarray
    y: np.ndarray
    valid: np.ndarray
    labels: np.ndarray
    split: int
    center: np.ndarray
    scale: np.ndarray

    @property
    def validation(self):
        return self.valid[: self.split], self.labels[: self.split]

    @property
    def calibration(self):
        return self.valid[self.split :], self.labels[self.split :]


def _prepare(x, y, validation, calibration):
    if not all(isinstance(pair, (tuple, list)) and len(pair) == 2 for pair in (validation, calibration)):
        raise ValueError("Expected validation and calibration (features, targets) pairs")
    for a, b, c in ((x, validation[0], calibration[0]), (y, validation[1], calibration[1])):
        if np.shares_memory(a, b) or np.shares_memory(b, c) or np.shares_memory(a, c):
            raise ValueError("Training, validation and calibration must be disjoint")
    x, y = _rows(x, y, 16)
    first, first_y = _rows(*validation, 4, x.shape[1])
    last, last_y = _rows(*calibration, 4, x.shape[1])
    valid, labels = np.vstack([first, last]), np.concatenate([first_y, last_y])
    center, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale < 1e-8] = 1.0
    return _Training(x, y, valid, labels, len(first), center, scale)


def _fallback(data):
    x, y, valid = data.x, data.y, data.valid
    center, scale = data.center, data.scale
    if np.ptp(y) == 0:
        constant = np.zeros((1, x.shape[1] + 1))
        constant[0, -1] = y[0]
        return ExpertRegressor(center, scale, constant, [], {}, [], {"constant": 1.0})
    if len(valid) < 10 * (len(_TREES) + 2):
        trees = dict(_shallow(x, y))
        return ExpertRegressor(
            center, scale, np.zeros((1, x.shape[1] + 1)), [], trees, [], dict.fromkeys(trees, 1.0 / len(trees))
        )
    return None


def _fit_experts(x, y, *, validation, calibration, local=True, lookahead=True, boundary_noise=False):
    """Fit the initial ensemble. Private switches reproduce earlier research controls."""
    if not isinstance(boundary_noise, (bool, np.bool_)):
        raise ValueError("boundary_noise must be True or False")
    if not isinstance(lookahead, (bool, np.bool_)) and not (
        isinstance(lookahead, str) and lookahead in ("two_step", "blend")
    ):
        raise ValueError('lookahead must be True, False, "two_step" or "blend"')
    data = _prepare(x, y, validation, calibration)
    fallback = _fallback(data)
    if fallback is not None:
        return fallback
    forests = _shared_forests(data.x, data.y, data.valid, data.labels)
    return _initial(data, forests, local=local, lookahead=lookahead, boundary_noise=boundary_noise)


def _initial(data, forests, *, local=True, lookahead=True, boundary_noise=True):
    x, y, valid, labels = data.x, data.y, data.valid, data.labels
    center, scale = data.center, data.scale
    z = _design(x, center, scale)
    zv = _design(valid, center, scale)
    shared = linear(x, y)
    base = shared.coef.copy()
    base[:-1] *= scale / shared.scale
    split = data.split

    def assemble(gates, coefficients, history):
        choices = {"ridge": zv @ base}
        if local:
            joint = zv @ coefficients[0]
            for gate, effect in zip(gates, coefficients[1:], strict=True):
                joint += gate.weight(valid, zv, calibrated=True) * (zv @ effect)
            choices["joint"] = joint
        trees, weights = _blend(x, y, valid, labels, choices, gated=bool(gates), shared=forests)
        unblended = coefficients
        coefficients = unblended * weights.get("joint", 0)
        coefficients[0] += weights["ridge"] * base
        if weights.get("joint", 0) == 0:
            gates, coefficients = [], coefficients[:1]
        for i, entry in enumerate(history):
            entry["retained"] = i < len(gates)
        model = ExpertRegressor(center, scale, coefficients, gates, trees, history, weights)
        if gates:
            _calibrate(
                model, x, y, valid, labels, z=z, zv=zv, split=split, coefficients=unblended, joint=choices["joint"]
            )
        return model

    if not local:
        return assemble([], np.zeros_like(base)[None, :], [])
    candidates, comparison = _joint(
        x, y, z, valid, labels, zv=zv, growth_rows=split, lookahead=lookahead, boundary_noise=boundary_noise
    )
    model = assemble(*candidates[0])
    if len(candidates) == 2:
        other = assemble(*candidates[1])
        decision = _compare_blends(model.predict(valid) - labels, other.predict(valid) - labels, split)
        decision["growth_switched"] = comparison["switched"]
        comparison["blend"] = decision
        if decision["replaced"]:
            model = other
            comparison["switched"] = not comparison["switched"]
    if comparison is not None:
        model.history[0]["lookahead"] = comparison
    return model


def _dense_fit(x, y, *, validation, calibration):
    model = _fit_experts(x, y, validation=validation, calibration=calibration, boundary_noise=True)
    return _evolve(model, x, y, validation, calibration)


def _evolve(model, x, y, validation, calibration):
    if "joint" in model.weights:
        _residual_specialist(model, x, y, validation, calibration)
    else:
        reason = "constant" if "constant" in model.weights else "insufficient_rows"
        model.evolution.append({"action": "stop", "reason": reason, "count": 0})
    return model


def _iterative_fit(x, y, *, validation, calibration):
    """Reproduce the single-path estimator before tree-first discovery."""
    from ._sparse import _finish  # noqa: PLC0415

    model = _dense_fit(x, y, validation=validation, calibration=calibration)
    _finish(model, x, y, validation, calibration)
    return model


def fit_experts(x, y, *, validation, calibration):
    """Fit a numeric regressor with automatic expert discovery and selection.

    Pass two disjoint (features, targets) pairs in addition to the training
    rows. Validation guides discovery. Both pairs determine the blend and
    fit local corrections to its errors. Keep test rows separate.
    For time series, use consecutive partitions in chronological order.

    The tree-first path discovers individual slope changes in shared
    LightGBM residuals, then trains new trees on the remaining target.
    It competes with joint discovery. A final expert can correct nonlinear
    errors that recur in both sets. Inspect selection for the decision
    and evolution, history and contributions for the retained model.
    """
    from ._agreement import _correct  # noqa: PLC0415
    from ._tree_first import _automatic  # noqa: PLC0415

    data = _prepare(x, y, validation, calibration)
    return _correct(data, _automatic(data))
