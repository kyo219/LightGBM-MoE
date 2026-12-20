"""Reconsider local effects after blending, keeping the shared predictor fixed."""

from dataclasses import dataclass
from functools import cache

import numpy as np

from .local_growth import regions


@dataclass
class _Move:
    action: str
    index: int | None = None
    rule: tuple | None = None


@dataclass
class _Fit:
    fixed: tuple
    free: tuple
    cross: np.ndarray
    pooled: np.ndarray
    train: np.ndarray | None = None
    beta: np.ndarray | None = None
    move: _Move | None = None
    gains: dict | None = None
    score: float = 0.0


@dataclass
class _Rows:
    x: np.ndarray
    z: np.ndarray
    initial: np.ndarray
    effects: dict

    def target(self, fixed):
        # Undo every dropped or released contribution. No coefficient
        # estimated during the loop enters the next regression target.
        return self.initial + sum(term for i, term in self.effects.items() if i not in fixed)


def _gain(before, after):
    """Require both losses to improve even without their single largest saving."""
    squared = before**2 - after**2
    absolute = np.abs(before) - np.abs(after)
    if squared.sum() > max(0, squared.max()) and absolute.sum() > max(0, absolute.max()):
        return float(squared.mean())
    return 0.0


def _moves(x, split, current, seen):
    width = x.shape[1] + 1
    room = (len(current.free) + 1) * width <= min(split, len(x) - split)
    for i in current.fixed:
        yield _Move("drop", i)
        if room:
            yield _Move("refit", i)
    for i in current.free:
        yield _Move("drop", i)
    if not room and not current.free:
        return
    for seed in regions(x[:split], current.pooled[:split]):
        mask = seed.weight(x)
        if mask[split:].sum() < width or np.packbits(mask).tobytes() in seen:
            continue
        rule = (int(seed.axis), float(seed.cut), bool(seed.right))
        if room:
            yield _Move("add", rule=rule)
            for i in current.fixed:
                yield _Move("replace", i, rule)
        for i in current.free:
            yield _Move("replace", i, rule)


def _residual_specialist(model, x, y, validation, calibration):
    """Resume discovery on the current prediction and jointly fit all released slopes."""
    # The public fit in residual invokes this stage after initializing the model.
    from .residual import _design, _Gate, _ridge  # noqa: PLC0415

    split = len(validation[0])
    minimum = max(32, 3 * len(model.center))
    if split < 2 * minimum or len(calibration[0]) <= len(model.center):
        model.evolution.append({"action": "stop", "reason": "insufficient_rows", "count": len(model.gates)})
        return

    # Stable ids refer to history, including any rejected early steps.
    original = tuple(i for i, h in enumerate(model.history) if h["retained"])
    gates = dict(zip(original, model.gates, strict=True))
    slopes = dict(zip(original, model.coefficients[1:], strict=True))

    def data(features, labels):
        features = np.asarray(features, dtype=float)
        z = _design(features, model.center, model.scale)
        parts = model.contributions(features)
        errors = np.asarray(labels, dtype=float) - parts.sum(axis=1)
        return _Rows(features, z, errors, dict(zip(original, parts.T[1:], strict=True)))

    @cache
    def training():
        return data(x, y)

    rows = data(np.vstack([validation[0], calibration[0]]), np.concatenate([validation[1], calibration[1]]))
    current = _Fit(original, (), rows.initial, rows.initial)
    weights = {i: gate.weight(rows.x, rows.z, calibrated=True) for i, gate in gates.items()}
    seen = {np.packbits(w).tobytes() for w in weights.values() if w.dtype == bool}

    def evaluate(move, best_score):
        fixed = tuple(i for i in current.fixed if i != move.index)
        free = tuple(i for i in current.free if i != move.index)
        if move.action == "refit":
            free += (move.index,)
        masks = [weights[i] for i in free]
        if move.rule is not None:
            gate = _Gate("region", ((move.rule,), False))
            masks.append(gate.weight(rows.x, rows.z))
            free += (len(model.history),)

        residual = rows.target(fixed)
        cross = residual
        if free:
            design = np.column_stack([rows.z * w[:, None] for w in masks])
            a, b = design[:split], design[split:]
            # Compare like with like across rounds. Each side grades slopes
            # estimated on the opposite side, including the incumbent slopes.
            cross = residual - np.concatenate([a @ _ridge(b, residual[split:]), b @ _ridge(a, residual[:split])])
        left = _gain(current.cross[:split], cross[:split])
        right = _gain(current.cross[split:], cross[split:])
        score = left * split + right * (len(rows.x) - split)
        if not left or not right or score <= best_score:
            return None

        pooled = residual
        beta = np.empty((0, rows.z.shape[1]))
        if free:
            beta = _ridge(design, residual)
            pooled = residual - design @ beta
            beta = beta.reshape(len(free), -1)
        selection_gain = float(np.mean(current.pooled**2 - pooled**2))
        if selection_gain <= 0:
            return None

        # Training rows can veto a move, never rank the candidates.
        train = training()
        error = train.target(fixed)
        for i, coef in zip(free, beta, strict=True):
            if i in gates:
                mask = gates[i].weight(train.x, train.z, calibrated=True)
            else:
                mask = gate.weight(train.x, train.z)
                if mask.sum() < minimum:
                    return None
            error = error - mask * (train.z @ coef)
        previous = train.initial if current.train is None else current.train
        train_gain = float(np.mean(previous**2 - error**2))
        if train_gain <= 0:
            return None
        gains = {
            "validation_mse_gain": left,
            "calibration_mse_gain": right,
            "pooled_mse_gain": selection_gain,
            "training_mse_gain": train_gain,
        }
        return _Fit(fixed, free, cross, pooled, error, beta, move, gains, score)

    while True:
        best = None
        for move in _moves(rows.x, split, current, seen):
            candidate = evaluate(move, 0 if best is None else best.score)
            if candidate is not None:
                best = candidate
        if best is None:
            break
        current = best
        move = best.move
        count = len(best.fixed) + len(best.free)
        event = {"action": move.action, "refitted": list(best.free), "count": count, **best.gains}
        if move.index is not None and move.action != "refit":
            event["removed"] = move.index
            model.history[move.index]["retained"] = False
        if move.rule is not None:
            new = len(model.history)
            event["added"] = new
            gates[new] = _Gate("region", ((move.rule,), False))
            weights[new] = gates[new].weight(rows.x, rows.z)
            # Finite termination: a mask can enter only once, a fixed gate
            # can be released only once, and every drop reduces the count.
            seen.add(np.packbits(weights[new]).tobytes())
            model.history.append(
                {"gate": "region", "rule": list(move.rule), "retained": True, "residual_fit": best.gains}
            )
        model.evolution.append(event)
        slopes.update(zip(best.free, best.beta, strict=True))

    ids = sorted(current.fixed + current.free)
    model.gates = [gates[i] for i in ids]
    model.coefficients = np.vstack([model.coefficients[0], *(slopes[i] for i in ids)])
    model.evolution.append({"action": "stop", "reason": "no_improving_move", "count": len(ids)})
