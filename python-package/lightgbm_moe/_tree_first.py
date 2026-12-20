"""Discover local slopes on tree residuals and give the remaining signal back to trees."""

import numpy as np

from ._sparse import _discover, _finish, _merge, _transfer
from .residual import (
    ExpertRegressor,
    _blend,
    _design,
    _evolve,
    _fallback,
    _initial,
    _ridge,
    _shared_forests,
)


def _start(data, forests):
    """Start with shared LightGBM models alone."""
    trees, weights = _blend(data.x, data.y, data.valid, data.labels, {}, gated=False, shared=forests)
    coef = np.zeros((1, len(data.center) + 1))
    return ExpertRegressor(data.center, data.scale, coef, [], trees, [], weights)


def _specialize(data, model):
    """Learn from actual tree errors, without fitting a global linear path first."""
    x = np.vstack([data.x, data.valid])
    z = _design(x, data.center, data.scale)
    target = np.concatenate([data.y, data.labels])
    error = target - model.predict(x)
    sizes = {"start": len(data.x), "split": data.split}
    fit = _discover(model, x, z, error, **sizes)
    _merge(model, x, z, fit.error, **sizes)


def _refit(data, pilot):
    """Estimate the local signal on training targets, then fit fresh shared trees."""
    if not pilot.gates:
        return pilot
    x, y = data.x, data.y
    z = _design(x, data.center, data.scale)
    weights = pilot.gate_weights(x)
    # Keep only the slopes supported by residual discovery. Global terms
    # control for common trends in this solve but never enter the prediction.
    columns = [np.flatnonzero(row) for row in pilot.coefficients[1:]]
    basis = [z[:, ids] * w[:, None] for ids, w in zip(columns, weights.T, strict=True)]
    design = np.column_stack([z, *basis])
    local = _ridge(design, y - y.mean())[z.shape[1] :]
    coef = np.zeros_like(pilot.coefficients)
    offset = 0
    for row, ids in zip(coef[1:], columns, strict=True):
        row[ids] = local[offset : offset + len(ids)]
        offset += len(ids)

    model = ExpertRegressor(data.center, data.scale, coef, pilot.gates, {}, pilot.history, {})
    # The old trees have already absorbed part of this signal. They cannot
    # be reused with a different target, even when their configuration matches.
    remaining = y - model.predict(x)
    labels = data.labels - model.predict(data.valid)
    model.trees, model.weights = _blend(x, remaining, data.valid, labels, {}, gated=False)
    active = [i for i, step in enumerate(pilot.history) if step["retained"]]
    model.evolution = [
        *pilot.evolution,
        {"action": "backfit", "refitted": active, "count": len(active)},
        {"action": "stop", "reason": "backfit_complete", "count": len(active)},
    ]
    return model


def _choose(data, joint, candidate):
    """Require tree-first discovery to beat the joint path on both sets."""
    decision = {"path": "joint", "joint_count": len(joint.gates), "tree_first_count": len(candidate.gates)}
    winner = joint
    if not candidate.gates:
        decision["reason"] = "no_local_slope"
    else:
        before = data.labels - joint.predict(data.valid)
        after = data.labels - candidate.predict(data.valid)
        approved = True
        for name, part in (("validation", slice(None, data.split)), ("calibration", slice(data.split, None))):
            a, b = before[part], after[part]
            decision[name + "_mse_gain"] = float(np.mean(a**2 - b**2))
            decision[name + "_mae_gain"] = float(np.mean(np.abs(a) - np.abs(b)))
            if not _transfer(a, b):
                approved = False
        if approved:
            winner = candidate
            decision.update(path="tree_first", reason="both_improved")
        else:
            decision["reason"] = "insufficient_gain"
    winner.selection = decision
    return winner


def _automatic(data):
    fallback = _fallback(data)
    if fallback is not None:
        fallback = _evolve(fallback, data.x, data.y, data.validation, data.calibration)
        fallback.selection = {"path": "fallback", "reason": fallback.evolution[-1]["reason"]}
        return fallback
    # Cache the original-target forests across both paths, only within this fit.
    forests = _shared_forests(data.x, data.y, data.valid, data.labels)
    pilot = None
    if data.split >= 2 * max(32, 3 * len(data.center)) and len(data.labels) - data.split > len(data.center):
        pilot = _start(data, forests)
        _specialize(data, pilot)
    joint = _initial(data, forests)
    _evolve(joint, data.x, data.y, data.validation, data.calibration)
    _finish(joint, data.x, data.y, data.validation, data.calibration)
    if pilot is None:
        joint.selection = {"path": "joint", "reason": "insufficient_rows"}
        return joint
    return _choose(data, joint, _refit(data, pilot))
