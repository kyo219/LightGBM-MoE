"""Conditional one-step errors for a single growing mixture.

The lag is always computed relative to each expert's *unadjusted* prediction.
This makes the emission conditional on observed data alone, so that the
ordinary finite-state forward and backward recursions still apply.
"""

from dataclasses import replace

import numpy as np

from ._growing_chain import Gate, Model, cells, maximize
from ._growing_scores import _gain, _groups, _neighbors, _split
from ._switching import _log_density


def _standard_errors(model, x, y):
    error, sigma = y[:, None] - model.means(x), model.sigma(x)
    z = error / sigma
    lag = np.zeros_like(z)
    lag[1:] = np.clip(z[:-1], -4, 4)
    # A cold row or a gap in a detected lag column has no usable history.
    usable = np.isfinite(x[:, -1])
    usable[0] = False
    lag[~usable] = 0
    return z, lag, usable, np.log(sigma)


def _lag_fit(gate, x, data, *, seed=None, law=None, learn_gate=False):
    """Fit state-specific residual regressions with the tree functions fixed."""
    z, lag, usable, log_sigma = data
    index = cells(gate.cuts, x)

    def update(gamma):
        w = gamma * usable[:, None]
        # Shrink toward zero slope and unit innovation variance.
        slope = np.clip((w * z * lag).sum(0) / ((w * lag**2).sum(0) + 10), -1, 1)
        ratio = np.sqrt(((w * (z - lag * slope) ** 2).sum(0) + 10) / (w.sum(0) + 10))
        return np.column_stack([slope, ratio])

    if seed is not None:
        law = update(seed)
    if law is None:
        law = np.tile([0.0, 1.0], (gate.table.shape[1], 1))
    movement = []
    for _ in range(8):
        error = z - lag * law[:, 0]
        scale = np.where(usable[:, None], law[:, 1], 1.0)
        gamma, flow = gate.infer(gate.table[index], _log_density(error, scale) - log_sigma, smooth=True)
        if learn_gate:
            gate = maximize(gate.cuts, index, gamma, flow)
        if seed is not None:
            movement.append(float(abs(gamma - seed).sum() / (2 * len(x))))
        seed = gamma
        law = update(gamma)
    return gate, law, gamma, movement


def _lag_losses(model, x, y):
    errors, scales = model.errors(x, y)
    gate = model.gate
    prior, _, lp = gate.infer(gate.probabilities(x), _log_density(errors, scales))
    return (errors * prior).sum(1) ** 2, lp


def _innovations(model, validation, calibration, history):
    """Calibrate one lag of standardized error per expert before replay."""
    v, t = validation
    c, target = calibration
    if min(len(t), len(target)) < 40:
        return None
    _, trial, _, movement = _lag_fit(model.gate, v, _standard_errors(model, v, t))
    before, lp0 = _lag_losses(model, c, target)
    after, lp1 = _lag_losses(replace(model, innovation=trial), c, target)
    gain = _gain(lp1 - lp0)
    reduction = _gain(before - after)
    keep = gain > model.size * np.log1p(len(target)) and reduction > 0
    history.append(
        {"action": "innovation", "gain": gain, "reduction": reduction, "accepted": bool(keep), "movement": movement}
    )
    return trial if keep else None


def _clone_lag(model, gate, law):
    """Preserve the unconditioned trees while separating the residual dynamics."""
    return Model(
        model.trees * 2,
        np.repeat(model.scales, 2),
        gate,
        None if model.trend is None else np.repeat(model.trend, 2, axis=1),
        model.noise * 2,
        law,
    )


def _lag_split(model, law, x, y, *, validation, calibration, history):
    """Identical means and marginal variances may conceal distinct dynamics."""
    if model.size != 1 or len(y) < 100 or min(len(validation[1]), len(calibration[1])) < 40:
        return None
    data = _standard_errors(model, x, y)
    z, lag = np.clip(data[0][:, 0], -4, 4), data[1][:, 0]
    slope = (lag @ z) / (lag @ lag + 10)
    score = lag * (z - slope * lag)
    score -= score.mean()
    local = _neighbors(score[:, None])[:, 0]
    product = score * local
    strength = product.sum() / np.sqrt(product @ product + 1e-12)
    if strength < np.sqrt(2 * np.log(len(y))):
        return None
    # Pool the lag score within a neighbourhood, normalized by information.
    energy = lag**2
    side = _groups((score + local) / (1 + energy + _neighbors(energy[:, None])[:, 0]), np.ones_like(z))
    if side is None:
        return None
    seed = _split(np.ones((len(y), 1)), 0, side)
    gate = Gate((), seed.mean(0, keepdims=True), 0.85)
    gate, init, gamma, movement = _lag_fit(gate, x, data, seed=seed, learn_gate=True)
    v, t = validation
    gate, candidate, _, _ = _lag_fit(gate, v, _standard_errors(model, v, t), law=init, learn_gate=True)
    old = replace(model, innovation=law)
    trial = _clone_lag(model, gate, candidate)
    before, lp0 = _lag_losses(old, *calibration)
    after, lp1 = _lag_losses(trial, *calibration)
    gain = _gain(lp1 - lp0)
    reduction = _gain(before - after)
    # Two slopes and scales, one initial probability, one copy rate.
    keep = gain > (3 if law is None else 2) * np.log1p(len(before)) and reduction > 0
    history.append(
        {
            "action": "split",
            "seed": "innovation",
            "parent": 0,
            "partner": None,
            "rounds": 0,
            "movement": [],
            "innovation_movement": movement,
            "moved": float(abs(gamma - seed).sum() / (2 * len(y))),
            "reassigned": float((gamma.argmax(1) != seed.argmax(1)).mean()),
            "mass": gamma.sum(0).tolist(),
            "gain": gain,
            "reduction": reduction,
            "accepted": bool(keep),
        }
    )
    return (gate, candidate) if keep else None
