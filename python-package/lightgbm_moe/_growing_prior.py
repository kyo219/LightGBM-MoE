"""Open a shared mean with one intercept contrast per predictable volatility state."""

from dataclasses import replace

import numpy as np

from ._growing_memory import has_history
from ._growing_scores import _gain
from ._switching import _log_density


def shifted(model, shift):
    """Keep any level offset and store the new intercepts in the existing affine leaf."""
    if shift is None:
        return model
    trend = np.zeros((model.width + 1, model.size)) if model.trend is None else model.trend.copy()
    trend[0] += shift
    return replace(model, trend=trend)


def _fit(model, x, y):
    gate = model.gate
    q = gate.probabilities(x)
    residual = y - model.means(x)[:, 0]
    sigma = model.sigma(x)
    eye = np.eye(model.size)
    center = eye - q[0]
    shift = np.zeros(model.size)
    # Charge ten pseudo-redraws. Long runs provide fewer independent contrasts.
    ridge = 10 / (1 - gate.stay)
    variance = np.mean(residual**2)
    for _ in range(4):
        logp = _log_density(residual[:, None] - shift, sigma)
        prior, _, _ = gate.infer(q, logp)
        gamma, _ = gate.infer(q, logp, smooth=True)
        # Freeze both probability sets for one step. The issued forecast moves
        # by (prior - q) @ beta. The EM term protects low-variance components.
        design = prior - q
        weight = gamma * variance / sigma**2
        gram = design.T @ design + center.T @ (weight.sum(0)[:, None] * center)
        rhs = design.T @ residual + center.T @ (weight.T @ residual)
        shift = center @ np.linalg.solve(gram + ridge * eye, rhs)
    return shift


def prior_shift(model, validation, calibration, *, history):
    """Calibrate a contrast only when the retained mean is still the shared root."""
    gate = model.gate
    if (
        model.size < 2
        or not gate.temporal
        or gate.cuts
        or model.innovation is not None
        or model.response is not None
        or min(len(validation[1]), len(calibration[1])) < 40
        or not has_history(validation[0])
        or any(length != history[0]["trees"] for length in model.lengths())
        or (model.trend is not None and np.any(model.trend != model.trend[:, :1]))
    ):
        return None
    # A fixed redraw distribution lets the affine intercepts preserve the
    # independent prediction exactly. Refitting the shared root leaves q intact.
    shift = _fit(model, *validation)
    x, y = calibration
    q, sigma = gate.probabilities(x), model.sigma(x)
    old = y - model.means(x)[:, 0]
    errors = old[:, None] - shift
    _, _, lp0 = gate.infer(q, _log_density(old[:, None], sigma))
    p, _, lp1 = gate.infer(q, _log_density(errors, sigma))
    new = (p * errors).sum(1)
    gain, reduction = _gain(lp1 - lp0), _gain(old**2 - new**2)
    # A common intercept error should not be evidence for a state contrast.
    centered = _gain((old - old.mean()) ** 2 - (new - new.mean()) ** 2)
    keep = gain > 0.5 * (model.size - 1) * np.log1p(len(y)) and min(reduction, centered) > 0
    history.append(
        {
            "action": "prior_shift",
            "gain": gain,
            "reduction": reduction,
            "centered": centered,
            "accepted": bool(keep),
        }
    )
    return shift if keep else None
