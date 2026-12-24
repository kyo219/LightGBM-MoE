"""Frozen one-step comparison from 6d359bb8 for the automatic-fit experiments."""

import numpy as np
from lightgbm_moe.residual import _design, _fit_experts, _Gate, _ridge, regions


def _residual_specialist(model, x, y, validation, calibration):
    """Propose a local correction to the actual blended prediction."""
    valid, labels = validation
    check, targets = calibration
    minimum = max(32, 3 * model.center.size)
    if (
        len(valid) < 2 * minimum
        or len(check) <= model.center.size
        or len(model.gates) >= 4
    ):
        return
    valid, check = np.asarray(valid, dtype=float), np.asarray(check, dtype=float)
    left = np.asarray(labels, dtype=float) - model.predict(valid)
    right = np.asarray(targets, dtype=float) - model.predict(check)
    a = _design(valid, model.center, model.scale)
    b = _design(check, model.center, model.scale)

    def improvement(residual, correction):
        gain = correction * (2 * residual - correction)
        if gain.mean() <= gain.std(ddof=1) / np.sqrt(len(gain)):
            return None
        if np.abs(residual - correction).sum() >= np.abs(residual).sum():
            return None
        return float(gain.mean())

    # Only validation proposes boundaries. For a fixed region, exchange the
    # roles of the two sets so neither grades the slopes it just fitted.
    candidates = []
    for seed in regions(valid, left):
        v, c = seed.weight(valid), seed.weight(check)
        if c.sum() < b.shape[1]:
            continue
        fit_v, fit_c = _ridge(a[v], left[v]), _ridge(b[c], right[c])
        gain_v = improvement(left, v * (a @ fit_c))
        gain_c = improvement(right, c * (b @ fit_v))
        if gain_v is None or gain_c is None:
            continue
        beta = _ridge(np.vstack([a[v], b[c]]), np.concatenate([left[v], right[c]]))
        candidates.append(
            (gain_v * len(left) + gain_c * len(right), seed, beta, gain_v, gain_c)
        )

    if not candidates:
        return
    # A shift common to both selection sets need not transfer to training.
    # The in-sample check is a veto, never an estimate of future performance.
    x = np.asarray(x, dtype=float)
    residual = np.asarray(y, dtype=float) - model.predict(x)
    z = _design(x, model.center, model.scale)
    for _, seed, beta, gain_v, gain_c in sorted(candidates, key=lambda item: -item[0]):
        active = seed.weight(x)
        if active.sum() < minimum:
            continue
        correction = z[active] @ beta
        saving = correction @ (2 * residual[active] - correction)
        if saving <= 0:
            continue
        term = (int(seed.axis), float(seed.cut), bool(seed.right))
        model.gates.append(_Gate("region", ((term,), False)))
        model.coefficients = np.vstack([model.coefficients, beta])
        model.history.append(
            {
                "gate": "region",
                "retained": True,
                "residual_fit": {
                    "validation_mse_gain": gain_v,
                    "calibration_mse_gain": gain_c,
                    "training_mse_gain": float(saving / len(x)),
                },
            }
        )
        return


def previous_fit(x, y, *, validation, calibration):
    model = _fit_experts(
        x, y, validation=validation, calibration=calibration, boundary_noise=True
    )
    if "joint" in model.weights:
        _residual_specialist(model, x, y, validation, calibration)
    return model
