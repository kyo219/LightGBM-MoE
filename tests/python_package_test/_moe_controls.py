"""Restricted fits used only in comparisons against individual additive stages."""

from lightgbm_moe._additive import (
    _evolve,
    _fallback,
    _initial,
    _prepare,
    _shared_forests,
)
from lightgbm_moe._sparse import _finish


def _fit_experts(
    x, y, *, validation, calibration, local=True, lookahead=True, boundary_noise=False
):
    """Fit the initial ensemble. Use the specified restrictions for this control."""
    data = _prepare(x, y, validation, calibration)
    fallback = _fallback(data)
    if fallback is not None:
        return fallback
    forests = _shared_forests(data.x, data.y, data.valid, data.labels)
    return _initial(
        data, forests, local=local, lookahead=lookahead, boundary_noise=boundary_noise
    )


def _dense_fit(x, y, *, validation, calibration):
    model = _fit_experts(
        x, y, validation=validation, calibration=calibration, boundary_noise=True
    )
    return _evolve(model, x, y, validation, calibration)


def _iterative_fit(x, y, *, validation, calibration):
    """Reproduce the single-path estimator before tree-first discovery."""
    model = _dense_fit(x, y, validation=validation, calibration=calibration)
    _finish(model, x, y, validation, calibration)
    return model
