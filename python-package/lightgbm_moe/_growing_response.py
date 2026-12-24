"""Fit a local level and response to changes against the forecast actually issued."""

from dataclasses import replace

import numpy as np

from ._growing_innovation import _lag_losses
from ._growing_memory import has_history, lag_column, original
from ._growing_scores import _gain
from ._switching import _log_density


def _columns(x, y):
    """Only use response lags supplied as ordinary columns of the design."""
    if has_history(x):
        x = x[:, : original(x.shape[1])]
    out = []
    for lag in range(1, 4):
        j = lag_column(x, y, lag)
        if j is None or j in out:
            break
        out.append(j)
    return tuple(out)


def _fit(model, cols, x, y, *, shared=False):
    """Fit up to three coefficients per state on predictions outside the tree fit.

    Freeze the causal priors and smoothed responsibilities within each step,
    then refresh both using the new emissions. The optional tied fit is for
    a research control only. It is never compared or selected during training.
    """
    base = model.means(x)
    sigma = np.broadcast_to(model.sigma(x), base.shape)
    ar = model.innovation
    gate = model.gate
    q = gate.probabilities(x)
    levels = x[:, cols]
    d, k = len(cols), model.size
    z = np.empty((len(x), k, d))
    z[:, :, 0] = levels[:, :1] - base
    z[:, :, 1:] = -np.diff(levels, axis=1)[:, None, :]
    beta = np.zeros((k, d))
    for n in range(4):
        error = y[:, None] - base - np.einsum("nkd,kd->nk", z, beta)
        jac = z.copy()
        scale = sigma
        if ar is not None:
            # The previous offset changes with beta except when clipped.
            use = np.isfinite(x[1:, -1, None])
            u = error[:-1] / sigma[:-1]
            ratio = ar[:, 0] * use * sigma[1:]
            error[1:] -= ratio * np.clip(u, -4, 4)
            jac[1:] -= (ratio / sigma[:-1] * (abs(u) < 4))[:, :, None] * z[:-1]
            scale = sigma.copy()
            scale[1:] *= np.where(use, ar[:, 1], 1.0)
        if n == 0:
            norm = np.maximum(np.sqrt(np.mean(jac**2, axis=(0, 1))), 1e-8)
        jac /= norm
        emissions = _log_density(error, scale)
        prior, _, _ = gate.infer(q, emissions)
        gamma, _ = gate.infer(q, emissions, smooth=True)
        # D' D couples states through the one-step loss. The diagonal
        # blocks add the responsibility-weighted risk of each expert.
        design = (prior[:, :, None] * jac).reshape(len(x), k * d)
        gram = design.T @ design + 10 * np.eye(k * d)
        rhs = design.T @ (error * prior).sum(1) - 10 * (beta * norm).ravel()
        for j in range(k):
            block = slice(j * d, (j + 1) * d)
            w = jac[:, j].T * gamma[:, j]
            gram[block, block] += w @ jac[:, j]
            rhs[block] += w @ error[:, j]
        if shared:
            repeat = np.tile(np.eye(d), (k, 1))
            step = repeat @ np.linalg.solve(repeat.T @ gram @ repeat, repeat.T @ rhs)
        else:
            step = np.linalg.solve(gram, rhs)
        beta = np.clip(beta + step.reshape(k, d) / norm, -1, 1)
    return cols, beta


def response(model, x, y, validation, calibration, *, history):
    """Require evidence in both issued squared error and predictive density."""
    if min(len(y), len(validation[1]), len(calibration[1])) < 40:
        return None
    cols = _columns(x, y)
    if not cols:
        return None
    law = _fit(model, cols, *validation)
    old, lp0 = _lag_losses(model, *calibration)
    new, lp1 = _lag_losses(replace(model, response=law), *calibration)
    gain, reduction = _gain(lp1 - lp0), _gain(old - new)
    keep = gain > 0.5 * len(cols) * model.size * np.log1p(len(old)) and reduction > 0
    history.append(
        {"action": "response", "columns": list(cols), "gain": gain, "reduction": reduction, "accepted": bool(keep)}
    )
    return law if keep else None
