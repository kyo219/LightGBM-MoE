"""Combine forecast distributions on consecutive confirmation blocks."""

import numpy as np
from scipy.optimize import minimize

from ._regime_model import _Portfolio
from ._switching import _rms


def _stack(errors, density, block, reference):
    """Fit simplex weights with each time block contributing comparable risk."""
    # A highly volatile episode should not determine the weights for the
    # whole sequence. Normalize each block by the median candidate MSE.
    energy = np.stack([np.mean(errors[g] ** 2, axis=0) for g in block])
    typical = np.median(energy, axis=1)
    floor = max(np.median(typical) * 0.01, np.finfo(float).tiny)
    # Also include unscaled risk, to retain sensitivity to large misses.
    scale = np.maximum(typical, floor)
    weights = np.concatenate(
        [
            np.full(len(g), (0.7 / v + 0.3 / scale.mean()) / (len(block) * len(g)))
            for v, g in zip(scale, block, strict=True)
        ]
    )
    gram = errors.T @ (weights[:, None] * errors)
    likelihood = np.exp(np.clip(density - density.max(axis=1, keepdims=True), -24, 0))
    n, k = errors.shape

    # Estimate the uncertainty of each branch relative to the average
    # of the shared predictors using contiguous rather than iid rows.
    base = errors @ reference
    disagreement = np.stack([np.mean((errors[g] - base[g, None]) ** 2, axis=0) for g in block]) / scale[:, None]
    evidence = energy / scale[:, None] - np.array([np.mean(base[g] ** 2) for g in block])[:, None] / scale[:, None]
    uncertainty = np.minimum(disagreement.mean(0), evidence.std(0) / np.sqrt(len(block)))

    def objective(w):
        mse_grad = gram @ w
        p = np.maximum(likelihood @ w, 1e-15)
        value = w @ mse_grad - 0.06 * np.log(p).mean()
        grad = 2 * mse_grad - (0.06 / n) * (1 / p) @ likelihood
        return value + uncertainty @ w, grad + uncertainty

    initial = np.full(k, 1 / k)
    result = minimize(
        objective,
        initial,
        method="SLSQP",
        jac=True,
        constraints={"type": "eq", "fun": lambda w: w.sum() - 1, "jac": np.ones_like},
        bounds=[(0, 1)] * k,
        options={"ftol": 1e-9},
    )
    if not result.success or not np.isfinite(result.x).all():
        return np.eye(k)[np.argmin(energy.mean(0))]
    mixture = np.maximum(result.x, 0)
    return mixture / mixture.sum()


def select(branches, x, y, history, mode):
    distributions = [m.distribution(x, y)[0] for m in branches]
    errors = np.column_stack([d.mean - y for d in distributions])
    logp = np.column_stack([d.logpdf(y) for d in distributions])
    scale = _rms(errors[:, 0])
    density = np.logaddexp(logp + np.log(scale), np.log(1e-5))
    groups = np.array_split(np.arange(len(y)), min(8, len(y) // 24))
    reference = np.array([b.source in {"previous", "additive", "direct", "randomized"} for b in branches], dtype=float)
    if not reference.any():
        reference[0] = 1
    reference /= reference.sum()
    # A lag can duplicate a simpler regression. Drop the extra degrees
    # of freedom if the two predict similarly and the gain is uncertain.
    keep = np.ones(len(branches), dtype=bool)
    for i, branch in enumerate(branches):
        simpler = {"arx": "single", "arx_markov": "markov"}.get(branch.source)
        if simpler is None:
            continue
        for j, b in enumerate(branches):
            if b.source != simpler or b.count != branch.count:
                continue
            rms = _rms(errors[:, j])
            if _rms(errors[:, i] - errors[:, j]) < 0.2 * rms:
                gain = (errors[:, j] ** 2 - errors[:, i] ** 2) / rms**2 + 0.06 * (density[:, i] - density[:, j])
                means = np.array([gain[g].mean() for g in groups])
                keep[i] = means.mean() > means.std() / np.sqrt(len(groups))
    w = np.zeros(len(branches))
    w[keep] = _stack(errors[:, keep] / scale, density[:, keep], groups, reference[keep])
    # Keep a single interpretable model if the mixture does not change
    # the predictions appreciably or if one candidate already dominates.
    best = int(w.argmax())
    forecast = errors @ w
    change = _rms(forecast - errors[:, best])
    if w[best] >= 0.88 or change < 0.06 * _rms(forecast):
        w = np.eye(len(w))[best]
    else:
        # Ignore tiny weights, cap memory and re-normalize.
        w[w < 0.025] = 0
        w[np.argsort(-w)[5:]] = 0
        w /= w.sum()

    for j, branch in enumerate(branches):
        history.append(
            {
                "mode": mode,
                "action": "select",
                "source": branch.source,
                "count": branch.count,
                "accepted": j == best,
                "weight": float(w[j]),
                "rmse": float(_rms(errors[:, j])),
                "nll": float(-logp[:, j].mean()),
            }
        )
    kept = np.flatnonzero(w)
    if len(kept) == 1:
        return branches[best]
    return _Portfolio(tuple(branches[i] for i in kept), w[kept], mode == "ordered", float(_rms(errors @ w)))
