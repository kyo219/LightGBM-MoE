"""Training-only evidence for ambiguous transitions in local regressions."""

import numpy as np
from scipy.special import expit, logsumexp, ndtr


def transition(values, cut, log_odds):
    """Approximate a noisy threshold by averaging over location and width.

    log_odds is the log likelihood ratio for applying the right-hand
    prediction instead of the left. A row that cannot distinguish the
    predictions has zero log odds and contributes the same to every fit.
    """
    order = np.argsort(values)
    pos = np.searchsorted(values[order], cut, side="right")
    ids = order[max(0, pos - 48) : pos + 48]
    x = values[ids]
    # Ties, sparse categories and empty intervals give little information
    # about the shape of a transition. Keep the original calibration there.
    if len(x) < 48:
        return None
    q = 0.01 + 0.98 * expit(log_odds[ids])
    if min(q.sum(), len(q) - q.sum()) < 10:
        return None
    # Fit in local spacing units so the grid is independent of input units.
    spacing = (x[-1] - x[0]) / len(x)
    if not np.isfinite(spacing) or spacing <= 0:
        return None
    center = (x - cut) / spacing
    if not np.isfinite(center).all() or np.any(np.diff(center) <= 0):
        return None
    mids = (center[1:] + center[:-1]) * 0.5
    widths = np.array([0, 0.5, 1, 2, 4, 8, 16])
    delta = center[None, :] - mids[:, None]
    sharp = delta > 0
    soft = ndtr(delta[:, None, :] / widths[None, 1:, None])
    activation = np.concatenate([sharp[:, None, :], soft], axis=1)
    # Marginalize the latent side. Compare to random routing locally.
    # The caller aggregates gains over sharp cuts across the rule.
    score = np.log((1 - q) + (2 * q - 1) * activation).sum(axis=2)
    gain = score.max() - score[:, 0].max()
    if score.max() + len(x) * np.log(2) < 18 or score.max(axis=0).argmax() == len(widths) - 1:
        return None
    return _curve(center, mids, widths, score, gain, cut=cut, spacing=spacing)


def _curve(center, mids, widths, score, gain, *, cut, spacing):
    # Uniform mass per unit of cut location, equal prior mass per width.
    log_mass = score + np.log(np.diff(center))[:, None]
    mass = np.exp(log_mass - logsumexp(log_mass))
    mean = mass.sum(axis=1) @ mids
    variance = mass.sum(axis=0) @ widths**2 + mass.sum(axis=1) @ (mids - mean) ** 2
    location, width = cut + spacing * mean, spacing * np.sqrt(variance)
    grid = np.linspace(-4, 4, 33)
    knots = location + width * grid
    if not np.isfinite(knots).all() or not np.all(np.diff(knots) > 0):
        return None
    cdf = ndtr(grid)
    cdf[0], cdf[-1] = 0, 1
    return (knots.tolist(), cdf.tolist()), float(gain)
