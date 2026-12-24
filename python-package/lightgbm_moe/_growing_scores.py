"""Score clustering and gain checks shared by structural and residual proposals."""

import numpy as np


def _groups(values, weights):
    """Separate the two strongest clusters of a one-dimensional residual score."""
    order = np.argsort(values, kind="stable")
    v, w = values[order], weights[order]
    total = w.cumsum()
    tail = total[-1] - total
    legal = (total >= 40) & (tail >= 40) & (v < np.roll(v, -1))
    if not legal.any():
        return None
    moment = (w * (v - np.average(v, weights=w))).cumsum()
    i = np.argmax(np.where(legal, moment**2 / np.maximum(total * tail, 1e-10), -1))
    return values > v[i]


def _neighbors(z):
    prefix = np.vstack([np.zeros_like(z[:1]), z.cumsum(0)])
    i = np.arange(len(z))
    return prefix[np.minimum(i + 9, len(z))] - prefix[np.maximum(i - 8, 0)] - z


def _split(gamma, j, side):
    child = gamma[:, j] * np.where(side, 0.97, 0.03)
    result = np.column_stack([gamma, child])
    result[:, j] -= child
    return result


def _gain(delta):
    # Avoid admitting a split based on a single outlying observation.
    return float(delta.sum() - max(0.0, delta.max(), 1.5 * np.sqrt(len(delta)) * delta.std()))
