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


def _interaction(x, residual):
    """Propose one persistent slope reversal hidden in an input pair.

    For lag h, the product for pair (i, j) factors into the two axis
    products z[t,i] z[t-h,i] and z[t,j] z[t-h,j]. A weighted Gram matrix
    therefore suffices. Storage is O(n p + p²), with a fixed width cap.
    """
    n, p = x.shape
    if not 2 <= p <= 32 or n < 160:
        return None
    mid = n // 2
    signs = np.where(x > np.median(x[:mid], axis=0), 1.0, -1.0)
    score = np.zeros((p, p))
    for h in range(1, 9):
        pair = signs[h:mid] * signs[: mid - h]
        cross = residual[h:mid] * residual[: mid - h]
        score += pair.T @ (pair * (cross - cross.mean())[:, None])
    i, j = np.unravel_index(np.triu(score, 1).argmax(), score.shape)
    if i == j:
        return None

    # A persistent level error alone should not count. The residuals
    # must agree when the product keeps its sign and oppose each other
    # when it changes, on both the discovery and the confirmation half.
    direction = signs[:, i] * signs[:, j]
    for block in (slice(None, mid), slice(mid, None)):
        e, f = residual[block], direction[block]
        # A static product left underfit by the trunk is not a regime.
        e = e - (e @ f / len(e)) * f
        for group in (1, -1):
            evidence = np.zeros(len(e) - 8)
            for h in range(1, 9):
                same = f[8:] * f[8 - h : len(e) - h] == group
                evidence += e[8:] * e[8 - h : len(e) - h] * group * same
            if evidence.sum() <= np.sqrt(2 * np.log(n) * (evidence @ evidence + 1e-12)):
                return None
    signal = (residual * direction)[:, None]
    signal -= signal.mean()
    return _groups((signal + _neighbors(signal))[:, 0], np.ones(n))


def _paired_cut(x, residual):
    """Propose a joint split when marginal residual scores cancel across groups."""
    n, p = x.shape
    if not 2 <= p <= 32 or n < 160:
        return None
    thresholds = np.median(x, axis=0)
    signs = np.where(x > thresholds, 1.0, -1.0)
    z = np.clip((x - x.mean(0)) / np.maximum(x.std(0), 1e-10), -3, 3)
    r = np.clip(residual / max(np.sqrt(np.mean(residual**2)), 1e-12), -4, 4)
    scores = np.column_stack([r, r**2, r[:, None] * z])
    scores -= scores.mean(0)
    # Screen by signal-to-noise, but rank slopes by the size of the
    # standardized slope change. Dividing by the variability of r*z
    # also penalizes the true slope variable when |r| grows with |z|.
    norm = np.maximum(np.linalg.norm(scores, axis=0), 1e-10)
    scale = norm.copy()
    scale[2:] = norm[0] * np.maximum(z.std(0), 1e-10)
    # A pair of median cuts supplies four cells. Look for a reversal in
    # level, scale or slope across the two diagonals of the table.
    minimum = np.sqrt(2 * np.log(n * p * (p - 1) * scores.shape[1]))
    best = 0.0
    pair = None
    for i in range(p - 1):
        cross = np.abs(signs[:, i + 1 :].T @ (scores * signs[:, i, None]))
        cross = np.where(cross > minimum * norm, cross / scale, 0.0)
        j, k = np.unravel_index(cross.argmax(), cross.shape)
        if cross[j, k] > best:
            best = cross[j, k]
            pair = i, i + 1 + int(j), k
    if pair is None:
        return None
    i, j, k = pair
    # Conditional on the other axis, the interaction becomes a single
    # change point. Refine both thresholds using only the training scores.
    for axis, other in ((i, j), (j, i), (i, j)):
        order = np.argsort(x[:, axis], kind="stable")
        values = x[order, axis]
        signal = scores[order, k] * signs[order, other]
        total = np.cumsum(signal)
        legal = values[:-1] < values[1:]
        strength = np.abs(2 * total[:-1] - total[-1])
        at = np.where(legal, strength, -1).argmax()
        thresholds[axis] = 0.5 * values[at] + 0.5 * values[at + 1]
        signs[:, axis] = np.where(x[:, axis] > thresholds[axis], 1.0, -1.0)
    index = (signs[:, i] > 0).astype(int) + 2 * (signs[:, j] > 0)
    if np.bincount(index, minlength=4).min() < 40:
        return None
    return ((i, float(thresholds[i])), (j, float(thresholds[j]))), signs[:, i] != signs[:, j]
