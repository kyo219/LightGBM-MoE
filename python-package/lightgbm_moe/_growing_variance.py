"""Within-state Gaussian variance trees. A leaf estimates E[(y - mu_k(x))**2 | x,k]."""

from dataclasses import dataclass

import numpy as np

from ._growing_memory import has_history, original


@dataclass(frozen=True)
class VarianceTree:
    """A rule splits an existing leaf, allocating the next index to its right child."""

    rules: tuple
    levels: np.ndarray

    def leaves(self, x):
        leaf = np.zeros(len(x), dtype=int)
        for right, (left, j, cut) in enumerate(self.rules, 1):
            leaf[(leaf == left) & (x[:, j] > cut)] = right
        return leaf

    def values(self, x):
        return self.levels[self.leaves(x)]

    def record(self):
        return {"rules": self.rules, "levels": self.levels.tolist()}

    @classmethod
    def restore(cls, data, width):
        rules = tuple((i, j, v) for i, j, v in data["rules"])
        levels = np.asarray(data["levels"], dtype=float)
        if (
            not 1 <= len(rules) <= 3
            or any(
                type(i) is not int or not 0 <= i <= k or type(j) is not int or not 0 <= j < width or not np.isfinite(v)
                for k, (i, j, v) in enumerate(rules)
            )
            or levels.shape != (len(rules) + 1,)
            or not np.isfinite(levels).all()
            or (levels <= 0).any()
        ):
            raise ValueError("Invalid conditional noise tree")
        return cls(rules, levels)


def conditional(x, scales, noise):
    if not noise:
        return scales
    result = np.broadcast_to(scales, (len(x), len(scales))).copy()
    for k, tree in enumerate(noise):
        if tree is not None:
            result[:, k] = tree.values(x)
    return result


def precision(weights, sigma):
    """Normalize each inverse-variance column to preserve its state mass and ridge units."""
    if sigma.ndim == 1:
        return weights
    w = weights / sigma**2
    return w * (weights.sum(0) / np.maximum(w.sum(0), 1e-30))


def estimate(errors, gamma, floor, leaves, prior=None):
    """Weighted RMS with weak pooling. On validation, shrink to training estimates."""
    mass = gamma.sum(0)
    base = (gamma * errors**2).sum(0)
    if prior is not None:
        base = base + 10 * prior[0] ** 2
        mass = mass + 10
    scales = np.sqrt(np.maximum(base / np.maximum(mass, 1e-10), floor**2))
    noise = []
    for k, item in enumerate(leaves):
        if item is None:
            noise.append(None)
            continue
        rules, index = item
        count = len(rules) + 1
        w = gamma[:, k]
        n = np.bincount(index, weights=w, minlength=count)
        ss = np.bincount(index, weights=w * errors[:, k] ** 2, minlength=count)
        anchor = scales[k] if prior is None else prior[1][k].levels
        strength = 2 if prior is None else 10
        levels = np.sqrt(np.maximum((ss + strength * anchor**2) / (n + strength), floor**2))
        noise.append(VarianceTree(rules, levels))
    return scales, tuple(noise)


def partitions(x, noise):
    return tuple(None if tree is None else (tree.rules, tree.leaves(x)) for tree in noise)


def _split(x, w, sq, floor):
    """Maximize the reduction in profiled Gaussian NLL, charging for the split search."""
    mass = w.sum()
    if mass < 80:
        return None
    # Bound the influence of an isolated shock on structure only. The leaf
    # update below uses the unmodified squared errors.
    sq = np.minimum(sq, 25 * np.average(sq, weights=w))
    total = np.dot(w, sq)
    if total <= mass * floor**2:
        return None
    best = 2 * np.log(len(x) * x.shape[1])
    rule = None
    for j, column in enumerate(x.T):
        order = np.argsort(column, kind="stable")
        a = w[order].cumsum()
        b = mass - a
        valid = (a >= 40) & (b >= 40) & (column[order] < np.roll(column[order], -1))
        if not valid.any():
            continue
        s = (w[order] * sq[order]).cumsum()
        left = np.maximum(s / np.maximum(a, 1e-10), floor**2)
        right = np.maximum((total - s) / np.maximum(b, 1e-10), floor**2)
        gain = 0.5 * (mass * np.log(total / mass) - a * np.log(left) - b * np.log(right))
        i = np.argmax(np.where(valid, gain, -np.inf))
        if gain[i] > best:
            best = gain[i]
            rule = (j, float(column[order[i]] * 0.5 + column[order[i + 1]] * 0.5))
    return rule


def grow(x, errors, gamma, floor):
    """Separate depth-two partitions, built only from training observations."""
    if has_history(x):
        x = x[:, : original(x.shape[1])]
    result = []
    for error, w in zip(errors.T, gamma.T, strict=True):
        leaf = np.zeros(len(x), dtype=int)
        rules = []
        for _ in range(2):
            for i in range(len(rules) + 1):
                rows = leaf == i
                rule = _split(x[rows], w[rows], error[rows] ** 2, floor)
                if rule is None:
                    continue
                j, cut = rule
                rules.append((i, j, cut))
                leaf[rows & (x[:, j] > cut)] = len(rules)
            if not rules:
                break
        result.append((tuple(rules), leaf) if rules else None)
    return tuple(result) if any(result) else ()
