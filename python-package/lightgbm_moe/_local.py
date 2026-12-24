"""Shared tree fitting and local linear proposals for the additive candidate."""

from dataclasses import dataclass

import numpy as np

from .basic import Booster, Dataset
from .engine import train


def trees(x, y, n, leaves=8, rate=0.15, *, weight=None, average=False):
    p = {
        "objective": "regression",
        "num_threads": 1,
        "num_leaves": leaves,
        "learning_rate": rate,
        "min_data_in_leaf": 8,
        "seed": 917,
        "verbosity": -1,
        "boost_from_average": average,
        "force_col_wise": True,
        "lambda_l2": 0.1,
    }
    return train(p, Dataset(x, label=y, weight=weight), num_boost_round=n)


def pred(model, x):
    return model.predict(x, num_threads=1)


def coefficient(x, r, z, n, leaves):
    # Approximate the minimizer of sum (r-z*f(x))^2 + 0.02*f(x)^2.
    w = z * z + 0.02
    return trees(x, r * z / w, n, leaves, 0.30, weight=w)


@dataclass
class Linear:
    axis: int
    cut: float
    right: bool
    center: np.ndarray
    scale: np.ndarray
    coef: np.ndarray

    def weight(self, x):
        if self.axis < 0:
            return np.ones(len(x))
        return (x[:, self.axis] > self.cut) == self.right

    def predict(self, x):
        return self.weight(x) * self.effect(x)

    def effect(self, x):
        return ((x - self.center) / self.scale) @ self.coef[:-1] + self.coef[-1]


@dataclass
class GatedLinear(Linear):
    """The threshold identifies the seed. Only the learned gate routes predictions."""

    gate: Booster

    def weight(self, x):
        return np.clip(pred(self.gate, x), 0.0, 1.0)


def _ridge(design, target):
    penalty = np.eye(design.shape[1]) * 5
    penalty[-1, -1] = 0.0
    return np.linalg.solve(design.T @ design + penalty, design.T @ target)


def linear(x, r, axis=-1, cut=0.0, right=True):
    mask = np.ones(len(x), dtype=bool) if axis < 0 else (x[:, axis] > cut) == right
    sub = x[mask]
    center = sub.mean(axis=0)
    scale = sub.std(axis=0)
    scale[scale < 1e-9] = 1
    design = np.column_stack([(sub - center) / scale, np.ones(len(sub))])
    beta = _ridge(design, r[mask])
    return Linear(axis, cut, right, center, scale, beta)


def regions(x, r):
    """Rank cut points by change in residual-feature covariance, not by residual size."""
    n, d = x.shape
    minimum = max(32, 3 * d)
    if n < 2 * minimum:
        return
    z = np.clip((x - x.mean(axis=0)) / np.maximum(x.std(axis=0), 1e-9), -4, 4)
    score = z * r[:, None]
    score -= score.mean(axis=0)
    candidates = []
    for j in range(d):
        order = np.argsort(x[:, j], kind="stable")
        values = x[order, j]
        cuts = np.flatnonzero(np.diff(values) > 0) + 1
        cuts = cuts[(cuts >= minimum) & (cuts <= n - minimum)]
        if not len(cuts):
            continue
        cumulative = np.cumsum(score[order], axis=0)[cuts - 1]
        cumulative[:, j] = 0.0
        gains = np.sum(cumulative**2, axis=1) * n / (cuts * (n - cuts))
        best = int(np.argmax(gains))
        i = cuts[best]
        cut = 0.5 * values[i - 1] + 0.5 * values[i]
        if cut >= values[i]:
            cut = values[i - 1]
        candidates.append((gains[best], j, cut))
    for _, j, cut in sorted(candidates, reverse=True)[:2]:
        for side in (True, False):
            yield linear(x, r, j, cut, side)


def _learn_gates(x, r, seeds):
    """Alternate a gate and a ridge update once, using only training residuals."""
    # For each axis, start with the side where a linear effect helps most per row.
    best = {}
    for seed in seeds:
        mask = seed.weight(x)
        effect = seed.effect(x)
        gain = np.mean((effect * (2 * r - effect))[mask])
        if gain > 0 and (seed.axis not in best or gain > best[seed.axis][0]):
            best[seed.axis] = gain, seed, effect
    for _, seed, effect in best.values():
        rms = np.sqrt(np.mean(effect**2))
        if rms < 1e-12:
            continue
        # Fit r ~ gate(x) * effect(x), then refit the effect at fixed gate.
        gate = coefficient(x, r / rms, effect / rms, 24, 5)
        p = np.clip(pred(gate, x), 0.0, 1.0)
        if np.count_nonzero(p > 0.5) < max(32, 3 * x.shape[1]):
            continue
        center = np.average(x, axis=0, weights=p**2)
        scale = np.sqrt(np.average((x - center) ** 2, axis=0, weights=p**2))
        scale[scale < 1e-9] = 1
        beta = _gated_ridge(x, r, p, center, scale)
        yield GatedLinear(seed.axis, seed.cut, seed.right, center, scale, beta, gate)


def _gated_ridge(x, r, weights, center, scale):
    design = np.column_stack([(x - center) / scale, np.ones(len(x))])
    return _ridge(weights[:, None] * design, r)
