"""Experimental additive local experts. No mixture booster or native patch required."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .basic import Booster, Dataset
from .engine import train

__all__ = ["LocalModel", "fit"]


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


def directions(x, r):
    """Look for non-additive residual patterns on pairs of quantile axes."""
    n, d = x.shape
    if n < 100 or d < 2:
        return []
    bins = 12
    codes = []
    for col in x.T:
        cuts = np.unique(np.quantile(col, np.arange(1, bins) / bins))
        codes.append(np.searchsorted(cuts, col))
    candidates = []
    for j, u in enumerate(codes):
        for k in range(j):
            v = codes[k]
            ids = u * bins + v
            cnt = np.bincount(ids, minlength=bins * bins).reshape(bins, bins)
            sums = np.bincount(ids, weights=r, minlength=bins * bins).reshape(bins, bins)
            # Remove marginal means before using the leading interaction.
            for axis in (1, 0, 1, 0):
                sums -= cnt * sums.sum(axis, keepdims=True) / np.maximum(cnt.sum(axis, keepdims=True), 1)
            left, s, right = np.linalg.svd(sums / np.sqrt(cnt + 8), full_matrices=False)
            if s[0] <= 1e-10:
                continue
            for effect, z in ((j, left[:, 0][u]), (k, right[0][v])):
                if z.std() > 1e-8:
                    candidates.append((s[0], effect, (z - z.mean()) / z.std()))
    ranked = []
    for _, j, z in sorted(candidates, key=lambda item: -item[0]):
        if all(j != other for other, _ in ranked):
            ranked.append((j, z))
        if len(ranked) == 2:
            break
    return ranked


def coefficient(x, r, z, n, leaves):
    # Approximate the minimizer of sum (r-z*f(x))^2 + 0.02*f(x)^2.
    w = z * z + 0.02
    return trees(x, r * z / w, n, leaves, 0.30, weight=w)


@dataclass
class Expert:
    axis: int
    gate: Booster
    sign: int
    scale: float
    correction: Booster

    def weight(self, x):
        g = self.sign * pred(self.gate, np.delete(x, self.axis, axis=1)) / self.scale
        return np.clip(g, 0.0, 1.0)

    def predict(self, x):
        return self.weight(x) * pred(self.correction, x[:, [self.axis]])


def discover(x, r):
    """Each gate uses the other columns. Both positive and negative regions compete."""
    if not np.any(r):
        return
    for axis, z in directions(x, r):
        features = np.delete(x, axis, axis=1)
        gate = coefficient(features, r, z, 24, 5)
        raw = pred(gate, features)
        for sign in (1, -1):
            positive = sign * raw
            active = positive[positive > 0]
            if len(active) < 24:
                continue
            scale = np.quantile(active, 0.90)
            if scale < 1e-12:
                continue
            weights = np.clip(positive / scale, 0, 1)
            correction = coefficient(x[:, [axis]], r, weights, 12, 6)
            yield Expert(axis, gate, sign, scale, correction)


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
        return self.weight(x) * (((x - self.center) / self.scale) @ self.coef[:-1] + self.coef[-1])


def linear(x, r, axis=-1, cut=0.0, right=True):
    mask = np.ones(len(x), dtype=bool) if axis < 0 else (x[:, axis] > cut) == right
    sub = x[mask]
    center = sub.mean(axis=0)
    scale = sub.std(axis=0)
    scale[scale < 1e-9] = 1
    design = np.column_stack([(sub - center) / scale, np.ones(len(sub))])
    penalty = np.eye(design.shape[1]) * 5
    penalty[-1, -1] = 0.0
    beta = np.linalg.solve(design.T @ design + penalty, design.T @ r[mask])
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


def correction(block, x):
    return pred(block, x) if isinstance(block, Booster) else block.predict(x)


@dataclass
class LocalModel:
    """Additive regressor. Local weights are independent and may overlap."""

    initial: Booster
    blocks: list
    history: list

    def predict(self, x):
        """Sum the shared trees and all accepted corrections."""
        x = self._features(x)
        out = pred(self.initial, x)
        for block in self.blocks:
            out += correction(block, x)
        return out

    def contributions(self, x):
        """Return one column per additive update, starting with the initial trees."""
        x = self._features(x)
        return np.column_stack([pred(self.initial, x), *[correction(b, x) for b in self.blocks]])

    def _features(self, x):
        x = np.asarray(x)
        if x.ndim != 2 or x.shape[1] != self.initial.num_feature() or not np.isfinite(x).all():
            raise ValueError("Expected finite features in training column order")
        return x

    def save_model(self, filename):
        """Save LightGBM text models and linear coefficients in one JSON file."""
        records = []
        for b in self.blocks:
            if isinstance(b, Booster):
                records.append({"type": "trees", "model": b.model_to_string()})
            elif isinstance(b, Linear):
                records.append(
                    {
                        "type": "linear",
                        "axis": b.axis,
                        "cut": float(b.cut),
                        "right": b.right,
                        "center": b.center.tolist(),
                        "scale": b.scale.tolist(),
                        "coef": b.coef.tolist(),
                    }
                )
            else:
                records.append(
                    {
                        "type": "product",
                        "axis": b.axis,
                        "scale": float(b.scale),
                        "sign": b.sign,
                        "gate": b.gate.model_to_string(),
                        "correction": b.correction.model_to_string(),
                    }
                )
        payload = {"version": 1, "initial": self.initial.model_to_string(), "blocks": records, "history": self.history}
        Path(filename).write_text(json.dumps(payload, allow_nan=False), encoding="utf-8")

    @classmethod
    def load_model(cls, filename):
        """Restore a local growth model saved by this implementation."""
        obj = json.loads(Path(filename).read_text(encoding="utf-8"))
        if obj.get("version") != 1:
            raise ValueError("Unsupported local growth model version")
        initial = Booster(model_str=obj["initial"])
        blocks = []
        for item in obj["blocks"]:
            kind = item.pop("type")
            if kind == "trees":
                blocks.append(Booster(model_str=item["model"]))
            elif kind == "linear":
                for key in ("center", "scale", "coef"):
                    item[key] = np.asarray(item[key], dtype=float)
                blocks.append(Linear(**item))
            elif kind == "product":
                for key in ("gate", "correction"):
                    item[key] = Booster(model_str=item[key])
                blocks.append(Expert(**item))
            else:
                raise ValueError("Unknown correction type")
        return cls(initial, blocks, obj["history"])

    @property
    def experts(self):
        """Return only the local corrections in training order."""
        return [block for block in self.blocks if not isinstance(block, Booster) and block.axis >= 0]


def stable_gain(reference, candidate, weights):
    """Reject tiny or ubiquitous gates and gains concentrated in a few rows or blocks."""
    active = np.count_nonzero(weights > 0.5)
    if active < 20 or active > 0.85 * len(weights):
        return False
    delta = reference**2 - candidate**2
    blocks = np.array([chunk.mean() for chunk in np.array_split(delta, 12)])
    return all(sample.mean() > 2 * sample.std(ddof=1) / np.sqrt(len(sample)) for sample in (delta, blocks))


def fit(
    x,
    y,
    valid,
    labels,
    *,
    stages=10,
    local=True,
    ridge=True,
    product=True,
    regional=True,
    stable=True,
):
    """Grow a regression ensemble from 16 shared trees and zero local experts.

    Pass finite numeric training and validation matrices with matching 1D
    target vectors. Reserve separate rows for testing. Each stage compares
    ordinary trees, an optional global linear correction and local experts.
    Set local=False for the matched global-only control. regional and product
    enable the two expert families. stable=True screens for concentrated gains.
    The validation rows choose the architecture and are not used for refitting.
    """
    if not isinstance(stages, int) or isinstance(stages, bool) or stages < 0:
        raise ValueError("stages must be a nonnegative integer")
    x, y, valid, labels = (np.asarray(v, dtype=np.float64) for v in (x, y, valid, labels))
    if (
        x.ndim != 2
        or valid.ndim != 2
        or valid.shape[1] != x.shape[1]
        or not x.shape[1]
        or y.shape != (len(x),)
        or labels.shape != (len(valid),)
        or len(valid) < 4
        or len(x) < 16
        or not all(np.isfinite(v).all() for v in (x, y, valid, labels))
    ):
        raise ValueError("Expected finite numeric matrices and matching 1D labels")
    initial = trees(x, y, 16, average=True)
    model = LocalModel(initial, [], [])
    r = y - pred(initial, x)
    err = labels - pred(initial, valid)
    for stage in range(stages):
        # A general block costs 24*8 leaves. An expert costs 24*5 + 12*6.
        general = trees(x, r, 24)
        general_error = err - pred(general, valid)
        before = np.mean(err**2)
        ordinary = np.mean(general_error**2)
        best = min(before, ordinary)
        choice = "trees" if ordinary < before else "stop"
        chosen = general
        newerr = general_error
        if ridge:
            line = linear(x, r)
            error = err - line.predict(valid)
            mse = np.mean(error**2)
            if mse < best:
                choice, chosen, newerr, best = "global_linear", line, error, mse
        guard = err if choice == "stop" else newerr
        threshold = 0.99 * best
        proposals = []
        if local:
            if regional:
                proposals.extend(regions(x, r))
            if product:
                proposals.extend(discover(x, r))
        for expert in proposals:
            residual = err - expert.predict(valid)
            loss = np.mean(residual**2)
            if loss >= best or loss > threshold:
                continue
            if any(
                np.mean(a * a) > 1.01 * np.mean(b * b)
                for a, b in zip(np.array_split(residual, 2), np.array_split(guard, 2), strict=True)
            ):
                continue
            if stable and not stable_gain(guard, residual, expert.weight(valid)):
                continue
            choice = "local_linear" if isinstance(expert, Linear) else "product"
            chosen, newerr, best = expert, residual, loss
        model.history.append(
            {
                "stage": stage + 1,
                "choice": choice,
                "before": np.sqrt(before),
                "ordinary": np.sqrt(ordinary),
                "after": np.sqrt(best),
                "candidates": len(proposals),
                "axis": chosen.axis if choice in ("local_linear", "product") else None,
            }
        )
        if choice == "stop":
            break
        model.blocks.append(chosen)
        r = r - correction(chosen, x)
        err = newerr
    return model
