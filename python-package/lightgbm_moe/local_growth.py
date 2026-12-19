"""Experimental additive local experts. No mixture booster or native patch required."""

import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .basic import Booster, Dataset
from .engine import train

__all__ = ["LocalModel", "fit", "fit_adaptive"]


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
            # Keep bin scores, not two full training vectors per pair.
            candidates.extend([(s[0], j, left[:, 0].copy()), (s[0], k, right[0].copy())])
    ranked = []
    for _, j, scores in sorted(candidates, key=lambda item: -item[0]):
        if all(j != other for other, _ in ranked):
            z = scores[codes[j]]
            if z.std() > 1e-8:
                ranked.append((j, (z - z.mean()) / z.std()))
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


def _refit_effect(seed, x, r):
    """Refit only the correction for an initial gate, for the frozen control."""
    if isinstance(seed, Expert):
        effect = coefficient(x[:, [seed.axis]], r, seed.weight(x), 12, 6)
        return replace(seed, correction=effect)
    if isinstance(seed, GatedLinear):
        beta = _gated_ridge(x, r, seed.weight(x), seed.center, seed.scale)
        return replace(seed, coef=beta)
    return linear(x, r, seed.axis, seed.cut, seed.right)


def _proposals(x, r, regional, learned_gate, product):
    if regional:
        seeds = list(regions(x, r))
        yield from seeds
        if learned_gate:
            yield from _learn_gates(x, r, seeds)
    if product:
        yield from discover(x, r)


def correction(block, x):
    return pred(block, x) if isinstance(block, Booster) else block.predict(x)


@dataclass
class LocalModel:
    """Additive regressor. Local weights are independent and may overlap."""

    initial: Booster
    blocks: list
    history: list
    selection: dict | None = None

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
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != self.initial.num_feature() or not np.isfinite(x).all():
            raise ValueError("Expected finite features in training column order")
        return x

    def _calibration(self, x, y, tolerance):
        x = self._features(x)
        y = np.asarray(y, dtype=float)
        if len(x) < 4 or y.shape != (len(x),) or not np.isfinite(y).all():
            raise ValueError("Expected at least four calibration rows with finite targets")
        if not np.isfinite(tolerance) or not 0 <= tolerance < 1:
            raise ValueError("Expected 0 <= tolerance < 1")
        history = [dict(record) for record in self.history]
        stages = [h for h in history if h["choice"] != "stop" and not h.get("removed")]
        if len(stages) != len(self.blocks):
            raise ValueError("Growth history and model disagree")
        return x, y, history, stages

    def checkpoint(self, x, y, *, tolerance=0.005):
        """Return a shorter prefix chosen on calibration rows, including ordinary updates.

        Compare all prefixes with the final prediction on both halves. Among
        prefixes passing that guard, keep the earliest within tolerance of
        the best mean squared error. Initial trees are always retained.
        """
        x, y, history, stages = self._calibration(x, y, tolerance)
        errors = self.contributions(x).cumsum(axis=1) - y[:, None]
        losses = np.mean(errors**2, axis=0)
        eligible = np.ones(len(losses), dtype=bool)
        for half in np.array_split(errors, 2):
            mse = np.mean(half**2, axis=0)
            eligible &= mse <= (1 + 2 * tolerance) * mse[-1]
        limit = losses[eligible].min() * (1 + tolerance)
        end = int(np.flatnonzero(eligible & (losses <= limit))[0])
        for record in stages[end:]:
            record["removed"] = True
        return LocalModel(self.initial, self.blocks[:end], history)

    def prune(self, x, y, *, tolerance=0.005):
        """Return a new model with dispensable experts removed on fresh calibration rows.

        Keep all other corrections fixed. Limit the cumulative relative MSE
        increase to tolerance and each half's increase to twice tolerance.
        Use different rows for fitting, growth, pruning and final evaluation.
        """
        x, y, history, stages = self._calibration(x, y, tolerance)
        contributions = self.contributions(x)
        remaining = {i for i, b in enumerate(self.blocks) if _is_local(b)}
        keep = np.ones(len(self.blocks), dtype=bool)

        def losses(err):
            a, b = np.array_split(err, 2)
            return np.array([np.mean(v**2) for v in (err, a, b)])

        error = contributions.sum(axis=1) - y
        start = current = losses(error)
        limit = 1 + tolerance * np.array([1.0, 2.0, 2.0])
        while remaining:
            best = None
            for i in sorted(remaining):
                trial = losses(error - contributions[:, i + 1])
                if np.all(trial <= np.minimum(start, current) * limit) and (best is None or trial[0] < best[0][0]):
                    best = trial, i
            if best is None:
                break
            current, i = best
            stages[i]["removed"] = True
            keep[i] = False
            remaining.remove(i)
            error -= contributions[:, i + 1]
        return LocalModel(self.initial, [b for b, k in zip(self.blocks, keep, strict=True) if k], history)

    def save_model(self, filename):
        """Save LightGBM text models and linear coefficients in one JSON file."""
        records = []
        for b in self.blocks:
            if isinstance(b, Booster):
                records.append({"type": "trees", "model": b.model_to_string()})
            elif isinstance(b, Linear):
                records.append(
                    {
                        "type": "gated_linear" if isinstance(b, GatedLinear) else "linear",
                        "axis": b.axis,
                        "cut": float(b.cut),
                        "right": b.right,
                        "center": b.center.tolist(),
                        "scale": b.scale.tolist(),
                        "coef": b.coef.tolist(),
                    }
                )
                if isinstance(b, GatedLinear):
                    records[-1]["gate"] = b.gate.model_to_string()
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
        payload = {
            "version": 2,
            "initial": self.initial.model_to_string(),
            "blocks": records,
            "history": self.history,
            "selection": self.selection,
        }
        Path(filename).write_text(json.dumps(payload, allow_nan=False), encoding="utf-8")

    @classmethod
    def load_model(cls, filename):
        """Restore a local growth model saved by this implementation."""
        obj = json.loads(Path(filename).read_text(encoding="utf-8"))
        if obj.get("version") not in (1, 2):
            raise ValueError("Unsupported local growth model version")
        initial = Booster(model_str=obj["initial"])
        blocks = []
        for item in obj["blocks"]:
            kind = item.pop("type")
            if kind == "trees":
                blocks.append(Booster(model_str=item["model"]))
            elif kind in ("linear", "gated_linear"):
                for key in ("center", "scale", "coef"):
                    item[key] = np.asarray(item[key], dtype=float)
                if kind == "gated_linear":
                    item["gate"] = Booster(model_str=item["gate"])
                    blocks.append(GatedLinear(**item))
                else:
                    blocks.append(Linear(**item))
            elif kind == "product":
                for key in ("gate", "correction"):
                    item[key] = Booster(model_str=item[key])
                blocks.append(Expert(**item))
            else:
                raise ValueError("Unknown correction type")
        return cls(initial, blocks, obj["history"], obj.get("selection"))

    @property
    def experts(self):
        """Return only the local corrections in training order."""
        return [block for block in self.blocks if _is_local(block)]


def _is_local(block):
    return not isinstance(block, Booster) and block.axis >= 0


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
    learned_gate=False,
    freeze_gates=False,
):
    """Grow a regression ensemble from 16 shared trees and zero local experts.

    Pass finite numeric training and validation matrices with matching 1D
    target vectors. Reserve separate rows for testing. Each stage compares
    ordinary trees, an optional global linear correction and local experts.
    Set local=False for the matched global-only control. regional and product
    enable the two expert families. learned_gate adds gated ridge candidates
    from the regional seeds. stable=True screens for concentrated gains.
    freeze_gates=True reuses all first-stage gates and refits their effects
    at each stage as an experimental control for repeated discovery.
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
    frozen = None
    for stage in range(stages):
        # A general block costs 24*8 leaves. A product costs 24*5 + 12*6.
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
        shared = best
        threshold = 0.99 * shared
        proposals = []
        if local:
            if frozen is None:
                proposals = list(_proposals(x, r, regional, learned_gate, product))
                if freeze_gates:
                    frozen = proposals
            else:
                proposals = [_refit_effect(seed, x, r) for seed in frozen]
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
            choice = {Linear: "local_linear", GatedLinear: "gated_linear", Expert: "product"}[type(expert)]
            chosen, newerr, best = expert, residual, loss
        model.history.append(
            {
                "stage": stage + 1,
                "choice": choice,
                "before": np.sqrt(before),
                "ordinary": np.sqrt(ordinary),
                "best_shared": np.sqrt(shared),
                "after": np.sqrt(best),
                "candidates": len(proposals),
                "axis": chosen.axis if _is_local(chosen) else None,
            }
        )
        if choice == "stop":
            break
        model.blocks.append(chosen)
        r = r - correction(chosen, x)
        err = newerr
    return model


def fit_adaptive(x, y, *, validation, calibration, stages=10, learned_gate=True, freeze_gates=False):
    """Fit and select an additive regressor on three disjoint sets of rows.

    Supply (features, targets) pairs for validation (growth) and calibration
    (prefix length and comparison with a global-only fit). Keep a fourth
    set for testing. Rows must be in time order for temporal applications.
    Only overlapping array views can be detected here. Splitting by row,
    group or time without leakage remains the caller's responsibility.

    The returned LocalModel records the calibration decision in selection.
    Its history describes the returned path, including any truncated stages.
    Set learned_gate=False to disable multivariate gates on linear corrections.
    Use freeze_gates=True for the fixed-initial-gates comparison only.
    """
    valid, labels = validation
    check, target = calibration
    for train_rows, valid_rows, check_rows in ((x, valid, check), (y, labels, target)):
        if (
            np.shares_memory(train_rows, valid_rows)
            or np.shares_memory(train_rows, check_rows)
            or np.shares_memory(valid_rows, check_rows)
        ):
            raise ValueError("Training, validation and calibration rows must be disjoint")
    target = np.asarray(target, dtype=np.float64)
    candidate = fit(x, y, valid, labels, stages=stages, learned_gate=learned_gate, freeze_gates=freeze_gates)
    local = candidate.checkpoint(check, target)
    if not candidate.experts:
        # Until the first expert wins, both runs follow exactly the same path.
        base = local
    else:
        base = fit(x, y, valid, labels, stages=stages, local=False).checkpoint(check, target)
    reference = (base.predict(check) - target) ** 2
    trial = (local.predict(check) - target) ** 2
    if not local.experts:
        reason = "no_expert"
    elif trial.mean() >= 0.99 * reference.mean():
        reason = "insufficient_gain"
    elif any(
        a.mean() > 1.01 * b.mean() for a, b in zip(np.array_split(trial, 2), np.array_split(reference, 2), strict=True)
    ):
        reason = "unstable_gain"
    else:
        reason = "accepted"
    selected = local if reason == "accepted" else base
    selected.selection = {
        "reason": reason,
        "global_rmse": float(np.sqrt(reference.mean())),
        "candidate_rmse": float(np.sqrt(trial.mean())),
        "candidate_path": [s["choice"] for s in candidate.history],
        "grown_experts": len(candidate.experts),
        "checkpoint_experts": len(local.experts),
        "retained_experts": len(selected.experts),
    }
    return selected
