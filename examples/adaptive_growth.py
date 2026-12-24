"""Select a shared GBDT prefix and residual mixture using training-only splits."""

from dataclasses import dataclass

import lightgbm_moe as lgb
import numpy as np


@dataclass(frozen=True)
class Plan:
    shared: int
    experts: int
    rounds: int

    @property
    def label(self):
        return "single" if self.experts == 1 else f"s{self.shared}_k{self.experts}"


def plans(leaves, budget):
    if leaves < 2 or budget < 2 * leaves + 4:
        raise ValueError("Insufficient capacity for two experts")
    yield Plan(0, 1, budget // leaves)
    for k in (2, 3):
        cost = 2 * leaves + 4 if k == 2 else 3 * (leaves + 4)
        for t in (0, 8, 32, 96):
            n = (budget - t * leaves) // cost
            if n >= 6 or (k == 2 and t == 0):
                yield Plan(t, k, n)


@dataclass
class Predictor:
    shared: lgb.Booster | None
    tail: lgb.Booster

    def predict(self, x):
        pred = self.tail.predict(x, num_threads=1)
        return (
            pred
            if self.shared is None
            else pred + self.shared.predict(x, num_threads=1)
        )


def fit(x, y, plan, *, leaves=8, rate=0.15, minimum=5):
    params = {
        "objective": "regression",
        "num_threads": 1,
        "verbosity": -1,
        "seed": 917,
        "learning_rate": rate,
        "num_leaves": leaves,
        "min_data_in_leaf": minimum,
        "force_col_wise": True,
    }
    shared = None
    if plan.shared:
        shared = lgb.train(params, lgb.Dataset(x, label=y), num_boost_round=plan.shared)
        y = y - shared.predict(x, num_threads=1)
    if plan.experts > 1:
        params.update(
            boosting="mixture",
            mixture_num_experts=plan.experts,
            mixture_gate_num_leaves=4,
        )
    return Predictor(
        shared, lgb.train(params, lgb.Dataset(x, label=y), num_boost_round=plan.rounds)
    )


def decide(scores):
    """Pick using paired validation scores. The first two rows are single and immediate K=2."""
    scores = np.asarray(scores)
    if (
        scores.ndim != 2
        or min(scores.shape) < 2
        or not np.isfinite(scores).all()
        or (scores < 0).any()
    ):
        raise ValueError(
            "Need finite nonnegative errors for at least two plans and two splits"
        )
    avg = scores.mean(axis=1)
    base = int(np.argmin(avg[:2]))
    ok = (avg <= 0.99 * avg[base]) & (scores <= 1.01 * scores[base]).all(axis=1)
    ok[base] = True
    return base, int(np.argmin(np.where(ok, avg, np.inf)))


def select(x, y, windows, *, leaves=8, budget=4096, rate=0.15, minimum=5):
    """Indices in windows must address the supplied training arrays only."""
    options = list(plans(leaves, budget))
    windows = list(windows)
    scores = np.empty((len(options), len(windows)))
    for j, (a, b) in enumerate(windows):
        a, b = np.asarray(a), np.asarray(b)
        for idx in (a, b):
            if (
                idx.ndim != 1
                or not np.issubdtype(idx.dtype, np.integer)
                or not len(idx)
                or idx.min() < 0
                or idx.max() >= len(y)
            ):
                raise ValueError("Expected nonempty training-local index vectors")
        if np.intersect1d(a, b).size:
            raise ValueError("Training and validation overlap")
        for i, plan in enumerate(options):
            model = fit(x[a], y[a], plan, leaves=leaves, rate=rate, minimum=minimum)
            err = model.predict(x[b]) - y[b]
            scores[i, j] = np.sqrt(np.mean(err**2))
    base, selected = decide(scores)
    return options, base, selected, scores
