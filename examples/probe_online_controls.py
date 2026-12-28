"""Isolate adaptation with known regressions and one previously unseen response."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import benchmark_online_value as benchmark
import numpy as np
import pandas as pd
from benchmark_online_value import compare
from field_tasks import Fold
from lightgbm_moe import growing
from lightgbm_moe._growing_chain import Gate, Model
from lightgbm_moe._growing_memory import expanded


def per_assignment(model, z, y):
    """Exploratory credit per unit of expected usage on a separate set of seeds."""
    errors, scales = model.errors(z, y)
    prior, _, _ = model.gate.infer(
        model.gate.sequence(z)[0], benchmark._log_density(errors, scales)
    )
    full = np.sum((prior * errors).sum(1) ** 2)
    out = np.zeros(model.size)
    for k in range(model.size):
        other = np.delete(prior, k, axis=1)
        weights = other / other.sum(1, keepdims=True)
        without = np.sum((weights * np.delete(errors, k, axis=1)).sum(1) ** 2)
        gain = max(0.0, without - full)
        if gain:
            out[k] = gain / (gain + y.var() * prior[:, k].sum())
    return out


def trial(job):
    name, seed, normalize = job
    rng = np.random.default_rng(seed)
    # Last 640 rows are evaluated. A short period of state 4 in the
    # calibration portion is the only initial evidence of its utility.
    learned = np.repeat(np.arange(5), [128, 128, 128, 128, 32])
    regimes = {
        "return": [0, 5, 4],
        "permanent": [0, 5, 5],
        "scale": [0, 0, 0],
        "stable": [0, 0, 0],
    }
    state = np.r_[learned, np.repeat(regimes[name], [128, 320, 192])]
    x = rng.normal(size=(len(state), 6))
    sd = np.full(len(x), 0.45)
    if name == "scale":
        sd[-512:] = 2.0
    y = 3 * x[np.arange(len(x)), state] + sd * rng.normal(size=len(x))
    lag = np.r_[0.0, y[:-1]][:, None]
    data = Fold(name, seed, 544, x, y, lag, None, (32, 64, 544))
    gate = Gate((), np.full((1, 5), 0.2), 0.97)
    trend = np.zeros((expanded(7) + 1, 5))
    trend[1:6] = 3 * np.eye(5)
    model = Model((None,) * 5, np.full(5, 0.45), gate, trend)
    rule = per_assignment if normalize else benchmark.credit
    with patch.object(benchmark, "credit", rule):
        return compare(data, growing.GrowingMoE(model, [], 6), controls=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--normalize", action="store_true")
    args = parser.parse_args()
    first = 721053 if args.normalize else 721043
    jobs = [
        (name, seed, args.normalize)
        for name in ("return", "permanent", "scale", "stable")
        for seed in range(first, first + 10)
    ]
    with ProcessPoolExecutor(args.jobs) as pool:
        results = [r for rows in pool.map(trial, jobs) for r in rows]
    pd.DataFrame(results).to_csv(args.output, index=False)
