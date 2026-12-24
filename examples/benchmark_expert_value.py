"""Isolate the value of local experts, including a CPU-budgeted control."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np
import pandas as pd
from benchmark_joint_routing import fixed
from benchmark_refinement import NEW, fresh, work
from benchmark_replacement import SYNTHETIC, compressor, dataset, leaf_count
from lightgbm_moe import residual as m

ARMS = ("trees", "ridge", "global_fit", "experts", "revised", "full")
PAIRS = ("balanced", "unequal", "opposed")
WINDOWS = ("pressure", "with_current")
KEY = ["group", "task", "fold"]
MAX_STARTS = 12


def jobs():
    real = [("archive", k, i) for _, k, i in work() if i < 500]
    return [
        *real,
        *(("window", k, i) for k in WINDOWS for i in range(3)),
        *(("series", k, i) for k in (*SYNTHETIC, *NEW) for i in range(23000, 23020)),
        *(("pair", k, i) for k in PAIRS for i in range(24000, 24020)),
    ]


def paired(task, fold):
    rng = np.random.default_rng(fold)
    x = rng.normal(size=(6000, 8))
    first, second = x[:, 0] > 0.8, x[:, 1] > 0.8
    u, v = x[:, 2] + x[:, 3], x[:, 4] - x[:, 5]
    if task == "opposed":
        v = -0.8 * u + 0.6 * v
    elif task == "unequal":
        v *= 0.4
    y = x[:, 6] + 4 * (u * first + v * second) + rng.normal(scale=0.5, size=len(x))
    return x, y, np.split(np.arange(len(x)), [4000, 4500, 5000])


def rows(job):
    group, task, fold = job
    if group == "window":
        x, y, splits = compressor(0, 18000)
        split = splits[fold]
        (left, b), (right, c) = split.inner
        parts = np.intersect1d(left, right), b, c, split.test
        if task == "pressure":
            x = x[:, :-1]
    elif group == "pair":
        x, y, parts = paired(task, fold)
    else:
        x, y, parts = (
            fresh
            if group == "series"
            or task in ("heat", "estate", "mpg", "next", "next_current")
            else dataset
        )(task, fold)
    indices = np.concatenate(parts)
    assert np.unique(indices).size == len(indices)
    return x, y, parts


def fit(x, y, parts, arm, seed=917):
    a, b, c, _ = parts
    train = m.train

    def seeded(params, *args, **kwargs):
        return train({**params, "seed": seed}, *args, **kwargs)

    with ExitStack() as stack:
        # Only shared forests call residual.train. Gate generation stays fixed.
        stack.enter_context(patch.object(m, "train", seeded))
        if arm == "trees":
            v = np.r_[b, c]
            if len(v) >= 60 and np.ptp(y[a]) > 0:
                trees, weights = m._blend(x[a], y[a], x[v], y[v], {}, gated=False)
                d = x.shape[1]
                return m.ExpertRegressor(
                    np.zeros(d),
                    np.ones(d),
                    np.zeros((1, d + 1)),
                    [],
                    trees,
                    [],
                    weights,
                )
        if arm == "global_fit":
            stack.enter_context(patch.object(m, "_propose", return_value=()))
        if arm == "experts":
            stack.enter_context(patch.object(m, "_revisit", fixed))
        if arm in ("experts", "revised"):
            stack.enter_context(
                patch.object(m, "_calibrate", lambda *args, **kwargs: None)
            )
        return m._fit_experts(
            x[a],
            y[a],
            validation=(x[b], y[b]),
            calibration=(x[c], y[c]),
            local=arm not in ("trees", "ridge"),
            lookahead=False,
        )


def choose(attempts, budget):
    eligible = [r for r in attempts if r["cpu"] <= budget]
    return min(eligible, key=lambda r: r["selection"])


def trial(job):
    x, y, parts = rows(job)
    a, b, c, t = parts
    v = np.r_[b, c]
    ids = dict(zip(KEY, job, strict=True))
    attempts = {arm: [] for arm in ARMS}

    def run(arm):
        records = attempts[arm]
        seed = 917 + len(records)
        start = process_time()
        model = fit(x, y, parts, arm, seed)
        selection = np.mean((model.predict(x[v]) - y[v]) ** 2)
        elapsed = process_time() - start
        leaves = leaf_count(model)
        assert leaves <= 4096
        records.append(
            {
                **ids,
                "arm": arm,
                "seed": seed,
                "cpu": elapsed + (records[-1]["cpu"] if records else 0.0),
                "selection": selection,
                "leaves": leaves,
                "gates": len(model.gates),
                "rmse": np.sqrt(np.mean((model.predict(x[t]) - y[t]) ** 2)),
            }
        )

    # Rotate the first fit within each worker to avoid always warming up one arm.
    for arm in np.random.default_rng(job[2]).permutation(ARMS):
        run(str(arm))
    budget = max(records[0]["cpu"] for records in attempts.values())
    row = {**ids, "train": len(a), "test": len(t), "budget": budget}
    for arm, records in attempts.items():
        while records[-1]["cpu"] < budget and len(records) < MAX_STARTS:
            run(arm)
        winner = choose(records, budget)
        row[arm] = records[0]["rmse"]
        row[arm + "_cpu"] = winner["rmse"]
        row[arm + "_extra"] = choose(records, records[-1]["cpu"])["rmse"]
    row["gates"] = attempts["full"][0]["gates"]
    return row, [r for records in attempts.values() for r in records]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    tasks = jobs()
    scores, trace = [], []
    with ProcessPoolExecutor(args.workers) as pool:
        for result, records in pool.map(trial, tasks):
            scores.append(result)
            trace.extend(records)
            if len(scores) % 20 == 0:
                print(len(scores), "/", len(tasks), flush=True)
    args.directory.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(scores).to_csv(
        args.directory / "folds.csv", index=False, float_format="%.15g"
    )
    pd.DataFrame(trace).to_csv(
        args.directory / "budget.csv", index=False, float_format="%.15g"
    )
