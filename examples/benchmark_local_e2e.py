"""Evaluate fixed initial routing, shared updates and adaptive local growth."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import benchmark_tasks
import numpy as np
import pandas as pd
from adaptive_data import REAL, data, jobs
from benchmark_local_growth import CONTROL, generate
from lightgbm_moe.local_growth import (
    GatedLinear,
    LocalModel,
    fit,
    fit_adaptive,
    pred,
    regions,
    trees,
)

MULTI = ("intersection", "union", "oblique")


def synthetic(task, seed):
    if task in CONTROL:
        return generate(task, seed)
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(6000, 8))
    active = {
        "intersection": np.minimum(x[:, 0], x[:, 1]) > 0.7,
        "union": np.maximum(x[:, 0], x[:, 1]) > 1.8,
        "oblique": x[:, 0] + x[:, 1] > 2.0,
    }[task]
    y = 3 * x[:, 2] + x[:, 3] + 0.5 * rng.normal(size=len(x))
    return x, y + 3 * active * x[:, 2:].sum(axis=1), active


def split(task, fold):
    if task in (*CONTROL, *MULTI):
        x, y, active = synthetic(task, fold)
        parts = np.split(np.arange(len(y)), [4000, 4500, 5000])
        return x, y, active, parts
    if task in REAL:
        x, y, s = data(task, fold)
    else:
        d = benchmark_tasks.load(task)
        x, y, s = d.x, d.y, d.splits[fold]
    (left, b), (right, c) = s.inner
    return x, y, None, (np.intersect1d(left, right), b, c, s.test)


def ordinary(x, y, train, valid, test, rounds):
    model = trees(x[train], y[train], max(rounds), average=True)

    def mse(n):
        return np.mean(
            (model.predict(x[valid], num_iteration=n, num_threads=1) - y[valid]) ** 2
        )

    n = min(rounds, key=mse) if len(valid) else max(rounds)
    return model.predict(x[test], num_iteration=n, num_threads=1)


def fixed(x, y, train, valid, test, fallback):
    initial = trees(x[train], y[train], 16, average=True)
    seed = next(regions(x[train], y[train] - pred(initial, x[train])), None)
    if seed is None:
        return fallback
    group = seed.weight(x)
    out = np.empty(len(test))
    for side in (False, True):
        a, b, t = (i[group[i] == side] for i in (train, valid, test))
        if len(t):
            out[group[test] == side] = ordinary(
                x, y, a, b, t, (16, 40, 64, 88, 112, 128)
            )
    return out


def trial(job):
    task, fold = job
    x, y, active, (a, b, c, t) = split(task, fold)
    indices = np.concatenate((a, b, c, t))
    assert np.unique(indices).size == indices.size
    row = {
        "task": task,
        "fold": fold,
        "train": len(a),
        "valid": len(b),
        "calibration": len(c),
        "test": len(t),
    }
    predictions = {}
    start = perf_counter()
    predictions["trees"] = ordinary(x, y, a, b, t, range(16, 257, 24))
    row["trees_s"] = perf_counter() - start
    start = perf_counter()
    predictions["fixed"] = fixed(x, y, a, b, t, predictions["trees"])
    row["fixed_s"] = perf_counter() - start
    methods = ["shared", "previous", "adaptive"]
    if task in benchmark_tasks.EXTRA_TARGETS:
        methods.append("frozen")
    for name in methods:
        start = perf_counter()
        if name == "shared":
            model = fit(x[a], y[a], x[b], y[b], local=False).checkpoint(x[c], y[c])
        else:
            model = fit_adaptive(
                x[a],
                y[a],
                validation=(x[b], y[b]),
                calibration=(x[c], y[c]),
                learned_gate=name != "previous",
                freeze_gates=name == "frozen",
            )
        row[name + "_s"] = perf_counter() - start
        with TemporaryDirectory() as folder:
            path = Path(folder) / "model.json"
            model.save_model(path)
            loaded = LocalModel.load_model(path)
        assert loaded.selection == model.selection
        np.testing.assert_allclose(
            loaded.contributions(x[t]),
            model.contributions(x[t]),
            atol=1e-10,
            rtol=1e-10,
        )
        predictions[name] = loaded.predict(x[t])
        if model.selection:
            row[name + "_grown"] = model.selection["grown_experts"]
            row[name + "_kept"] = len(loaded.experts)
            row[name + "_reason"] = model.selection["reason"]
            if not loaded.experts:
                np.testing.assert_allclose(
                    predictions[name], predictions["shared"], atol=1e-10
                )
        if name == "adaptive":
            row["calibration_shared"] = model.selection["global_rmse"]
            row["calibration_local"] = model.selection["candidate_rmse"]
            row["gates"] = sum(isinstance(e, GatedLinear) for e in loaded.experts)
            row["path"] = "|".join(
                h["choice"] for h in loaded.history if not h.get("removed")
            )
            if task in MULTI:
                detected = np.zeros(len(t), dtype=bool)
                for e in loaded.experts:
                    detected |= e.weight(x[t]) > 0.5
                row.update(
                    active=active[t].sum(),
                    detected=detected.sum(),
                    correct=(active[t] & detected).sum(),
                )
    for name, prediction in predictions.items():
        row[name] = np.sqrt(np.mean((prediction - y[t]) ** 2))
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--synthetic-only", action="store_true")
    group.add_argument("--extra-targets", action="store_true")
    args = parser.parse_args()
    work = [(task, seed) for task in (*CONTROL, *MULTI) for seed in range(9500, 9520)]
    if args.extra_targets:
        work = [
            (task, i)
            for task in benchmark_tasks.EXTRA_TARGETS
            for i in range(len(benchmark_tasks.load(task).splits))
        ]
    elif not args.synthetic_only:
        work.extend(j[:2] for j in jobs(True))
        work.extend((task, i) for task in benchmark_tasks.AUDIT for i in range(5))
    with ProcessPoolExecutor(args.workers) as pool:
        pd.DataFrame(pool.map(trial, work)).to_csv(
            args.out, index=False, float_format="%.10g"
        )
