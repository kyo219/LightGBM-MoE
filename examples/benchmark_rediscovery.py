"""What changes when the first set of gates is allowed to evolve?"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import benchmark_tasks
import numpy as np
import pandas as pd
from adaptive_data import jobs
from benchmark_local_e2e import MULTI, split
from lightgbm_moe.local_growth import _proposals, fit, fit_adaptive, pred, trees


def overlapping(seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(6000, 10))
    strong = x[:, :2].max(axis=1) > 1.8
    weak = x[:, 2:4].max(axis=1) > 1.8
    y = 3 * x[:, 4] + x[:, 5] + 0.5 * rng.normal(size=len(x))
    y += 6 * strong * x[:, 4:].sum(axis=1)
    y += 3 * weak * (x[:, 4:] @ np.tile([1, -1], 3))
    return x, y, weak, np.split(np.arange(len(y)), [4000, 4500, 5000])


def best_iou(gates, x, target):
    scores = []
    for gate in gates:
        group = gate.weight(x) > 0.5
        scores.append((group & target).sum() / max(1, (group | target).sum()))
    return max(scores, default=0.0)


def trial(job):
    task, fold = job
    x, y, target, (a, b, c, t) = (
        overlapping(fold) if task == "overlap" else split(task, fold)
    )
    indices = np.concatenate((a, b, c, t))
    assert np.unique(indices).size == indices.size
    models = {"shared": fit(x[a], y[a], x[b], y[b], local=False).checkpoint(x[c], y[c])}
    for name in ("frozen", "rescan"):
        models[name] = fit_adaptive(
            x[a],
            y[a],
            validation=(x[b], y[b]),
            calibration=(x[c], y[c]),
            learned_gate=True,
            freeze_gates=name == "frozen",
        )
    row = {"task": task, "fold": fold, "test": len(t)}
    for name, model in models.items():
        row[name] = np.sqrt(np.mean((model.predict(x[t]) - y[t]) ** 2))
        if name != "shared":
            row[name + "_count"] = len(model.experts)
            row[name + "_path"] = "|".join(
                h["choice"] for h in model.history if not h.get("removed")
            )
    if task == "overlap":
        residual = y[a] - pred(trees(x[a], y[a], 16, average=True), x[a])
        gates = list(
            _proposals(x[a], residual, regional=True, learned_gate=True, product=True)
        )
        row["initial_iou"] = best_iou(gates, x[t], target[t])
        for name in ("frozen", "rescan"):
            row[name + "_iou"] = best_iou(models[name].experts, x[t], target[t])
        assert row["frozen_iou"] <= row["initial_iou"]
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--synthetic-only", action="store_true")
    args = parser.parse_args()
    work = [("overlap", i) for i in range(9600, 9640)]
    work.extend(
        (task, i) for task in (*MULTI, "noise", "null") for i in range(9600, 9620)
    )
    if not args.synthetic_only:
        work.extend(j[:2] for j in jobs(True))
        work.extend((task, i) for task in benchmark_tasks.AUDIT for i in range(5))
    with ProcessPoolExecutor(args.workers) as pool:
        pd.DataFrame(pool.map(trial, work)).to_csv(
            args.out, index=False, float_format="%.10g"
        )
