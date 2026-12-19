"""Assess expert pruning and a separately trained global fallback on untouched rows."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import benchmark_tasks
import numpy as np
import pandas as pd
from adaptive_data import REAL, data, jobs
from benchmark_local_growth import CONTROL, generate
from lightgbm_moe.local_growth import fit


def choose(global_model, local, x, y):
    base = (global_model.predict(x) - y) ** 2
    candidate = (local.predict(x) - y) ** 2
    if candidate.mean() < 0.99 * base.mean() and all(
        a.mean() <= 1.01 * b.mean()
        for a, b in zip(
            np.array_split(candidate, 2), np.array_split(base, 2), strict=True
        )
    ):
        return local
    return global_model


def trial(job):
    task, fold, checkpoint = job
    if task in CONTROL:
        x, y, _ = generate(task, fold)
        a, b, c, test = np.split(np.arange(len(y)), [4000, 4500, 5000])
    else:
        if task in REAL:
            x, y, s = data(task, fold)
        else:
            d = benchmark_tasks.load(task)
            x, y, s = d.x, d.y, d.splits[fold]
        (left, b), (right, c) = s.inner
        a = np.intersect1d(left, right)
        test = s.test
    indices = np.concatenate((a, b, c, test))
    assert np.unique(indices).size == indices.size
    full = fit(x[a], y[a], x[b], y[b])
    base = fit(x[a], y[a], x[b], y[b], local=False)
    smaller = full.prune(x[c], y[c])
    models = {
        "base": base,
        "full": full,
        "pruned": smaller,
        "fallback": choose(base, full, x[c], y[c]),
        "both": choose(base, smaller, x[c], y[c]),
    }
    if checkpoint:
        prefix = full.checkpoint(x[c], y[c])
        global_prefix = base.checkpoint(x[c], y[c])
        models.update(
            prefix=prefix,
            global_prefix=global_prefix,
            guarded=choose(global_prefix, prefix, x[c], y[c]),
        )
    row = {
        "task": task,
        "fold": fold,
        "train": len(a),
        "valid": len(b),
        "calibration": len(c),
        "test": len(test),
    }
    for name, m in models.items():
        row[name] = np.mean((m.predict(x[test]) - y[test]) ** 2) ** 0.5
        row[name + "_count"] = len(m.experts)
        if checkpoint:
            row[name + "_blocks"] = len(m.blocks)
    return row


def office():
    x, y, s = data("office", 2)
    a, b = s.inner[-1]
    m = fit(x[a], y[a], x[b], y[b])
    rows = []
    for name, idx in [("selection", b), ("test", s.test)]:
        errors = m.predict(x[idx]) - y[idx]
        for i, q in enumerate(m.history):
            if q["choice"] in ("product", "local_linear"):
                e = m.blocks[i]
                removed = errors - e.predict(x[idx])
                rows.append(
                    {
                        "window": name,
                        "stage": i + 1,
                        "axis": e.axis,
                        "active": np.mean(e.weight(x[idx]) > 0.5),
                        "full": np.mean(errors**2) ** 0.5,
                        "without": np.mean(removed**2) ** 0.5,
                    }
                )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--checkpoint", action="store_true")
    args = ap.parse_args()
    seeds = range(9400, 9420) if args.checkpoint else range(9300, 9320)
    work = [(t, i) for t in CONTROL for i in seeds]
    work.extend(j[:2] for j in jobs(True))
    work.extend((t, i) for t in benchmark_tasks.AUDIT for i in range(5))
    args.out.mkdir(exist_ok=True, parents=True)
    work = [(*job, args.checkpoint) for job in work]
    if not args.checkpoint:
        office().to_csv(args.out / "office.csv", index=False)
    with ProcessPoolExecutor(4) as pool:
        pd.DataFrame(pool.map(trial, work)).to_csv(
            args.out / ("checkpoint.csv" if args.checkpoint else "pruning.csv"),
            index=False,
        )
