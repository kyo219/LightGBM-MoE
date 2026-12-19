"""Summarize paired out-of-sample errors. No model selection takes place here."""

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def write_table(path, rows):
    columns = dict.fromkeys(k for row in rows for k in row)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(columns), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def pool(rows, metric, count="test"):
    weights = [row[count] for row in rows]
    a = np.array([row[metric] for row in rows])
    if metric == "mae":
        return np.average(a, weights=weights)
    return np.sqrt(np.average(a**2, weights=weights))


def paired_intervals(blocks, repeats=2000):
    """Resample the same blocks in all columns, within (not across) test folds."""
    rng = np.random.default_rng(8059)
    sums = np.zeros((repeats, blocks[0].shape[1]))
    for fold in blocks:
        for start in range(0, repeats, 64):
            batch = sums[start : start + 64]
            draws = rng.integers(len(fold), size=(len(batch), len(fold)))
            batch += fold[draws].sum(axis=1)
    changes = 100 * (np.sqrt(sums[:, 0:1] / sums[:, 1:]) - 1)
    return np.percentile(changes, [2.5, 97.5], axis=0)


def summarize(task, cap, rows, files):
    methods = defaultdict(list)
    for row in rows:
        methods[row["method"]].append(row)
    rmse = {m: pool(r, "rmse") for m, r in methods.items()}
    summary = dict(task=task, cap=cap, n=sum(r["test"] for r in methods["single"]), **rmse)
    comparators = ("single", "pair", "fixed")
    blocks = []
    for path in files:
        with np.load(path) as f:
            _, block = np.unique(f["blocks"], return_inverse=True)
            blocks.append(
                np.column_stack([np.bincount(block.ravel(), weights=f[f"{cap}_{m}"]) for m in ("moe", *comparators)])
            )
    low, high = paired_intervals(blocks)
    for i, m in enumerate(comparators):
        summary[f"vs_{m}_pct"] = 100 * (rmse["moe"] / rmse[m] - 1)
        summary[f"vs_{m}_lo"] = low[i]
        summary[f"vs_{m}_hi"] = high[i]
    summary["candidate"] = int(all(summary[f"vs_{m}_pct"] < -1 for m in comparators))
    summary["chose_moe"] = sum(r["selected"] == "moe" for r in methods["selected"])
    summary["folds"] = len(files)
    for method, values in methods.items():
        summary[f"{method}_mae"] = pool(values, "mae")
        if "rare_n" in values[0]:
            summary[f"{method}_rare_rmse"] = pool(values, "rare_rmse", "rare_n")
    return summary


def report(folder: Path, output: Path, jobs, grid, checkpoints):
    output.mkdir(parents=True, exist_ok=True)
    files = defaultdict(list)
    details, search, summary = [], [], []
    for task, i in jobs:
        path = folder / f"{task}-{i}"
        records, curves = json.loads(path.with_suffix(".json").read_text())
        details.extend(records)
        files[task].append(path.with_suffix(".npz"))
        for method, (scores, _) in curves.items():
            for (leaves, rate, minimum), values in zip(grid, scores, strict=True):
                search.append(
                    dict(
                        task=task,
                        fold=i,
                        method=method,
                        max_leaves=leaves,
                        rate=rate,
                        min_rows=minimum,
                        **{f"rmse_{k}": score for k, score in zip(checkpoints, values, strict=True)},
                    )
                )
    for name, paths in files.items():
        for cap in sorted({r["cap"] for r in details}):
            rows = [r for r in details if r["task"] == name and r["cap"] == cap]
            s = summarize(name, cap, rows, paths)
            summary.append(s)
            print(
                f"{name:10s} {cap:4d} leaves   MoE vs single {s['vs_single_pct']:+.2f}%   "
                f"vs pair {s['vs_pair_pct']:+.2f}%   vs fixed {s['vs_fixed_pct']:+.2f}%"
            )
    write_table(output / "summary.csv", summary)
    write_table(output / "folds.csv", details)
    write_table(output / "search.csv", search)
