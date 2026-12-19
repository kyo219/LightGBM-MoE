"""Exploratory ablations. Use a separate build with alternate.patch for alternate only."""

import argparse
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from benchmark import CAPS, CHECKPOINTS, FOLDS, GRID, cached, choose, cost, models, predict
from benchmark_report import pool
from benchmark_tasks import CONTROLS, TASKS, control


def allocation(method, leaves, cap):
    full = cost("moe", leaves)
    if method == "alternate":
        # Count the zero leaf used to align the inactive expert's iteration.
        warmup = min(5, cap // full)
        extra = (cap - full * warmup) // (leaves + 5) if warmup == 5 else 0
        return 0, warmup + extra
    prefix = cap // (3 * leaves) if method == "prefix" else 0
    return prefix, (cap - prefix * leaves) // full


def check_build(method):
    data = control("switch", 917)
    model = models("moe", GRID[0], data.x, data.y, 7)[0]
    for _ in range(7):
        model.update()
    counts = [[tree["num_leaves"] for tree in model.get_expert_booster(i).dump_model()["tree_info"]] for i in range(2)]
    skipped = [[i for i, n in enumerate(row) if n == 1] for row in counts]
    if skipped != ([[6], [5]] if method == "alternate" else [[], []]):
        raise RuntimeError(f"Wrong native build for {method}: {counts}")


def curve(method, config, data, train, valid, *, budgets):
    x, y, test = data.x[train], data.y[train], data.x[valid]
    prefix_max, rounds_max = allocation(method, config[0], budgets[-1])
    base = models("single", config, x, y, prefix_max) if prefix_max else None
    mixture = None
    previous = previous_base = 0
    for cap in budgets:
        prefix, rounds = allocation(method, config[0], cap)
        residual, offset = y, 0.0
        if base:
            for _ in range(previous_base, prefix):
                base[0].update()
            previous_base = prefix
            residual = y - predict(base, x)
            offset = predict(base, test)
            # A different prefix changes every training target.
            mixture, previous = None, 0
        if mixture is None:
            mixture = models("moe", config, x, residual, rounds_max)
        for _ in range(previous, rounds):
            mixture[0].update()
        previous = rounds
        yield predict(mixture, test) + offset - data.y[valid], base, mixture[0]


def evaluate(job):
    method, task, fold = job
    if task in CONTROLS or task == "shared":
        data = control("switch" if task == "shared" else task, 1801 + fold)
        if task == "shared":
            data.y += 10 * data.x[:, 4]
        split = data.splits[0]
    else:
        data = cached(task)
        split = data.splits[fold]
    scores = np.array(
        [
            [
                [np.sqrt(np.mean(e**2)) for e, _, _ in curve(method, cfg, data, a, b, budgets=CHECKPOINTS)]
                for a, b in split.inner
            ]
            for cfg in GRID
        ]
    ).mean(axis=1)
    if not np.isfinite(scores).all():
        raise ValueError("Invalid validation score")
    rows = []
    for cap in CAPS:
        score, budget, cfg = choose(scores, cap)
        err, base, moe = next(curve(method, cfg, data, split.train, split.test, budgets=[budget]))
        leaves = moe._mixture_num_leaves()
        if base:
            leaves += sum(t["num_leaves"] for t in base[0].dump_model()["tree_info"])
        if leaves > budget or not np.isfinite(err).all():
            raise ValueError((job, leaves, budget))
        rare = err[data.rare[split.test]] if data.rare is not None else []
        rows.append(
            [
                task,
                fold,
                cap,
                method,
                len(err),
                np.sqrt(np.mean(err**2)),
                np.mean(np.abs(err)),
                score,
                budget,
                leaves,
                *allocation(method, cfg[0], budget),
                *cfg,
                len(rare),
                np.sqrt(np.mean(rare**2)) if len(rare) else "",
            ]
        )
    return rows


def summarize(folder):
    """Pool matched outer folds, weighting each held-out row equally."""
    records = {}
    for filename in ["raw/folds", "moe", "alternate", "prefix"]:
        with (folder / f"{filename}.csv").open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["method"] not in {"moe", "alternate", "prefix"}:
                    continue
                key = (row["task"], int(row["cap"]), row["method"], int(row["fold"]))
                if key in records:
                    raise ValueError(f"Duplicate result for {key}")
                records[key] = {"test": int(row["test"]), "rmse": float(row["rmse"])}
    for task in [*TASKS, "shared"]:
        for cap in CAPS:
            result = {"task": task, "cap": cap}
            reference = None
            for method in ["moe", "alternate", "prefix"]:
                rows = [records[task, cap, method, fold] for fold in range(FOLDS.get(task, 5))]
                result[method] = pool(rows, "rmse")
                if reference is None:
                    reference = rows
                    continue
                if [r["test"] for r in rows] != [r["test"] for r in reference]:
                    raise ValueError(f"Unmatched test sizes for {task}")
                result[f"{method}_pct"] = 100 * (result[method] / result["moe"] - 1)
                result[f"{method}_wins"] = sum(a["rmse"] < b["rmse"] for a, b in zip(rows, reference, strict=True))
            yield result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=["alternate", "prefix", "moe", "summary"])
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--folder", type=Path, default=Path("benchmark-output"), help="Input directory for summary")
    args = parser.parse_args()
    if args.method == "summary":
        rows = list(summarize(args.folder))
        summary = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
        summary.writeheader()
        summary.writerows(rows)
        return
    check_build(args.method)
    tasks = ["shared"] if args.method == "moe" else [*TASKS, "shared"]
    jobs = [(args.method, task, i) for task in tasks for i in range(FOLDS.get(task, 5))]
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        "task fold cap method test rmse mae inner_rmse budget leaves prefix rounds max_leaves rate min_rows rare_n rare_rmse".split()
    )
    with ProcessPoolExecutor(args.jobs) as pool:
        for rows in pool.map(evaluate, jobs):
            writer.writerows(rows)
            sys.stdout.flush()


if __name__ == "__main__":
    main()
