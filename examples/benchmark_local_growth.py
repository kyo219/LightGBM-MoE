"""Test the addition of local experts against matched no-local controls."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter

import benchmark_tasks
import lightgbm_moe as lgb
import numpy as np
from adaptive_data import REAL, data, jobs
from lightgbm_moe.local_growth import Linear, fit

CONTROL = ("sparse", "noise", "dense", "two", "xor", "null")


def generate(task, seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(6000, 7))
    affected = x[:, 0] > 1.5
    y = 3 * x[:, 1] + x[:, 2] + 0.5 * rng.normal(size=len(x))
    if task == "noise":
        y[affected] += 7 * rng.normal(size=affected.sum())
    elif task == "dense":
        y[affected] += 3 * x[affected, 1:].sum(1)
    elif task in ("sparse", "two"):
        y[affected] += 7 * x[affected, 3]
        if task == "two":
            y += 6 * (x[:, 4] < -1.0) * x[:, 5]
    elif task == "xor":
        affected = x[:, 0] * x[:, 4] < 0
        y += 5 * affected * x[:, 5]
    elif task != "null":
        raise ValueError(task)
    return x, y, affected


def reference(x, y, a, b, c):
    params = {
        "boosting": "mixture",
        "objective": "regression",
        "num_threads": 1,
        "seed": 917,
        "num_leaves": 8,
        "min_data_in_leaf": 8,
        "learning_rate": 0.15,
        "num_iterations": 102,
        "verbosity": -1,
        "force_col_wise": True,
    }
    model = lgb.Booster(params, lgb.Dataset(x[a], label=y[a]))
    for _ in range(102):
        model.update()
    choices = [6, 16, 26, 36, 46, 56, 66, 76, 86, 96, 102]
    best = min(
        choices,
        key=lambda n: np.mean((model.predict(x[b], num_iteration=n) - y[b]) ** 2),
    )
    return model.predict(x[c], num_iteration=best), best


def run(job):
    task, fold, confirm = job
    if task in benchmark_tasks.AUDIT:
        d = benchmark_tasks.load(task)
        x, y, s = d.x, d.y, d.splits[fold]
        a, b = s.inner[-1]
        c = s.test
        region = None
    elif task in REAL:
        x, y, s = data(task, fold)
        a, b = s.inner[-1]
        c = s.test
        region = None
    else:
        x, y, mask = generate(task, fold)
        a, b, c = np.arange(4000), np.arange(4000, 5000), np.arange(5000, 6000)
        region = mask[c]
    assert not (np.intersect1d(a, b).size or np.intersect1d(c, np.r_[a, b]).size)
    rows = []
    methods = (
        ("trees", "global", "all", "stable", "moe")
        if confirm
        else ("trees", "global", "regional", "product", "all", "moe")
    )
    for name in methods:
        start = perf_counter()
        extra = {}
        if name == "moe":
            pred, best = reference(x, y, a, b, c)
            extra["moe_rounds"] = best
        else:
            m = fit(
                x[a],
                y[a],
                x[b],
                y[b],
                ridge=name != "trees",
                local=name not in ("trees", "global"),
                product=name in ("product", "all", "stable"),
                stable=name == "stable",
                regional=name in ("regional", "all", "stable"),
            )
            pred = m.predict(x[c])
            extra["experts"] = len(m.experts)
            extra["path"] = "|".join(q["choice"] for q in m.history)
            extra["axes"] = "|".join(str(e.axis) for e in m.experts)
            extra["cuts"] = "|".join(
                f"{'>' if e.right else '<='}{e.cut:.5g}"
                if isinstance(e, Linear)
                else "soft"
                for e in m.experts
            )
            extra["coverage"] = "|".join(
                f"{(e.weight(x[c]) > 0.5).mean():.4f}" for e in m.experts
            )
        elapsed = perf_counter() - start
        err = (pred - y[c]) ** 2
        assert np.isfinite(err).all()
        row = {
            "task": task,
            "fold": fold,
            "method": name,
            "train": len(a),
            "valid": len(b),
            "test": len(c),
            "rmse": np.sqrt(err.mean()),
            "seconds": elapsed,
            **extra,
        }
        if region is not None:
            row.update(
                affected=int(region.sum()),
                local_rmse=np.sqrt(err[region].mean()),
                rest_rmse=np.sqrt(err[~region].mean()),
            )
        rows.append(row)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--confirm", action="store_true")
    args = ap.parse_args()
    seeds = range(9200, 9220) if args.confirm else range(9100, 9110)
    work = [(task, i) for task in CONTROL for i in seeds]
    work.extend(j[:2] for j in jobs(True))
    if args.confirm:
        work.extend((name, i) for name in benchmark_tasks.AUDIT for i in range(5))
    work = [(*job, args.confirm) for job in work]
    with open(args.out, "w", newline="") as f, ProcessPoolExecutor(args.jobs) as pool:
        writer = None
        for rows in pool.map(run, work):
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]) + ["moe_rounds"])
                writer.writeheader()
            writer.writerows(rows)
            f.flush()
