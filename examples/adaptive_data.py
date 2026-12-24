"""Re-use archived train/validation/test boundaries. No model selection on outer labels."""

from functools import lru_cache
from pathlib import Path

import benchmark_tasks
import numpy as np
import pandas as pd
import switching_tasks

ROOT = Path(__file__).resolve().parents[1]
SYNTHETIC = ("visible", "late", "curved", "constant", "latent", "quadratic")
REAL = (*switching_tasks.REAL, *benchmark_tasks.SOURCES)


@lru_cache(maxsize=2)
def archive(task):
    if task in switching_tasks.REAL:
        return switching_tasks.load(task, 0)
    return benchmark_tasks.load(task)


def jobs(real=False, first=500, count=10):
    if not real:
        return [
            (task, i, 8, 0.15, 5, 4096)
            for task in SYNTHETIC
            for i in range(first, first + count)
        ]
    a = pd.read_csv(ROOT / "bench_results/switching_v1/folds.csv")
    b = pd.read_csv(ROOT / "bench_results/regression_v4/raw/folds.csv")
    tab = pd.concat([a, b[(b.cap == 4096) & (~b.centered)]])
    return [
        (
            r.task,
            int(r.fold),
            int(r.max_leaves),
            float(r.rate),
            int(r.min_rows),
            int(r.budget),
        )
        for r in tab[tab.task.isin(REAL) & (tab.method == "moe")].itertuples()
    ]


def data(task, fold):
    if task in REAL:
        d = archive(task)
        return d.x, d.y, d.splits[fold]
    d = switching_tasks.synthetic(
        task if task in switching_tasks.CONTROL else "visible", fold
    )
    x, y = d.x, d.y.copy()
    if task == "late":
        x = np.column_stack([x, x[:, 2] > 0])
        y += 200 * x[:, -1]
    elif task == "curved":
        y += 6 * ((abs(x[:, 3]) > 0.67).astype(float) - d.state) * x[:, 1]
    elif task == "quadratic":
        y += 3 * (2 * d.state - 1) * ((x[:, 1] ** 2 - 1) / np.sqrt(2) - x[:, 1])
    return x, y, d.splits[0]
