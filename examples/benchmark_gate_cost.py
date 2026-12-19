"""Measure gate redundancy and fixed-round performance on the UCI outer splits."""

import csv
import sys
from statistics import median
from time import perf_counter

import numpy as np
from benchmark import models
from benchmark_tasks import SOURCES, load


def measure(data, split):
    train, test = split.train, split.test
    x = data.x[test]
    start = perf_counter()
    (b,) = models("moe", (8, 0.15, 30), data.x[train], data.y[train], 64)
    for _ in range(64):
        b.update()
    elapsed = perf_counter() - start
    times = []
    for _ in range(5):
        start = perf_counter()
        pred = b.predict(x, num_threads=1)
        times.append(perf_counter() - start)
    gate = b.get_gate_booster()
    raw = gate.predict(x, raw_score=True, num_threads=1)
    error = np.abs(raw.sum(axis=1)).max() if raw.ndim == 2 else ""
    prob = b.predict_regime_proba(x)
    z = raw[:, 0] if raw.ndim == 2 else raw
    discrepancy = np.max(np.abs(1 / (1 + np.exp(-2 * z)) - prob[:, 0]))
    return [
        len(test),
        gate.num_trees(),
        b._mixture_num_leaves(),
        len(b.model_to_string().encode()),
        error,
        discrepancy,
        np.sqrt(np.mean((pred - data.y[test]) ** 2)),
        elapsed,
        median(times),
    ]


if __name__ == "__main__":
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow("task fold n gate_trees leaves bytes max_logit_sum max_p_error rmse fit_s predict_s".split())
    for name in SOURCES:
        d = load(name)
        for i, s in enumerate(d.splits):
            writer.writerow([name, i, *measure(d, s)])
            sys.stdout.flush()
