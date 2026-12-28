"""Score every method on the same rows, one CSV line per task, split and method."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter

import confirmation_tasks as confirmation
import fresh_tasks as fresh
import heterogeneous_baselines as base
import heterogeneous_tasks as tasks
import numpy as np
import pandas as pd
from benchmark_gate_replay import EXTRA, GROUPED


def load(suite, name, i):
    if suite == "real":
        x, y, parts, _ = base.data(name, i, "dev")
        return x, y, parts, None, None
    if suite == "repeat":
        x, y, parts, _ = base.data(name, i, "repeat")
        return x, y, parts, None, None
    if suite == "confirm":
        return *fresh.split(name, i, source=confirmation.load), None, None
    if suite == "fresh":
        return *fresh.split(name, i), None, None
    return tasks.sample(name, i, rows=1500 if suite == "small" else 6000)


def trial(job):
    suite, name, i, methods = job
    x, y, parts, state, truth = load(suite, name, i)
    d = parts[3]
    rows = []
    for method in methods:
        start = perf_counter()
        row = base.METHODS[method](x, y, parts, state)
        info = {"suite": suite, "task": name, "fold": i, "method": method}
        if truth is not None:
            info["noise"] = np.sqrt(np.mean((y[d] - truth[d]) ** 2))
        rows.append({**info, **row, "seconds": perf_counter() - start})
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    parser.add_argument("--suite", choices=("full", "small", "real", "repeat", "fresh", "confirm"), default="full")
    parser.add_argument("--methods", nargs="+", default=list(base.METHODS))
    parser.add_argument("--tasks", nargs="+")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    names = {
        "real": GROUPED + EXTRA,
        "repeat": GROUPED + EXTRA,
        "fresh": fresh.NAMES,
        "confirm": confirmation.NAMES,
    }.get(args.suite, tasks.NAMES)
    names = args.tasks or names
    work = [(args.suite, n, i, args.methods) for n in names for i in range(args.start, args.start + args.repeats)]
    done = []
    with ProcessPoolExecutor(args.jobs) as pool:
        for rows in pool.map(trial, work):
            done += rows
            pd.DataFrame(done).to_csv(args.output, index=False)
