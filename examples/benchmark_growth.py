"""Evaluate deployment choices on outer splits after validation is complete."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter

import numpy as np
from adaptive_data import data, jobs
from adaptive_growth import decide, fit, select


def run(job):
    task, fold, leaves, rate, minimum, budget = job
    x, y, s = data(task, fold)
    idx = np.full(len(x), -1, dtype=int)
    idx[s.train] = np.arange(len(s.train))
    assert not np.intersect1d(s.train, s.test).size
    windows = [(idx[a], idx[b]) for a, b in s.inner]
    cfg = {"leaves": leaves, "rate": rate, "minimum": minimum}
    start = perf_counter()
    options, base, selected, scores = select(
        x[s.train], y[s.train], windows, budget=budget, **cfg
    )
    elapsed = perf_counter() - start
    end2 = sum(o.experts <= 2 for o in options)
    _, selected2 = decide(scores[:end2])
    rows = []
    for i, plan in enumerate(options):
        start = perf_counter()
        model = fit(x[s.train], y[s.train], plan, **cfg)
        fit_s = perf_counter() - start
        err = model.predict(x[s.test]) - y[s.test]
        assert np.isfinite(err).all()
        rows.append(
            {
                "task": task,
                "fold": fold,
                "n": len(s.test),
                "budget": budget,
                "plan": plan.label,
                "rounds": plan.rounds,
                "base": i == base,
                "selected2": i == selected2,
                "selected": i == selected,
                "inner1": scores[i, 0],
                "inner2": scores[i, 1],
                "search_s": elapsed,
                "fit_s": fit_s,
                "rmse": np.sqrt(np.mean(err**2)),
            }
        )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--jobs", type=int, default=4)
    args = p.parse_args()
    with (
        open(args.out, "w", newline="") as stream,
        ProcessPoolExecutor(args.jobs) as pool,
    ):
        writer = None
        for rows in pool.map(run, jobs(True) + jobs()):
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
            writer.writerows(rows)
            stream.flush()
