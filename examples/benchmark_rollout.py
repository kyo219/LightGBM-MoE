"""Policy-level rollouts with time-ordered or grouped inner validation."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter

import lightgbm_moe as lgb
import numpy as np
from adaptive_data import REAL, data, jobs
from residual_discovery import grow


def decide(base, candidate):
    a, b = np.asarray(base), np.asarray(candidate)
    return bool(a.mean() > 0 and b.mean() <= 0.99 * a.mean() and np.all(b <= 1.01 * a))


def trial(x, y, test, cfg, init, fold, probes):
    leaves, rate, minimum, budget = cfg
    n = budget // (2 * leaves + 4)
    start = perf_counter()
    p = {
        "boosting": "mixture",
        "objective": "regression",
        "seed": 917,
        "verbosity": -1,
        "num_threads": 1,
        "force_col_wise": True,
        "num_leaves": leaves,
        "learning_rate": rate,
        "min_data_in_leaf": minimum,
        "num_iterations": n,
        "mixture_init": "auto" if init == "auto" else "kmeans_features",
    }
    model = lgb.Booster(p, lgb.Dataset(x, label=y))
    initial = None
    if init == "random":
        initial = np.random.default_rng(5050 + fold).integers(0, 2, len(y))
    if init == "uniform":
        initial = np.full(len(y), 0.5)
    events = grow(model, x, y, n, initial, checks=(16, 40, 80) if probes else ())
    seconds = perf_counter() - start
    return (
        model.predict(test),
        model.predict(test, num_iteration=min(64, n)),
        seconds,
        "|".join(str(t) for t, _, _, ok in events if ok),
    )


def evaluate(job):
    task, fold, *cfg = job
    x, y, s = data(task, fold)
    rows = []
    for init in ["auto"] if task in REAL else ["auto", "uniform", "random"]:
        start = perf_counter()
        scores = np.empty((2, 2, 2))
        for j, (a, b) in enumerate(s.inner):
            for k in range(2):
                pred, short, _, _ = trial(x[a], y[a], x[b], cfg, init, fold, k)
                scores[j, k] = [np.mean((v - y[b]) ** 2) ** 0.5 for v in (pred, short)]
        selected, early = [decide(scores[:, 0, i], scores[:, 1, i]) for i in range(2)]
        elapsed = perf_counter() - start
        row = {
            "task": task,
            "fold": fold,
            "init": init,
            "n": len(s.test),
            "selected": selected,
            "early": early,
            "search_s": elapsed,
        }
        for k, name in enumerate(["base", "probe"]):
            pred, _, fit, events = trial(
                x[s.train], y[s.train], x[s.test], cfg, init, fold, k
            )
            row[name] = np.mean((pred - y[s.test]) ** 2) ** 0.5
            row[name + "_fit_s"] = fit
            row[name + "_inner1"], row[name + "_inner2"] = scores[:, k, 0]
            row[name + "_short1"], row[name + "_short2"] = scores[:, k, 1]
        row["triggers"] = events
        row["chosen"] = row["probe" if selected else "base"]
        row["short"] = row["probe" if early else "base"]
        if not events:
            np.testing.assert_allclose(row["probe"], row["base"], rtol=0, atol=0)
        rows.append(row)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    tasks = jobs(True) + jobs()
    with open(args.out, "w", newline="") as f, ProcessPoolExecutor(args.jobs) as pool:
        writer = None
        for rows in pool.map(evaluate, tasks):
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
            writer.writerows(rows)
            f.flush()
