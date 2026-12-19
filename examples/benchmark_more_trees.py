"""Can ordinary boosting catch up if allowed up to twelve times the leaf budget?"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter

import benchmark_tasks
import lightgbm_moe as lgb
import numpy as np
import pandas as pd
from adaptive_data import data, jobs
from benchmark_local_growth import CONTROL, generate


def run(job):
    task, fold = job
    if task in CONTROL:
        x, y, affected = generate(task, fold)
        a, b, c = np.arange(4000), np.arange(4000, 5000), np.arange(5000, 6000)
    else:
        if task in benchmark_tasks.AUDIT:
            d = benchmark_tasks.load(task)
            x, y, s = d.x, d.y, d.splits[fold]
        else:
            x, y, s = data(task, fold)
        a, b = s.inner[-1]
        c = s.test
    t = perf_counter()
    scores = []
    for leaves in (8, 24):
        for rate in (0.05, 0.15):
            p = {
                "objective": "regression",
                "num_leaves": leaves,
                "learning_rate": rate,
                "min_data_in_leaf": 8,
                "lambda_l2": 0.1,
                "num_threads": 1,
                "seed": 917,
                "force_col_wise": True,
                "verbosity": -1,
                "num_iterations": 1024,
            }
            model = lgb.Booster(p, lgb.Dataset(x[a], label=y[a]))
            prev = 0
            for n in (16, 32, 64, 128, 256, 512, 1024):
                for _ in range(prev, n):
                    model.update()
                prev = n
                val_mse = np.mean((model.predict(x[b]) - y[b]) ** 2)
                scores.append((val_mse, n * leaves, n, rate, model))
    mse, cost, n, rate, m = min(scores, key=lambda row: row[:4])
    elapsed = perf_counter() - t
    err = (m.predict(x[c], num_iteration=n) - y[c]) ** 2
    row = {
        "task": task,
        "fold": fold,
        "test": len(c),
        "leaves": cost // n,
        "rounds": n,
        "rate": rate,
        "valid": mse**0.5,
        "rmse": err.mean() ** 0.5,
        "search_s": elapsed,
    }
    if task in CONTROL:
        row["region"] = err[affected[c]].mean() ** 0.5
        row["affected"] = affected[c].sum()
    return row


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    args = p.parse_args()
    work = [(k, f) for k in CONTROL for f in range(9200, 9220)]
    work.extend(j[:2] for j in jobs(True))
    work.extend((k, i) for k in benchmark_tasks.AUDIT for i in range(5))
    with ProcessPoolExecutor(5) as pool:
        pd.DataFrame(pool.map(run, work)).to_csv(args.out, index=False)
