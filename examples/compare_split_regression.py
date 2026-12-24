"""Check how much independent LightGBMs can achieve on the replacement splits."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from benchmark_local_e2e import fixed, ordinary
from benchmark_replacement import SYNTHETIC, dataset, tuned_model
from report_replacement import expected_rows


def trial(job):
    task, fold = job
    x, y, (a, b, c, t) = dataset(task, fold)
    v = np.r_[b, c]
    model, rounds, cap, _ = tuned_model(x[a], y[a], x[v], y[v], method="single")
    single = model.predict(x[t], num_iteration=rounds, num_threads=1)
    control = ordinary(x, y, a, v, t, range(16, 257, 24))
    divided = fixed(x, y, a, v, t, control)
    row = {"task": task, "fold": fold, "test": len(t), "single_cap": cap}
    for name, predictions in (
        ("single", single),
        ("ordinary", control),
        ("fixed", divided),
    ):
        row[name] = np.sqrt(np.mean((predictions - y[t]) ** 2))
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    work = expected_rows(13000)
    for start in (11000, 12000):
        work.update((k, i) for k, i in expected_rows(start) if k not in SYNTHETIC)
    with ProcessPoolExecutor(args.workers) as pool:
        rows = []
        for result in pool.map(trial, sorted(work)):
            rows.append(result)
            if len(rows) % 20 == 0:
                print(len(rows), "/", len(work), flush=True)
    pd.DataFrame(rows).to_csv(args.out, index=False, float_format="%.12g")
