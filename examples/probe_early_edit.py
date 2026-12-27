"""Test detection before tree one and an early split as an edit to the existing structure."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from benchmark_early_split import branch, data, detect, grow, growing, tr


def trial(job):
    name, i, suite = job
    x, y, parts, _ = data(*job)
    a, b, c, d = parts
    root, watch = grow(x[a], y[a], x[b], y[b])
    length = root.lengths()[0]
    z = np.concatenate(parts[:3])
    zero = detect(x[a], y[a] - y[a].mean()) if len(a) >= 100 else None
    row = {"task": name, "fold": i, "suite": suite, "n": len(d)}

    def measure(label, m):
        fitted, _ = tr._finalize(m, x[z], y[z], train_size=len(a), length=length)
        p = growing.GrowingMoE(fitted, []).predict_distribution(x[d])
        row[label + "_sse"] = np.sum((p.mean - y[d]) ** 2)
        row[label + "_nll"] = -p.logpdf(y[d]).sum()

    initial, row["zero_status"], _ = branch(zero, root, x, y, parts)
    measure("zero", initial)
    early = watch.candidate if watch.at < length else None
    if zero is not None and early is not None:
        row["same_columns"] = tuple(j for j, _ in early[0]) == tuple(
            j for j, _ in zero[0]
        )
        row["different_rows"] = np.count_nonzero(early[1] != zero[1])
    candidate, status, _ = branch(early, root, x, y, parts)
    row["edit"] = "ineligible"
    if status == "accepted":
        with patch.object(tr, "_root", return_value=root):
            current, _ = tr._search(x[a], y[a], (x[b], y[b]), (x[c], y[c]))
        ref = tr._rms(y[a] - y[a].mean())
        for label, ix in (("validation", b), ("confirmation", c)):
            delta = tr._evaluate(candidate, x[ix], y[ix], ref) - tr._evaluate(
                current, x[ix], y[ix], ref
            )
            row[label + "_gain"] = tr._gain(delta)
            row[label + "_mse_drop"] = tr._reduction(current, candidate, x[ix], y[ix])
            if row[label + "_gain"] <= 0 or row[label + "_mse_drop"] < 0:
                row["edit"] = label
                break
        else:
            row["edit"] = "accepted"
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    jobs = []
    for suite in ("dev", "extra", "synthetic", "repeat"):
        d = pd.read_csv(args.folder / (suite + ".csv"))
        jobs.extend(
            (r.task, r.fold, suite) for r in d.itertuples() if r.method == "root"
        )
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = list(pool.map(trial, jobs))
    pd.DataFrame(rows).to_csv(args.folder / "zero.csv", index=False)
