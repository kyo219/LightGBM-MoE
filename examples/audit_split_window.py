"""Diagnostic only. Supply the true threshold to isolate failures after discovery."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from benchmark_split_window import growing, sample, tr


def trial(job):
    name, seed = job
    x, y, (a, b, c, d), state = sample(name, seed)
    root = tr._root(x[a], y[a], x[b], y[b])
    ref = tr._rms(y[a] - y[a].mean())
    gamma = tr._split(np.ones((len(a), 1)), 0, state[a])
    cuts = ((0, 0.0),)
    gate = tr.maximize(cuts, tr.cells(cuts, x[a]), gamma, np.zeros_like(gamma))
    model, _, _ = tr._rebuild(gate, gamma, x[a], y[a], (x[b], y[b]), reference=ref)
    row = {"task": name, "fold": seed, "status": "accepted"}
    if model is None:
        row["status"] = "collapsed"
        return row
    row["trees"] = model.lengths()[0]
    for label, ix in (("validation", b), ("confirmation", c)):
        delta = tr._evaluate(model, x[ix], y[ix], ref) - tr._evaluate(
            root, x[ix], y[ix], ref
        )
        gain = tr._gain(delta)
        drop = tr._reduction(root, model, x[ix], y[ix])
        row[label + "_gain"] = gain
        row[label + "_drop"] = drop
        if row["status"] == "accepted" and (
            gain <= (2 * np.log1p(len(ix)) if label == "validation" else 0.0)
            or drop < 0
        ):
            row["status"] = label
    z = np.concatenate([a, b, c])
    final, _ = tr._finalize(
        model, x[z], y[z], train_size=len(a), length=root.lengths()[0]
    )
    m = growing.GrowingMoE(final, [])
    q = m.predict_proba(x[d])
    row["gap"] = abs(q[state[d]].mean(0) - q[~state[d]].mean(0)).sum() / 2
    p = m.predict_distribution(x[d])
    row["forced_rmse"] = np.sqrt(np.mean((p.mean - y[d]) ** 2))
    row["forced_nll"] = -p.logpdf(y[d]).mean()
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    jobs = [
        (name, start + i)
        for name in ("same", "axis")
        for start in (17401, 17501)
        for i in range(8)
    ]
    with ProcessPoolExecutor(args.jobs) as pool:
        pd.DataFrame(list(pool.map(trial, jobs))).to_csv(args.output, index=False)
