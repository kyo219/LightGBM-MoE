"""Separate the value of an input gate from a fresh affine start."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from benchmark_early_split import branch, data, grow, tr
from lightgbm_moe import growing
from lightgbm_moe._growing_chain import Gate


def trial(job):
    name, fold, suite = job
    x, y, parts, _ = data(name, fold, suite)
    a, b, _, d = parts
    z = np.concatenate(parts[:3])
    root, watch = grow(x[a], y[a], x[b], y[b])
    n = root.lengths()[0]
    assert watch.at < n and watch.candidate is not None
    pair, status, _ = branch(watch.candidate, root, x, y, parts)
    assert status == "accepted"
    ref = tr._rms(y[a] - y[a].mean())
    one, _, _ = tr._rebuild(
        Gate((), np.ones((1, 1)), 0.0),
        np.ones((len(a), 1)),
        x[a],
        y[a],
        (x[b], y[b]),
        reference=ref,
    )

    def replay(m):
        return tr._finalize(m, x[z], y[z], train_size=len(a), length=n)[0]

    pair, one = replay(pair), replay(one)
    prior = pair.gate.probabilities(x[z]).mean(0, keepdims=True)
    fixed = replace(pair, gate=Gate((), prior, 0.0))
    result = {"suite": suite, "task": name, "fold": fold, "n": len(d)}
    for label, m in (("early", pair), ("constant", fixed), ("one", one)):
        pred = growing.GrowingMoE(m, []).predict_distribution(x[d])
        result[label + "_sse"] = ((pred.mean - y[d]) ** 2).sum()
        result[label + "_nll"] = -pred.logpdf(y[d]).sum()
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    jobs = []
    for suite in ("dev", "extra", "synthetic", "repeat"):
        frame = pd.read_csv(args.folder / (suite + ".csv"))
        jobs.extend(
            (row.task, row.fold, suite)
            for row in frame.itertuples()
            if row.method == "early" and row.status == "accepted"
        )
    with ProcessPoolExecutor(args.jobs) as pool:
        pd.DataFrame(list(pool.map(trial, jobs))).to_csv(
            args.folder / "controls.csv", index=False
        )
