"""Exploratory replication across two successive past windows. Never refit on test."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from adaptive_data import data, jobs
from lightgbm_moe.local_growth import fit

ORDERED = ("metro", "metro_current", "office", "gnp", "bike", "power", "turbine")


def run(job):
    task, fold = job
    x, y, s = data(task, fold)
    (a, b), (_, c) = s.inner
    test = s.test
    assert max(a) < min(b) and max(b) < min(c) and max(c) < min(test)
    base = fit(x[a], y[a], x[b], y[b], local=False)
    candidate = fit(x[a], y[a], x[b], y[b])
    ref = (base.predict(x[c]) - y[c]) ** 2
    trial = (candidate.predict(x[c]) - y[c]) ** 2
    accepted = bool(
        candidate.experts
        and trial.mean() < 0.99 * ref.mean()
        and all(
            np.mean(v) <= 1.01 * np.mean(u)
            for u, v in zip(
                np.array_split(ref, 2), np.array_split(trial, 2), strict=True
            )
        )
    )

    def score(model):
        return np.mean((model.predict(x[test]) - y[test]) ** 2) ** 0.5

    baseline, proposal = score(base), score(candidate)
    return {
        "task": task,
        "fold": fold,
        "train": len(a),
        "select": len(b),
        "confirm": len(c),
        "test": len(test),
        "experts": len(candidate.experts),
        "accepted": accepted,
        "confirm_global": ref.mean() ** 0.5,
        "confirm_local": trial.mean() ** 0.5,
        "global": baseline,
        "local": proposal,
        "chosen": proposal if accepted else baseline,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    args = p.parse_args()
    with ProcessPoolExecutor(4) as pool:
        pd.DataFrame(
            pool.map(run, [j[:2] for j in jobs(True) if j[0] in ORDERED])
        ).to_csv(args.out, index=False)
