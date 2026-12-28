"""Hold the pair proposal and 48 trees per expert fixed. Change the E-step cadence."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import benchmark_membership as membership
import numpy as np
import pandas as pd
from lightgbm_moe._growing_train import _edits, _root
from probe_specialization import FIT, SEEDS, sample


def trial(job):
    name, seed = job
    x, y, state = sample(seed, name)
    parts = np.split(np.arange(len(x)), [3400, 4400, FIT])
    a, v, _, _ = parts
    root = _root(x[a], y[a], x[v], y[v])
    edit = next(e for e in _edits(root, x[a], y[a]) if e.seed == "interaction")
    rows = []
    for corrupt in (False, True):
        initial = edit.weights.copy()
        if corrupt:
            ix = np.random.default_rng([seed, 71]).choice(
                len(a), len(a) // 4, replace=False
            )
            initial[ix] = initial[ix, ::-1]
        for stride in (0, membership.ROUNDS, 1):
            final, score = membership.grow(edit, initial, x, y, parts, stride=stride)
            rows.append(
                {
                    "case": name,
                    "seed": seed,
                    "corrupt": corrupt,
                    "stride": stride,
                    "before": membership.accuracy(initial, state[a]),
                    "after": membership.accuracy(final, state[a]),
                    "reassigned": np.mean(initial.argmax(1) != final.argmax(1)),
                    "rmse": score["rmse"],
                    "nll": score["nll"],
                }
            )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with ProcessPoolExecutor(3) as pool:
        jobs = [(name, seed) for name in ("pair", "smooth") for seed in SEEDS]
        frame = pd.DataFrame(
            row for trial_rows in pool.map(trial, jobs) for row in trial_rows
        )
    frame.to_csv(args.output, index=False)
    print(
        frame.drop(columns="seed")
        .groupby(["case", "corrupt", "stride"])
        .mean()
        .round(5)
        .to_string()
    )
