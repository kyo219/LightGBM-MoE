"""Can the filter find dynamics when marginal means and variances agree?

Restrict the comparison to the learned emission and gate, without online edits.
Pre-observation state names come from the fitted slopes, never from test labels.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from benchmark_field import frozen
from lightgbm_moe import growing

CASES = {
    "opposite": (0.88, 0.03),
    "weak": (0.60, 0.03),
    "fast": (0.88, 0.15),
    "steady": (0.88, 0.0),
    "iid": (0.0, 0.0),
}


def trial(job):
    case, seed = job
    rng = np.random.default_rng(seed)
    rho, rate = CASES[case]
    x = rng.normal(size=(6200, 4))
    state = (1 + np.cumsum(rng.random(len(x)) < rate)) % 2
    noise = rng.normal(scale=0.5, size=len(x))
    for i in range(1, len(x)):
        noise[i] += rho * (2 * state[i] - 1) * noise[i - 1]
    y = 1.2 * x[:, 0] + noise
    m = growing.fit(
        x[:2600],
        y[:2600],
        validation=(x[2600:3500], y[2600:3500]),
        calibration=(x[3500:4400], y[3500:4400]),
    )
    x, y, state = x[4400:], y[4400:], state[4400:]
    row = {
        "case": case,
        "seed": seed,
        "experts": m.n_experts,
        "split": any(
            e.get("seed") == "innovation" and e["accepted"] for e in m.history
        ),
    }
    means, _, prior, reset = frozen(m._model, x, y)
    old, _, original, _ = frozen(replace(m._model, innovation=None), x, y)
    for key, pred in (
        ("conditional", means * prior),
        ("reset", means * reset),
        ("no_ar", old * original),
    ):
        row[key + "_mse"] = np.mean((pred.sum(1) - y) ** 2)
    if rate:
        law = m.innovation_parameters
        # Include failures to discover a pair. A one-class forecast scores 0.5.
        pred = np.zeros_like(state) if law is None else prior @ (law[:, 0] > 0) > 0.5
        row["balanced"] = np.mean([(pred[state == i] == i).mean() for i in (0, 1)])
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    jobs = [(case, seed) for case in CASES for seed in range(807960, 807970)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        scores = pd.DataFrame(pool.map(trial, jobs))
    scores.to_csv(args.output, index=False)
    result = scores.drop(columns="seed").groupby("case").mean()
    for method in ["conditional", "reset", "no_ar"]:
        result[method + "_rmse"] = np.sqrt(result.pop(method + "_mse"))
    print(result.round(5).to_string())
