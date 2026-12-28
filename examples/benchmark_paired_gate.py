"""Independent-row comparisons with no feedback or regime labels at prediction."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch

import numpy as np
import pandas as pd
from benchmark_field import single_forecast
from lightgbm_moe import _growing_train as train
from lightgbm_moe import growing
from lightgbm_moe._switching import _log_density
from scipy.special import logsumexp


def sample(name, seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(6000, 5))
    shift = 0.3 if name == "shift" else 0.0
    state = (x[:, 0] > shift) != (x[:, 2] > -shift)
    if name == "axis":
        state = x[:, 0] > 0
    slope = np.where(state, -2.5, 2.5) if name not in ("scale", "homogeneous") else 2.5
    scale = np.where(state, 1.0, 0.4) if name != "homogeneous" else 0.4
    y = x[:, 3] + slope * x[:, 1] + rng.normal(size=len(x)) * scale
    return x, y, state


def trial(job):
    name, seed = job
    x, y, state = sample(name, seed)
    a, b, c = 3000, 3800, 4800
    t, truth, group = x[c:], y[c:], state[c:]
    rows = []

    def record(method, mean, logp, experts=1, separation=0.0):
        rows.append(
            {
                "task": name,
                "seed": seed,
                "method": method,
                "experts": experts,
                "separation": separation,
                "mse": np.mean((mean - truth) ** 2),
                "nll": -logp.mean(),
            }
        )

    mean, scale, _ = single_forecast(x, y, (a, b, c))
    record("single", mean, _log_density(truth - mean, scale))

    def fit():
        return growing.fit(
            x[:a], y[:a], validation=(x[a:b], y[a:b]), calibration=(x[b:c], y[b:c])
        )

    # Preserve the original comparison as new structural edits are added.
    with (
        patch.object(train, "_local_partition", return_value=None),
        patch.object(train, "_rediscover", lambda model, *args: model),
    ):
        with patch.object(train, "_paired_cut", return_value=None):
            old = fit()
        paired = fit()
    for method, m in (("v6", old), ("paired", paired)):
        p = m.predict_proba(t)
        gap = np.abs(p[group].mean(0) - p[~group].mean(0)).sum() / 2
        d = m.predict_distribution(t)
        record(method, d.mean, d.logpdf(truth), m.n_experts, gap)
        if method == "paired":
            q = m.predict_proba(x[:c]).mean(0)
            means = m.predict_experts(t)
            lp = _log_density(truth[:, None] - means, m.predict_scales(t))
            record(
                "constant", means @ q, logsumexp(lp + np.log(q), axis=1), m.n_experts
            )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    jobs = [
        (name, seed)
        for name in ("xor", "shift", "axis", "scale", "homogeneous")
        for seed in range(14305, 14309)
    ]
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = [r for batch in pool.map(trial, jobs) for r in batch]
    pd.DataFrame(rows).to_csv(args.output, index=False)
