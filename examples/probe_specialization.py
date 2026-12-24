"""Mean switching controls. Fit from a single tree ensemble without regime labels."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from benchmark_field import frozen
from benchmark_latent_regimes import FIT, attribution
from lightgbm_moe import growing
from lightgbm_moe._growing_memory import design
from probe_interaction_birth import sample

CASES = ("pair", "smooth", "single", "stable", "static_product", "momentum")
SEEDS = range(590400, 590410)


def series(seed, case):
    if case == "static_product":
        x, y, state = sample(seed, "stable")
        return x, y + 2 * np.sign(x[:, 0] * x[:, 1]), state
    if case != "momentum":
        return sample(seed, case)
    rng = np.random.default_rng(seed)
    values = np.zeros(FIT + 2003)
    high = np.cumsum(rng.random(len(values)) < 0.02) % 2
    for i in range(3, len(values)):
        drift = (0.75 if high[i] else -0.75) * (values[i - 1] - values[i - 2])
        values[i] = (
            0.85 * values[i - 1] + drift + rng.normal(scale=1 if high[i] else 0.2)
        )
    return (
        np.column_stack([values[:-3], values[2:-1], values[1:-2]]),
        values[3:],
        high[3:],
    )


def run(job):
    case, seed = job
    x, y, state = series(seed, case)
    model = growing.fit(
        x[:3400],
        y[:3400],
        validation=(x[3400:4400], y[3400:4400]),
        calibration=(x[4400:FIT], y[4400:FIT]),
    )
    target = y[FIT:]
    features = design(x[FIT:], model._lag, y=target)
    means, scales, probs, q = frozen(model._model, features, target)
    dist = growing._distribution(means, probs, scales)
    return {
        "case": case,
        "seed": seed,
        "experts": model.n_experts,
        "proposed": any(e.get("seed") == "interaction" for e in model.history),
        "adjusted": getattr(model._model, "response", None) is not None,
        "balanced": attribution(model, x, y, state, probs)
        if case not in ("stable", "static_product")
        else np.nan,
        "mse": np.mean((dist.mean - target) ** 2),
        "reset_mse": np.mean(((means * q).sum(1) - target) ** 2),
        "nll": -dist.logpdf(target).mean(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    jobs = [(case, seed) for seed in SEEDS for case in CASES]
    with ProcessPoolExecutor(args.workers) as pool:
        data = pd.DataFrame(pool.map(run, jobs))
    data.to_csv(args.output, index=False)
    rows = data.drop(columns="seed").groupby("case").mean()
    for key in ["mse", "reset_mse"]:
        rows[key.replace("mse", "rmse")] = np.sqrt(rows.pop(key))
    print(rows.round(5).to_string())
