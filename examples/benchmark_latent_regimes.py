"""Causal, paired diagnostics for growing MoE on known but unobserved regimes."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm_moe import growing
from lightgbm_moe._switching import _log_density
from scipy.special import logsumexp

DEV = range(72100, 72104)
FRESH = range(812600, 812616)
CASES = ("joint", "volatility", "conditional", "stable")
FIT = 5600
BLOCK = 320
LAWS = (1, 2, 3, 4, 2, 5, 6, 2, 7)


def sample(seed, case):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(FIT + BLOCK * len(LAWS), 8))
    a, b, c, d = x.T[:4]
    state = np.cumsum(rng.random(len(x)) < 0.035) % 2
    noise = rng.normal(size=len(x))
    mu = 0.55 * a
    if case == "joint":
        mu += np.where(state, 1.1 * b, -1.35 * b)
        high = np.where(state, c > 0, d < 0)
    elif case == "volatility":
        high = (c > 0) != state
    elif case == "conditional":
        high = c > 0
    elif case == "stable":
        high = None
    else:
        raise ValueError(case)
    sigma = 0.48 if high is None else np.where(high, 1.28, 0.19)
    return x, mu + sigma * noise, state, noise


def attribution(model, x, y, state, prior):
    # The training block labels name states. Never find a test-set permutation.
    gamma = model.responsibilities(x[:FIT], y[:FIT])
    freq = np.array([gamma[state[:FIT] == k].mean(0) for k in range(2)])
    labels = freq.argmax(0)
    decisions = prior[:, labels == 1].sum(1) > 0.5
    return np.mean([np.mean(decisions[state[FIT:] == k] == k) for k in range(2)])


def forecast(model, x, y, state, case):
    test, target = x[FIT:], y[FIT:]
    q = model.predict_proba(test)
    errors = target[:, None] - model.predict_experts(test)
    gate = model._model.gate
    scales = (
        model.predict_scales(test) if hasattr(model, "predict_scales") else model.scales
    )
    density = _log_density(errors, scales)
    prior, _, lp = gate.infer(q, density)
    _, _, fixed_lp = gate.infer(q, _log_density(errors, model.scales))
    row = {
        "experts": model.n_experts,
        "nll": -lp.mean(),
        "flat_nll": -fixed_lp.mean(),
        "reset_nll": -logsumexp(density + np.log(q), axis=1).mean(),
        "rmse": np.mean((errors * prior).sum(1) ** 2) ** 0.5,
        "reset_rmse": np.mean((errors * q).sum(1) ** 2) ** 0.5,
    }
    if case in ("joint", "volatility"):
        row["balanced"] = attribution(model, x, y, state, prior)
    stream = model.filter()
    stream.observe(test, target)
    row["additions"] = sum(e["accepted"] for e in stream.history)
    return row


def turnover(model, x, noise):
    state = np.repeat(LAWS, BLOCK)
    target = 2.8 * x[np.arange(len(x)), state] + 0.48 * noise
    stream = model.filter()
    dist = stream.predict_then_observe(x, target)
    err = (dist.mean - target) ** 2
    events = [e for e in stream.history if e["accepted"]]
    return {
        "experts": stream.model.n_experts,
        "nll": -dist.logpdf(target).mean(),
        "rmse": err.mean() ** 0.5,
        "late_rmse": err[4 * BLOCK :].mean() ** 0.5,
        "return_rmse": err[
            np.repeat(np.isin(np.arange(len(LAWS)), [4, 7]), BLOCK)
        ].mean()
        ** 0.5,
        "additions": len(events),
        "replacements": sum(e["action"] == "replace" for e in events),
        "return_edits": sum((e["observed"] - 1) // BLOCK in (4, 7) for e in events),
    }


def trial(job):
    seed, case = job
    x, y, state, noise = sample(seed, case)
    model = growing.fit(
        x[:3400],
        y[:3400],
        validation=(x[3400:4400], y[3400:4400]),
        calibration=(x[4400:FIT], y[4400:FIT]),
    )
    rows = [dict(seed=seed, case=case, **forecast(model, x, y, state, case))]
    if case == "stable":
        rows.append(
            dict(seed=seed, case="turnover", **turnover(model, x[FIT:], noise[FIT:]))
        )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    jobs = [(s, c) for s in (FRESH if args.fresh else DEV) for c in CASES]
    with ProcessPoolExecutor(args.workers) as pool:
        data = pd.DataFrame([row for rows in pool.map(trial, jobs) for row in rows])
    print(data.groupby("case").mean().round(4).to_string())
    args.output.parent.mkdir(exist_ok=True, parents=True)
    data.to_csv(args.output, index=False)
