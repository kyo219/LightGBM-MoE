"""Post-hoc comparisons with earlier algorithms and known conditional means."""

import argparse
import copy
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import lightgbm_moe as lgb
import numpy as np
import pandas as pd
from benchmark_lagged_inputs import features
from benchmark_regime_opening import (
    MATCH,
    evaluate,
    groups,
    online,
    paired,
    rmse,
    sample,
)
from benchmark_regimes import native

STABLE = ("single", "scale", "weak", "iid", "iid3")


def diagnostic(group):
    """Issue forecasts on the actual sequence. Only then remove outcome noise for scoring."""
    (job,) = group
    x, y, parts, starts = sample("opening_test", job)
    a, v, c, t = parts
    opts = {"validation": (x[v], y[v]), "calibration": (x[c], y[c])}
    model = lgb.fit_adaptive_regimes(x[a], y[a], **opts)
    if not hasattr(model, "_extended"):
        raise RuntimeError("Use the new package for the conditional mean diagnostic")
    previous = copy.copy(model)
    previous._opening = previous._calibration = None
    additive = lgb.fit_experts(x[a], y[a], **opts)
    pred = {
        "rmse": model.filter().predict_then_observe(x[t], y[t]).mean,
        "previous_rmse": previous.filter().predict_then_observe(x[t], y[t]).mean,
        "adaptive_stream": additive.adaptive_stream().predict_then_observe(x[t], y[t]),
    }
    task = job[1]
    target = 0.4 + 1.5 * x[t, 0] - 0.8 * x[t, 1]
    if task == "weak":
        target += 0.025 * x[t, 2:].sum(axis=1)
    elif task in ("iid", "iid3"):
        probs = [0.65, 0.35] if task == "iid" else [0.2, 0.35, 0.45]
        target += (np.linspace(-2.1, 2.7, len(probs)) @ probs) * x[t, 2]
    row = online.native.identity(job, x, y, parts, starts)
    for name, mu in pred.items():
        row[name] = rmse(mu - y[t])
        row["mean_" + name] = rmse(mu - target)
    row["omitted"] = -1
    if model._opening:
        row["omitted"] = model.history[-1]["coefficients"][1:].count(0)
    return row


def compare_means(pool, out):
    cases = [g for g in groups("opening_test") if g[0][1] in STABLE]
    data = pd.DataFrame(list(pool.map(diagnostic, cases)))
    trial = pd.read_csv(out / "opening_test.csv")
    matched = paired(trial[trial.task.isin(STABLE)], data)
    for key in ("rmse", "previous_rmse", "adaptive_stream"):
        np.testing.assert_allclose(matched[key + "_x"], matched[key + "_y"], rtol=1e-10)
    data.drop(columns=["rmse", "previous_rmse", "adaptive_stream"]).to_csv(
        out / "means.csv", index=False, float_format="%.17g"
    )


def run(pair):
    suite, (job,) = pair
    x, y, parts, starts = sample(suite, job)
    a, v, c, t = parts
    model = lgb.fit_adaptive_regimes(
        x[a], y[a], validation=(x[v], y[v]), calibration=(x[c], y[c])
    )
    if hasattr(model, "_extended"):
        raise RuntimeError("Run with the preceding wheel (85139a71)")
    row = online.native.identity(job, x, y, parts, starts)
    old = evaluate(model, x[t], y[t], starts[t])
    row.update({"wheel_" + k: v for k, v in old.items()})
    for name, data in (("native", x), ("native_lag", features(x, y, parts, starts))):
        pred, rounds = native(data, y, np.r_[a, v], c, t)
        row[name] = rmse(pred - y[t])
        row[name + "_rounds"] = rounds
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--report", action="store_true")
    mode.add_argument("--means", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(args.workers) as pool:
        if args.means:
            compare_means(pool, args.out)
            return
        for suite in ("opening_test", "sensor"):
            file = args.out / f"{suite}_controls.csv"
            if args.report:
                data = paired(pd.read_csv(args.out / f"{suite}.csv"), pd.read_csv(file))
                for metric in ("rmse", "nll", "coverage90"):
                    diff = data[f"previous_{metric}"] - data[f"wheel_{metric}"]
                    print(
                        suite, metric, "maximum absolute difference", diff.abs().max()
                    )
                for ref in ("native", "native_lag"):
                    delta = data.rmse - data[ref]
                    print(
                        suite,
                        ref,
                        "wins",
                        sum(delta < -1e-9),
                        "losses",
                        sum(delta > 1e-9),
                    )
            else:
                rows = pool.map(run, [(suite, g) for g in groups(suite)])
                data = pd.DataFrame(list(rows))
                if (
                    data.duplicated(MATCH).any()
                    or not np.isfinite(data.select_dtypes("number")).all().all()
                ):
                    raise ValueError("Invalid control results")
                data.to_csv(file, index=False, float_format="%.17g")
                print(suite, len(data), flush=True)


if __name__ == "__main__":
    main()
