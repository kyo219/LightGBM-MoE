"""Post-hoc controls for unstable variance trees and shifts outside the fitted scales."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import lightgbm_moe as lgb
import numpy as np
import pandas as pd
from benchmark_switching_scale import KEY, gaussian, inputs, jobs, read, segments
from report_expert_value import validate
from scipy.signal import lfilter


def audit(job):
    x, y, (a, b, c, d, t), _, starts = inputs(job)
    base = lgb.fit_experts(
        x[a], y[a], validation=(x[b], y[b]), calibration=(x[c], y[c])
    )
    model = base.fit_switching(x[d], y[d])
    errors = y[d] - base.predict(x[d])
    mse = max(np.mean(errors**2), 1e-24)
    test = y[t] - base.predict(x[t])
    row = dict(zip(KEY, job, strict=True))
    row.update(
        test=len(t), before_rms=np.sqrt(mse), after_rms=np.sqrt(np.mean(test**2))
    )
    for key, cap in (("gamma", 0.0), ("bounded", 1.0)):
        params = {
            "objective": "gamma",
            "num_threads": 1,
            "num_leaves": 6,
            "learning_rate": 0.2,
            "min_data_in_leaf": 32,
            "verbosity": -1,
            "force_col_wise": True,
            "max_delta_step": cap,
        }
        booster = lgb.train(
            params, lgb.Dataset(x[d], label=errors**2 / mse + 1e-6), num_boost_round=32
        )
        ratio = booster.predict(x[t], num_threads=1)
        nll, inside, width = gaussian(test, mse * ratio)
        row[key] = nll.mean()
        row[key + "_min"] = ratio.min()
        row[key + "_coverage"] = inside.mean()
        row[key + "_width"] = width.mean()

    # Keep the fitted probabilities. Rescale both components by a common
    # factor using past squared standardized errors only, restarting at gaps.
    values = []
    for ix in segments(np.arange(len(t)), starts[t]):
        obs = t[ix]
        dist = model.filter().predict_then_observe(x[obs], y[obs])
        standardized = test[ix] ** 2 / dist.variance
        after, _ = lfilter([1 / 16], [1, -15 / 16], standardized, zi=[15 / 16])
        scale = np.sqrt(np.maximum(np.r_[1, after[:-1]], 1e-6))
        adjusted = dist.mean + test[ix] / scale
        lower, upper = dist.interval()
        values.append(
            np.column_stack(
                [
                    -dist.logpdf(y[obs]),
                    -dist.logpdf(adjusted) + np.log(scale),
                    (lower <= adjusted) & (adjusted <= upper),
                    scale * (upper - lower),
                ]
            )
        )
    row["filter"], row["rescaled"], row["rescaled_coverage"], row["rescaled_width"] = (
        np.vstack(values).mean(axis=0)
    )
    return row


def report(root):
    audit_data = read(root / "audit.csv")
    validate(audit_data, jobs)
    original = read(root / "folds.csv")
    data = original.merge(
        audit_data, on=KEY, validate="one_to_one", suffixes=("", "_audit")
    )
    for key in ("gamma", "filter", "test"):
        np.testing.assert_allclose(
            data[key], data[key + "_audit"], rtol=1e-8, atol=1e-9
        )
    summary = []
    for task, d in data.groupby("task"):
        row = {"task": task, "min_ratio": d.gamma_min.min()}
        for key in (
            "normal",
            "static",
            "filter",
            "bounded",
            "moving",
            "rescaled",
            "bounded_coverage",
            "rescaled_coverage",
            "rescaled_width",
        ):
            row[key] = np.average(d[key], weights=d.test)
        summary.append(row)
    table = pd.DataFrame(summary)
    table.to_csv(root / "audit_summary.csv", index=False, float_format="%.12g")
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if not args.report_only:
        with ProcessPoolExecutor(args.workers) as pool:
            rows = list(pool.map(audit, jobs()))
        pd.DataFrame(rows).to_csv(
            args.directory / "audit.csv", index=False, float_format="%.16g"
        )
    report(args.directory)
