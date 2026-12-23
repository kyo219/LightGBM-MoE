"""Give the historical estimators explicit causal lags as a post-hoc control."""

import argparse
from pathlib import Path

import lightgbm_moe as lgb
import numpy as np
import pandas as pd
from benchmark_growth_regimes import replay, rmse
from benchmark_guarded_regimes import KEY, fresh, identity, inputs, native, run
from lightgbm_moe import _regime_growth

METHODS = ("additive", "native", "regimes", "previous")


def features(x, y, parts, starts):
    """Reset both lags at each boundary without using the current response."""
    center = float(y[parts[0]].mean())
    z = np.zeros((len(y), 2 * x.shape[1] + 1))
    for ix in parts:
        start = starts[ix].copy()
        start[0] = True
        start[1:] |= np.diff(ix) != 1
        last = np.where(start, ix, ix - 1)
        z[ix] = np.column_stack([x[ix], x[last], np.where(start, center, y[last])])
    return z


def trial(job):
    x, y, parts, starts = inputs(job)
    a, v, c, t = parts
    row = identity(job, x, y, parts, starts)
    z = features(x, y, parts, starts)
    blocks = {"validation": (z[v], y[v]), "calibration": (z[c], y[c])}
    native_mean, row["rounds"] = native(z, y, np.r_[a, v], c, t)
    row["native"] = rmse(native_mean - y[t])
    additive = lgb.fit_experts(z[a], y[a], **blocks)
    row["additive"] = rmse(additive.predict(z[t]) - y[t])
    for name, fit in [
        ("regimes", lgb.fit_regimes),
        ("previous", lgb.fit_adaptive_regimes),
    ]:
        model = fit(z[a], y[a], **blocks)
        dist = replay(model, z[t], y[t], starts[t])
        row[name] = rmse(dist.mean - y[t])
    return row


def report(directory):
    logged = pd.read_csv(directory / "folds.csv")
    old = pd.read_csv(directory / "lagged.csv")
    d = logged.loc[
        logged.suite == "fresh", [*KEY, "dataset_sha256", "test", "ordered"]
    ].merge(old, on=[*KEY, "dataset_sha256", "test"], validate="one_to_one")
    assert len(d) == len(old) == len(fresh())
    rows = []
    for name, g in d.groupby("task"):
        row = {"task": name, "test": g.test.sum()}
        for method in (*METHODS, "ordered"):
            row[method] = np.sqrt(np.average(g[method] ** 2, weights=g.test))
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(directory / "lagged_summary.csv", index=False, float_format="%.12g")
    print(summary.round(5).to_string(index=False))
    for label, tasks in [
        ("all", summary.task),
        ("real", d.loc[d.group != "synthetic", "task"]),
        ("arx", summary.loc[summary.task.str.startswith("hidden_arx"), "task"]),
    ]:
        part = summary[summary.task.isin(tasks)]
        print(
            label,
            {
                method: round((part.ordered / part[method]).mean(), 6)
                for method in METHODS
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if not args.report_only:
        if hasattr(_regime_growth, "_fit_guarded"):
            parser.error("Run with the previous 35f72407 package")
        run(args.directory / "lagged.csv", trial, fresh(), args.workers)
    report(args.directory)
