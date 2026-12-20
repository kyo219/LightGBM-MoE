"""Reconstruct final choices from the selection scores before reading test results."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from benchmark_blend_selection import KEY, jobs
from report_expert_value import check, interval, pooled, read, validate

METHODS = ("growth", "blend", "pooled", "shared")
TIMED = ("growth", "blend", "shared")


def verify(d):
    validate(d, jobs)
    for key in (
        "compared",
        "growth_selected",
        "blend_selected",
        "pooled_replaced",
        "replaced",
    ):
        check(d[key].dtype == bool, "Invalid decision")
        check((~d[key] | d.compared).all(), "Decision without a competitor")
    for name in (*METHODS, "other"):
        values = d[[name, name + "_tail"]]
        check(
            np.isfinite(values).all().all() and (values >= 0).all().all(),
            "Invalid errors",
        )
        check((d[name + "_tail"] >= d[name] - 1e-10).all(), "Invalid tail")
        check(
            d[name + "_gates"].between(0, 4).all()
            and d[name + "_leaves"].between(0, 4096).all(),
            "Capacity exceeded",
        )
    for name in TIMED:
        cpu = d[name + "_cpu"]
        check((np.isfinite(cpu) & (cpu > 0)).all(), "Invalid time")
    scores = d[
        [
            "mae_gain",
            "mae_se",
            *(
                p + "_" + k
                for p in ("incumbent", "challenger")
                for k in ("rmse", "calibration_rmse", "calibration_mae")
            ),
        ]
    ]
    check(
        np.isfinite(scores.loc[d.compared]).all().all()
        and scores.loc[~d.compared].isna().all().all(),
        "Incorrect score coverage",
    )
    check(
        (scores.loc[d.compared].drop(columns="mae_gain") >= 0).all().all(),
        "Invalid comparison",
    )
    replaced = (
        (d.challenger_rmse < 0.99 * d.incumbent_rmse)
        & (d.mae_gain > d.mae_se)
        & (d.challenger_calibration_rmse < d.incumbent_calibration_rmse)
        & (d.challenger_calibration_mae < d.incumbent_calibration_mae)
    )
    np.testing.assert_array_equal(replaced, d.replaced)
    np.testing.assert_array_equal(d.blend_selected, d.growth_selected ^ replaced)
    np.testing.assert_array_equal(
        d.pooled_replaced, d.challenger_rmse < d.incumbent_rmse
    )
    for name, mask in [("blend", replaced), ("pooled", d.pooled_replaced)]:
        for suffix in ("", "_tail", "_leaves", "_gates"):
            expected = np.where(mask, d["other" + suffix], d["growth" + suffix])
            np.testing.assert_allclose(
                d[name + suffix], expected, rtol=1e-9, atol=1e-10
            )


def summarize(frame):
    verify(frame)
    rows = []
    for (group, task), d in frame.groupby(KEY[:2]):
        row = {
            "group": group,
            "task": task,
            "folds": len(d),
            "test": d.test.sum(),
            "compared": d.compared.sum(),
            "replaced": d.replaced.sum(),
            "pooled_replaced": d.pooled_replaced.sum(),
        }
        tail_n = (d.test + 99) // 100
        for name in METHODS:
            row[name] = pooled(d, name)
            row[name + "_tail"] = np.sqrt(
                np.average(d[name + "_tail"] ** 2, weights=tail_n)
            )
            if name in TIMED:
                row[name + "_cpu"] = d[name + "_cpu"].sum()
            if name != "growth":
                for suffix in ("", "_tail"):
                    row[name + suffix + "_pct"] = 100 * (
                        row[name + suffix] / row["growth" + suffix] - 1
                    )
        row["blend_vs_shared_pct"] = 100 * (row["blend"] / row["shared"] - 1)
        if group not in ("external", "window"):
            row["low"], row["high"] = interval(d, "blend", "growth")
        rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory
    frame = read(directory / "folds.csv")
    summary = summarize(frame)
    summary.to_csv(directory / "summary.csv", index=False, float_format="%.10g")
    for name in TIMED:
        print(name, round(frame[name + "_cpu"].sum(), 2), "CPU seconds")
    print("Improved / within 1% / worse")
    for name in ("blend", "pooled", "blend_vs_shared"):
        pct = summary[name + "_pct"]
        print(name, (pct < -1).sum(), (abs(pct) <= 1).sum(), (pct > 1).sum())
