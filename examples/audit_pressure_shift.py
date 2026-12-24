"""Post-hoc error breakdown by pressure, without using the slices to fit."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from benchmark_expert_value import WINDOWS, fit, rows


def breakdown(task, fold):
    x, y, parts = rows(("window", task, fold))
    a, b, c, t = parts
    current = fit(x, y, parts, "full")
    global_fit = fit(x, y, parts, "global_fit")
    low = x[:, 0] < 8
    for name, mask in [("low", low), ("rest", ~low)]:
        i = t[mask[t]]
        row = {
            "task": task,
            "fold": fold,
            "region": name,
            "train": mask[a].sum(),
            "validation": mask[b].sum(),
            "calibration": mask[c].sum(),
            "test": len(i),
        }
        if len(i):
            row["target_mean"] = y[i].mean()
            for arm, model in [("global_fit", global_fit), ("full", current)]:
                prediction = model.predict(x[i])
                row[arm + "_mean"] = prediction.mean()
                row[arm + "_sse"] = ((prediction - y[i]) ** 2).sum()
            row["local_mean"] = current.contributions(x[i])[:, 1:].sum(axis=1).mean()
        yield row


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    root = parser.parse_args().directory
    data = pd.DataFrame(
        r for task in WINDOWS for fold in range(3) for r in breakdown(task, fold)
    )
    ref = (
        pd.read_csv(root / "folds.csv", keep_default_na=False)
        .query("group == 'window'")
        .set_index(["task", "fold"])
        .sort_index()
    )
    totals = data.groupby(["task", "fold"]).sum()
    np.testing.assert_array_equal(totals.test, ref.test)
    for arm in ("global_fit", "full"):
        np.testing.assert_allclose(
            np.sqrt(totals[arm + "_sse"] / totals.test), ref[arm], rtol=1e-9
        )
    data.to_csv(root / "pressure.csv", index=False, float_format="%.12g")
