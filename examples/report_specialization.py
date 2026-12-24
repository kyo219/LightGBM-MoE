"""Verify paired designs and aggregate scores of the mean-specialization study."""

import argparse
from pathlib import Path

import field_tasks
import numpy as np
import pandas as pd
from benchmark_specialization import NEW, OLD
from specialization_tasks import FRESH

SIZES = {**field_tasks.LENGTH, **dict.fromkeys(FRESH, 1344), "beijing": 300}


def summarize(data):
    expected = pd.MultiIndex.from_product([list(SIZES), range(3), OLD + NEW])
    actual = data.set_index(["task", "fold", "method"]).index
    if (
        not actual.is_unique
        or len(actual) != len(expected)
        or not expected.isin(actual).all()
    ):
        raise ValueError("Incomplete or repeated specialization trials")
    pairs = data.groupby(["task", "fold"])
    if (
        not data.sha256.str.fullmatch(r"[0-9a-f]{64}", na=False).all()
        or not (pairs[["sha256", "start"]].nunique() == 1).all().all()
    ):
        raise ValueError("Unpaired data or test periods")
    if (
        not np.isfinite(data[["sse", "sae", "nll_sum", "start"]]).all().all()
        or (data[["sse", "sae"]] < 0).any().any()
        or not data.n.eq(data.task.map(SIZES)).all()
    ):
        raise ValueError("Invalid score totals")
    fixed = data[data.method.isin(["tied", "fixed", "rotated", "reset", "off"])]
    if (
        not fixed.distinct.between(0, fixed.n).all()
        or not fixed.experts.between(1, 5).all()
        or (fixed.groupby(["task", "fold"]).experts.nunique() != 1).any()
    ):
        raise ValueError("Invalid fixed-structure comparison")
    for name, group in data.groupby("task"):
        if (
            np.min(np.diff(np.sort(group.start.unique())), initial=SIZES[name])
            < SIZES[name]
            or group.start.nunique() != 3
        ):
            raise ValueError("Overlapping test periods")
    totals = data.groupby(["task", "method"])[["n", "sse", "sae", "nll_sum"]].sum()
    result = totals[["n"]].copy()
    result["rmse"] = np.sqrt(totals.sse / totals.n)
    result["mae"] = totals.sae / totals.n
    result["nll"] = totals.nll_sum / totals.n
    result = result.reset_index()
    result.insert(0, "group", np.where(result.task.isin(FRESH), "new", "known"))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    data = pd.concat(
        [pd.read_csv(args.folder / f"{v}.csv") for v in ("v4", "v5")], ignore_index=True
    )
    result = summarize(data)
    result.to_csv(args.folder / "summary.csv", index=False)
    print(
        result.pivot(index=["group", "task"], columns="method", values="rmse")
        .round(5)
        .to_string()
    )
