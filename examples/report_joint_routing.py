"""Check the paired cut-revision experiment and aggregate by condition."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from benchmark_joint_routing import CROSSING, jobs

KEYS = ["group", "task", "fold"]
EXTRA = ["neither", "both"]
COUNTS = ["test", "tail_n", "neither_n", "both_n"]
ABLATIONS = ["credit_only", "revision_only"]


def validate(frame):
    expected = pd.MultiIndex.from_tuples(jobs(), names=KEYS)
    if not frame.set_index(KEYS).index.sort_values().equals(expected.sort_values()):
        raise ValueError("Missing, duplicate or unexpected split")
    if not (frame.test.gt(0) & frame.tail_n.eq((frame.test + 99) // 100)).all():
        raise ValueError("Invalid test size")
    cross = frame.task.isin(CROSSING)
    subgroups = frame.loc[cross, ["neither_n", "both_n"]]
    if (
        not (subgroups > 0).all().all()
        or (subgroups.sum(axis=1) > frame.loc[cross, "test"]).any()
    ):
        raise ValueError("Invalid overlap counts")
    if not frame.leaves.between(0, 4096).all():
        raise ValueError("Invalid leaf count")
    for columns, part in [(["rmse", "tail"], frame), (EXTRA, frame[cross])]:
        values = part[columns].to_numpy()
        if not np.isfinite(values).all() or (values <= 0).any():
            raise ValueError("Invalid scores")


def pair(before, after):
    for frame in (before, after):
        validate(frame)
    ablations = after.loc[after.group.isin(["case", "boundary"]), ABLATIONS].to_numpy()
    if not np.isfinite(ablations).all() or (ablations <= 0).any():
        raise ValueError("Missing ablation")
    joined = before.merge(
        after, on=KEYS + COUNTS, validate="one_to_one", suffixes=("_before", "_after")
    )
    if len(joined) != len(before):
        raise ValueError("Mismatched row counts")
    return joined


def summarize(frame):
    rows = []
    for (group, task), part in frame.groupby(["group", "task"]):
        ratio = 100 * (part.rmse_after / part.rmse_before - 1)
        row = {
            "group": group,
            "task": task,
            "folds": len(part),
            "test": part.test.sum(),
            "revised_models": (part.revised > 0).sum(),
            "better_1pct": (ratio < -1).sum(),
            "worse_1pct": (ratio > 1).sum(),
            "worst_pct": ratio.max(),
            "worst_fold": part.loc[ratio.idxmax(), "fold"],
        }
        metrics = {"rmse": "test", "tail": "tail_n"}
        if task in CROSSING:
            metrics.update(neither="neither_n", both="both_n")
        for metric, count in metrics.items():
            for variant in ("before", "after"):
                name = f"{metric}_{variant}"
                row[name] = np.sqrt(np.average(part[name] ** 2, weights=part[count]))
            row[metric + "_pct"] = 100 * (
                row[metric + "_after"] / row[metric + "_before"] - 1
            )
        if group in ("case", "boundary"):
            for name in ABLATIONS:
                row[name] = np.sqrt(np.average(part[name] ** 2, weights=part.test))
        if group in ("boundary", "series"):
            index = np.random.default_rng(917).integers(
                len(part), size=(5000, len(part))
            )
            before = (part.rmse_before**2 * part.test).to_numpy()[index].sum(1)
            after = (part.rmse_after**2 * part.test).to_numpy()[index].sum(1)
            row["low"], row["high"] = np.quantile(
                100 * (np.sqrt(after / before) - 1), [0.025, 0.975]
            )
        rows.append(row)
    return pd.DataFrame(rows)


def read(path):
    # One dataset is literally named "null".
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--before", type=Path)
    parser.add_argument("--after", type=Path)
    args = parser.parse_args()
    path = args.directory / "folds.csv"
    if args.before and args.after:
        pair(read(args.before), read(args.after)).to_csv(
            path, index=False, float_format="%.12g"
        )
    elif args.before or args.after:
        parser.error("Pass both --before and --after")
    frame = read(path)
    for suffix in ("_before", "_after"):
        validate(
            frame[[*KEYS, *COUNTS, *(k for k in frame if k.endswith(suffix))]].rename(
                columns=lambda k, suffix=suffix: k.removesuffix(suffix)
            )
        )
    summarize(frame).to_csv(
        args.directory / "summary.csv", index=False, float_format="%.10g"
    )
