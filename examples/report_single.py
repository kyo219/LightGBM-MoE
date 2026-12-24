"""Recompute the single LightGBM comparison from folds.csv without fitting any models."""

import argparse
from pathlib import Path

import accuracy_tasks as tasks
import numpy as np
import pandas as pd
from moe_tasks import KEY, SIZES, identity

PAIRS = [
    ("moe", "tuned"),
    ("moe", "default"),
    ("filter", "ordered"),
    ("filter", "rolling"),
    ("filter", "moe"),
]
STREAM_METRICS = ("filter", "ordered", "rolling")


def validate(data, *, check_data=False):
    jobs = list(tasks.jobs())
    by_key = data.set_index(KEY)
    if not by_key.index.is_unique or set(by_key.index) != set(jobs):
        raise ValueError("Expected every planned split exactly once")
    if not data.dataset_sha256.str.fullmatch("[0-9a-f]{64}", na=False).all():
        raise ValueError("Invalid dataset fingerprint")
    ordered = data.task.isin(tasks.ORDERED)
    for model in ("moe", "tuned", "default", *STREAM_METRICS):
        valid = ordered if model in STREAM_METRICS else np.ones(len(data), bool)
        values = data[[model + "_rmse", model + "_mae"]].to_numpy(float)
        if not np.isnan(values[~valid]).all():
            raise ValueError(f"Unexpected {model} scores")
        rmse, mae = values[valid].T
        if (
            not np.isfinite(values[valid]).all()
            or np.any(mae <= 0)
            or np.any(rmse + 1e-12 < mae)
        ):
            raise ValueError(f"Invalid {model} scores")
    if (data[SIZES] <= 0).any().any():
        raise ValueError("Empty data block")
    if check_data:
        for job in jobs:
            expected = identity(job, *tasks.sample(job))
            for field in (*SIZES, "dataset_sha256"):
                if expected[field] != by_key.at[job, field]:
                    raise ValueError(f"{job} changed {field}")


def pooled(frame, model, metric):
    values = frame[model + "_" + metric].to_numpy()
    power = 2 if metric == "rmse" else 1
    return np.average(values**power, weights=frame.test) ** (1 / power)


def counts(ratios):
    a = np.asarray(ratios)
    wins = int((a < 1 - 1e-9).sum())
    losses = int((a > 1 + 1e-9).sum())
    return wins, len(a) - wins - losses, losses


def compare(data):
    records = []
    for (group, task), frame in data.groupby(["group", "task"], sort=False):
        for method, reference in PAIRS:
            if method == "filter" and task not in tasks.ORDERED:
                continue
            ratios = frame[method + "_rmse"] / frame[reference + "_rmse"]
            wins, ties, losses = counts(ratios)
            row = {
                "group": group,
                "task": task,
                "method": method,
                "reference": reference,
                "folds": len(frame),
                "rows": frame.test.sum(),
                "fold_wins": wins,
                "fold_ties": ties,
                "fold_losses": losses,
            }
            for metric in ("rmse", "mae"):
                actual = pooled(frame, method, metric)
                baseline = pooled(frame, reference, metric)
                row[metric] = actual
                row["reference_" + metric] = baseline
                row[metric + "_ratio"] = actual / baseline
            records.append(row)
    return pd.DataFrame(records)


def summarize(table):
    records = []
    for (group, method, reference), frame in table.groupby(
        ["group", "method", "reference"], sort=False
    ):
        wins, ties, losses = counts(frame.rmse_ratio)
        row = {
            "group": group,
            "method": method,
            "reference": reference,
            "tasks": len(frame),
            "wins": wins,
            "ties": ties,
            "losses": losses,
            "worst_task": frame.loc[frame.rmse_ratio.idxmax(), "task"],
            "worst_ratio": frame.rmse_ratio.max(),
        }
        for key in ("folds", "rows", "fold_wins", "fold_ties", "fold_losses"):
            row[key] = frame[key].sum()
        for metric in ("rmse_ratio", "mae_ratio"):
            row[metric] = np.exp(np.log(frame[metric]).mean())
        records.append(row)
    return pd.DataFrame(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=Path("single-output"))
    parser.add_argument(
        "--check-data",
        action="store_true",
        help="Rebuild inputs to verify split hashes.",
    )
    args = parser.parse_args()
    data = pd.read_csv(args.root / "folds.csv")
    validate(data, check_data=args.check_data)
    table = compare(data)
    summary = summarize(table)
    table.to_csv(args.root / "tasks.csv", index=False)
    summary.to_csv(args.root / "summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
