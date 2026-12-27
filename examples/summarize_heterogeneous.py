"""Compare one method with the others. The dataset is the unit: folds are averaged within it first."""

import argparse

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

METRICS = {"rmse": np.log, "nll": np.positive, "crps": np.log}


def differences(frame, reference, metric):
    """Per-task mean difference, log ratio for scale-dependent errors. Negative favours the reference."""
    table = METRICS[metric](frame.pivot_table(index=["task", "fold"], columns="method", values=metric, sort=False))
    table = pd.DataFrame(table)
    out = {}
    for name in table.columns.drop(reference):
        pair = table[[reference, name]].dropna()
        out[name] = pair[reference] - pair[name]
    return out


def summary(frame, reference, exclude=()):
    rows = []
    for metric in METRICS:
        used = frame[~frame.task.isin(exclude)] if metric == "nll" else frame
        for name, fold in differences(used, reference, metric).items():
            task = fold.groupby("task", sort=False).mean()
            wins, losses = (task < -1e-9).sum(), (task > 1e-9).sum()
            row = {"metric": metric, "against": name, "tasks": f"{wins}-{losses}"}
            row["folds"] = f"{(fold < -1e-9).sum()}-{(fold > 1e-9).sum()}"
            row.update(mean=task.mean(), median=task.median(), worst=task.max(), worst_task=task.idxmax())
            row["p"] = wilcoxon(task).pvalue if wins + losses > 5 else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+")
    parser.add_argument("--reference", default="shipped")
    parser.add_argument("--exclude", nargs="*", default=[], help="tasks left out of NLL because of repeated targets")
    args = parser.parse_args()
    data = pd.concat([pd.read_csv(f) for f in args.files])
    data = data.drop_duplicates(["suite", "task", "fold", "method"], keep="last")
    common = data[data.method == args.reference][["suite", "task", "fold"]]
    for suite, part in data.merge(common).groupby("suite", sort=False):
        print(f"\n{suite}")
        for metric in METRICS:
            print(metric)
            print(part.pivot_table(index="task", columns="method", values=metric, sort=False).round(3).to_string())
        print(summary(part, args.reference, args.exclude).round(4).to_string(index=False))
