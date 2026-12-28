"""Verify matched causal splits and pool error totals. No averaging of fold RMSEs."""

import argparse
from pathlib import Path

import field_tasks as tasks
import numpy as np
import pandas as pd

REFERENCE = ("previous", "constant", "lgbm", "root", "v31", "v31_fixed", "v31_reset")
CANDIDATE = ("root_ar", "candidate", "candidate_fixed", "candidate_reset")
KEY = ["task", "lags", "fold", "method"]


def summarize(scores, *, candidate=False, changes=False):
    methods = REFERENCE + CANDIDATE if candidate else REFERENCE
    if not scores.changes.eq(changes).all():
        raise ValueError("Wrong target")
    keys = pd.MultiIndex.from_product(
        [tasks.LENGTH, (True,) if changes else (True, False), range(3), methods],
        names=KEY,
    )
    actual = scores.set_index(KEY).index
    if not actual.is_unique or len(actual) != len(keys) or not keys.isin(actual).all():
        raise ValueError("Missing or duplicate field trials")
    if (
        scores.sha256.isna().any()
        or not scores.sha256.str.fullmatch("[0-9a-f]{64}").all()
    ):
        raise ValueError("Invalid data fingerprint")
    groups = scores.groupby(["task", "fold"])
    if (groups[["sha256", "start"]].nunique() != 1).any().any():
        raise ValueError("Mismatched data")
    if (scores.n != scores.task.map(tasks.LENGTH)).any() or not np.isfinite(
        scores[["sse", "sae", "nll_sum", "start"]]
    ).all().all():
        raise ValueError("Invalid test count or score")
    if (scores[["sse", "sae"]] < 0).any().any():
        raise ValueError("Negative error total")
    labelled = scores.task.isin(tasks.LABELLED) & scores.method.str.endswith(
        ("_fixed", "_reset")
    )
    counts = scores.loc[labelled, ["correct0", "correct1", "n0", "n1"]]
    if (
        not np.isfinite(counts).all().all()
        or (counts < 0).any().any()
        or (counts.correct0 > counts.n0).any()
        or (counts.correct1 > counts.n1).any()
        or not (counts.n0 + counts.n1).eq(scores.loc[labelled, "n"]).all()
        or (scores.loc[labelled].groupby(["task", "fold"]).n0.nunique() > 1).any()
    ):
        raise ValueError("Invalid state counts")

    rows = []
    for (name, lags), block in scores.groupby(["task", "lags"]):
        starts = np.sort(block.start.unique())
        if len(starts) != 3 or np.min(np.diff(starts)) < tasks.LENGTH[name]:
            raise ValueError("Overlapping test periods")
        totals = block.groupby("method")[
            ["n", "sse", "sae", "nll_sum", "n0", "n1", "correct0", "correct1"]
        ].sum()
        for method in methods:
            r = totals.loc[method]
            balanced = (
                (r.correct0 / r.n0 + r.correct1 / r.n1) / 2 if r.n0 and r.n1 else np.nan
            )
            rows.append(
                {
                    "task": name,
                    "lags": lags,
                    "changes": changes,
                    "method": method,
                    "n": int(r.n),
                    "rmse": np.sqrt(r.sse / r.n),
                    "mae": r.sae / r.n,
                    "nll": r.nll_sum / r.n,
                    "skill_previous": 1 - r.sse / totals.loc["previous", "sse"],
                    "skill_constant": 1 - r.sse / totals.loc["constant", "sse"],
                    "balanced": balanced,
                }
            )
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--candidate", action="store_true")
    parser.add_argument("--changes", action="store_true")
    args = parser.parse_args()
    suffix = "_changes.csv" if args.changes else ".csv"
    scores = [pd.read_csv(args.folder / ("reference" + suffix))]
    if args.candidate:
        scores.append(pd.read_csv(args.folder / ("candidate" + suffix)))
    summary = summarize(
        pd.concat(scores, ignore_index=True),
        candidate=args.candidate,
        changes=args.changes,
    )
    summary.to_csv(args.folder / ("summary" + suffix), index=False)
    print(
        summary.pivot(index=["task", "lags"], columns="method", values="rmse")
        .round(5)
        .to_string()
    )


if __name__ == "__main__":
    main()
