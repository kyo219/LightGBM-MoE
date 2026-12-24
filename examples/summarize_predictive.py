"""Check the two sets of predictions and aggregate paired errors within each task."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from predictive_tasks import CASES, SEEDS


def read(path, version):
    frame = pd.read_csv(path / f"{version}.csv")
    keys = ["task", "fold", "method"]
    spans = {"motor": (range(3, 7), 1300), "electric": (range(2, 8), 1800)}
    spans.update({case: (SEEDS, 2000) for case in CASES})
    if frame.duplicated(keys).any() or set(frame.task) != set(spans):
        raise ValueError("Unexpected or duplicated task")
    for task, (folds, n) in spans.items():
        part = frame[frame.task == task]
        methods = {"online", "fixed", "reset", "no_age"}
        if version == "v51":
            methods.add("one")
            if task in ("motor", "electric"):
                methods.update(["level", "change", "previous"])
            if task == "motor":
                methods.update(["level_age", "change_age"])
        if (
            set(part.fold) != set(folds)
            or not part.n.eq(n).all()
            or any(set(group.method) != methods for _, group in part.groupby("fold"))
        ):
            raise ValueError(f"Incomplete comparison for {task}")
        fixed = part[part.method == "fixed"].sort_values("fold")
        reset = part[part.method == "reset"].sort_values("fold")
        np.testing.assert_allclose(
            reset.sse.to_numpy() - fixed.sse.to_numpy(),
            2 * fixed.alignment - fixed.energy,
            atol=1e-8,
        )
    return frame.assign(version=version)


def summarize(path):
    df = pd.concat([read(path, version) for version in ("v51", "v6")])
    key = ["task", "fold"]
    if not df.groupby(key)[["start", "n", "sha256"]].nunique().eq(1).all().all():
        raise ValueError("Mismatched inputs or test rows")
    df["rmse"] = np.sqrt(df.sse / df.n)
    ref = df[(df.method == "online") & (df.version == "v51")].set_index(key).rmse
    rows = []
    for (task, version, method), group in df.groupby(["task", "version", "method"]):
        errors = group.set_index(key).rmse
        diff = errors / ref.reindex(errors.index) - 1
        n = group.n.sum()
        summary = {
            "task": task,
            "version": version,
            "method": method,
            "n": n,
            "rmse": np.sqrt(group.sse.sum() / n),
            "mae": group.sae.sum() / n,
            "nll": group.nll_sum.sum() / n,
            "wins": (diff < -1e-9).sum(),
            "ties": (abs(diff) <= 1e-9).sum(),
            "losses": (diff > 1e-9).sum(),
        }
        if method == "fixed":
            for name in (
                "prior_changed",
                "shifted",
                "contrast",
                "duration",
                "shift",
                "rounds",
            ):
                summary[name] = int(group[name].sum())
            if group.n0.notna().all():
                summary["balanced_accuracy"] = 0.5 * (
                    group.correct0.sum() / group.n0.sum()
                    + group.correct1.sum() / group.n1.sum()
                )
        rows.append(summary)
    pd.DataFrame(rows).to_csv(path / "summary.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    summarize(parser.parse_args().path)
