"""Measure the contribution of state-specific noise on the public feedback tasks."""

import argparse
from pathlib import Path

import accuracy_tasks as tasks
import numpy as np
import pandas as pd
from benchmark_recovery import CASES, REPLICATION, summary
from lightgbm_moe._growing_memory import linked, prepare
from lightgbm_moe._growing_train import _root
from moe_tasks import KEY, SIZES, identity
from report_single import counts


def noise_scores(frame):
    """Score a single Gaussian with the root's validation scale and causal test RMSE."""
    rows = []
    for row in frame[frame.group == "stream"].to_dict("records"):
        job = tuple(row[k] for k in KEY)
        x, y, parts, starts = tasks.sample(job)
        a, v, c, _ = parts
        fingerprint = identity(job, x, y, parts, starts)
        if any(fingerprint[k] != row[k] for k in (*SIZES, "dataset_sha256")):
            raise ValueError("Stream inputs changed")
        lag = linked(x[a], y[a])
        z, _, (valid, target), _ = prepare(x[a], y[a], (x[v], y[v]), (x[c], y[c]), lag)
        root = _root(z, y[a], valid, target)
        if root.lengths() != [row["root_trees"]] or row["memory"] != (lag is not None):
            raise ValueError("Unmatched root")
        sigma = root.scales[0]
        baseline = np.log(sigma) + 0.5 * (
            np.log(2 * np.pi) + (row["causal_root_rmse"] / sigma) ** 2
        )
        rows.append(
            {
                "task": row["task"],
                "fold": row["fold"],
                "test": row["test"],
                "root_scale": sigma,
                "root_rmse": row["causal_root_rmse"],
                "rmse": row["sequential_rmse"],
                "root_nll": baseline,
                "nll": row["sequential_nll"],
            }
        )
    result = pd.DataFrame(rows)
    keys = result.set_index(["task", "fold"]).index
    expected = {(k, f) for group, k, f in tasks.jobs() if group == "stream"}
    if not keys.is_unique or set(keys) != expected:
        raise ValueError("Missing public feedback splits")
    return result


def public(scores):
    rows = scores[
        (scores.group.isin(["grouped", "temporal"]))
        | ((scores.group == "stream") & (scores["mode"] == "sequential"))
    ]
    if rows.task.duplicated().any() or set(rows.task) != {
        *tasks.GROUPED,
        *tasks.TEMPORAL,
        *tasks.STREAMS,
    }:
        raise ValueError("Expected one result for each public task")
    records = []
    for name in ("lightgbm", "frozen", "v1", "root"):
        ratios = rows["vs_" + name]
        wins, ties, losses = counts(ratios)
        records.append(
            {
                "reference": name,
                "wins": wins,
                "ties": ties,
                "losses": losses,
                "geometric_mean": np.exp(np.log(ratios).mean()),
                "median": ratios.median(),
            }
        )
    return pd.DataFrame(records)


def paired_intervals(folder):
    """Paired percentile intervals over seeds, computed separately per condition."""

    def read(name):
        frame = pd.read_csv(folder / (name + ".csv"))
        summary(frame, seeds=REPLICATION)
        return frame.set_index(["case", "seed"]).sort_index()

    latest = read("replication")
    draws = np.random.default_rng(17).integers(
        len(REPLICATION), size=(10000, len(REPLICATION))
    )
    records = []
    for method in ("previous", "frozen"):
        baseline = read("replication_" + method)
        if not latest.onset.equals(baseline.onset):
            raise ValueError("Change times differ between methods")
        for case in CASES:
            a = latest.loc[case].rmse.to_numpy()
            b = baseline.loc[case].rmse.to_numpy()
            change = np.sqrt((a**2).mean() / (b**2).mean()) - 1
            low, high = np.percentile(
                np.sqrt((a[draws] ** 2).mean(1) / (b[draws] ** 2).mean(1)) - 1,
                [2.5, 97.5],
            )
            records.append(
                {
                    "case": case,
                    "reference": method,
                    "wins": int((a < b).sum()),
                    "change": change,
                    "low": low,
                    "high": high,
                }
            )
    return pd.DataFrame(records)


def plot_intervals(frame, path):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10.2, 5.25))
    fig.subplots_adjust(left=0.22, right=0.875, top=0.75, bottom=0.195)
    ink = "#17314b"
    fig.text(
        0.035,
        0.914,
        "How well does the mixture recover after a change?",
        weight="bold",
        size=16,
        color=ink,
    )
    fig.text(
        0.035,
        0.85,
        "Change in one-step RMSE for the growing model. Lower is better.",
        size=11,
        color="#435b70",
    )
    order = ["linear", "nonlinear", "return", "variance", "stable"]
    labels = [
        "Linear change",
        "Nonlinear change",
        "Return to original",
        "Variance only",
        "No change",
    ]
    loc = np.arange(5)[::-1]
    for i, (name, label, color) in enumerate(
        [
            ("previous", "vs. first growing model", "#086c72"),
            ("frozen", "vs. frozen fit_moe", "#b84b1e"),
        ]
    ):
        rows = frame[frame.reference == name].set_index("case").loc[order]
        y = loc + 0.17 - i * 0.34
        ax.hlines(y, 100 * rows.low, 100 * rows.high, color=color, lw=2.4)
        ax.scatter(100 * rows.change, y, s=35, c=color, label=label, zorder=3)
        for v, k in zip(rows.change, y, strict=True):
            ax.text(6, k, f"{v:+.1%}", color=color, va="center", size=10)
    ax.axvline(0, color="#657784", lw=1.2, zorder=0)
    ax.set(ylim=(-0.55, 4.55), xlim=(-60, 5), yticks=loc, yticklabels=labels)
    ticks = np.arange(-60, 1, 10)
    ax.set_xticks(ticks, [f"{t}%" for t in ticks])
    ax.grid(axis="x", color="#dce4e9", lw=0.7)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.tick_params(colors=ink, length=0, pad=8)
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(-0.015, 0.985),
        ncol=2,
        frameon=False,
        fontsize=10,
    )
    fig.text(
        0.035,
        0.043,
        "24 paired seeds per case. Bars show 95% bootstrap intervals across seeds (10,000 resamples).",
        color="#435b70",
        fontsize=10,
    )
    fig.savefig(path, dpi=144)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("growing-output"))
    root = parser.parse_args().output
    public(pd.read_csv(root / "tasks.csv")).to_csv(root / "public.csv", index=False)
    intervals = paired_intervals(root)
    intervals.to_csv(root / "intervals.csv", index=False)
    plot_intervals(intervals, root / "recovery.png")
    result = noise_scores(pd.read_csv(root / "folds.csv"))
    result.to_csv(root / "noise.csv", index=False)
    for name, group in result.groupby("task"):
        values = np.average(group[["root_nll", "nll"]], weights=group.test, axis=0)
        print(name, *values.round(5))
