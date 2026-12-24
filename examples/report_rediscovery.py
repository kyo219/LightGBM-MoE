"""Summarize paired test errors and show when rediscovery finds a second region."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def load(folder, name):
    frame = pd.read_csv(folder / f"{name}.csv", keep_default_na=False, na_values=[""])
    assert not frame.duplicated(["task", "fold"]).any()
    return frame


def report(table, methods, reference):
    rows = []
    for name, group in table.groupby("task"):
        errors = {
            method: np.sqrt(np.average(group[method] ** 2, weights=group.test))
            for method in methods
        }
        method = methods[-1]
        ratio = group[method] / group[reference]
        row = {
            "task": name,
            **errors,
            "change_pct": 100 * (errors[method] / errors[reference] - 1),
            "wins": (ratio < 0.99).sum(),
            "losses": (ratio > 1.01).sum(),
        }
        if group.fold.min() >= 9500:
            # Paired resampling over complete synthetic series, never individual rows.
            indices = np.random.default_rng(808).integers(
                len(group), size=(5000, len(group))
            )
            trial = group[method].to_numpy()[indices]
            base = group[reference].to_numpy()[indices]
            change = np.sqrt((trial**2).sum(1) / (base**2).sum(1)) - 1
            row["low"], row["high"] = np.quantile(100 * change, [0.025, 0.975])
        rows.append(row)
    print(pd.DataFrame(rows).round(4).to_string(index=False, na_rep=""))


def plot(data, folder):
    subset = data[data.task == "overlap"].copy()
    assert len(subset) == 40
    unseen = subset.initial_iou < 0.2
    found = unseen & (subset.rescan_iou >= 0.5)
    better = (subset.rescan < 0.99 * subset.frozen).sum()
    worse = (subset.rescan > 1.01 * subset.frozen).sum()
    colors = np.where(found, "#008678", np.where(unseen, "#c74a20", "#3561a6"))
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.2, 5.4))
    fig.subplots_adjust(left=0.09, right=0.97, bottom=0.21, top=0.75, wspace=0.32)
    fig.text(
        0.05,
        0.925,
        "Can a later expert recover the weaker region?",
        fontsize=17,
        weight="bold",
    )
    fig.text(
        0.05,
        0.86,
        "Two overlapping effects   /   40 paired simulations   /   Held-out predictions",
        fontsize=11,
    )
    left.set_title(
        f"Recovered in {found.sum()} of {unseen.sum()} initial misses",
        loc="left",
        weight="bold",
    )
    left.axvspan(0, 0.2, color="#e7f1f1")
    left.axhline(0.5, color="#637585", lw=1, ls="--")
    left.set(
        xlabel="Best initial gate overlap",
        ylabel="Best retained overlap after rescanning",
    )
    right.set_title(
        f"RMSE fell in {better} runs and rose in {worse} (>1%)",
        loc="left",
        weight="bold",
    )
    right.set(xlabel="RMSE with frozen gates", ylabel="RMSE after rescanning")
    for ax, x, y, limits in (
        (left, "initial_iou", "rescan_iou", (-0.04, 1.05)),
        (right, "frozen", "rescan", (0.95, 2.5)),
    ):
        ax.set(xlim=limits, ylim=limits)
        ax.grid(alpha=0.18)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.plot(limits, limits, color="#92a0b0", lw=1, zorder=1)
        ax.scatter(
            subset[x],
            subset[y],
            c=colors,
            s=47,
            edgecolors="white",
            linewidths=0.75,
            zorder=2,
        )
    fig.text(0.05, 0.072, "Initial overlap below 0.2", fontsize=10, weight="bold")
    fig.text(0.315, 0.072, "Recovered (≥0.5)", color="#008678", weight="bold")
    fig.text(0.50, 0.072, "Missed", color="#c74a20", weight="bold")
    fig.text(0.62, 0.072, "All other simulations", color="#3561a6", weight="bold")
    fig.text(
        0.05,
        0.023,
        "Overlap is the Jaccard index for gate weights above 0.5. Each dot represents one test series.",
        fontsize=9,
    )
    fig.savefig(folder / "rediscovery.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    methods = ["trees", "fixed", "shared", "previous", "adaptive"]
    report(load(args.folder, "e2e"), methods, "shared")
    if (args.folder / "transfer.csv").exists():
        report(
            load(args.folder, "transfer"),
            [*methods[:-1], "frozen", "adaptive"],
            "shared",
        )
    data = load(args.folder, "rediscovery")
    report(data, ["shared", "frozen", "rescan"], "frozen")
    plot(data, args.folder)
