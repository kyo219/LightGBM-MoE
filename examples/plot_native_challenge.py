"""Show every new split and the historical losses against the original EM."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from benchmark_native_challenge import combine, pooled
from matplotlib.ticker import PercentFormatter

INK = "#16334a"
TEAL = "#087967"
RUST = "#be512d"
MUTED = "#6a8091"
NAMES = {
    "PM2.5_short": "PM2.5",
    "evening": "Evening pressure",
    "evening_current": "With motor current",
    "visible": "Visible, 2 states",
    "hidden": "Hidden, 2 states",
    "equal": "Equal variance",
    "hidden_slopes3": "Hidden slopes, 3",
    "hidden_slopes4": "Hidden slopes, 4",
    "visible_curves4": "Visible curves, 4",
    "hidden_arx3": "Hidden ARX, 3",
    "hidden_arx4": "Hidden ARX, 4",
}


def setup(ax):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, colors=INK, labelsize=10, pad=7)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#e5ebef", lw=0.8)
    ax.axvline(0, color=MUTED, lw=1.2)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.invert_yaxis()


def plot(folder):
    replay = combine(folder, "replay")
    fresh = combine(folder, "fresh")
    fig = plt.figure(figsize=(12, 9))
    grid = fig.add_gridspec(2, 2, height_ratios=[5, 12], wspace=0.3)
    ax = fig.add_subplot(grid[0, :])
    bx, cx = fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1])
    fig.subplots_adjust(top=0.835, bottom=0.085, left=0.20, right=0.94, hspace=0.46)
    fig.text(
        0.035,
        0.94,
        "Sequential forecasts vs. the original EM",
        weight="bold",
        color=INK,
        fontsize=20,
    )
    fig.text(
        0.035,
        0.899,
        "RMSE change on held-out rows. Lower is better. Zero marks the original EM.",
        fontsize=11,
        color=INK,
    )
    lost = replay[replay.ordered_ref > replay.native + 1e-9].sort_values(
        ["task", "fold"]
    )
    ax.set_title(
        "Five development splits lost by the previous version",
        loc="left",
        color=INK,
        fontsize=12,
        weight="bold",
        pad=12,
    )
    old = lost.ordered_ref / lost.native - 1
    new = lost.ordered / lost.native - 1
    y = np.arange(len(lost))
    ax.hlines(y, old, new, color="#b9c8d0", lw=2)
    ax.scatter(old, y, color=MUTED, s=48, label="Previous", zorder=2)
    ax.scatter(new, y, color=TEAL, marker="D", s=42, label="Updated", zorder=3)
    ax.legend(
        frameon=False,
        ncol=2,
        loc="lower right",
        bbox_to_anchor=(1, 1),
        handlelength=1,
        columnspacing=1.5,
    )
    ax.set_yticks(
        y, [f"{r.task.replace('_', ' ').title()} / {r.fold}" for r in lost.itertuples()]
    )
    for k, change in enumerate(new):
        ax.annotate(
            f"{change:+.2%}",
            (change, k),
            xytext=(-10, 0),
            textcoords="offset points",
            ha="right",
            va="center",
            color=TEAL,
            fontsize=10,
        )
    ax.set_xlim(left=min(new) - 0.038, right=max(old) + 0.01)
    ax.set_ylim(-0.5, len(y) - 0.5)
    ax.set_xticks(np.arange(-5, 6) * 0.02)
    setup(ax)
    fig.text(0.033, 0.555, "66 new splits", weight="bold", fontsize=13, color=INK)
    tasks = [(task, g) for task, g in fresh.groupby("task", sort=False)]
    tasks.sort(key=lambda pair: pair[1].group.iloc[0] == "synthetic")
    for panel, ref, title in [
        (bx, "native", "Original inputs"),
        (cx, "native_lag", "Original EM also sees previous X and y"),
    ]:
        panel.set_title(
            title, loc="left", color=INK, fontsize=11, weight="bold", pad=12
        )
        for i, (task, g) in enumerate(tasks):
            changes = g.ordered / g[ref] - 1
            delta = pooled(g.ordered, g.test) / pooled(g[ref], g.test) - 1
            t = i + np.linspace(-0.21, 0.21, len(g))
            panel.scatter(
                changes,
                t,
                color=np.where(changes > 0, RUST, TEAL),
                alpha=0.55,
                s=24,
                edgecolors="none",
            )
            panel.scatter(
                delta,
                i,
                color=INK,
                marker="D",
                s=47,
                edgecolors="white",
                linewidths=0.7,
                zorder=3,
            )
            panel.text(
                1.015,
                i,
                f"{delta:+.1%}",
                transform=panel.get_yaxis_transform(),
                ha="left",
                va="center",
                fontsize=9,
                color=INK,
            )
        panel.axhline(3.5, color="#d7e1e8")
        panel.set_yticks(
            np.arange(len(tasks)),
            [NAMES.get(task, task) if panel is bx else "" for task, _ in tasks],
        )
        panel.set_ylim(-0.55, len(tasks) - 0.45)
        panel.set_xlim(-0.82, 0.10)
        panel.set_xticks([-0.8, -0.6, -0.4, -0.2, 0])
        setup(panel)
    bx.scatter([], [], color=TEAL, s=24, label="Win")
    bx.scatter([], [], color=RUST, s=24, label="Loss")
    bx.scatter([], [], color=INK, marker="D", s=40, label="Pooled RMSE")
    bx.legend(
        frameon=False,
        ncol=3,
        loc="lower right",
        bbox_to_anchor=(2.44, 1.1),
        handlelength=1,
        columnspacing=1.2,
    )
    fig.savefig(folder / "native.png", dpi=160, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    plot(parser.parse_args().folder)
