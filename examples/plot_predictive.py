"""Visualize paired holdouts and the separate experiment with 25% seed corruption."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

INK = "#142F43"
TEAL = "#08746E"
GOLD = "#BB5C23"
NAMES = {
    "motor": "Motor current",
    "electric": "Household power",
    "slope": "Slope",
    "weak": "Weak slope",
    "swap": "Input switches",
    "separate": "Separate scale",
    "stationary": "Stationary",
    "scale": "Scale only",
    "iid": "Independent",
}


def plot(path):
    data = pd.read_csv(path / "summary.csv")
    scores = (
        data[data.method == "online"]
        .pivot(index="task", columns="version", values="rmse")
        .loc[list(NAMES)]
    )
    diff = 100 * (scores.v6 / scores.v51 - 1)
    fig = plt.figure(figsize=(12.6, 5.8), facecolor="white")
    fig.text(
        0.035,
        0.908,
        "When does learning the next regime improve the mean?",
        color=INK,
        fontsize=19,
        weight="bold",
    )
    fig.text(
        0.035, 0.809, "Forecast error vs. v5.1", color=INK, fontsize=14, weight="bold"
    )
    fig.text(
        0.035, 0.76, "Online RMSE change   /   Lower is better", color=INK, fontsize=10
    )
    ax = fig.add_axes([0.158, 0.108, 0.286, 0.592])
    ax.axhspan(-0.5, 1.5, color="#EEF5F4")
    ax.axvline(0, lw=1, color=INK)
    for i, d in enumerate(diff):
        color = TEAL if d < -1e-7 else (GOLD if d > 1e-7 else "#70808B")
        ax.plot([0, d], [i, i], lw=3, color=color, solid_capstyle="round")
        ax.scatter([d], [i], s=33, color=color, zorder=4)
        ax.text(
            max(d, 0) + 0.85,
            i,
            f"{d:+.1f}%" if abs(d) > 1e-7 else "tie",
            va="center",
            color=color,
            fontsize=10,
        )
    ax.set_yticks(range(len(NAMES)), NAMES.values())
    ax.set_ylim(len(NAMES) - 0.5, -0.5)
    ax.set_xlim(min(-10, diff.min() - 2), max(diff.max(), 0) + 6)
    ax.xaxis.set_major_formatter(PercentFormatter(100, 0))
    ax.grid(axis="x", color="#E6E8ED", lw=0.8)
    ax.set_axisbelow(True)
    fig.text(
        0.523,
        0.809,
        "After flipping 25% of initial assignments",
        color=INK,
        fontsize=14,
        weight="bold",
    )
    fig.text(
        0.523,
        0.76,
        "Separate simulation   /   24 trees per expert   /   Lower is better",
        color=INK,
        fontsize=10,
    )
    ablation = pd.read_csv(path / "em.csv")
    table = (
        ablation[ablation.corrupt.eq(True)].groupby(["task", "arm"])[["sse", "n"]].sum()
    )
    table = np.sqrt(table.sse / table.n).unstack()
    right = fig.add_axes([0.588, 0.147, 0.373, 0.545])
    for task, color, mark in zip(
        list(NAMES)[2:6],
        [TEAL, GOLD, "#5C62A5", INK],
        ["o", "s", "D", "^"],
        strict=True,
    ):
        series = table.loc[task, ["frozen", "affine", "trees"]]
        right.plot(
            range(3),
            series,
            color=color,
            marker=mark,
            label=NAMES[task],
            lw=2,
            markersize=6,
        )
    right.set_xticks(range(3), ["Fixed", "First 6 EM steps", "Every round"])
    right.set_ylabel("Test RMSE", color=INK)
    right.set_xlim(-0.12, 2.12)
    right.grid(axis="y", color="#E6E8ED", lw=0.8)
    right.legend(loc="upper right", frameon=False, fontsize=9, labelcolor=INK)
    for axis in (ax, right):
        axis.spines[:].set_visible(False)
        axis.tick_params(length=0, labelcolor=INK, pad=7)
    fig.text(
        0.035,
        0.017,
        "Shading marks the two field tasks. All other rows are simulations.",
        color=INK,
        fontsize=9,
    )
    fig.text(
        0.523,
        0.017,
        "Expert assignments are updated during training. All arms filter at test time.",
        color=INK,
        fontsize=9,
    )
    fig.savefig(path / "predictive.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    plot(parser.parse_args().path)
