"""Plot each task relative to two baselines and each seeded assignment experiment."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter
from plot_field import LABELS

FRESH = {
    "steel": "Steel electricity",
    "zone3": "Tetouan, zone 3",
    "registered": "DC registered riders",
    "beijing": "Beijing PM2.5",
}
INK, TEAL, RUST = "#162F41", "#00736D", "#AA4923"


def plot(folder):
    scores = pd.read_csv(folder / "summary.csv").pivot(
        index="task", columns="method", values="rmse"
    )
    em = pd.read_csv(folder / "em.csv")
    fig = plt.figure(figsize=(12, 5.6))
    fig.text(
        0.025,
        0.916,
        "Where do specialist means help?",
        size=18,
        weight="bold",
        color=INK,
    )
    ax = fig.add_axes([0.17, 0.14, 0.35, 0.57])
    names = {**FRESH, **LABELS}
    y = np.arange(len(names))
    scores = scores.loc[list(names)]
    ax.axvspan(-33, 0, color="#EBF6F3")
    ax.axvline(0, color=INK, lw=1)
    ax.axhline(3.5, color="#91A1AD", lw=1)
    for other, title, color, shift, mark in [
        ("v4", "vs v4", TEAL, -0.14, "o"),
        ("lgbm_change", "vs change-target LightGBM", RUST, 0.14, "D"),
    ]:
        value = 100 * (scores.v5 / scores[other] - 1)
        ax.hlines(y + shift, 0, value, lw=1.5, color=color)
        ax.scatter(
            value, y + shift, color=color, s=30, marker=mark, label=title, zorder=3
        )
    ax.set(yticks=y, yticklabels=list(names.values()), ylim=(8.6, -0.6), xlim=(-33, 26))
    ax.xaxis.set_major_formatter(PercentFormatter(decimals=0))
    ax.set_xlabel("Relative change in RMSE     ·     lower is better", labelpad=9)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.42, 1.01),
        ncol=2,
        frameon=False,
        handletextpad=0.3,
    )
    fig.text(
        0.025,
        0.82,
        "Real forecasts   /   v5 on four new tasks and five known tasks",
        size=11,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.60,
        0.82,
        "Simulated regimes   /   25% of initial labels flipped",
        size=11,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.60,
        0.765,
        "Each line tracks a seed. Dots show the mean test RMSE.",
        color=INK,
        size=10,
    )
    for i, (case, title, color) in enumerate(
        [("pair", "Sign product", TEAL), ("smooth", "Smooth product", RUST)]
    ):
        bx = fig.add_axes([0.635 + i * 0.187, 0.14, 0.153, 0.515])
        data = em[em.corrupt & (em.case == case)]
        r = data.pivot(index="stride", columns="seed", values="rmse").loc[[0, 48, 1]]
        bx.plot(range(3), r, color=color, alpha=0.25, lw=1)
        bx.plot(range(3), r.mean(axis=1), color=color, marker="o", lw=2.5)
        bx.set(
            xticks=range(3),
            xticklabels=["Fixed", "Last", "Each"],
            xlim=(-0.2, 2.2),
            ylim=(0.65, 2.1),
            yticks=[0.8, 1.2, 1.6, 2.0],
        )
        if i:
            bx.set_yticklabels([])
        bx.set_title(title, color=color, size=11, weight="bold", pad=10)
        bx.grid(axis="y", color="#DAE2E8", lw=0.7)
    fig.text(
        0.81,
        0.048,
        "Assignment updates over 48 rounds",
        ha="center",
        color=INK,
        size=10,
    )
    for axis in fig.axes:
        axis.spines[:].set_visible(False)
        axis.tick_params(length=0, pad=6, colors=INK)
    fig.savefig(folder / "specialization.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    plot(parser.parse_args().folder)
