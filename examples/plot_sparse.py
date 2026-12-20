"""Compare localization and the number of retained experts on six-region tasks."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from benchmark_sparse import MULTI, jobs
from report_expert_value import read, validate

PAIRS = [("dense", "full"), ("cold", "cold_full")]
TITLES = ("Usual initialization", "Initial local regression disabled")
CONDITIONS = ("Strong", "Weak + steps", "Rare")


def coverage(d, k):
    matched = d[k + "_iou"]
    adjusted = 6 * matched / np.maximum(6, d[k + "_gates"])
    return matched.mean(), adjusted.mean(), d[k + "_gates"].mean()


def draw(root):
    d = read(root / "folds.csv")
    validate(d, jobs)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.6))
    fig.subplots_adjust(left=0.149, right=0.95, bottom=0.19, top=0.72, wspace=0.32)
    ink = "#182D40"
    fig.text(
        0.035,
        0.913,
        "How closely do the experts match the six true regions?",
        fontsize=17,
        weight="bold",
        color=ink,
    )
    fig.text(
        0.035,
        0.851,
        "20 runs per setting   /   Bar length shows mean matched IoU. Dark fill counts extra experts as zeros.",
        fontsize=10,
        color=ink,
    )
    for panel, (ax, pair) in enumerate(zip(axes, PAIRS, strict=True)):
        ax.set_title(
            TITLES[panel], loc="left", weight="bold", fontsize=12, color=ink, pad=14
        )
        ax.set_xlim(0, 1)
        ax.set_ylim(8.1, -0.6)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
        ax.set_yticks([])
        ax.tick_params(axis="x", colors=ink, labelsize=9, length=0, pad=6)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#DFE5EB")
        for row, task in enumerate(MULTI):
            v = d[(d.group == "multi") & (d.task == task)]
            if not panel:
                ax.text(
                    -0.04,
                    3 * row + 0.5,
                    CONDITIONS[row],
                    ha="right",
                    va="center",
                    weight="bold",
                    color=ink,
                    size=10,
                )
            for i, k in enumerate(pair):
                y = row * 3 + i
                score, adjusted, size = coverage(v, k)
                print(
                    task,
                    k,
                    f"IoU {score:.4f} with extras {adjusted:.4f} count {size:.2f}",
                )
                color = ("#657587", "#00796B")[i]
                ax.barh(y, score, height=0.7, color=color, alpha=0.25)
                ax.barh(y, adjusted, height=0.7, color=color)
                ax.text(
                    1.03,
                    y,
                    f"{size:.2f}",
                    ha="left",
                    va="center",
                    color=color,
                    weight="bold",
                    fontsize=9,
                )
        ax.text(
            1.03, 1.02, "N", transform=ax.transAxes, weight="bold", color=ink, size=10
        )
    fig.text(0.035, 0.068, "Previous", color="#657587", weight="bold", size=10)
    fig.text(0.135, 0.068, "New", color="#00796B", weight="bold", size=10)
    fig.text(
        0.21,
        0.068,
        "N is the mean number of experts. Each true region can match at most one expert.",
        size=10,
        color=ink,
    )
    fig.savefig(root / "coverage.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    draw(parser.parse_args().directory)
