"""Plot per-fold and pooled RMSE changes for the public-data comparisons."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgb
from matplotlib.patches import Rectangle
from report_single import compare, validate

LABEL = {
    "auto": "Automobile price",
    "concrete": "Concrete",
    "estate": "Real estate",
    "fires": "Forest fires",
    "grade": "Student grades",
    "heat": "Heating load",
    "machines": "CPU performance",
    "mpg": "Auto MPG",
    "naval": "Naval propulsion",
    "plant": "Power plant",
    "rent": "Median rent",
    "wine": "Wine quality",
    "bike": "Bike rentals",
    "power": "Tetouan power",
    "turbine": "Gas turbine",
    "metro_current": "MetroPT-3",
    "office": "Office CO₂",
    "steel": "Steel energy",
    "gnp": "Real GNP",
}
GROUPS = [
    ("grouped", "GROUPED HOLDOUT", "tuned"),
    ("temporal", "TIME HOLDOUT", "tuned"),
    ("stream", "ONE-STEP FORECAST", "ordered"),
]


def change(value):
    pct = (value - 1) * 100
    if abs(pct) < 1e-7:
        return "0%"
    if abs(pct) < 0.01:
        return f"{pct:+.3f}%"
    return f"{pct:+.2f}%" if abs(pct) < 1 else f"{pct:+.1f}%"


def plot(data, output):
    table = compare(data)
    fig, ax = plt.subplots(figsize=(11, 10.1))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.axis("off")
    ax.set(xlim=(0, 11), ylim=(0, 10.1))
    ink, gray = "#14283b", "#476079"
    blue, orange = "#006c79", "#ac421b"

    def text(x, y, label, *, size=10, color=ink, align="left", weight="normal"):
        ax.text(
            x,
            y,
            label,
            fontsize=size,
            color=color,
            ha=align,
            va="center",
            weight=weight,
        )

    text(0.28, 9.72, "RMSE change vs tuned LightGBM", size=18, weight="bold")
    text(
        0.3,
        9.36,
        "Each cell compares MoE with one LightGBM model on the same test rows.",
        color=gray,
    )
    text(8.03, 9.72, "−  MoE lower", color=blue, weight="bold")
    text(9.32, 9.72, "+  LightGBM lower", color=orange, weight="bold")

    def cell(x, y, ratio, *, pooled=False):
        color = blue if ratio < 1 else orange
        intensity = min(1, abs(np.log(ratio)) / np.log(1.25))
        bg = 1 - (1 - np.array(to_rgb(color))) * (0.035 + 0.24 * intensity)
        ax.add_patch(
            Rectangle((x - 0.565, y - 0.143), 1.13, 0.286, color=bg, linewidth=0)
        )
        text(
            x,
            y,
            change(ratio),
            color=color,
            weight="bold" if pooled else "normal",
            align="center",
        )

    y = 8.90
    for group, title, ref in GROUPS:
        selected = table[(table.group == group) & (table.reference == ref)].sort_values(
            "rmse_ratio"
        )
        text(0.3, y, title, size=9, color=gray, weight="bold")
        for i in range(selected.folds.max()):
            text(
                3.85 + 1.19 * i, y, f"Fold {i + 1}", size=9, color=gray, align="center"
            )
        text(10.08, y, "Pooled", color=ink, weight="bold", align="center")
        ax.hlines(y - 0.165, 0.29, 10.68, color="#b6c7d4", lw=0.8)
        for row in selected.itertuples():
            y -= 0.325
            text(0.31, y, LABEL.get(row.task, row.task.capitalize()))
            folds = data[data.task == row.task].sort_values("fold")
            ratios = folds[row.method + "_rmse"] / folds[row.reference + "_rmse"]
            for i, value in enumerate(ratios):
                cell(3.85 + 1.19 * i, y, value)
            cell(10.08, y, row.rmse_ratio, pooled=True)
        y -= 0.49
    text(
        0.3,
        0.36,
        "Pooled RMSE uses all test rows within each task. The one-step baseline can use past outcomes.",
        size=9,
        color=gray,
    )
    fig.savefig(output, dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=Path("single-output"))
    args = parser.parse_args()
    frame = pd.read_csv(args.root / "folds.csv")
    validate(frame)
    plot(frame, args.root / "accuracy.png")
