"""Show every held-out RMSE change, including ties and small regressions."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

INK = "#122f43"
GRAY = "#576e7c"
BLUE, RED = "#036f7e", "#a84216"
CASES = {
    "single": "Single regression",
    "scale": "Switching variance",
    "iid": "Independent, 2 states",
    "iid3": "Independent, 3 states",
    "weak": "Eight weak effects",
    "persistent": "Persistent, 2 states",
    "curved": "Nonlinear",
    "late": "Change after row 460",
}


def draw(fig, frame, pos, rows, columns):
    ax = fig.add_axes(pos)
    n = len(columns)
    ax.set(xlim=(-3.65, n + 1.85), ylim=(len(rows), -0.9))
    ax.set_axis_off()
    for j, label in enumerate(columns):
        ax.text(j + 0.5, -0.38, label, ha="center", color=GRAY, fontsize=10)
    ax.text(n + 1.1, -0.38, "Pooled", ha="center", color=INK, weight="bold")
    for i, (key, label) in enumerate(rows.items()):
        sub = frame[frame.task == key].sort_values("fold")
        assert len(sub) == n
        ax.text(-0.18, i + 0.52, label, ha="right", va="center", fontsize=11)
        for j, row in enumerate(sub.itertuples()):
            delta = row.rmse - row.previous_rmse
            effect = 100 * delta / row.previous_rmse
            color = BLUE if effect < 0 else RED
            shade = 0.09 + 0.74 * min(1, abs(effect) / 0.55)
            if abs(delta) <= 1e-9:
                color, shade, value = GRAY, 0.07, "="
            else:
                value = (
                    f"{effect:+.2f}"
                    if abs(effect) >= 0.005
                    else ("−" if effect < 0 else "+")
                )
            ax.add_patch(
                Rectangle((j + 0.02, i + 0.035), 0.96, 0.93, fc=color, alpha=shade)
            )
            ax.text(
                j + 0.5,
                i + 0.52,
                value,
                ha="center",
                va="center",
                color=INK if shade < 0.55 else "white",
                fontsize=10,
            )
        ratio = (
            np.sqrt(
                (sub.test * sub.rmse**2).sum() / (sub.test * sub.previous_rmse**2).sum()
            )
            - 1
        )
        ax.text(
            n + 1.1,
            i + 0.52,
            f"{100 * ratio:+.3f}%" if ratio else "0%",
            ha="center",
            va="center",
            color=BLUE if ratio < 0 else RED if ratio > 0 else GRAY,
            weight="bold",
        )


def plot(root):
    trial = pd.read_csv(root / "opening_test.csv")
    machine = pd.read_csv(root / "sensor.csv")
    plt.rcParams.update({"font.size": 11, "text.color": INK})
    fig = plt.figure(figsize=(13.6, 8.2))
    fig.text(
        0.037,
        0.932,
        "Change in RMSE compared with the previous filter",
        weight="bold",
        size=20,
    )
    fig.text(0.037, 0.884, "Lower error", color=BLUE, weight="bold")
    fig.text(0.128, 0.884, "Higher error", color=RED, weight="bold")
    fig.text(
        0.23,
        0.884,
        "Cells show percent changes.  =  tie     + / −  change below 0.005%     Shading saturates at ±0.55%.",
        color=GRAY,
    )
    fig.text(0.037, 0.819, "Synthetic sequences", size=14, weight="bold")
    fig.text(
        0.233, 0.819, "12 seeds per condition, 2,200 predictions per seed", color=GRAY
    )
    draw(fig, trial, [0.025, 0.362, 0.946, 0.44], CASES, sorted(trial.fold.unique()))
    fig.text(0.037, 0.299, "MetroPT-3 pressure changes", size=14, weight="bold")
    fig.text(
        0.309, 0.299, "12 periods on one compressor, 30,843 predictions", color=GRAY
    )
    draw(
        fig,
        machine,
        [0.025, 0.070, 0.514, 0.202],
        {
            "shift_0": "00:00 – 07:59",
            "shift_1": "08:00 – 15:59",
            "shift_2": "16:00 – 23:59",
        },
        ["Mar", "May", "Jun", "Aug"],
    )
    fig.text(
        0.565,
        0.200,
        "Five periods improved, one tied and six worsened.",
        weight="bold",
        size=12,
    )
    fig.text(
        0.565,
        0.140,
        "The largest gain came in the June overnight period.\nAcross all 12 periods, pooled RMSE fell by 0.28%.",
        color=GRAY,
        linespacing=1.45,
    )
    fig.text(
        0.565,
        0.077,
        "Pooled values weight squared errors by row count.",
        color=GRAY,
        size=10,
    )
    fig.savefig(root / "changes.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    plot(parser.parse_args().out)
