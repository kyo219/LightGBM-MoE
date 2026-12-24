"""Show the distribution of prediction errors and true region overlap side by side."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from benchmark_evolution import KEY, MULTI
from report_expert_value import pooled, read

METHODS = {
    "previous": ("One step", "#6A7081"),
    "grow": ("Repeated additions", "#4F70B9"),
    "full": ("Full search", "#00796B"),
    "cold": ("Start from zero", "#AC5722"),
}
LABELS = ["Six strong effects", "Six weak effects + steps", "Six rare effects"]


def draw(root):
    d = read(root / "folds.csv").merge(
        read(root / "cold.csv").rename(columns={"iou": "cold_iou"}),
        on=KEY + ["test"],
        validate="one_to_one",
    )
    fig, axes = plt.subplots(3, 2, figsize=(10.4, 7.5))
    fig.subplots_adjust(
        top=0.82, bottom=0.115, left=0.20, right=0.94, hspace=0.53, wspace=0.27
    )
    ink = "#162B3C"
    fig.text(
        0.035,
        0.937,
        "Can the model recover six local effects?",
        weight="bold",
        size=18,
        color=ink,
    )
    fig.text(
        0.035,
        0.896,
        "20 runs per setting   /   2,000 held-out rows per run   /   Each dot represents one run",
        size=10,
        color=ink,
    )
    for col, title in enumerate(("Test RMSE   ↓", "Region overlap (IoU)   ↑")):
        fig.text(
            axes[0, col].get_position().x0,
            0.841,
            title,
            color=ink,
            size=12,
            weight="bold",
        )
    for row, task in enumerate(MULTI):
        v = d[(d.group == "multi") & (d.task == task)].sort_values("fold")
        assert len(v) == 20
        ymax = axes[row, 0].get_position().y1
        fig.text(0.035, ymax + 0.003, LABELS[row], weight="bold", color=ink, size=10)
        jitter = np.random.default_rng(917).permutation(
            np.linspace(-0.18, 0.18, len(v))
        )
        for col, ax in enumerate(axes[row]):
            ax.set_yticks(
                range(4), [label for label, _ in METHODS.values()] if not col else []
            )
            ax.set_ylim(3.54, -0.54)
            if col:
                ax.set_xlim(-0.025, 1.025)
                ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
            ax.tick_params(axis="both", colors=ink, labelsize=9, length=0, pad=6)
            ax.spines[:].set_visible(False)
            ax.set_axisbelow(True)
            ax.grid(axis="x", color="#DFE5EB")
            for j, (k, (_, color)) in enumerate(METHODS.items()):
                values = v[k + "_iou"] if col else v[k]
                center = values.mean() if col else pooled(v, k)
                ax.scatter(
                    values, j + jitter, s=13, color=color, alpha=0.36, edgecolors="none"
                )
                ax.scatter(
                    center,
                    j,
                    s=57,
                    marker="D",
                    color=color,
                    edgecolors="white",
                    linewidth=0.8,
                    zorder=4,
                )
                ax.text(
                    1.03,
                    j,
                    f"{center:.3f}",
                    color=color,
                    transform=ax.get_yaxis_transform(),
                    va="center",
                    size=9,
                    weight="bold",
                )
    fig.text(
        0.035,
        0.046,
        "Diamonds show pooled test RMSE and mean matched IoU. Starting from zero skips the initial local regression.",
        size=9,
        color=ink,
    )
    fig.savefig(root / "recovery.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    draw(parser.parse_args().directory)
