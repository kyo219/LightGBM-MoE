"""Plot ratios to last-value persistence in the two matched target comparisons."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FixedLocator, NullLocator

LABELS = {
    "hydraulic": "Hydraulic flow",
    "metro": "Compressor pressure",
    "office": "Office CO₂",
    "home": "Appliance energy",
    "seoul": "Seoul bike rentals",
}
METHODS = {
    "lgbm": ("LightGBM 4.6", "#606e83", "s"),
    "v31": ("Growing v3.1", "#b95128", "^"),
    "candidate": ("Growing v4", "#036a67", "o"),
}


def ratios(path):
    s = pd.read_csv(path)
    p = (
        s.loc[s.lags]
        .pivot(index="task", columns="method", values="rmse")
        .loc[list(LABELS)]
    )
    return p.div(p.previous, axis=0)


def plot(folder):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.5))
    fig.subplots_adjust(left=0.20, right=0.98, bottom=0.16, top=0.72, wspace=0.10)
    fig.text(
        0.03,
        0.909,
        "One-step RMSE relative to the last observation",
        weight="bold",
        size=17,
        color="#142c3a",
    )
    fig.text(
        0.03,
        0.852,
        "Each point pools three test periods. Values below 1 beat persistence. Lower is better.",
        size=11,
        color="#475768",
    )
    for i, (title, filename) in enumerate(
        [
            ("Predict the level", "summary.csv"),
            ("Predict the change", "summary_changes.csv"),
        ]
    ):
        data = ratios(folder / filename)
        ax = axes[i]
        ax.set_title(title, loc="left", size=12, color="#142c3a", weight="bold", pad=10)
        ax.set_xscale("log")
        ticks = [0.4, 0.6, 1, 2, 4, 8]
        ax.set_xlim(0.33, 12)
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xticks(ticks, [str(t) for t in ticks])
        ax.set_ylim(len(data) - 0.5, -0.5)
        ax.set_yticks(range(len(data)), list(LABELS.values()) if not i else [])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7, labelcolor="#354659")
        ax.axvspan(0.33, 1, color="#edf7f5")
        ax.axvline(1, ls="--", lw=1.1, color="#488080")
        for j in range(len(data) + 1):
            ax.axhline(j - 0.5, lw=0.85, color="#d4e0e5")
        for offset, (method, (name, color, symbol)) in zip(
            [-0.22, 0, 0.22], METHODS.items(), strict=True
        ):
            yy = np.arange(len(data)) + offset
            ax.scatter(
                data[method], yy, label=name, color=color, marker=symbol, s=32, zorder=3
            )
            for x, y in zip(data[method], yy, strict=True):
                left = 0.75 < x < 0.94 or x > 8
                ax.annotate(
                    f"{x:.3f}",
                    (x, y),
                    xytext=(-7 if left else 7, 0),
                    ha="right" if left else "left",
                    textcoords="offset points",
                    va="center",
                    fontsize=8.5,
                    color=color,
                )
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        bbox_to_anchor=(0.55, 0.003),
        ncol=3,
        frameon=False,
    )
    fig.savefig(folder / "forecast.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    plot(parser.parse_args().folder)
