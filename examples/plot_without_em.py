"""Compare the same two online methods on the switching and discovery suites."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

INK, GREEN, RED = "#193149", "#067968", "#b84a29"
SETS = [
    (
        "fresh",
        "Switching study  /  66 later splits",
        {
            "PM10": "PM10",
            "PM2.5_short": "PM2.5, short history",
            "evening": "Evening pressure",
            "evening_current": "Pressure with motor current",
            "visible": "Visible regimes",
            "visible_curves4": "Visible curves, 4 states",
            "hidden": "Hidden regimes",
            "equal": "Equal variance",
            "hidden_slopes3": "Hidden slopes, 3 states",
            "hidden_slopes4": "Hidden slopes, 4 states",
            "hidden_arx3": "Switching ARX, 3 states",
            "hidden_arx4": "Switching ARX, 4 states",
        },
        4,
    ),
    (
        "drift",
        "Online discovery study  /  216 splits",
        {
            "SO2": "SO2",
            "CO": "CO",
            "PM10": "PM10",
            "slope": "New slope",
            "rare": "Rare slope",
            "steps": "New nonlinear steps",
            "both": "Slope, then steps",
            "flip": "Slope reversal",
            "pulse": "Short-lived slope",
            "stable": "No change",
            "offset": "Mean shift",
            "noise": "Increased noise",
        },
        3,
    ),
]


def plot(folder):
    data = pd.read_csv(folder / "comparisons.csv")
    rows = data[(data.reference == "adaptive_stream") & (data["mode"] == "ordered")]
    fig, axes = plt.subplots(2, 1, figsize=(11.4, 11.2), sharex=True)
    fig.subplots_adjust(left=0.27, right=0.78, top=0.86, bottom=0.09, hspace=0.34)
    fig.text(
        0.04,
        0.95,
        "Current EM vs. online additive experts",
        fontsize=21,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.04,
        0.913,
        "Change in pooled RMSE for each task. Both models receive the observed target after each forecast.",
        fontsize=11,
        color=INK,
    )
    for ax, (suite, title, names, split) in zip(axes, SETS, strict=True):
        part = rows[rows.suite == suite].set_index("scope").loc[list(names)]
        delta = part.ratio - 1
        y = np.arange(len(delta))
        colors = np.where(delta < 0, GREEN, RED)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e5ebef")
        ax.axvline(0, color=INK, lw=0.9)
        ax.axhline(split - 0.5, color="#bdcdda", lw=0.9)
        ax.set_yticks(y, list(names.values()))
        ax.set_ylim(len(y) - 0.45, -0.6)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=8, colors=INK, labelsize=10)
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.barh(y, delta, height=0.5, color=colors)
        for xpos, label in [(-0.45, title), (1.035, "RMSE"), (1.22, "W / T / L")]:
            ax.text(
                xpos,
                1.04,
                label,
                transform=ax.transAxes,
                fontsize=12 if xpos < 0 else 10,
                color=INK,
                weight="bold",
            )
        for i, row in enumerate(part.itertuples()):
            ax.text(
                1.035,
                i,
                f"{delta.iloc[i]:+.2%}",
                transform=ax.get_yaxis_transform(),
                color=colors[i],
                va="center",
                fontsize=10,
            )
            ax.text(
                1.22,
                i,
                f"{row.wins} / {row.ties} / {row.losses}",
                transform=ax.get_yaxis_transform(),
                color=INK,
                va="center",
                fontsize=10,
            )
    axes[0].tick_params(labelbottom=True)
    fig.text(
        0.27,
        0.022,
        "Lower RMSE with current EM",
        color=GREEN,
        fontsize=11,
        weight="bold",
    )
    fig.text(
        0.78,
        0.022,
        "Lower RMSE with additive experts",
        ha="right",
        color=RED,
        fontsize=11,
        weight="bold",
    )
    fig.savefig(folder / "online.png", dpi=160, bbox_inches="tight", pad_inches=0.28)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    plot(parser.parse_args().folder)
