"""Plot a held-out trace and the fitted dynamics from audit_guarded_regimes.py."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch


def plot(directory):
    coefficients = pd.read_csv(directory / "coefficients.csv")
    trace = pd.read_csv(directory / "trace.csv").iloc[:240]
    example = coefficients[coefficients.task == "hidden_arx4"]
    states = example[example.fold == example.fold.min()].sort_values("state")
    colors = ["#225b92", "#da782f", "#2b947e", "#98578d"]
    ink = "#152f47"
    fig = plt.figure(figsize=(11, 6.5), facecolor="white")
    grid = fig.add_gridspec(
        3,
        3,
        left=0.095,
        right=0.96,
        top=0.794,
        bottom=0.1,
        height_ratios=[1.25, 0.16, 0.86],
        hspace=0.45,
        wspace=0.28,
    )
    fig.text(
        0.045,
        0.926,
        "Learning four hidden regressions",
        color=ink,
        fontsize=20,
        weight="bold",
    )
    fig.text(
        0.045,
        0.868,
        "Bars show fitted values. Black ticks mark the generating parameters.",
        fontsize=11,
        color=ink,
    )
    labels = ["Input slope", "Previous target coefficient", "Noise standard deviation"]
    for i, (label, key) in enumerate(zip(labels, ["slope", "lag", "sd"], strict=True)):
        ax = fig.add_subplot(grid[0, i])
        y = np.arange(4)
        ax.set_title(label, fontsize=11, weight="bold", color=ink)
        ax.axvline(0, color="#a1b3c3", lw=1)
        ax.barh(y, states["fit_" + key], height=0.55, color=colors)
        ax.vlines(states[key], y - 0.37, y + 0.37, color="#071523", lw=2)
        ax.set_yticks(y, ["State " + str(j + 1) for j in y] if not i else [])
        ax.invert_yaxis()
        ax.margins(x=0.08)
        ax.grid(axis="x", color="#e1e9ee", lw=0.7)
        ax.set_axisbelow(True)
    truth = fig.add_subplot(grid[1, :])
    t = np.arange(len(trace) + 1)
    truth.imshow(
        [trace.true.to_numpy()],
        aspect="auto",
        interpolation="nearest",
        cmap=ListedColormap(colors),
        extent=(0, len(trace), 0, 1),
        vmin=1,
        vmax=4,
    )
    truth.set_yticks([0.5], ["Actual"])
    truth.set_xticks([])
    probs = fig.add_subplot(grid[2, :], sharex=truth)
    p = trace[["p1", "p2", "p3", "p4"]].to_numpy()
    probs.stackplot(t, np.vstack([p, p[-1]]).T, colors=colors, step="post")
    probs.set(
        xlim=(0, len(trace)), ylim=(0, 1), xlabel="Test row  ·  hidden_arx4, seed 75000"
    )
    probs.set_yticks([0, 0.5, 1], ["0%", "50%", "100%"])
    probs.set_xticks(np.arange(0, len(trace) + 1, 20))
    truth.tick_params(labelbottom=False)
    probs.set_title(
        "State probability before observing the target",
        loc="left",
        fontsize=11,
        weight="bold",
        color=ink,
    )
    probs.legend(
        handles=[Patch(color=c, label=f"State {j + 1}") for j, c in enumerate(colors)],
        loc="lower right",
        bbox_to_anchor=(1, 1.02),
        frameon=False,
        ncol=4,
        handlelength=1,
        borderaxespad=0,
        fontsize=9,
        columnspacing=1.3,
    )
    for ax in fig.axes:
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors=ink, labelsize=9, pad=6)
        ax.xaxis.label.set_color(ink)
    fig.savefig(directory / "dynamics.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    plot(parser.parse_args().directory)
