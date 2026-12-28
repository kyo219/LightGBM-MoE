"""Plot matched reassignment diagnostics. No refitting or model selection here."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from benchmark_membership import STRIDES, summarize


def plot(root):
    df = summarize(pd.read_csv(root / "membership.csv"))
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    fig.subplots_adjust(
        left=0.065, right=0.974, top=0.78, bottom=0.16, wspace=0.25, hspace=0.23
    )
    ink = "#12314b"
    gray = "#48647c"
    blue = "#006d77"
    orange = "#c14c22"
    fig.text(
        0.025,
        0.93,
        "Can tree updates repair the initial split?",
        weight="bold",
        color=ink,
        fontsize=18,
    )
    fig.text(
        0.026,
        0.878,
        "Two experts, 48 new trees each. Only the frequency of membership updates changes.",
        fontsize=11,
        color=gray,
    )
    names = {
        "persistent": "Switching slope",
        "persistent_tree": "Switching nonlinear response",
        "scale": "Switching noise level",
    }
    for j, (name, title) in enumerate(names.items()):
        axes[0, j].set_title(title, fontsize=11, color=ink, fontweight="bold", pad=11)
        for i, field in enumerate(("final", "rmse")):
            ax = axes[i, j]
            for corrupt, color, marker in [(True, orange, "o"), (False, blue, "s")]:
                rows = (
                    df[(df.task == name) & (df.corrupt == corrupt)]
                    .set_index("stride")
                    .loc[list(STRIDES)]
                )
                values = rows[field].to_numpy()
                y = values * 100 if not i else 100 * (values / values[0] - 1)
                ax.plot(
                    np.arange(len(y)),
                    y,
                    marker=marker,
                    color=color,
                    lw=2,
                    ms=5,
                    label="25% flipped" if corrupt else "Original split",
                )
            ax.set_xticks(range(5), ["Fixed", "48", "12", "4", "1"] if i else [])
            if j == 0:
                ax.set_ylabel(
                    "Train state accuracy (%)" if not i else "Test RMSE change (%)",
                    fontsize=10,
                    color=ink,
                )
            if i:
                ax.set_ylim(-32, 4)
                ax.set_yticks([-30, -20, -10, 0])
                ax.axhline(0, color=gray, lw=0.75, zorder=0)
                ax.set_xlabel("Trees per update", color=gray)
            else:
                ax.set_ylim(62, 101)
            ax.spines[:].set_visible(False)
            ax.grid(axis="y", color="#dce5ed")
            ax.tick_params(length=0, labelcolor=gray)
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper right",
        bbox_to_anchor=(0.983, 0.986),
        frameon=False,
        ncol=2,
    )
    fig.text(
        0.025,
        0.035,
        "Ten seeds per condition. Accuracy uses training outcomes. RMSE changes compare one-step predictions with each fixed split.",
        fontsize=10,
        color=gray,
    )
    fig.savefig(root / "membership.png", dpi=135, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=Path("growing-output"))
    plot(parser.parse_args().root)
