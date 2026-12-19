"""Pool held-out squared errors and check that every replacement trial is present."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from benchmark_replacement import EVENING, SYNTHETIC

METHODS = ("reference", "moe", "shared", "residual")


def summarize(table):
    if (
        table.duplicated(["task", "fold"]).any()
        or len(table) != 338
        or table.task.nunique() != 33
    ):
        raise ValueError("Expected all 338 distinct task and fold pairs")
    if not np.isfinite(table[list(METHODS)]).all().all() or (table.test <= 0).any():
        raise ValueError("Missing or invalid scores")
    result = []
    for name, part in table.groupby("task"):
        scores = {
            k: np.sqrt(np.average(part[k] ** 2, weights=part.test)) for k in METHODS
        }
        change = {
            k + "_pct": 100 * (scores["residual"] / scores[k] - 1) for k in METHODS[:-1]
        }
        both = part.residual < part[["reference", "moe"]].min(axis=1)
        row = {
            "task": name,
            "set": "synthetic"
            if name in SYNTHETIC
            else "new_hours"
            if name in EVENING
            else "development",
            "folds": len(part),
            "rows": part.test.sum(),
            **scores,
            **change,
            "wins_both": both.sum(),
            "local_folds": (part.experts > 0).sum(),
            "max_loss_pct": 100 * ((part.residual / part.moe).max() - 1),
        }
        if name in SYNTHETIC:
            assert set(part.fold) == set(range(11000, 11020))
            idx = np.random.default_rng(808).integers(len(part), size=(5000, len(part)))
            change = 100 * (
                np.sqrt(
                    (part.residual.to_numpy()[idx] ** 2).sum(1)
                    / (part.moe.to_numpy()[idx] ** 2).sum(1)
                )
                - 1
            )
            row["low"], row["high"] = np.quantile(change, [0.025, 0.975])
        result.append(row)
    return pd.DataFrame(result)


def plot(summary, filename):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 8.2), sharex=True)
    fig.subplots_adjust(left=0.15, right=0.97, top=0.79, bottom=0.14, wspace=0.47)
    fig.text(
        0.035,
        0.932,
        "Do residual experts beat the native MoE?",
        fontsize=18,
        weight="bold",
    )
    fig.text(
        0.035,
        0.881,
        "Change in pooled test RMSE (%)     /     Lower is better     /     Both use at most 4,096 leaves",
        fontsize=11,
    )
    for ax, synthetic, title in zip(
        axes, [False, True], ["Measured data", "New synthetic series"], strict=True
    ):
        sub = summary[(summary.set == "synthetic") == synthetic].sort_values("moe_pct")
        ys = np.linspace(0, 1, len(sub))
        ax.set_title(title, loc="left", fontsize=13, weight="bold", pad=12)
        ax.axvline(0, color="#303848", lw=1)
        ax.set(
            yticks=ys,
            yticklabels=[
                ("* " if r.set == "new_hours" else "") + r.task
                for r in sub.itertuples()
            ],
            ylim=(1.035, -0.035),
        )
        ax.grid(axis="x", alpha=0.2)
        ax.spines[["left", "top", "right"]].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=5)
        ax.hlines(ys, sub.reference_pct, sub.moe_pct, color="#abb5c2", lw=1.4)
        if synthetic:
            ax.hlines(ys, sub.low, sub.high, color="#2d736d", lw=2)
        ax.scatter(
            sub.reference_pct,
            ys,
            facecolors="white",
            edgecolors="#3d6193",
            s=40,
            lw=1.6,
            zorder=3,
            label="Vs. 102-round MoE",
        )
        ax.scatter(sub.moe_pct, ys, c="#06766a", s=31, zorder=4, label="Vs. tuned MoE")
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower left",
        bbox_to_anchor=(0.026, 0.047),
        ncol=2,
        frameon=False,
    )
    fig.text(
        0.035,
        0.026,
        "* New time windows from the same compressor. Other measured data were used in development. Green lines show paired 95% bootstrap intervals.",
        fontsize=9,
    )
    fig.savefig(filename, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    table = pd.read_csv(args.folder / "folds.csv", keep_default_na=False)
    summary = summarize(table)
    summary.to_csv(args.folder / "summary.csv", index=False, float_format="%.10g")
    print(
        summary[
            [
                "task",
                "set",
                "moe_pct",
                "reference_pct",
                "shared_pct",
                "wins_both",
                "folds",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )
    plot(summary, args.folder / "comparison.png")
