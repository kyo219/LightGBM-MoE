"""Inspect the learned correction on the largest failure of the first discovery version."""

import argparse
from pathlib import Path

import lightgbm_moe as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from benchmark_online_regimes import rmse, sample
from plot_online_regimes import GREEN, INK, ORANGE


def plot(folder):
    data = pd.read_csv(folder / "holdout.csv")
    row = data.loc[(data["first"] / data.adaptive_stream).idxmax()]
    if row.task != "slope" or row.fold != 79004:
        raise ValueError("Expected the original held-out slope failure")
    x, y, (a, v, c, t), _ = sample("holdout", ("synthetic", row.task, int(row.fold)))
    model = lgb.fit_adaptive_regimes(
        x[a], y[a], validation=(x[v], y[v]), calibration=(x[c], y[c])
    )
    x, y = x[t], y[t]
    stream = model.filter()
    grid = np.zeros((501, x.shape[1]))
    grid[:, 0] = 1.2
    grid[:, 1] = np.linspace(-2.5, 2.5, len(grid))
    truth = 3 * grid[:, 1]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.9), sharey=True)
    fig.subplots_adjust(top=0.73, bottom=0.17, left=0.087, right=0.965, wspace=0.12)
    fig.text(
        0.045,
        0.912,
        "Can the filter correct an early mistake?",
        fontsize=20,
        color=INK,
        weight="bold",
    )
    fig.text(
        0.045,
        0.834,
        "Online adjustment on the same input slice (x₀ = 1.2). The dashed line is the true change, 3 × x₁.",
        color=INK,
        fontsize=11,
    )
    forecasts = []
    start = 0
    for ax, stop, col, expected, caption in zip(
        axes,
        [896, 1088],
        [ORANGE, GREEN],
        [["region", "region"], ["slope"]],
        ["Two plateaus", "One local slope"],
        strict=True,
    ):
        forecasts.extend(stream.predict_then_observe(x[start:stop], y[start:stop]).mean)
        if [e["kind"] for e in stream.experts] != expected:
            raise ValueError(f"Unexpected active rules at {stop}")
        # Isolate the filter's online correction from all fitted base regressions.
        adjustment = stream._discovery.shift(grid)
        ax.axhline(0, color="#cedade", lw=1)
        ax.axvline(0, color="#cedade", lw=1)
        ax.plot(grid[:, 1], adjustment, color=col, lw=3.5)
        ax.plot(grid[:, 1], truth, color=INK, ls=(0, (4, 4)), lw=1.6)
        ax.set_title(
            f"After {stop:,} labels    /    {caption}",
            color=col,
            fontsize=12,
            weight="bold",
            pad=11,
        )
        ax.set_xlabel("Input x₁", color=INK)
        ax.set_xlim(-2.5, 2.5)
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#e5ebed", lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, colors=INK, pad=6)
        start = stop
    axes[0].set_ylabel("Change in predicted mean", color=INK, labelpad=9)
    forecasts.extend(stream.predict_then_observe(x[start:], y[start:]).mean)
    np.testing.assert_allclose(rmse(np.asarray(forecasts) - y), row.online, rtol=1e-9)
    fig.savefig(folder / "merge.png", dpi=165, bbox_inches="tight", pad_inches=0.23)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    plot(parser.parse_args().folder)
