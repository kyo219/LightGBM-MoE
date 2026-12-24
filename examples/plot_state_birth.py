"""Show which laws were found in the first development sequence with two new states."""

import argparse
from pathlib import Path

import lightgbm_moe as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from benchmark_state_birth import EXTRA, rmse, series
from matplotlib.ticker import PercentFormatter

INK, TEAL, RED = "#132f48", "#00766d", "#bc4c28"


def plot(folder):
    seed = EXTRA["pilot"][0]
    samples = {job[1]: (x, y, parts) for job, x, y, parts, _, _ in series(seed)}
    x, y, (a, v, c, t) = samples["two_new"]
    m = lgb.fit_adaptive_regimes(
        x[a], y[a], validation=(x[v], y[v]), calibration=(x[c], y[c])
    )
    x, y = x[t], y[t]
    f = m.filter()
    d = f.predict_then_observe(x, y)
    data = pd.read_csv(folder / "pilot.csv")
    row = data[(data.task == "two_new") & (data.fold == seed)].iloc[0]
    np.testing.assert_allclose(rmse(d.mean - y), row.birth, rtol=1e-10)
    states = sorted(
        (s for s in f.states if s["beta"] is not None), key=lambda e: -e["beta"][3]
    )
    if len(states) != 2:
        raise ValueError("Expected two independent regressions")
    begin = max(s["created_at"] for s in states)
    grid = np.linspace(-2, 2, 201)
    fig = plt.figure(figsize=(11.5, 7.5))
    axes = fig.subplot_mosaic(
        [["a", "b"], ["series", "series"]], height_ratios=[1.4, 1.0]
    )
    fig.subplots_adjust(
        left=0.09, right=0.965, top=0.795, bottom=0.1, hspace=0.56, wspace=0.2
    )
    fig.text(
        0.044,
        0.926,
        "Two new regimes learned from a single stream",
        color=INK,
        weight="bold",
        fontsize=21,
    )
    fig.text(
        0.044,
        0.874,
        f"Development seed {seed}. Both regressions were admitted after {begin:,} labels. Shading shows one learned standard deviation.",
        color=INK,
        fontsize=11,
    )
    span = np.arange(begin, begin + 440)
    timeline = axes["series"]
    # Each realization from state A also appears in the replacement scenario.
    # Use this only to mark true switches in the figure, after all forecasts.
    truth = y[span] == samples["replacement"][1][t][span]
    for mark in span[1:][truth[1:] != truth[:-1]]:
        timeline.axvline(mark, color=INK, lw=1, alpha=0.35, ls="--")
    for ax, law, letter, col, slope, offset, sigma in zip(
        [axes["a"], axes["b"]],
        states,
        "AB",
        [TEAL, RED],
        [2.8, -2.1],
        [1.1, -0.8],
        [1.35, 0.35],
        strict=True,
    ):
        pred = law["beta"][0] + law["beta"][3] * grid
        noise = law["scale"]
        ax.fill_between(grid, pred - noise, pred + noise, color=col, alpha=0.16, lw=0)
        ax.plot(grid, pred, color=col, lw=2.5, label="Learned")
        ax.plot(grid, offset + slope * grid, color=INK, ls="--", lw=1.4, label="True")
        ax.set_title(
            f"State {letter}     σ = {noise:.2f}   (true {sigma:.2f})",
            color=col,
            weight="bold",
            fontsize=12,
            pad=9,
        )
        ax.set_ylim(-8, 9)
        ax.set_xlabel("Input x₂, other inputs at zero", color=INK, labelpad=6)
        (index,) = np.flatnonzero(d.scales == noise)
        timeline.plot(
            span,
            d.probabilities[span, index],
            lw=1.6,
            label=f"State {letter}",
            color=col,
        )
    axes["a"].set_ylabel("Conditional mean", color=INK, labelpad=10)
    axes["a"].legend(loc="upper left", frameon=False, fontsize=9)
    timeline.set_title(
        "Forecast probabilities before each label    /    dashed lines mark actual switches",
        color=INK,
        weight="bold",
        fontsize=12,
        loc="left",
        pad=12,
    )
    timeline.set_xlim(span[0], span[-1])
    timeline.set_ylim(-0.05, 1.05)
    timeline.yaxis.set_major_formatter(PercentFormatter(1, 0))
    timeline.set_xlabel("Outcomes observed", color=INK, labelpad=8)
    timeline.legend(
        loc="lower right", ncol=2, bbox_to_anchor=(1.01, 1.015), frameon=False
    )
    for ax in axes.values():
        ax.grid(axis="y", color="#e3ebef", lw=0.9)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, colors=INK)
        ax.set_axisbelow(True)
    fig.savefig(folder / "states.png", dpi=160, bbox_inches="tight", pad_inches=0.3)
    plt.close(fig)
    print(states)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    plot(parser.parse_args().folder)
