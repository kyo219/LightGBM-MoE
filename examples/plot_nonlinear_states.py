"""Plot two online tree emissions and their pre-observation probabilities."""

import argparse
import itertools
from pathlib import Path

import lightgbm_moe as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from benchmark_nonlinear_states import NEW, series
from benchmark_without_em import rmse
from matplotlib.ticker import PercentFormatter

INK, BLUE, ORANGE = "#172f47", "#006f81", "#b44b20"


def plot(folder):
    seed = NEW["curves_dev"][3]
    cases = {
        job[1]: (x, y, parts, onset) for job, x, y, parts, _, onset in series(seed)
    }
    x, y, (a, v, c, t), onset = cases["competing"]
    model = lgb.fit_adaptive_regimes(
        x[a], y[a], validation=(x[v], y[v]), calibration=(x[c], y[c])
    )
    x, y = x[t], y[t]
    stream = model.filter()
    d = stream.predict_then_observe(x, y)
    data = pd.read_csv(folder / "curves_dev.csv")
    row = data[(data.task == "competing") & (data.fold == seed)].iloc[0]
    np.testing.assert_allclose(rmse(d.mean - y), row.birth, rtol=1e-10)
    np.testing.assert_allclose(-d.logpdf(y).mean(), row.birth_nll, rtol=1e-10)
    trees = [law for law in stream._tracker.laws if law.tree is not None]
    if len(trees) != 2:
        raise ValueError("Expected two online tree states")
    grid = np.linspace(-2.2, 2.2, 401)
    points = np.zeros((len(grid), x.shape[1]))
    points[:, 3] = -0.8
    points[:, 2] = grid
    # Label by the learned response to x2. Only the plot uses the known generator.
    jump, curve = sorted(trees, key=lambda law: -np.ptp(law.tree.predict(points)))
    start = max(law.created_at for law in trees)
    end = min(start + 420, len(t))
    true_jump = (y == cases["stairs"][1][t]) & (np.arange(len(y)) >= onset)
    which = [np.flatnonzero(d.scales == law.scale).item() for law in (curve, jump)]

    fig = plt.figure(figsize=(11.8, 7.0))
    axes = fig.subplot_mosaic(
        [["curve", "jump"], ["prob", "prob"]], height_ratios=[1.24, 1]
    )
    fig.subplots_adjust(
        left=0.08, right=0.966, top=0.794, bottom=0.105, wspace=0.17, hspace=0.68
    )
    fig.text(
        0.045,
        0.93,
        "Two functions learned after deployment",
        color=INK,
        fontsize=20,
        weight="bold",
    )
    fig.text(
        0.046,
        0.884,
        f"Development run  {seed}     /     Change after {onset} observations     /     Dashed lines show the true means",
        color="#486279",
        fontsize=11,
    )
    for ax in axes.values():
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e3eaef", lw=0.8)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#bacbd7")
        ax.tick_params(length=0, pad=7, colors=INK, labelsize=10)
    for key, law, label, col, color, truth in (
        ("curve", curve, "A", 4, BLUE, 3.2 * np.sin(2.5 * grid) - 0.04),
        ("jump", jump, "B", 2, ORANGE, 3 * np.sign(grid - 0.25)),
    ):
        ax = axes[key]
        points[:, [2, 4]] = 0
        points[:, col] = grid
        mu = law.tree.predict(points)
        ax.plot(grid, mu, color=color, lw=2.3)
        ax.plot(grid, truth, color=INK, lw=1.35, ls=(0, (4, 3)))
        ax.set(
            xlim=(-2.2, 2.2),
            ylim=(-5, 5),
            yticks=[-4, -2, 0, 2, 4],
            xticks=[-2, -1, 0, 1, 2],
        )
        ax.set_title(
            f"Tree state {label}    /    added after {law.created_at:,} labels",
            loc="left",
            pad=10,
            fontsize=12,
            color=color,
            weight="bold",
        )
        ax.set_xlabel(f"Feature {col}", color=INK, labelpad=5)
    axes["curve"].set_ylabel("Conditional mean", color=INK)
    ax = axes["prob"]
    clock = np.arange(start, end)
    for j, (color, label) in enumerate(((BLUE, "State A"), (ORANGE, "State B"))):
        ax.plot(
            clock, d.probabilities[clock, which[j]], color=color, lw=1.6, label=label
        )
    boundaries = np.r_[
        start, 1 + start + np.flatnonzero(np.diff(true_jump[clock])), end
    ]
    for left, right in itertools.pairwise(boundaries):
        ax.axvspan(
            left,
            right,
            ymin=0.95,
            ymax=1,
            facecolor=ORANGE if true_jump[left] else BLUE,
            lw=0,
        )
    ax.set(xlim=(start, end), ylim=(0, 1.11), yticks=(0, 0.5, 1))
    ax.set_title(
        "Probability before each label arrives",
        loc="left",
        pad=12,
        fontsize=12,
        color=INK,
        weight="bold",
    )
    ax.text(
        1,
        1.095,
        "Top strip shows the true state",
        transform=ax.transAxes,
        ha="right",
        color=INK,
        fontsize=10,
    )
    ax.set_xlabel("Test row", color=INK, labelpad=5)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    fig.savefig(folder / "trees.png", dpi=160)
    plt.close(fig)
    print("Learned scales", curve.scale, jump.scale)
    for mask in (~true_jump, true_jump):
        after = mask & (np.arange(len(t)) >= start)
        print("Mean priors", d.probabilities[after][:, which].mean(axis=0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    plot(parser.parse_args().folder)
