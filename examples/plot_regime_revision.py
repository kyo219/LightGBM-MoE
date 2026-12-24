"""Show the learned regressions and their forecasts across a full-capacity split."""

import argparse
from pathlib import Path

import lightgbm_moe as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from benchmark_regime_revision import SUITES, series
from benchmark_without_em import rmse
from matplotlib.ticker import PercentFormatter

INK, BLUE, ORANGE, GRAY = "#172f47", "#006f81", "#b44b20", "#63798b"


def plot(folder):
    seed = SUITES["revision_dev"][0]
    data = pd.read_csv(folder / "revision_dev.csv")
    row = data[(data.fold == seed) & (data.task == "split")].iloc[0]
    cases = {
        job[1]: (x, y, parts, onset) for job, x, y, parts, _, onset in series(seed)
    }
    x, y, (a, v, c, t), onset = cases["split"]
    model = lgb.fit_adaptive_regimes(
        x[a], y[a], validation=(x[v], y[v]), calibration=(x[c], y[c])
    )
    x, y = x[t], y[t]
    before = model.filter()
    before.observe(x[:onset], y[:onset])
    stream = model.filter()
    d = stream.predict_then_observe(x, y)
    np.testing.assert_allclose(rmse(d.mean - y), row.birth, rtol=1e-10)
    np.testing.assert_allclose(-d.logpdf(y).mean(), row.birth_nll, rtol=1e-10)
    children = [s for s in stream.states if s["created_at"] > onset]
    if (
        len(before.states) != 3
        or len(children) != 2
        or stream.state_updates["split"] != 1
        or children[0]["created_at"] != children[1]["created_at"]
    ):
        raise ValueError("Expected a split at capacity")
    # Align the two learned states to the generator for display only.
    children.sort(key=lambda s: s["beta"][3])
    change = children[0]["created_at"]
    cols = [np.flatnonzero(d.scales == s["scale"]).item() for s in children]
    p = d.probabilities[:, cols]
    np.testing.assert_array_equal(p[:change], 0)
    truth_a = y == cases["replace"][1][t]
    colors = (BLUE, ORANGE)
    truth = [[0, 0, 0, -2.7, 0, 1.6, -2.1, 0, 0], [1.4, 1.8, -3.2, 0, 0, 0, 0, 0, 0]]
    fig = plt.figure(figsize=(11.8, 7.1))
    axes = fig.subplot_mosaic([["prob", "prob"], ["A", "B"]], height_ratios=[1.1, 1])
    fig.subplots_adjust(
        left=0.079, right=0.965, top=0.78, bottom=0.095, wspace=0.16, hspace=0.62
    )
    fig.text(
        0.048,
        0.929,
        "One split discovers two new regressions",
        color=INK,
        fontsize=20,
        weight="bold",
    )
    fig.text(
        0.049,
        0.888,
        f"Development run  {seed}     /     All three slots occupied     /     Post-change RMSE   {row.previous_post:.2f}  →  {row.birth_post:.2f}",
        color=GRAY,
        fontsize=11.5,
    )
    for ax in axes.values():
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e3eaef", lw=0.8)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#bacbd7")
        ax.tick_params(length=0, pad=7, colors=INK, labelsize=10)
    ax = axes["prob"]
    ax.set_title(
        "Probability before each observation",
        loc="left",
        pad=11,
        fontsize=12,
        color=INK,
        weight="bold",
    )
    ax.text(
        1,
        1.09,
        "Top strip shows the true state",
        transform=ax.transAxes,
        ha="right",
        color=GRAY,
        fontsize=10,
    )
    end = change + 540
    clock = np.arange(onset, end)
    ax.axvspan(onset, change, color="#eef2f5", lw=0)
    ax.axvline(change, ls="--", lw=1.0, color=GRAY)
    ax.text(
        (onset + change) / 2,
        0.54,
        f"{change - onset} observations\nuntil the split",
        color=INK,
        fontsize=11,
        ha="center",
        va="center",
    )
    ax.imshow(
        np.where(truth_a[clock], 0, 1)[None, :],
        aspect="auto",
        interpolation="nearest",
        extent=(onset - 0.5, end - 0.5, 1.07, 1.14),
        cmap=plt.matplotlib.colors.ListedColormap(colors),
    )
    for j, color in enumerate(colors):
        ax.plot(clock, p[clock, j], color=color, lw=1.6)
    ax.set(
        xlim=(onset, end),
        ylim=(-0.02, 1.14),
        yticks=(0, 0.5, 1),
        xticks=[onset, change, *range(change + 100, end, 100)],
    )
    ax.set_xlabel("Number of observed test labels", color=INK, labelpad=5)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    for j, (key, s, color) in enumerate(zip(("A", "B"), children, colors, strict=True)):
        ax = axes[key]
        pos = np.arange(9)
        ax.axhline(0, color="#bacbd7", lw=1)
        ax.bar(pos, s["beta"], color=color, width=0.60, label="Learned")
        ax.scatter(
            pos,
            truth[j],
            marker="_",
            s=380,
            linewidths=2.3,
            color=INK,
            label="True",
            zorder=3,
        )
        ax.set_title(
            f"State {key}    /    estimated noise SD  {s['scale']:.2f}",
            loc="left",
            fontsize=12,
            color=color,
            weight="bold",
            pad=10,
        )
        ax.set(
            xticks=pos,
            xticklabels=["Bias", *[f"x{i}" for i in range(8)]],
            ylim=(-4, 3.1),
            yticks=[-4, -2, 0, 2],
        )
        ax.legend(
            frameon=False, ncol=2, loc="upper right", labelcolor=INK, fontsize=9.8
        )
        print(
            key,
            "mean forecast probabilities",
            p[(np.arange(len(t)) >= change) & (truth_a == (j == 0))].mean(0),
        )
    axes["A"].set_ylabel("Coefficient", color=INK)
    fig.savefig(folder / "split.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    plot(parser.parse_args().folder)
