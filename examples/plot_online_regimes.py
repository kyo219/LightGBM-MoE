"""Replay the first held-out slope-plus-steps sequence and plot its discoveries."""

import argparse
from pathlib import Path

import lightgbm_moe as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from benchmark_online_regimes import SEEDS, rmse, sample
from matplotlib.ticker import PercentFormatter

INK, GREEN, ORANGE, BLUE = "#142e45", "#007666", "#b74520", "#62769b"
TASKS = {
    "slope": "New slope",
    "rare": "Rare slope",
    "steps": "Two plateaus",
    "both": "Slope, then plateaus",
    "flip": "Slope reversal",
}


def replay(folder):
    seed = SEEDS[0]
    x, y, (a, v, c, t), _ = sample("holdout", ("synthetic", "both", seed))
    options = {"validation": (x[v], y[v]), "calibration": (x[c], y[c])}
    model = lgb.fit_adaptive_regimes(x[a], y[a], **options)
    old = lgb.fit_experts(x[a], y[a], **options)
    x, y = x[t], y[t]
    stream = model.filter()
    events, predictions = [], []
    for start in range(0, len(x), 16):
        part = slice(start, start + 16)
        predictions.extend(stream.predict_then_observe(x[part], y[part]).mean)
        for i, expert in enumerate(stream.experts):
            if expert["created_at"] == start + 16:
                events.append({"slot": i, **expert})
    pd.DataFrame(events).to_csv(
        folder / "admissions.csv", index=False, float_format="%.12g"
    )
    # With identical base parameters the original ordered branch gives the
    # forecasts before discovery. Check every path against the locked replay.
    errors = pd.DataFrame(
        {
            "frozen": model._ordered.distribution(x, y)[0].mean - y,
            "adaptive_stream": old.adaptive_stream().predict_then_observe(x, y) - y,
            "online": np.asarray(predictions) - y,
        }
    )
    data = pd.read_csv(folder / "holdout.csv")
    row = data[(data.task == "both") & (data.fold == seed)].iloc[0]
    assert len(events) == row.discoveries
    for name in errors:
        np.testing.assert_allclose(rmse(errors[name]), row[name], rtol=1e-9)
    return errors, events


def plot(folder):
    errors, events = replay(folder)
    table = pd.read_csv(folder / "comparisons.csv")
    rows = table[(table.suite == "holdout") & (table.reference == "adaptive_stream")]
    fig, (ax, trace) = plt.subplots(
        2, 1, figsize=(11, 8.5), gridspec_kw={"height_ratios": [1, 1.12]}
    )
    fig.subplots_adjust(top=0.82, bottom=0.09, left=0.21, right=0.93, hspace=0.66)
    fig.text(
        0.045,
        0.938,
        "What changes when the filter can learn new rules?",
        fontsize=20,
        color=INK,
        weight="bold",
    )
    fig.text(
        0.045,
        0.896,
        "RMSE against online additive experts on 25 held-out sequences, five per task. Lower is better.",
        fontsize=11,
        color=INK,
    )
    for axis in (ax, trace):
        axis.spines[:].set_visible(False)
        axis.tick_params(length=0, colors=INK, pad=7)
        axis.set_axisbelow(True)
    ax.grid(axis="x", color="#e1e8ed")
    ax.axvline(0, color=INK, lw=1)
    y = np.arange(len(TASKS))
    for mode, color, off, label in [
        ("frozen", ORANGE, -0.17, "Switching EM before discovery"),
        ("online", GREEN, 0.17, "Switching EM with discovery"),
    ]:
        change = (
            rows[rows["mode"] == mode].set_index("scope").loc[list(TASKS), "ratio"] - 1
        )
        ax.barh(y + off, change, height=0.31, color=color, label=label)
        for i, value in enumerate(change):
            ax.text(
                value + np.sign(value) * 0.018,
                i + off,
                f"{value:+.1%}",
                ha="left" if value >= 0 else "right",
                va="center",
                fontsize=10,
                color=color,
                weight="bold",
            )
    ax.set_yticks(y, list(TASKS.values()))
    ax.invert_yaxis()
    ax.set_xlim(min(-0.4, ax.get_xlim()[0] - 0.1), ax.get_xlim()[1] + 0.12)
    ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(-0.01, 1.01),
        frameon=False,
        ncol=2,
        borderaxespad=0,
    )
    trace.set_title(
        f"Slope, then plateaus   /   Holdout seed {SEEDS[0]}",
        loc="left",
        fontsize=14,
        color=INK,
        pad=34,
        weight="bold",
    )
    trace.grid(axis="y", color="#e1e8ed")
    for name, color, label in [
        ("frozen", ORANGE, "Before"),
        ("adaptive_stream", BLUE, "Online additive"),
        ("online", GREEN, "With discovery"),
    ]:
        curve = np.sqrt(errors[name].pow(2).rolling(192).mean())
        trace.plot(
            np.arange(1, len(curve) + 1), curve, color=color, lw=1.8, label=label
        )
    for start, label in [(777, "Slope begins"), (2371, "Plateaus begin")]:
        trace.axvline(start, color=INK, lw=1, ls="--")
        trace.text(
            start + 35,
            0.97,
            label,
            transform=trace.get_xaxis_transform(),
            va="top",
            color=INK,
            fontsize=10,
        )
    times = sorted({e["created_at"] for e in events})
    trace.scatter(
        times,
        [0.045] * len(times),
        transform=trace.get_xaxis_transform(),
        s=64,
        marker="^",
        color=GREEN,
        label="Rule added",
        zorder=4,
    )
    trace.set_xlim(0, len(errors))
    trace.set_ylim(0, trace.get_ylim()[1] * 1.14)
    trace.set_ylabel("Trailing 192-row RMSE", color=INK, labelpad=12)
    trace.set_xlabel("Outcomes observed", color=INK, labelpad=10)
    trace.legend(
        loc="lower left",
        bbox_to_anchor=(-0.01, 1),
        frameon=False,
        ncol=4,
        borderaxespad=0,
    )
    fig.savefig(folder / "discovery.png", dpi=160, bbox_inches="tight", pad_inches=0.3)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    plot(parser.parse_args().folder)
