"""Plot paired forecast errors and replay the first load cycle in the June holdout."""

import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from benchmark import models, predict
from benchmark_switching import METHODS, TASKS, balanced_accuracy
from switching_regression import forecast
from switching_tasks import metro

INK = "#172d47"
SLATE = "#49607a"
TEAL = "#00796f"
ORANGE = "#b44b1b"
GRID = "#dae4eb"


def routing(folder, x, duration, *, observed, forecast_values, weight):
    """Zoom in on the same event and fitted MoE as the six-panel comparison."""
    fig, (top, gate) = plt.subplots(2, figsize=(10, 4.65), sharex=True, height_ratios=[1.5, 1])
    fig.subplots_adjust(left=0.092, right=0.967, bottom=0.18, top=0.78, hspace=0.52)
    fig.text(0.035, 0.905, "MetroPT-3   /   Compressor under load", fontsize=17, weight="bold", color=INK)
    fig.text(0.967, 0.905, "June holdout   ·   Pressure + motor current", ha="right", fontsize=11, color=SLATE)
    for ax in (top, gate):
        ax.spines[:].set_visible(False)
        ax.set_xlim(x[0], x[-1])
        ax.axvspan(-0.5, duration - 0.5, color="#d9f2ed", zorder=-2)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.tick_params(length=0, colors=SLATE, labelsize=11, pad=8)
    top.set_title("Next pressure change (bar)", loc="left", color=INK, weight="bold", fontsize=12, pad=9)
    top.plot(x, observed, lw=2.2, color=INK, label="Observed")
    top.plot(x, forecast_values, lw=2.2, color=ORANGE, ls="--", label="MoE forecast")
    top.set_yticks([0, 0.1, 0.2])
    top.legend(frameon=False, loc="upper right", fontsize=11, labelcolor=INK)
    gate.set_title("Gate weight", loc="left", color=INK, weight="bold", fontsize=12, pad=9)
    gate.text(
        (duration - 1) / 2,
        1.14,
        "Recorded load",
        transform=gate.get_xaxis_transform(),
        color=TEAL,
        weight="bold",
        ha="center",
        fontsize=11,
    )
    gate.plot(x, weight, color=TEAL, lw=2.5)
    gate.set_ylim(-0.06, 1.06)
    gate.set_yticks([0, 0.5, 1], ["0%", "50%", "100%"])
    for i in (0, 1, duration):
        w = weight[x == i].item()
        gate.scatter(i, w, s=56, color=TEAL, edgecolor="white", zorder=3)
        gate.annotate(
            f"{w:.0%}",
            (i, w),
            xytext=(-11, -4) if i < duration else (0, -20),
            ha="right" if i < duration else "center",
            textcoords="offset points",
            color=TEAL,
            fontsize=11,
            weight="bold",
        )
    gate.set_xlabel("Readings from load onset   ·   9–10 seconds per step", labelpad=9, color=SLATE, fontsize=11)
    fig.savefig(folder / "routing.png", dpi=200)
    plt.close(fig)


def comparison(folder, rows):
    """Compare each baseline to MoE on matched observations, with a shared scale within each group."""
    real = {
        "metro": "Pressure only",
        "metro_current": "Pressure + current",
        "office": "Office CO₂",
        "gnp": "US real GNP",
    }
    controls = {"visible": "Cue visible", "latent": "Cue hidden", "constant": "No switches"}
    fig, axes = plt.subplots(2, 3, figsize=(10, 4.9), height_ratios=[4, 3])
    fig.subplots_adjust(top=0.77, left=0.225, right=0.903, bottom=0.11, hspace=0.55, wspace=0.58)
    fig.text(0.035, 0.91, "MoE change in RMSE (%)", fontsize=17, weight="bold", color=INK)
    fig.text(
        0.965, 0.91, "Lower favors MoE   ·   Paired 95% resampling intervals", ha="right", fontsize=11, color=SLATE
    )
    for group, tasks, base_ticks, panels in [
        ("OBSERVED", real, [-20, -10, 0, 10], axes[0]),
        ("SYNTHETIC", controls, [-60, -30, 0, 30, 60, 90], axes[1]),
    ]:
        # Keep comparable axes within each group when replaying a different build.
        bounds = [float(rows[t, m][key]) for t in tasks for m in METHODS[:-1] for key in ("low", "high")]
        scale = max(1, int(np.ceil(max(min(bounds) / base_ticks[0], max(bounds) / base_ticks[-1]))))
        ticks = [v * scale for v in base_ticks]
        panels[0].text(-0.95, 1.115, group, transform=panels[0].transAxes, color=SLATE, fontsize=10, weight="bold")
        for j, (ax, method, title) in enumerate(
            zip(panels, METHODS[:-1], ("vs Markov", "vs LightGBM", "vs two-model mean"), strict=True)
        ):
            ax.set_title(title, loc="left", pad=12, weight="bold", fontsize=11, color=INK)
            ax.spines[:].set_visible(False)
            ax.set_yticks([])
            ax.set_ylim(len(tasks) - 0.5, -0.5)
            ax.set_xticks(ticks)
            ax.set_xlim(ticks[0], ticks[-1])
            ax.tick_params(length=0, colors=SLATE, labelsize=10, pad=6)
            for tick in ticks:
                ax.axvline(tick, lw=1.2 if tick == 0 else 0.8, color=SLATE if tick == 0 else GRID)
            for i, (task, label) in enumerate(tasks.items()):
                r = rows[task, method]
                value, lo, hi = (float(r[k]) for k in ("moe_vs_method_pct", "low", "high"))
                color = TEAL if hi < 0 else ORANGE if lo > 0 else SLATE
                if j == 0:
                    ax.text(-0.95, i, label, transform=ax.get_yaxis_transform(), va="center", fontsize=11, color=INK)
                ax.plot([lo, hi], [i, i], color=color, lw=2.4, solid_capstyle="round")
                ax.scatter(value, i, s=50, color=color, edgecolor="white", linewidth=0.8, zorder=3)
                ax.text(
                    1.40,
                    i,
                    f"{value:+.2f}".replace("-", "−"),
                    transform=ax.get_yaxis_transform(),
                    color=color,
                    va="center",
                    ha="right",
                    weight="bold",
                    fontsize=11,
                )
    fig.savefig(folder / "comparison.png", dpi=200)
    plt.close(fig)


def replay(row, d, split):
    method = row["method"]
    if method == "markov":
        config = (row["switching_slopes"] == "True", row["switching_variance"] == "True", float(row["ridge"]))
        yhat, prob, _ = forecast(d, split.train, split.test, config)
    else:
        config = (int(row["max_leaves"]), float(row["rate"]), int(row["min_rows"]))
        rounds = int(row["rounds"])
        boosters = models(method, config, d.x[split.train], d.y[split.train], rounds)
        for _ in range(rounds):
            for b in boosters:
                b.update()
        yhat = predict(boosters, d.x[split.test])
        prob = boosters[0].predict_regime_proba(d.x[: split.test[-1] + 1])[:, 1] if method == "moe" else None
    np.testing.assert_allclose(np.sqrt(np.mean((yhat - d.y[split.test]) ** 2)), float(row["rmse"]), rtol=1e-6)
    if prob is not None and balanced_accuracy(d.state[split.train], prob[split.train] >= 0.5) < 0.5:
        prob = 1 - prob
    return yhat, prob


def cycle(folder):
    d = metro()
    split = d.splits[0]
    with (folder / "folds.csv").open(encoding="utf-8") as f:
        selected = {r["method"]: r for r in csv.DictReader(f) if r["task"] == "metro_current" and r["fold"] == "0"}
    begin, end = np.flatnonzero(d.switched[split.test])[:2]
    x = np.arange(-10, end - begin + 11)
    index = split.test[x + begin]
    assert d.state[index[0]] == 0
    assert not d.start[index].any()
    fig, axes = plt.subplots(3, 2, figsize=(10, 6), sharex=True)
    fig.subplots_adjust(top=0.81, bottom=0.12, left=0.085, right=0.97, hspace=0.47, wspace=0.21)
    fig.text(
        0.085,
        0.935,
        "MetroPT-3   /   First load cycle in the June test window",
        size=16,
        weight="bold",
        color="#17314b",
    )
    fig.text(
        0.085,
        0.882,
        "Motor current included    ·    Shading marks the recorded load signal    ·    One reading ≈ 10 s",
        size=11,
    )
    titles = ["Markov switching", "LightGBM", "Two-model average", "LightGBM-MoE"]
    for ax, title, method in zip(axes.flat[:4], titles, METHODS, strict=True):
        pred, p = replay(selected[method], d, split)
        ax.set_title(title, loc="left", fontsize=11, weight="bold")
        ax.plot(x, d.y[index], color="#404b58", lw=1.7, label="Observed")
        ax.plot(x, pred[x + begin], color="#be451d", lw=1.8, ls="--", label="Forecast")
        if method == "moe":
            routing(folder, x, end - begin, observed=d.y[index], forecast_values=pred[x + begin], weight=p[index])
        if method in ("markov", "moe"):
            bottom = axes[2, int(method == "moe")]
            bottom.set_title(
                "Markov prior" if method == "markov" else "MoE gate weight", loc="left", fontsize=11, weight="bold"
            )
            bottom.plot(x, p[index], color="#027770", lw=2)
            bottom.set_ylim(-0.05, 1.05)
    bounds = [ax.get_ylim() for ax in axes.flat[:4]]
    for ax in axes.flat[:4]:
        ax.set_ylim(min(y[0] for y in bounds), max(y[1] for y in bounds))
    for ax in axes.flat:
        ax.axvspan(-0.5, end - begin - 0.5, color="#d7efec", zorder=-2)
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", alpha=0.27)
        ax.set_xlim(x[0], x[-1])
        ax.tick_params(length=0, labelsize=9)
    axes[0, 0].legend(frameon=False, fontsize=8, loc="upper left")
    axes[0, 0].set_ylabel("ΔTP3 (bar)")
    axes[1, 0].set_ylabel("ΔTP3 (bar)")
    axes[2, 0].set_ylabel("Load weight")
    fig.text(0.5, 0.035, "Readings from load onset", ha="center")
    fig.savefig(folder / "cycle.png", dpi=165)
    plt.close(fig)


def render(folder):
    with (folder / "summary.csv").open(encoding="utf-8") as f:
        rows = {(r["task"], r["method"]): r for r in csv.DictReader(f)}
    tasks = {task for task, _ in rows}
    if tasks.issuperset(TASKS):
        comparison(folder, rows)
    if "metro_current" in tasks:
        cycle(folder)


if __name__ == "__main__":
    render(Path(sys.argv[1]))
