"""Re-fit the selected models for the first observed load cycle in the June holdout."""

import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from benchmark import models, predict
from benchmark_switching import METHODS, balanced_accuracy
from switching_regression import forecast
from switching_tasks import metro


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


def render(folder):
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


if __name__ == "__main__":
    render(Path(sys.argv[1]))
