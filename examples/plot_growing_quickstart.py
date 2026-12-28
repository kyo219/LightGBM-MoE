"""Reproduce the README figure with the growing mixture and a hidden regime."""

from itertools import pairwise
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from lightgbm_moe import growing
from matplotlib.ticker import PercentFormatter

INK, TEAL, RUST = "#142F43", "#00736F", "#B65324"


def example():
    rng = np.random.default_rng(7)
    signal = rng.normal(size=6001)
    state = np.cumsum(rng.random(len(signal)) < 0.04) % 2
    y = np.where(state, 2.5, -2.5) * signal + np.sin(3 * signal)
    y += rng.normal(size=len(y)) * np.where(state, 0.4, 1.0)

    X = np.column_stack([signal[1:], y[:-1]])
    y = y[1:]
    model = growing.fit(
        X[:3000],
        y[:3000],
        validation=(X[3000:3800], y[3000:3800]),
        calibration=(X[3800:4800], y[3800:4800]),
    )

    X_test, y_test = X[4800:], y[4800:]
    forecast = model.filter().predict_then_observe(X_test, y_test)
    return model, forecast, state[1:][4800:]


def plot(model, forecast, state):
    # The fitted model uses expert order. Forecast distributions sort by scale.
    if model.n_experts != 2 or forecast.scales.shape != (2,):
        raise ValueError("This figure requires two experts with constant scales")
    signal = np.linspace(-2, 2, 401)
    grid = np.column_stack([signal, np.zeros_like(signal)])
    means = model.predict_experts(grid)[:, model.scales.argsort()]
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(12, 3.7), gridspec_kw={"width_ratios": [1, 1.65]}
    )
    fig.subplots_adjust(left=0.055, right=0.975, bottom=0.17, top=0.75, wspace=0.26)
    for ax, title, description in (
        (
            left,
            "Two learned responses",
            "Expert means with previous outcome set to zero",
        ),
        (
            right,
            "How does the model switch?",
            "Weight on the teal expert before each outcome is observed",
        ),
    ):
        ax.text(
            0,
            1.22,
            title,
            transform=ax.transAxes,
            color=INK,
            fontsize=14,
            weight="bold",
        )
        ax.text(
            0, 1.08, description, transform=ax.transAxes, color="#465C6B", fontsize=10
        )
        ax.tick_params(length=0, pad=7, colors=INK)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DFE7EB")
        ax.spines[:].set_visible(False)
    for k, color in enumerate([TEAL, RUST]):
        left.plot(
            signal,
            means[:, k],
            lw=2.4,
            color=color,
            label=f"σ = {forecast.scales[k]:.2f}",
        )
    left.set(xlim=(-2, 2), xticks=range(-2, 3), yticks=range(-4, 7, 2))
    left.legend(
        ncol=2, loc="upper center", frameon=False, handlelength=1.5, columnspacing=1
    )
    left.set_xlabel("Input signal", color=INK, labelpad=6)
    n = 120
    t = np.arange(1, n + 1)
    edges = np.r_[0, np.flatnonzero(np.diff(state[:n])) + 1, n]
    for start, stop in pairwise(edges):
        color = TEAL if state[start] else RUST
        right.axvspan(start + 0.5, stop + 0.5, color=color, alpha=0.11, lw=0)
    right.plot(t, forecast.probabilities[:n, 0], color=TEAL, lw=2.3)
    right.set(
        xlim=(1, n),
        ylim=(0, 1),
        xticks=[1, 20, 40, 60, 80, 100, 120],
        yticks=[0, 0.25, 0.5, 0.75, 1],
    )
    right.yaxis.set_major_formatter(PercentFormatter(1, 0))
    right.set_xlabel(
        "Test row  ·  Background shows the hidden regime", color=INK, labelpad=6
    )
    fig.savefig(
        Path(__file__).resolve().parents[1] / "docs/moe/growing-quickstart.png", dpi=150
    )
    plt.close(fig)


if __name__ == "__main__":
    plot(*example())
