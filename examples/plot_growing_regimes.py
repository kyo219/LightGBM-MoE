"""Trace the first replication seed. State labels are used only after fitting."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from benchmark_latent_regimes import BLOCK, FIT, FRESH, LAWS, sample
from lightgbm_moe import growing
from lightgbm_moe._switching import _log_density


def fit(case, seed):
    x, y, state, noise = sample(seed, case)
    m = growing.fit(
        x[:3400],
        y[:3400],
        validation=(x[3400:4400], y[3400:4400]),
        calibration=(x[4400:FIT], y[4400:FIT]),
    )
    return m, x, y, state, noise


def figures(path, seed):
    ink, muted, sea, rust = "#102f41", "#4e6879", "#006c70", "#b73f08"
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.2))
    fig.subplots_adjust(left=0.086, right=0.945, bottom=0.12, top=0.78, hspace=1.15)
    fig.text(
        0.045,
        0.915,
        "Which regime explains the next observation?",
        weight="bold",
        fontsize=18,
        color=ink,
    )
    fig.text(
        0.046,
        0.864,
        f"Two simulations   /   Seed {seed}   /   Each prediction precedes its label",
        color=muted,
    )
    for ax in axes:
        ax.spines[:].set_visible(False)
        ax.tick_params(colors=muted, length=0, pad=7, labelsize=9)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dae4ea", linewidth=0.8)

    m, x, y, state, _ = fit("volatility", seed)
    gamma = m.responsibilities(x[:FIT], y[:FIT])
    k = np.argmax(gamma[state[:FIT] == 1].mean(0))
    z, t = x[FIT : FIT + 300], y[FIT : FIT + 300]
    likelihood = _log_density(t[:, None] - m.predict_experts(z), m.predict_scales(z))
    prior, _, _ = m._model.gate.infer(m.predict_proba(z), likelihood)
    ax = axes[0]
    ax.set_title(
        "A   /   Identical mean, opposite variance laws",
        loc="left",
        fontsize=12,
        weight="bold",
        color=ink,
        pad=12,
    )
    index = np.arange(1, len(t) + 1)
    ax.fill_between(
        index,
        state[FIT : FIT + len(t)],
        color="#bed4e4",
        step="mid",
        label="True state 1",
    )
    ax.plot(
        index, prior[:, k], color=sea, lw=1.65, label="Forecast probability of state 1"
    )
    ax.set(
        ylim=(-0.04, 1.04),
        yticks=[0, 0.5, 1],
        yticklabels=["0%", "50%", "100%"],
        xlim=(0, 300),
    )
    ax.legend(
        loc="lower right",
        bbox_to_anchor=(1, 1.03),
        ncol=2,
        frameon=False,
        labelcolor=muted,
        fontsize=9,
    )
    ax.set_xlabel("First 300 test rows", color=muted, fontsize=9)

    m, x, _, _, noise = fit("stable", seed)
    z = x[FIT:]
    law = np.repeat(LAWS, BLOCK)
    t = 2.8 * z[np.arange(len(z)), law] + 0.48 * noise[FIT:]
    stream = m.filter()
    d = stream.predict_then_observe(z, t)
    ax = axes[1]
    ax.set_title(
        "B   /   Five slots, seven new laws",
        loc="left",
        fontsize=12,
        weight="bold",
        color=ink,
        pad=24,
    )
    for i, j in enumerate(LAWS):
        repeat = j in LAWS[:i]
        ax.axvspan(
            i * BLOCK,
            (i + 1) * BLOCK,
            color="#c6e9df" if repeat else "#eef3f6",
            lw=0,
            zorder=-1,
        )
        ax.text(
            (i + 0.5) * BLOCK,
            1.04,
            f"Law {j}" + (" again" if repeat else ""),
            ha="center",
            transform=ax.get_xaxis_transform(),
            color=sea if repeat else muted,
            fontsize=9,
        )
        ax.axvline(i * BLOCK, color="white", lw=1.4)
    error = np.mean((d.mean - t).reshape(-1, 16) ** 2, axis=1) ** 0.5
    rows = np.arange(len(error)) * 16 + 8
    ax.plot(rows, error, color=ink, lw=1.4)
    for action, color, label, marker in (
        ("split", sea, "Add", "o"),
        ("replace", rust, "Replace", "D"),
    ):
        times = [
            e["observed"]
            for e in stream.history
            if e["accepted"] and e["action"] == action
        ]
        for end in times:
            ax.axvline(end, color=color, ls=":", lw=1.1)
        ax.scatter(
            times,
            [error.max() * 1.05] * len(times),
            label=label,
            marker=marker,
            color=color,
            s=30,
            zorder=4,
        )
    ax.set(
        xlim=(0, len(t)),
        ylim=(0, error.max() * 1.15),
        xticks=np.arange(len(LAWS) + 1) * BLOCK,
    )
    ax.set_ylabel("16-row RMSE", fontsize=9, color=muted)
    ax.set_xlabel("Test rows observed", color=muted, fontsize=9)
    ax.legend(
        loc="lower right",
        bbox_to_anchor=(1, 1.16),
        ncol=2,
        frameon=False,
        labelcolor=muted,
        fontsize=9,
    )
    fig.savefig(path, dpi=155, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=FRESH.start)
    args = parser.parse_args()
    figures(args.output, args.seed)
