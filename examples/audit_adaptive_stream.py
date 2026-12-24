"""Post-hoc checks on the staged changes and constant shifts in the online study."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import lightgbm_moe as lgb
import numpy as np
import pandas as pd
from benchmark_adaptive_stream import SEEDS, inputs, read, rmse


def trial(seed):
    x, y, (a, b, c, t) = inputs(("synthetic", "both", seed))
    model = lgb.fit_experts(
        x[a], y[a], validation=(x[b], y[b]), calibration=(x[c], y[c])
    )
    # This independent probe is never observed by the stream.
    probe = np.random.default_rng(seed + 100000).normal(size=(4096, x.shape[1]))
    slope = 3 * (probe[:, 0] > 0.65) * probe[:, 1]
    steps = 1.8 * ((probe[:, 2] > 0.4) & (probe[:, 3] > 0.3))
    steps -= 1.8 * ((probe[:, 4] < -0.4) & (probe[:, 5] < -0.2))
    design = np.column_stack([slope, steps, np.ones(len(probe))])
    online = model.adaptive_stream()
    rows = []
    start = 0
    for stop in (777, 1024, 1408, 2371, 2560, 2688, 3200, 4800):
        ix = t[start:stop]
        online.observe(x[ix], y[ix])
        added = online.contributions(probe)[:, 1 + len(model.gates) :].sum(axis=1)
        alpha, beta, _ = np.linalg.lstsq(design, added, rcond=None)[0]
        target = slope + (steps if stop >= 2371 else 0)
        rows.append(
            {
                "fold": seed,
                "observed": stop,
                "active": len(online.experts),
                "slope": alpha,
                "steps": beta,
                "error": rmse(target - added),
                "signal": rmse(target),
            }
        )
        start = stop

    # Replay the very same shift with residuals of an unchanging base predictor.
    # Preserve feature normalization while removing the original gate updates.
    _, shifted, _ = inputs(("synthetic", "offset", seed))
    fixed = model.predict(x[t])
    monitor = model.monitor().predict_then_observe(x[t], shifted[t])
    original = model.adaptive_stream()
    issued = original.predict_then_observe(x[t], shifted[t])
    base = lgb.ExpertRegressor(
        model.center, model.scale, np.zeros((1, x.shape[1] + 1)), [], {}, [], {}
    )
    frozen = base.adaptive_stream()
    frozen.observe(x[t], shifted[t] - fixed)
    offset = {
        "fold": seed,
        "created": original.discoveries,
        "frozen_created": frozen.discoveries,
        "fixed_sd": np.std((shifted[t] - fixed)[777:]),
        "monitor_sd": np.std((shifted[t] - monitor)[777:]),
        "adaptive": rmse(shifted[t] - issued),
    }
    return rows, offset


def plot(root):
    import matplotlib.pyplot as plt

    d = read(root / "curves.csv").query("task == 'both'")
    p = read(root / "probe.csv").groupby("observed")[["slope", "steps"]].mean()
    fig, axes = plt.subplots(
        2, 1, figsize=(9.4, 5.9), sharex=True, layout="constrained"
    )
    a, b = axes
    for ax in axes:
        ax.axvspan(777, 2371, color="#e8f5f6")
        ax.axvspan(2371, 4800, color="#fcf1e4")
        ax.set(xlim=(0, 4800), xticks=[0, 777, 1408, 2000, 2371, 3200, 4000, 4800])
        ax.grid(axis="y", alpha=0.23)
        ax.spines[["right", "top"]].set_visible(False)
    a.set_title(
        "A. Test error as two new effects appear", loc="left", fontweight="bold"
    )
    a.set(ylabel="RMSE", ylim=(0.4, 2.65))
    for col, label, color, ls in [
        ("monitor1", "Existing experts only", "#6d7685", "--"),
        ("rolling1", "Rolling LightGBM on errors", "#be5f20", "-"),
        ("adaptive1", "Online discovery", "#006677", "-"),
    ]:
        a.plot(
            d.start + 50,
            d[col],
            color=color,
            lw=2.1 if col == "adaptive1" else 1.6,
            ls=ls,
            label=label,
        )
    a.legend(loc="upper left", frameon=False, fontsize=9, ncol=3)
    a.text(825, 2.12, "New local slope", color="#006677", weight="bold", fontsize=10)
    a.text(
        2440,
        2.12,
        "Additional nonlinear effect",
        color="#984618",
        weight="bold",
        fontsize=10,
    )
    b.set_title(
        "B. What the new experts learned on independent inputs",
        loc="left",
        fontweight="bold",
    )
    b.set(
        ylabel="Coefficient on true effect",
        xlabel="Observed outcomes",
        ylim=(-0.06, 1.13),
        yticks=[0, 0.25, 0.5, 0.75, 1],
    )
    for col, label, color in [
        ("slope", "Local slope", "#006677"),
        ("steps", "Nonlinear effect", "#be5f20"),
    ]:
        b.plot(p.index, p[col], marker="o", linewidth=2, color=color, label=label)
        b.annotate(
            f"{p[col].iloc[-1]:.2f}",
            (4800, p[col].iloc[-1]),
            xytext=(-6, 7),
            textcoords="offset points",
            color=color,
            ha="right",
            weight="bold",
        )
    b.legend(loc="upper left", frameon=False, fontsize=9)
    fig.savefig(root / "discovery.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        records = list(pool.map(trial, SEEDS))
    probe = pd.DataFrame([r for values, _ in records for r in values])
    offset = pd.DataFrame([r for _, r in records])
    original = (
        read(args.directory / "folds.csv").query("task == 'offset'").sort_values("fold")
    )
    np.testing.assert_array_equal(original.fold, offset.fold)
    np.testing.assert_array_equal(original.created, offset.created)
    np.testing.assert_allclose(original.adaptive1, offset.adaptive, rtol=1e-8)
    probe.to_csv(args.directory / "probe.csv", index=False, float_format="%.12g")
    offset.to_csv(args.directory / "offset.csv", index=False, float_format="%.12g")
    print(
        probe.groupby("observed")[["slope", "steps", "active", "error", "signal"]]
        .mean()
        .round(3)
    )
    print(
        offset.groupby(offset.created > 0)[["frozen_created", "fixed_sd", "monitor_sd"]]
        .mean()
        .round(3)
    )
    if args.plot:
        plot(args.directory)
