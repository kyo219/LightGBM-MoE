"""Post-hoc check of every changed synthetic fit on 30 new test blocks."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from benchmark_blend_selection import KEY, data
from lightgbm_moe.residual import _fit_experts
from report_blend_selection import read, verify


def block(group, task, fold, seed):
    if group == "mixed":
        # In this family the parameters themselves vary with the training seed.
        # Keep them fixed and redraw only the inputs and noise.
        rho, theta, strength = np.random.default_rng(fold).uniform(
            [0, -1, 0.5], [0.9, 0, 1.5]
        )
        rng = np.random.default_rng(seed)
        x = rng.normal(size=(1000, 8))
        x[:, 1] = rho * x[:, 0] + np.sqrt(1 - rho**2) * x[:, 1]
        u = x[:, 2] + x[:, 3]
        v = theta * u + np.sqrt(1 - theta**2) * (x[:, 4] - x[:, 5])
        y = (
            x[:, 6]
            + 4 * (u * (x[:, 0] > 0.8) + strength * v * (x[:, 1] > 0.8))
            + rng.normal(scale=0.5, size=len(x))
        )
        return x, y
    x, y, parts = data((group, task, seed))
    return x[parts[-1]], y[parts[-1]]


def trial(item):
    job = tuple(item[k] for k in KEY)
    x, y, (a, b, c, t) = data(job)
    result = dict(zip(KEY, job, strict=True))
    blocks = [block(*job, seed) for seed in range(36000, 36030)]
    xx, yy = (np.concatenate(seq) for seq in zip(*blocks, strict=True))
    assert len(yy) == 30000
    # The jitter generator adds N(0, 0.02²) to the first four inputs.
    if job[1] == "jitter":
        near = np.min(np.abs(xx[:, :4] - 1.8), axis=1) <= 0.06
        result["near_count"] = near.sum()
    for method, mode in (("growth", True), ("blend", "blend")):
        model = _fit_experts(
            x[a],
            y[a],
            validation=(x[b], y[b]),
            calibration=(x[c], y[c]),
            lookahead=mode,
        )
        score = np.sqrt(np.mean((model.predict(x[t]) - y[t]) ** 2))
        np.testing.assert_allclose(score, item[method], rtol=1e-8)
        result[method + "_original"] = score
        error = (model.predict(xx) - yy) ** 2
        result[method] = np.sqrt(error.mean())
        if job[1] == "jitter":
            result[method + "_near_sse"] = error[near].sum()
            result[method + "_far_sse"] = error[~near].sum()
        result[method + "_tail"] = np.sqrt(np.partition(error, -300)[-300:].mean())
        result[method + "_raw"] = np.sqrt(
            np.mean((model.predict(xx, calibrated=False) - yy) ** 2)
        )
    for suffix in ("", "_original", "_tail", "_raw"):
        result["pct" + suffix] = 100 * (
            result["blend" + suffix] / result["growth" + suffix] - 1
        )
    return result


def plot(frame, path):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, ax = plt.subplots(figsize=(7.6, 5.2), layout="constrained")
    ax.axvline(0, color="#81909b", lw=1)
    ax.axhline(0, color="#81909b", lw=1)
    ax.plot([-40, 40], [-40, 40], ls="--", lw=1, color="#b3bdc1")
    for mask, label, color, marker in [
        (frame.task != "jitter", "Other changed fits", "#106d71", "o"),
        (frame.task == "jitter", "Noisy boundaries (jitter)", "#ad501e", "D"),
    ]:
        rows = frame[mask]
        ax.scatter(
            rows.pct_original,
            rows.pct,
            c=color,
            marker=marker,
            s=51,
            linewidths=0.7,
            edgecolors="white",
            alpha=0.92,
            label=label,
            zorder=3,
        )
    for row in frame[frame.task == "jitter"].itertuples():
        ax.annotate(
            str(row.fold),
            (row.pct_original, row.pct),
            xytext=(-8, 5),
            textcoords="offset points",
            ha="right",
            color="#8e4319",
        )
    ax.set(
        xlim=(-37, 41),
        ylim=(-34, 34),
        xlabel="Original test RMSE change",
        ylabel="RMSE change on 30,000 new rows",
    )
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.set_title("Rescoring the same expert paths", loc="left", weight="bold", pad=12)
    ax.spines[:].set_visible(False)
    ax.grid(alpha=0.12)
    ax.legend(loc="upper left", frameon=False)
    fig.savefig(path, dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    frame = read(args.directory / "folds.csv")
    verify(frame)
    eligible = frame.replaced & ~frame.group.isin(["external", "window", "simulation"])
    with ProcessPoolExecutor(4) as pool:
        results = pd.DataFrame(pool.map(trial, frame[eligible].to_dict("records")))
    results.to_csv(args.directory / "retest.csv", index=False, float_format="%.10g")
    plot(results, args.directory / "retest.png")
    print(
        results[[*KEY, "pct_original", "pct", "pct_tail", "pct_raw"]]
        .round(2)
        .to_string(index=False)
    )
