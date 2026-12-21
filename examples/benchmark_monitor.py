"""Replay ordered feedback for a frozen model at several label delays."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import lightgbm_moe as lgb
import numpy as np
import pandas as pd
from benchmark_agreement import KEY, SOURCES, _air, _shift, archive
from benchmark_evolution import multiple
from lightgbm_moe._monitor import _path
from report_expert_value import check, interval, pooled, read, validate
from scipy.signal import lfilter

DELAYS = (1, 24, 168)
SEGMENTS = {
    "start": slice(0, 500),
    "changed": slice(500, 1300),
    "return": slice(1300, None),
}
CASES = {"shift": ("persistent", "reverse", "switch"), "multi": ("stable", "remove")}
SEEDS = range(65000, 65020)
OLD = Path(__file__).resolve().parents[1] / "bench_results/agreement/folds.csv"


def jobs():
    previous = read(OLD)
    return [
        *(("air", task, i) for task in ("NO2", "O3") for i in range(48)),
        *(
            ("pm", row.task, row.fold)
            for row in previous.itertuples()
            if row.group == "beijing" and row.decision == "accepted"
        ),
        *((g, task, i) for g, tasks in CASES.items() for task in tasks for i in SEEDS),
    ]


def inputs(job):
    group, task, fold = job
    if group == "pm":
        return _air(task, fold)
    if group == "air":
        x, y, split = _air("same", fold)
        # Swap the new target with PM2.5 in the common complete-case sample.
        col = {"NO2": 3, "O3": 5}[task]
        target = x[:, col].copy()
        x[:, col] = y
        return x, target, split
    if group == "shift":
        x, y, split = _shift("persistent", fold)
        if task != "persistent":
            ix = split[-1]
            if task == "switch":
                ix = ix[SEGMENTS["changed"]]
            y[ix] = _shift("reverse", fold)[1][ix]
    else:
        x, y, split = multiple("steps", fold)
        if task == "remove":
            ix = split[-1][SEGMENTS["changed"]]
            y[ix] -= 4 * (x[ix, 0] > 0.9) * x[ix, 6]
    return x, y, split


def tracked(group, model, cal):
    """Identify the affected effect for diagnostics without looking at the test labels."""
    if group == "multi" and model.gates:
        effect = (cal[:, 0] > 0.9) * cal[:, 6]
        parts = model.contributions(cal)[:, 1:]
        denom = np.linalg.norm(parts, axis=0) * np.linalg.norm(effect)
        return int(np.argmax((effect @ parts) / np.maximum(denom, 1e-15)))
    if model.selection["agreement"] == "accepted":
        return len(model.gates) - 1
    return None


def cumulative(parts, y):
    """Same conservative multiplier, with no forgetting."""
    d = parts[:, 1:]
    terms = d * (y - parts.sum(axis=1))[:, None]
    energy = np.cumsum(d**2, axis=0)
    score = np.cumsum(terms, axis=0) + np.sqrt(np.cumsum(terms**2, axis=0))
    w = 1 + np.clip(
        np.divide(score, energy, out=np.zeros_like(d), where=energy > 0), -1, 0
    )
    return np.vstack([np.ones(d.shape[1]), w[:-1]])


def apply(parts, weights):
    adjusted = parts.copy()
    adjusted[:, 1:] *= weights
    return adjusted.sum(axis=1)


def rmse(errors):
    return np.sqrt(np.mean(errors**2))


def trial(job):
    group, task, fold = job
    x, y, (a, b, c, t) = inputs(job)
    assert a.max() < b.min() and b.max() < c.min() and c.max() < t.min()
    assert (np.diff(t) > 0).all()
    model = lgb.fit_experts(
        x[a], y[a], validation=(x[b], y[b]), calibration=(x[c], y[c])
    )
    j = tracked(group, model, x[c])
    parts = model.contributions(x[t])
    y = y[t]
    fixed = parts.sum(axis=1)
    predictions = {
        "fixed": fixed,
        "shared": parts[:, 0],
        "cumulative": apply(parts, cumulative(parts, y)),
    }
    if j is not None:
        predictions["omit"] = fixed - parts[:, j + 1]

    # path[k] has seen exactly k labels. Check both extremes of the replay
    # against the public interface before indexing the same path for delays.
    path, _ = _path(parts, y, np.zeros((3, len(model.gates))))

    def with_bias(base, available):
        bias = np.r_[0, lfilter([1 / 16], [1, -15 / 16], y - base)]
        return base + bias[available]

    for lag in DELAYS:
        available = np.maximum(0, np.arange(len(y)) + 1 - lag)
        predictions[f"monitor{lag}"] = apply(parts, path[available])
        predictions[f"bias{lag}"] = with_bias(fixed, available)
        # Post-hoc diagnostic. Apply the identical bias estimator to the
        # predictions actually issued at this delay, before bias correction.
        predictions[f"both{lag}"] = with_bias(predictions[f"monitor{lag}"], available)
    monitor = model.monitor()
    np.testing.assert_allclose(monitor.predict(x[t]), fixed, atol=1e-10)
    np.testing.assert_allclose(
        monitor.predict_then_observe(x[t], y), predictions["monitor1"], atol=1e-10
    )
    np.testing.assert_allclose(monitor.weights, path[-1], atol=1e-10)

    row = dict(zip(KEY, job, strict=True))
    row.update(test=len(y), gates=len(model.gates), tracked=j)
    row.update({name: rmse(y - p) for name, p in predictions.items()})
    traces = []
    if group in CASES:
        for key, ix in SEGMENTS.items():
            for name, pred in predictions.items():
                row[f"{key}_{name}"] = rmse(y[ix] - pred[ix])
        if j is not None:
            trace = path[:-1]
            others = np.delete(trace, j, axis=1)
            for start in range(0, len(trace), 10):
                ix = slice(start, start + 10)
                traces.append(
                    {
                        "group": group,
                        "task": task,
                        "fold": fold,
                        "start": start,
                        "weight": trace[ix, j].mean(),
                        "others": others[ix].mean() if others.size else np.nan,
                    }
                )
    return row, traces


def summarize(root):
    data = read(root / "folds.csv")
    validate(data, jobs)
    old = read(OLD).query("group == 'beijing' and decision == 'accepted'")
    pm = data.query("group == 'pm'").merge(
        old, on=["task", "fold"], validate="one_to_one"
    )
    np.testing.assert_allclose(pm.fixed, pm.auto, atol=1e-8)
    np.testing.assert_allclose(pm.omit, pm.before, atol=1e-8)
    result = []
    for (group, task), d in data.groupby(KEY[:2], sort=False):
        for delay in DELAYS:
            name = f"monitor{delay}"
            ratio = d[name] / d.fixed - 1
            check(np.isfinite(ratio).all(), "Non-finite comparison")
            check((ratio[d.gates == 0] == 0).all(), "Unexpected shared update")
            row = {
                "group": group,
                "task": task,
                "delay": delay,
                "folds": len(d),
                "active": (d.gates > 0).sum(),
                "win": (ratio < -1e-9).sum(),
                "loss": (ratio > 1e-9).sum(),
                "worst": 100 * ratio.max(),
                "fixed": pooled(d, "fixed"),
                "monitor": pooled(d, name),
                "bias": pooled(d, f"bias{delay}"),
                "shared": pooled(d, "shared"),
                "both": pooled(d, f"both{delay}"),
            }
            if delay == 1:
                row["cumulative"] = pooled(d, "cumulative")
            if d.tracked.notna().all():
                row["omit"] = pooled(d, "omit")
            if group in CASES:
                row["lo"], row["hi"] = interval(d, name, "fixed")
                for key in SEGMENTS:
                    row[key + "_pct"] = 100 * (
                        pooled(d, f"{key}_{name}") / pooled(d, key + "_fixed") - 1
                    )
            row["both_vs_bias_pct"] = 100 * (row["both"] / row["bias"] - 1)
            for k in ("monitor", "bias", "shared", "cumulative", "omit", "both"):
                if k in row:
                    row[k + "_pct"] = 100 * (row[k] / row["fixed"] - 1)
            result.append(row)
    summary = pd.DataFrame(result)
    summary.to_csv(root / "summary.csv", index=False, float_format="%.12g")
    cols = [
        "group",
        "task",
        "delay",
        "active",
        "win",
        "loss",
        "monitor_pct",
        "bias_pct",
        "cumulative_pct",
        "worst",
    ]
    print(summary[cols].round(3).to_string(index=False))


def run(directory, workers):
    directory.mkdir(exist_ok=True, parents=True)
    rows, traces = [], []
    with ProcessPoolExecutor(workers) as pool:
        for row, trace in pool.map(trial, jobs()):
            rows.append(row)
            traces.extend(trace)
            if len(rows) % 10 == 0:
                print(len(rows), flush=True)
    pd.DataFrame(rows).to_csv(
        directory / "folds.csv", index=False, float_format="%.16g"
    )
    curve = (
        pd.DataFrame(traces)
        .groupby(["group", "task", "start"], as_index=False)
        .agg(
            weight=("weight", "mean"),
            others=("others", "mean"),
            series=("fold", "nunique"),
        )
    )
    curve.to_csv(directory / "weights.csv", index=False, float_format="%.12g")


def plot(directory):
    import matplotlib.pyplot as plt

    data = read(directory / "weights.csv")
    figure, axes = plt.subplots(
        2, 1, figsize=(9, 5.1), sharex=True, layout="constrained"
    )
    for ax, task, title in zip(
        axes,
        ("switch", "remove"),
        ("A. One effect reverses", "B. One of six effects disappears"),
        strict=True,
    ):
        d = data[data.task == task]
        ax.axvspan(500, 1300, color="#fff0dc")
        ax.plot(
            d.start + 5,
            d.weight,
            label="Affected expert",
            color="#006a80",
            linewidth=2.1,
        )
        ax.plot(
            d.start + 5,
            d.others,
            label="Other experts (mean)",
            color="#a84b2a",
            linewidth=1.5,
            linestyle="--",
        )
        ax.set_title(title, loc="left", fontweight="bold", fontsize=11)
        ax.set(
            ylim=(-0.04, 1.08),
            xlim=(0, 2000),
            ylabel="Multiplier",
            yticks=[0, 0.25, 0.5, 0.75, 1],
        )
        ax.set_xticks([0, 250, 500, 750, 1000, 1300, 1500, 1750, 2000])
        ax.grid(axis="y", alpha=0.22)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(loc="lower left", frameon=False, fontsize=9)
    axes[1].set_xlabel("Test row   ·   effect changes at 500 and returns at 1,300")
    figure.savefig(directory / "recovery.png", dpi=160)
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    if args.download:
        archive("beijing", download=True, sources=SOURCES).close()
    if not args.report_only:
        run(args.directory, args.workers)
    summarize(args.directory)
    if args.plot:
        plot(args.directory)
