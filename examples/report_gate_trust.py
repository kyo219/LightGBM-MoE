"""Aggregate the paired gate study and illustrate the development failure."""

import argparse
from dataclasses import replace
from pathlib import Path

import lightgbm_moe as lgb
import numpy as np
import pandas as pd
from benchmark_gate_trust import SUITES, jobs, uniform
from benchmark_rediscovery import overlapping

METRICS = ["raw", "uniform", "hard", "soft", "calibrated"]
TAIL = ["raw_tail", "calibrated_tail"]


def summarize(frame, suite):
    keys = ["group", "task", "fold"]
    expected = pd.MultiIndex.from_tuples(jobs(suite), names=keys).sort_values()
    if not frame.set_index(keys).index.sort_values().equals(expected):
        raise ValueError("Missing, duplicate or unexpected split")
    metrics = METRICS.copy()
    tails = TAIL.copy()
    if suite in ("replication", "challenge"):
        metrics.append("unguarded")
        tails.append("unguarded_tail")
    if suite in ("holdout", "replication"):
        metrics.extend(["reference", "moe", "single"])
    values = frame[metrics + tails].to_numpy()
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("Invalid test scores")
    if not (frame.test.gt(0) & frame.tail_n.eq((frame.test + 99) // 100)).all():
        raise ValueError("Invalid test size")
    np.testing.assert_allclose(
        frame.test * frame.raw**2 + frame.added,
        frame.test * frame.calibrated**2 + frame.saved,
        atol=1e-9,
        rtol=1e-9,
    )
    result = []
    for (group, task), part in frame.groupby(["group", "task"]):
        row = {
            "suite": suite,
            "group": group,
            "task": task,
            "folds": len(part),
            "test": part.test.sum(),
        }
        for columns, weights in [(metrics, part.test), (tails, part.tail_n)]:
            scores = np.sqrt(
                np.average(part[columns].to_numpy() ** 2, axis=0, weights=weights)
            )
            row.update(zip(columns, scores, strict=True))
        for label in ("", "_tail"):
            row["change" + label + "_pct"] = 100 * (
                row["calibrated" + label] / row["raw" + label] - 1
            )
        delta = 100 * (part.calibrated / part.raw - 1)
        row["better_1pct"] = (delta < -1).sum()
        row["worse_1pct"] = (delta > 1).sum()
        row["worst_pct"] = delta.max()
        row["worst_fold"] = part.loc[delta.idxmax(), "fold"]
        if group in ("series", "stress", "new"):
            index = np.random.default_rng(917).integers(
                len(part), size=(5000, len(part))
            )

            comparisons = [("raw", "calibrated"), ("uniform", "hard")]
            if "unguarded" in metrics:
                comparisons.append(("unguarded", "calibrated"))
            sampled = {
                name: (part[name] ** 2 * part.test).to_numpy()[index].sum(axis=1)
                for name in metrics
            }
            for control, method in comparisons:
                change = 100 * (np.sqrt(sampled[method] / sampled[control]) - 1)
                row[control + "_lo"], row[control + "_hi"] = np.quantile(
                    change, [0.025, 0.975]
                )
        result.append(row)
    return result


def plot(path):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    x, y, _, (a, b, c, t) = overlapping(15009)
    model = lgb.fit_experts(
        x[a], y[a], validation=(x[b], y[b]), calibration=(x[c], y[c])
    )
    ramp = replace(model, gates=[uniform(g) for g in model.gates])
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.1), sharey=True)
    fig.subplots_adjust(left=0.08, right=0.97, top=0.71, bottom=0.23, wspace=0.13)
    fig.text(
        0.04,
        0.9,
        "How much of a local correction should apply?",
        size=18,
        weight="bold",
    )
    fig.text(
        0.04,
        0.825,
        "Overlap series 15009    /    Shading marks gaps between training observations. Dots show test rows.",
        size=11,
    )
    for i, ax in enumerate(axes):
        col = 2 * i + 1
        gate = model.gates[i]
        k = next(n for n, term in enumerate(gate.conditions()[0]) if term[0] == col)
        knots, _ = gate.curves[k]
        low, high = knots[0], knots[-1]
        grid = np.zeros((500, x.shape[1]))
        grid[:, col] = np.linspace(1.784, 1.805, len(grid))
        ax.axvspan(low, high, color="#eef2f5")
        ax.axvline(1.8, color="#1e282e", ls=":", lw=1.6, label="True boundary")
        ax.plot(
            grid[:, col],
            model.gate_weights(grid, calibrated=False)[:, i],
            drawstyle="steps-post",
            color="#b95124",
            lw=2,
            label="Original gate",
        )
        ax.plot(
            grid[:, col],
            model.gate_weights(grid)[:, i],
            color="#007f76",
            lw=3.2,
            label="Calibrated gate",
        )
        ax.plot(
            grid[:, col],
            ramp.gate_weights(grid)[:, i],
            color="#687597",
            lw=1.6,
            ls="--",
            label="Uniform interpolation",
        )
        selected = t[(x[t, col] > low) & (x[t, col] < high) & (x[t, col - 1] < 1.75)]
        ax.scatter(
            x[selected, col],
            model.gate_weights(x[selected])[:, i],
            s=62,
            color="#007f76",
            edgecolor="white",
            zorder=5,
        )
        ax.set_title(
            [
                "Strong correction   /   no selection rows in gap",
                "Weak correction   /   one selection row in gap",
            ][i],
            fontsize=11,
            pad=11,
        )
        ax.set(
            xlim=(1.784, 1.805),
            ylim=(-0.06, 1.06),
            xticks=[1.785, 1.79, 1.795, 1.8, 1.805],
            yticks=np.arange(0, 1.1, 0.25),
            xlabel=f"Feature {col + 1}",
        )
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.spines[["top", "right"]].set_visible(False)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.5, 0.025),
    )
    fig.savefig(path, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    results = []
    for name in SUITES:
        frame = pd.read_csv(args.directory / f"{name}.csv", keep_default_na=False)
        results.extend(summarize(frame, name))
    pd.DataFrame(results).to_csv(
        args.directory / "summary.csv", index=False, float_format="%.10g"
    )
    plot(args.directory / "cuts.png")
