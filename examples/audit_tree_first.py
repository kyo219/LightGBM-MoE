"""Measure where the known local signal goes before and after backfitting."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from benchmark_tree_first import KEY, MULTI, inputs, jobs
from lightgbm_moe import _tree_first, residual
from report_expert_value import check, read, validate

STAGES = ("residual", "backfit")


def subset():
    return [j for j in jobs() if j[0] == "multi" and j[1] in MULTI]


def trial(job):
    x, y, (a, b, c, t) = inputs(job)
    data = residual._prepare(x[a], y[a], (x[b], y[b]), (x[c], y[c]))
    forests = residual._shared_forests(data.x, data.y, data.valid, data.labels)
    pilot = _tree_first._start(data, forests)
    _tree_first._specialize(data, pilot)
    rebuilt = _tree_first._refit(data, pilot)

    # Use the data-generating process on held-out rows for diagnostics only.
    task = job[1]
    active = x[t, :6] > (1.35 if task == "tails" else 0.9)
    signal = (active * x[t, 6:12]).sum(axis=1) * (1 if task == "stepsmall" else 4)
    base = x[t, 13].copy()
    if task == "stepsmall":
        base += (
            4 * ((x[t, 9] > 0.5) & (x[t, 10] < 0.2))
            + 3 * (x[t, 8] > 1)
            - 6.0 * (x[t, 12] > 0.3)
        )
    row = {
        **dict(zip(KEY, job, strict=True)),
        "test": len(t),
        "energy": signal @ signal,
    }
    z = residual._design(x[t], data.center, data.scale)
    for stage, model in zip(STAGES, (pilot, rebuilt), strict=True):
        parts = model.contributions(x[t])
        local = parts[:, 1:].sum(1)
        shared = parts[:, 0] - base
        # Separate the six generating axis/slope pairs from any other terms.
        # Do not replace their learned thresholds or coefficients by the truth.
        matched = np.zeros(len(t))
        other_pairs = []
        weights = model.gate_weights(x[t])
        for i, gate in enumerate(model.gates):
            axis = gate.rule[0][0][0]
            coef = model.coefficients[i + 1]
            for j in np.flatnonzero(coef):
                if axis < 6 and j == axis + 6:
                    matched += weights[:, i] * z[:, j] * coef[j]
                else:
                    other_pairs.append(f"{axis}/{j}")
        row[stage + "_other_pairs"] = " ".join(other_pairs)
        row[stage + "_matched_error"] = np.sum((matched - signal) ** 2)
        row[stage + "_extra_energy"] = np.sum((local - matched) ** 2)
        row[stage] = np.sqrt(np.mean((parts.sum(1) - y[t]) ** 2))
        row[stage + "_local"] = local @ signal
        row[stage + "_shared"] = shared @ signal
        row[stage + "_error"] = np.sum((local - signal) ** 2)
    return row


def report(root):
    d = read(root / "signal.csv")
    validate(d, subset)
    check(d.energy.gt(0).all(), "Empty local signal")
    folds = read(root / "folds.csv")
    validate(folds, jobs)
    reference = folds.set_index(KEY).loc[d.set_index(KEY).index]
    for stage in STAGES:
        np.testing.assert_allclose(d[stage], reference[stage], rtol=1e-9, atol=1e-9)
    rows = []
    for task, v in d.groupby("task", sort=False):
        energy = v.energy.sum()
        for stage in STAGES:
            rows.append(
                {
                    "task": task,
                    "stage": stage,
                    "local": v[stage + "_local"].sum() / energy,
                    "shared": v[stage + "_shared"].sum() / energy,
                    "relative_error": np.sqrt(v[stage + "_error"].sum() / energy),
                    "matched_error": np.sqrt(
                        v[stage + "_matched_error"].sum() / energy
                    ),
                    "extra": np.sqrt(v[stage + "_extra_energy"].sum() / energy),
                }
            )
    metrics = pd.DataFrame(rows)
    print(metrics.round(4).to_string(index=False))
    return metrics


def draw(root, metrics):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 5.3))
    fig.subplots_adjust(left=0.21, right=0.97, bottom=0.2, top=0.72, wspace=0.3)
    ink = "#152E45"
    fig.text(
        0.037,
        0.902,
        "How much of the local signal do experts recover?",
        color=ink,
        weight="bold",
        size=17,
    )
    fig.text(
        0.037,
        0.838,
        "Six known regions  /  20 runs per setting  /  Same gates before and after one backfitting pass",
        color=ink,
        size=10,
    )
    stages = [
        ("residual", "Frozen trees", "#657587"),
        ("backfit", "Refitted trees", "#00786B"),
    ]
    for col, (key, title) in enumerate(
        [
            ("local", "Signal amplitude   ·   target 1"),
            ("relative_error", "Relative error   ·   target 0"),
        ]
    ):
        ax = axes[col]
        ax.set_xlim(0, 1.18)
        ax.set_ylim(7.95, -0.75)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
        ax.set_yticks([])
        ax.tick_params(colors=ink, labelsize=9, length=0, pad=7)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#DCE4EB")
        ax.set_title(title, loc="left", color=ink, weight="bold", size=12, pad=12)
        for row, task in enumerate(MULTI):
            values = metrics[metrics.task == task].set_index("stage")
            if col == 0:
                ax.text(
                    -0.055,
                    3 * row + 0.5,
                    ["Strong", "Weak + steps", "Rare"][row],
                    ha="right",
                    va="center",
                    weight="bold",
                    color=ink,
                    size=11,
                )
            for i, (stage, _, color) in enumerate(stages):
                v = values.loc[stage, key]
                y = 3 * row + i
                ax.barh(y, v, color=color, height=0.75)
                ax.text(
                    v + 0.022,
                    y,
                    f"{v:.3f}",
                    ha="left",
                    va="center",
                    weight="bold",
                    color=color,
                    size=9,
                )
    for i, (_, label, color) in enumerate(stages):
        fig.text(0.037 + i * 0.14, 0.062, label, color=color, weight="bold", size=10)
    fig.text(
        0.33,
        0.062,
        "Measured on held-out rows against the sum of the six true local effects.",
        color=ink,
        size=10,
    )
    fig.savefig(root / "signal.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if not args.report_only:
        with ProcessPoolExecutor(args.workers) as pool:
            pd.DataFrame(list(pool.map(trial, subset()))).to_csv(
                args.directory / "signal.csv", index=False, float_format="%.16g"
            )
    draw(args.directory, report(args.directory))
