"""Pool held-out squared errors and check that every replacement trial is present."""

import argparse
from pathlib import Path

import benchmark_tasks
import numpy as np
import pandas as pd
from adaptive_data import jobs
from benchmark_replacement import EVENING, LATER, NIGHT, SYNTHETIC

METHODS = ("reference", "moe", "shared", "residual")


def expected_rows(start):
    items = {(name, i) for name in SYNTHETIC for i in range(start, start + 20)}
    measured = {11000: EVENING, 12000: NIGHT, 13000: LATER}[start]
    items.update((name, i) for name in measured for i in range(3))
    if start == 11000:
        original = {(name, i) for name, i, *_ in jobs(True)}
        items.update(original)
        items.update((name, i) for name in benchmark_tasks.AUDIT for i in range(5))
        for name, (source, _) in benchmark_tasks.EXTRA_TARGETS.items():
            items.update((name, i) for task, i in original if task == source)
    return items


def summarize(table, *, start):
    expected = expected_rows(start)
    actual = set(zip(table.task, table.fold, strict=True))
    if len(table) != len(expected) or expected != actual:
        raise ValueError(f"Expected all {len(expected)} distinct task and fold pairs")
    if (
        not np.isfinite(table[[*METHODS, "test"]]).all().all()
        or (table.test <= 0).any()
        or (table[list(METHODS)] < 0).any().any()
    ):
        raise ValueError("Missing or invalid scores")
    result = []
    for name, part in table.groupby("task"):
        scores = {
            k: np.sqrt(np.average(part[k] ** 2, weights=part.test)) for k in METHODS
        }
        change = {
            k + "_pct": 100 * (scores["residual"] / scores[k] - 1) for k in METHODS[:-1]
        }
        both = part.residual < part[["reference", "moe"]].min(axis=1)
        row = {
            "task": name,
            "set": "synthetic"
            if name in SYNTHETIC
            else "new_hours"
            if name in LATER
            else "development",
            "folds": len(part),
            "rows": part.test.sum(),
            **scores,
            **change,
            "wins_both": both.sum(),
            "local_folds": (part.experts > 0).sum(),
            "max_loss_pct": 100 * ((part.residual / part.moe).max() - 1),
        }
        if name in SYNTHETIC:
            idx = np.random.default_rng(808).integers(len(part), size=(5000, len(part)))
            change = 100 * (
                np.sqrt(
                    (part.residual.to_numpy()[idx] ** 2).sum(1)
                    / (part.moe.to_numpy()[idx] ** 2).sum(1)
                )
                - 1
            )
            row["low"], row["high"] = np.quantile(change, [0.025, 0.975])
        result.append(row)
    return pd.DataFrame(result)


def plot(summary, filename):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 8.2), sharex=True)
    fig.subplots_adjust(left=0.15, right=0.97, top=0.79, bottom=0.14, wspace=0.47)
    fig.text(
        0.035,
        0.932,
        "Do residual experts beat the native MoE?",
        fontsize=18,
        weight="bold",
    )
    fig.text(
        0.035,
        0.881,
        "Change in pooled test RMSE (%)     /     Lower is better     /     Both use at most 4,096 leaves",
        fontsize=11,
    )
    for ax, synthetic, title in zip(
        axes, [False, True], ["Measured data", "New synthetic series"], strict=True
    ):
        sub = summary[(summary.set == "synthetic") == synthetic].sort_values("moe_pct")
        ys = np.linspace(0, 1, len(sub))
        ax.set_title(title, loc="left", fontsize=13, weight="bold", pad=12)
        ax.axvline(0, color="#303848", lw=1)
        ax.set(
            yticks=ys,
            yticklabels=[
                ("* " if r.set == "new_hours" else "") + r.task
                for r in sub.itertuples()
            ],
            ylim=(1.035, -0.035),
        )
        ax.grid(axis="x", alpha=0.2)
        ax.spines[["left", "top", "right"]].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=5)
        ax.hlines(ys, sub.reference_pct, sub.moe_pct, color="#abb5c2", lw=1.4)
        if synthetic:
            ax.hlines(ys, sub.low, sub.high, color="#2d736d", lw=2)
        ax.scatter(
            sub.reference_pct,
            ys,
            facecolors="white",
            edgecolors="#3d6193",
            s=40,
            lw=1.6,
            zorder=3,
            label="Vs. 102-round MoE",
        )
        ax.scatter(sub.moe_pct, ys, c="#06766a", s=31, zorder=4, label="Vs. tuned MoE")
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower left",
        bbox_to_anchor=(0.026, 0.047),
        ncol=2,
        frameon=False,
    )
    fig.text(
        0.035,
        0.026,
        "* Next observations from the same compressor. Other measured data were used in development. Green lines show paired 95% bootstrap intervals.",
        fontsize=9,
    )
    fig.savefig(filename, dpi=150)
    plt.close(fig)


def independent_baselines(folder):
    # Pair each held-out score with the same split used for the MoE comparison.
    def load(name):
        return pd.read_csv(folder / name, keep_default_na=False)

    baseline = load("split.csv")
    raw = pd.concat([load("folds.csv"), load("confirm.csv")], ignore_index=True)
    chosen = pd.concat([raw[~raw.task.isin(SYNTHETIC)], load("replicate.csv")])
    keys = ["task", "fold", "test"]
    if (
        not baseline.set_index(keys)
        .index.sort_values()
        .equals(chosen.set_index(keys).index.sort_values())
    ):
        raise ValueError("The independent baseline splits do not match")
    paired = chosen.merge(baseline, on=keys, validate="one_to_one")
    methods = ["single", "ordinary", "fixed", "reference", "moe", "shared", "residual"]
    if not np.isfinite(paired[methods]).all().all():
        raise ValueError("Invalid baseline scores")
    square = paired[methods].pow(2).mul(paired.test, axis=0)
    result = np.sqrt(
        square.groupby(paired.task).sum().div(paired.groupby("task").test.sum(), axis=0)
    )
    for method in ("single", "ordinary", "fixed"):
        result[method + "_pct"] = (result.residual / result[method] - 1) * 100
    result.to_csv(folder / "split_summary.csv", float_format="%.10g")


def report(folder):
    def read(name, start, output):
        rows = pd.read_csv(folder / name, keep_default_na=False)
        data = summarize(rows, start=start)
        data.to_csv(folder / output, index=False, float_format="%.10g")
        return data

    first = read("folds.csv", 11000, "summary.csv")
    second = read("confirm.csv", 12000, "confirm_summary.csv")
    final = read("replicate.csv", 13000, "replicate_summary.csv")
    measured = pd.concat([first, second], ignore_index=True)
    combined = pd.concat(
        [measured[measured.set == "development"], final], ignore_index=True
    )
    plot(combined, folder / "comparison.png")
    if (folder / "split.csv").exists():
        independent_baselines(folder)
    for label, data in (
        ("Original suite", first),
        ("Night", second),
        ("Replication", final),
    ):
        both = data.residual < data[["reference", "moe"]].min(axis=1)
        print(
            label,
            "conditions won",
            both.sum(),
            "/",
            len(data),
            "splits won",
            data.wins_both.sum(),
            "/",
            data.folds.sum(),
        )
        print(
            data[
                [
                    "task",
                    "moe_pct",
                    "reference_pct",
                    "shared_pct",
                    "local_folds",
                    "folds",
                ]
            ]
            .round(3)
            .to_string(index=False)
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    report(args.folder)
