"""Pair previous and current builds and verify that the full protocol ran."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from benchmark_refinement import PREVIOUS, work

KEY = ["suite", "task", "fold"]
SIZES = ["train", "growth", "calibration", "test"]
BASELINES = ["reference", "moe", "single"]
METRICS = ["previous", "current", *BASELINES]


def read(path):
    return pd.read_csv(path, keep_default_na=False)


def validate(df):
    expected = pd.MultiIndex.from_tuples(work(), names=KEY).sort_values()
    if not df.set_index(KEY).index.sort_values().equals(expected):
        raise ValueError("Missing, extra or duplicated trial")
    if not np.isfinite(df[SIZES]).all().all() or (df[SIZES] <= 0).any().any():
        raise ValueError("Invalid row counts")


def pair(previous, current):
    for data in (previous, current):
        validate(data)
        if not data.leaves.between(0, 4096).all():
            raise ValueError("Invalid leaf count")
    rows = previous.merge(
        current,
        on=[*KEY, *SIZES],
        validate="one_to_one",
        suffixes=("_previous", "_current"),
    ).rename(columns={"rmse_previous": "previous", "rmse_current": "current"})
    validate(rows)
    # Check the previous installation against the archived fold scores before
    # reusing any of the native or single-model controls on those exact rows.
    archive = pd.concat(
        [read(PREVIOUS / f"{k}.csv") for k in ("folds", "confirm", "replicate")]
    )
    join = ["task", "fold", *SIZES]
    dev = rows.suite == "dev"
    recorded = (
        rows.loc[dev, join]
        .merge(
            archive[join + ["residual", "reference", "moe"]],
            on=join,
            how="left",
            validate="one_to_one",
        )
        .merge(
            read(PREVIOUS / "split.csv")[["task", "fold", "test", "single"]],
            on=["task", "fold", "test"],
            how="left",
            validate="one_to_one",
        )
    )
    np.testing.assert_allclose(
        rows.loc[dev, "previous"], recorded.residual, rtol=1e-7, atol=1e-10
    )
    for name in BASELINES:
        rows[name] = rows[name].replace("", np.nan).astype(float)
        rows.loc[dev, name] = recorded[name].to_numpy()
    return rows


def summarize(rows):
    validate(rows)
    if not np.isfinite(rows[METRICS]).all().all() or (rows[METRICS] < 0).any().any():
        raise ValueError("Invalid test scores")
    result = []
    for (suite, task), group in rows.groupby(["suite", "task"]):
        scores = np.sqrt(
            np.average(group[METRICS].to_numpy() ** 2, axis=0, weights=group.test)
        )
        values = dict(zip(METRICS, scores, strict=True))
        row = {
            "suite": suite,
            "task": task,
            "folds": len(group),
            "rows": group.test.sum(),
            **values,
            "previous_pct": 100 * (values["current"] / values["previous"] - 1),
            "moe_pct": 100
            * (values["current"] / min(values["moe"], values["reference"]) - 1),
            "single_pct": 100 * (values["current"] / values["single"] - 1),
            "wins_previous": (group.current < group.previous).sum(),
            "worst_pct": 100 * ((group.current / group.previous).max() - 1),
        }
        if suite in ("new", "series"):
            index = np.random.default_rng(917).integers(
                len(group), size=(5000, len(group))
            )
            ratio = np.sqrt(
                (group.current.to_numpy()[index] ** 2).sum(1)
                / (group.previous.to_numpy()[index] ** 2).sum(1)
            )
            row["low"], row["high"] = np.quantile(100 * (ratio - 1), [0.025, 0.975])
        result.append(row)
    return pd.DataFrame(result)


def plot(table, target):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        2, 1, figsize=(10.8, 10.8), gridspec_kw={"height_ratios": [5, 16]}
    )
    fig.subplots_adjust(left=0.22, right=0.86, top=0.85, bottom=0.10, hspace=0.31)
    fig.text(
        0.04, 0.94, "What improved after the first comparison?", size=18, weight="bold"
    )
    fig.text(
        0.04,
        0.9,
        "Change in pooled test RMSE vs. the previous release candidate (%)     /     Lower is better",
        size=11,
    )
    names = {
        "mpg": "Auto MPG",
        "estate": "Real estate",
        "heat": "Heating load",
        "next": "Pressure history",
        "next_current": "With motor current",
        "band": "Band",
        "shifted": "Shifted XOR",
        "smooth": "Smooth switch",
    }
    for ax, groups, title in zip(
        axes,
        [("external", "window"), ("series", "new")],
        ["New datasets and compressor windows", "New synthetic series"],
        strict=True,
    ):
        frame = table[table.suite.isin(groups)].sort_values("previous_pct")
        ax.set_title(title, fontsize=12, loc="left", pad=12, weight="bold")
        ax.axvline(0, color="#334552", lw=1)
        ax.axvspan(-1, 1, alpha=0.09, color="#3d6193")
        ax.spines[["top", "right", "left"]].set_visible(False)
        labels = []
        for i, r in enumerate(frame.itertuples()):
            val = r.previous_pct
            color = "#047868" if val < -1 else "#b24d26" if val > 1 else "#526275"
            labels.append(
                ("* " if r.suite == "new" else "") + names.get(r.task, r.task.title())
            )
            ax.hlines(i, 0, val, color=color, alpha=0.2, linewidth=7)
            if r.suite in ("series", "new"):
                ax.hlines(i, r.low, r.high, color=color, linewidth=1.5)
            ax.scatter(val, i, s=34, color=color, zorder=5)
            text = f"{val:+.2f}%" if abs(val) >= 0.005 else "0.00%"
            ax.text(
                1.02,
                i,
                text,
                transform=ax.get_yaxis_transform(),
                color=color,
                va="center",
                fontsize=10,
            )
        ax.set(
            yticks=range(len(frame)),
            yticklabels=labels,
            ylim=(len(frame) - 0.45, -0.55),
        )
        ax.grid(axis="x", alpha=0.2)
        ax.tick_params(axis="y", length=0, pad=8)
    fig.text(
        0.04,
        0.037,
        "* New generator. Lines show 95% paired bootstrap intervals over 20 series. Shading marks changes within 1%.",
        size=10,
    )
    fig.savefig(target, dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--current", type=Path)
    args = parser.parse_args()
    if bool(args.previous) != bool(args.current):
        parser.error("Provide both builds or neither")
    path = args.folder / "folds.csv"
    if args.previous:
        paired = pair(read(args.previous), read(args.current))
        paired.to_csv(path, index=False, float_format="%.12g")
    table = summarize(read(path))
    plot(table, args.folder / "comparison.png")
    table.to_csv(args.folder / "summary.csv", index=False, float_format="%.10g")
    print(
        table[
            [
                "suite",
                "task",
                "previous_pct",
                "moe_pct",
                "single_pct",
                "wins_previous",
                "folds",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )
