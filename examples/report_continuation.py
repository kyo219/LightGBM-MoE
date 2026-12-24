"""Validate branch identities and summarize held-out errors against two-step search."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from benchmark_continuation import CASES, jobs
from benchmark_lookahead import KEY
from report_expert_value import check, interval, pooled, read, validate

METHODS = ("lookahead", "adaptive", "unpruned", "both", "greedy")
CHOICE = {
    "lookahead": "switched",
    "both": "second_selected",
    "adaptive": "adaptive_selected",
    "unpruned": "unpruned_selected",
}


def verify(d, plan):
    validate(d, plan)
    for k in ["compared", "adaptive_continued", "unpruned_continued", *CHOICE.values()]:
        check(d[k].dtype == bool, "Invalid decision")
    for method in METHODS:
        values = d[[method, method + "_tail", method + "_cpu"]]
        check(
            np.isfinite(values).all().all() and (values > 0).all().all(),
            "Missing errors or time",
        )
        check(d[method + "_leaves"].between(0, 4096).all(), "Leaf limit exceeded")
        check(
            d.loc[d.group == "pair", method + "_iou"].between(0, 1).all(),
            "Invalid region overlap",
        )
    for method, col in CHOICE.items():
        check((~d[col] | d.compared).all(), "Missing alternative")
        np.testing.assert_allclose(
            d[method], np.where(d[col], d.other, d.greedy), rtol=1e-9, atol=1e-10
        )
    # Stopped paths cannot add another gate on a second attempt.
    live = np.where(d.switched, d.first_2.notna(), d.second_2.notna())
    check((d.unpruned_continued == (d.compared & live)).all(), "Missing continuation")
    check(
        (~d.adaptive_continued | d.unpruned_continued).all(), "Unexpected continuation"
    )
    expected = np.where(d.adaptive_continued, d.unpruned_selected, d.switched)
    np.testing.assert_array_equal(d.adaptive_selected, expected)
    for method in ("adaptive", "unpruned"):
        changed = d[method + "_selected"] != d.switched
        check(
            (~changed | d[method + "_continued"]).all(),
            "Late change without continuation",
        )


def summarize(frame):
    verify(frame, jobs)
    results = []
    for (group, task), d in frame.groupby(KEY[:2]):
        changed = d.adaptive_selected != d.switched
        tail_n = (d.test + 99) // 100
        row = {
            "group": group,
            "task": task,
            "folds": len(d),
            "test": d.test.sum(),
            "compared": d.compared.sum(),
            "continued": d.adaptive_continued.sum(),
            "eligible": d.unpruned_continued.sum(),
            "changed": changed.sum(),
            "restored": (changed & d.switched).sum(),
            "late_alternative": (changed & ~d.switched).sum(),
            "disagree_unpruned": (d.adaptive_selected != d.unpruned_selected).sum(),
        }
        for method in METHODS:
            row[method] = pooled(d, method)
            row[method + "_tail"] = np.sqrt(
                np.average(d[method + "_tail"] ** 2, weights=tail_n)
            )
            row[method + "_cpu"] = d[method + "_cpu"].sum()
            if method != "lookahead":
                row[method + "_pct"] = 100 * (row[method] / row["lookahead"] - 1)
                row[method + "_tail_pct"] = 100 * (
                    row[method + "_tail"] / row["lookahead_tail"] - 1
                )
            if group == "pair":
                row[method + "_recovered"] = (d[method + "_iou"] > 0.8).sum()
        if group not in ("external", "window"):
            row["low"], row["high"] = interval(d, "adaptive", "lookahead")
        results.append(row)
    return pd.DataFrame(results)


def plot(cases, path):
    import matplotlib.pyplot as plt

    verify(cases, lambda: CASES)
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2))
    for ax, task in zip(axes, ["correlated", "opposed"], strict=True):
        row = cases[cases.task == task].iloc[0]
        ax.axvline(2, ls="--", lw=1.1, c="#8d9aa7")
        for key, color, marker in [
            ("first", "#106d71", "o"),
            ("second", "#ad501e", "D"),
        ]:
            scores = (
                row[[f"{key}_{i}" for i in range(1, 5)]].dropna().to_numpy(dtype=float)
            )
            ax.plot(
                np.arange(1, len(scores) + 1),
                scores,
                lw=2.5,
                ms=7,
                c=color,
                marker=marker,
                label="Best first step" if key == "first" else "Alternative first step",
            )
            if len(scores) < 4:
                ax.plot([len(scores), 4], [scores[-1]] * 2, ls=":", lw=2, c=color)
        ax.set(
            xlim=(0.75, 4.25),
            xticks=[1, 2, 3, 4],
            xlabel="Growth step",
            title=f"{task.capitalize()}   /   {row.fold}",
        )
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", alpha=0.22)
        ax.tick_params(length=0, pad=6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Validation RMSE (lower is better)")
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="upper center", ncols=2, frameon=False
    )
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.15, top=0.79, wspace=0.2)
    fig.savefig(path, dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    root = parser.parse_args().directory
    frame = read(root / "folds.csv")
    summary = summarize(frame)
    summary.to_csv(root / "summary.csv", index=False, float_format="%.10g")
    plot(read(root / "cases.csv"), root / "reversals.png")
    for name in METHODS:
        print(name, round(frame[name + "_cpu"].sum(), 2), "CPU seconds")
        if name != "lookahead":
            pct = summary[name + "_pct"]
            print(
                "Improved / within 1% / worse",
                (pct < -1).sum(),
                (abs(pct) <= 1).sum(),
                (pct > 1).sum(),
            )
