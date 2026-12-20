"""Rebuild the lookahead comparison from the paired, held-out predictions."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from benchmark_lookahead import KEY, jobs
from report_expert_value import check, interval, pooled, read, validate

METHODS = ("greedy", "lookahead", "both")


def verify(frame):
    validate(frame, jobs)
    for key in ("compared", "switched", "second_selected"):
        check(frame[key].dtype == bool, "Invalid decision")
    check(
        (frame.compared | ~(frame.switched | frame.second_selected)).all(),
        "Missing alternative",
    )
    check((frame.both_cpu >= frame.greedy_cpu).all(), "Incomplete time")
    for arm in METHODS:
        fields = [arm, arm + "_tail", arm + "_cpu"]
        check(
            np.isfinite(frame[fields]).all().all() and (frame[fields] > 0).all().all(),
            "Invalid scores or time",
        )
        check(frame[arm + "_leaves"].between(0, 4096).all(), "Invalid number of leaves")
        check(frame[arm + "_gates"].between(0, 4).all(), "Invalid number of experts")
        check(
            frame.loc[frame.group == "pair", arm + "_iou"].between(0, 1).all(),
            "Missing recovery score",
        )
    for mask, left, right in [
        (~frame.switched, "lookahead", "greedy"),
        (~frame.second_selected, "both", "greedy"),
        (frame.second_selected == frame.switched, "both", "lookahead"),
    ]:
        for suffix in ("", "_tail", "_gates", "_leaves", "_iou"):
            np.testing.assert_allclose(
                frame.loc[mask, left + suffix],
                frame.loc[mask, right + suffix],
                rtol=1e-9,
                atol=1e-10,
            )


def summarize(frame):
    verify(frame)
    results = []
    for (group, task), d in frame.groupby(KEY[:2]):
        row = {
            "group": group,
            "task": task,
            "folds": len(d),
            "test": d.test.sum(),
            "compared": d.compared.sum(),
            "switched": d.switched.sum(),
            "second_selected": d.second_selected.sum(),
        }
        tail_n = (d.test + 99) // 100
        for arm in METHODS:
            row[arm] = pooled(d, arm)
            row[arm + "_tail"] = np.sqrt(
                np.average(d[arm + "_tail"] ** 2, weights=tail_n)
            )
            row[arm + "_cpu"] = d[arm + "_cpu"].sum()
            if group == "pair":
                row[arm + "_recovered"] = (d[arm + "_iou"] > 0.8).sum()
            if arm == "greedy":
                continue
            row[arm + "_pct"] = 100 * (row[arm] / row["greedy"] - 1)
            row[arm + "_tail_pct"] = 100 * (row[arm + "_tail"] / row["greedy_tail"] - 1)
            if group not in ("external", "window"):
                row[arm + "_low"], row[arm + "_high"] = interval(d, arm, "greedy")
        results.append(row)
    return pd.DataFrame(results)


def plot(frame, summary, path):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, ax = plt.subplots(figsize=(9, 4.2))
    tasks = ["balanced", "opposed", "unequal", "rotated", "correlated"]
    metrics = summary.set_index("task")
    for i, task in enumerate(tasks):
        d = frame[frame.task == task]
        pct = 100 * (d.lookahead / d.greedy - 1)
        row = metrics.loc[task]
        jitter = np.random.default_rng(917).uniform(-0.16, 0.16, len(d))
        ax.scatter(
            pct, i + jitter, s=18, alpha=0.55, color="#517597", edgecolors="none"
        )
        color = "#007266" if row.lookahead_pct < 0 else "#b4451a"
        ax.plot([row.lookahead_low, row.lookahead_high], [i, i], lw=2.5, color=color)
        ax.scatter(
            row.lookahead_pct,
            i,
            marker="D",
            s=55,
            color=color,
            edgecolors="white",
            zorder=3,
        )
        ax.text(
            46,
            i,
            f"{row.lookahead_pct:+.1f}%",
            color=color,
            va="center",
            weight="bold",
            ha="right",
        )
    ax.set(
        yticks=range(len(tasks)),
        yticklabels=[t.capitalize() for t in tasks],
        xlim=(-80, 47),
        ylim=(4.55, -0.55),
        xticks=range(-80, 31, 20),
    )
    ax.xaxis.set_major_formatter(PercentFormatter(100))
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7)
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)
    ax.axvline(0, color="#617182", lw=1)
    ax.set_title(
        "Test RMSE change with lookahead",
        loc="left",
        fontsize=16,
        weight="bold",
        pad=32,
    )
    ax.text(
        0,
        1.04,
        "Lower is better. Dots show individual runs. Diamonds show pooled results with 95% bootstrap intervals.",
        transform=ax.transAxes,
        fontsize=9,
    )
    fig.subplots_adjust(left=0.14, right=0.985, bottom=0.12, top=0.8)
    fig.savefig(path, dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    root = parser.parse_args().directory
    frame = read(root / "folds.csv")
    summary = summarize(frame)
    plot(frame, summary, root / "pairs.png")
    summary.to_csv(root / "summary.csv", index=False, float_format="%.10g")
    for name in METHODS:
        print(name, "CPU seconds", round(frame[name + "_cpu"].sum(), 2))
        if name != "greedy":
            change = summary[name + "_pct"]
            print(
                "Improved / within 1% / worse",
                (change < -1).sum(),
                (change.abs() <= 1).sum(),
                (change > 1).sum(),
            )
