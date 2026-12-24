"""Check the paired experiment and report RMSE without mixing physical units."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from benchmark_boundary_noise import CASES, LEVELS, MODES, jobs
from report_expert_value import check, interval, pooled, read, validate

PAIRS = (("adaptive", "growth"), ("full", "blend"))


def verify(d, plan):
    validate(d, plan)
    primary = d.group.eq("noise") & d.task.eq("jitter")
    long_test = d.group.isin(["noise", "transfer", "development"])
    check(d.loc[long_test, "test"].eq(30000).all(), "Invalid retest size")
    check(d.loc[d.group.eq("control"), "test"].eq(1000).all(), "Invalid control")
    for key in [*MODES, "sharp"]:
        if key == "sharp" and not primary.any():
            continue
        s = d
        if key == "sharp":
            check(s[key].notna().equals(primary), "Invalid ablation")
            s = d[primary]
        scores = s[[key, key + "_tail", key + "_cpu"]]
        check(
            np.isfinite(scores).all().all() and (scores > 0).all().all(),
            "Missing scores",
        )
        check(s[key + "_tail"].ge(s[key]).all(), "Invalid upper tail")
        check(s[key + "_leaves"].between(0, 4096).all(), "Leaf budget exceeded")
        check(s[key + "_gates"].between(0, 4).all(), "Expert budget exceeded")
        check(
            s[key + "_adjusted"].between(0, s[key + "_gates"]).all(),
            "Invalid gate count",
        )
        if key in ("growth", "blend"):
            check(s[key + "_adjusted"].eq(0).all(), "Control adjusted")
        u = s[s.group == "noise"]
        if len(u):
            check(u.near.between(1, u.test - 1).all(), "Empty boundary group")
            check(
                np.isfinite(u[["oracle", key + "_excess"]]).all().all(),
                "Missing oracle",
            )
            np.testing.assert_allclose(
                u[key] ** 2 * u.test,
                u[key + "_near"] ** 2 * u.near
                + u[key + "_far"] ** 2 * (u.test - u.near),
                rtol=1e-10,
            )


def summarize(d):
    rows = []
    for (group, task), sub in d.groupby(["group", "task"], sort=False):
        r = {"group": group, "task": task, "folds": len(sub), "test": sub.test.sum()}
        primary = group == "noise" and task == "jitter"
        if group == "noise":
            r.update(near=sub.near.sum(), oracle=pooled(sub, "oracle"))
        for key in [*MODES, *(["sharp"] if primary else [])]:
            r[key] = pooled(sub, key)
            r[key + "_tail"] = pooled(
                sub.assign(test=(sub.test + 99) // 100), key + "_tail"
            )
            r[key + "_fits"] = sub[key + "_adjusted"].gt(0).sum()
            if group == "noise":
                r[key + "_near"] = pooled(sub.assign(test=sub.near), key + "_near")
                r[key + "_far"] = pooled(
                    sub.assign(test=sub.test - sub.near), key + "_far"
                )
                r[key + "_excess"] = np.average(sub[key + "_excess"], weights=sub.test)
        for after, before in [*PAIRS, *([("sharp", "blend")] if primary else [])]:
            pct = 100 * (sub[after] / sub[before] - 1)
            r[after + "_pct"] = 100 * (r[after] / r[before] - 1)
            r[after + "_wins"] = (pct < -1).sum()
            r[after + "_losses"] = (pct > 1).sum()
            r[after + "_worst"] = pct.max()
            if group != "window":
                r[after + "_lo"], r[after + "_hi"] = interval(sub, after, before)
        rows.append(r)
    return pd.DataFrame(rows)


def decision(d, summary):
    primary = summary[(summary.group == "noise") & (summary.task == "jitter")].iloc[0]
    for after, before in PAIRS:
        cpu = 100 * (d[after + "_cpu"].sum() / d[before + "_cpu"].sum() - 1)
        target = (
            primary[after + "_pct"] < -5
            and primary[after + "_hi"] < 0
            and primary[after + "_near"] < primary[before + "_near"]
            and primary[after + "_tail"] < primary[before + "_tail"]
        )
        change = summary[after + "_pct"]
        print(
            after,
            "primary",
            bool(target),
            "CPU %",
            round(cpu, 2),
            "worst %",
            round(change.max(), 2),
            "real wins",
            int((change[summary.group == "window"] < -1).sum()),
        )
        print(
            "Excess MSE reduction %",
            round(
                100 * (1 - primary[after + "_excess"] / primary[before + "_excess"]), 2
            ),
        )


def plot(d, summary, path):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained")
    noise = summary[summary.group == "noise"].set_index("task").loc[list(LEVELS)]
    primary = d[(d.group == "noise") & (d.task == "jitter")]
    for key, label, color, marker in [
        ("blend", "Previous blend", "#ad501e", "o"),
        ("full", "Blend with learned width", "#106d71", "s"),
        ("oracle", "Known conditional mean", "#66717d", "^"),
    ]:
        ax.plot(
            list(LEVELS.values()),
            noise[key],
            label=label,
            c=color,
            marker=marker,
            ms=5,
            lw=1.6,
        )
    ax.set(
        xlabel="Input noise standard deviation",
        ylabel="Test RMSE",
        title="Overlapping effects",
    )
    ax.legend(frameon=False, fontsize=9)
    idx = primary.full.div(primary.blend).sort_values().index
    for key, label, color, marker in [
        ("sharp", "Center only", "#9ba7b1", "o"),
        ("full", "Center and width", "#106d71", "D"),
    ]:
        pct = 100 * (primary[key] / primary.blend - 1)
        bx.scatter(
            range(1, len(idx) + 1),
            pct.loc[idx],
            color=color,
            label=label,
            s=18,
            marker=marker,
        )
    bx.axhline(0, c="#69737c", lw=1, zorder=0)
    bx.set(
        xlabel="Paired fits ranked by change with width",
        ylabel="RMSE change vs previous blend",
        title="Input noise SD 0.02 · 30,000 test rows per fit",
    )
    bx.yaxis.set_major_formatter(PercentFormatter(decimals=0))
    bx.legend(frameon=False, fontsize=9)
    for axis in (ax, bx):
        axis.grid(axis="y", alpha=0.2)
        axis.spines[["right", "top"]].set_visible(False)
    fig.savefig(path, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    out = parser.parse_args().directory
    verify(read(out / "cases.csv"), lambda: CASES)
    folds = read(out / "folds.csv")
    verify(folds, jobs)
    summary = summarize(folds)
    summary.to_csv(out / "summary.csv", index=False, float_format="%.12g")
    print(
        summary[
            ["group", "task", "adaptive_pct", "full_pct", "full_losses", "full_worst"]
        ]
        .round(3)
        .to_string(index=False)
    )
    decision(folds, summary)
    plot(folds, summary, out / "width.png")
