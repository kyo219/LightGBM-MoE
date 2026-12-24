"""Recompute budget and order decisions before reporting pooled test errors."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from audit_discovery_order import confirmation_jobs
from benchmark_expert_value import ARMS, KEY, MAX_STARTS, jobs


def read(path):
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def validate(frame, plan=jobs):
    actual = pd.MultiIndex.from_frame(frame[KEY]).sort_values()
    expected = pd.MultiIndex.from_tuples(plan(), names=KEY).sort_values()
    check(actual.equals(expected), "Missing, repeated or extra split")
    check((frame.test > 0).all(), "Invalid test size")


def verify_cpu(folds, trace):
    validate(folds)
    columns = [*KEY, "arm"]
    required = ["cpu", "selection", "rmse"]
    check(
        np.isfinite(trace[required]).all().all() and (trace[required] >= 0).all().all(),
        "Invalid trace",
    )
    check(trace.leaves.between(0, 4096).all(), "Leaf budget exceeded")
    trace = trace.sort_values(columns + ["seed"]).reset_index(drop=True)
    runs = trace.groupby(columns)
    check(
        runs.ngroups == len(folds) * len(ARMS) and set(trace.arm) == set(ARMS),
        "Missing method",
    )
    check(
        (runs.cumcount() + 917 == trace.seed).all()
        and trace.seed.max() < 917 + MAX_STARTS,
        "Invalid start sequence",
    )
    check((runs.cpu.diff().fillna(trace.cpu) > 0).all(), "Invalid CPU times")
    first = trace[trace.seed == 917]
    base = folds.set_index(KEY).sort_index()
    np.testing.assert_allclose(first.groupby(KEY).cpu.max(), base.budget)
    trace = trace.merge(
        folds[KEY + ["budget"]], on=KEY, how="left", validate="many_to_one"
    )
    check(trace.budget.notna().all(), "Unknown split")
    check(
        (trace.groupby(columns).cpu.shift().fillna(0) < trace.budget).all(),
        "Repeated after budget reached",
    )
    last = trace.groupby(columns).tail(1)
    check(
        ((last.cpu >= last.budget) | (last.seed == 916 + MAX_STARTS)).all(),
        "Incomplete CPU race",
    )
    for suffix, candidates in [
        ("", first),
        ("_cpu", trace[trace.cpu <= trace.budget]),
        ("_extra", trace),
    ]:
        winners = candidates.loc[candidates.groupby(columns).selection.idxmin()]
        scores = winners.pivot(index=KEY, columns="arm", values="rmse").sort_index()
        for arm in ARMS:
            np.testing.assert_allclose(base[arm + suffix], scores[arm], rtol=1e-10)
    np.testing.assert_array_equal(first[first.arm == "full"].gates, base.gates)


def verify_paths(order):
    check(order.selection.ge(0).all(), "Missing or invalid selection loss")
    check(order["swap"].notna().equals(order.n >= 2), "Incomplete order reversal")
    check(
        order.alternative.notna().equals(order.alt_selection.notna()),
        "Incomplete alternate path",
    )
    check(
        order.loc[order.alternative.notna(), "apart"].ge(0.05 - 1e-12).all(),
        "Duplicate first choice",
    )
    selected = order.alt_selection < order.selection
    np.testing.assert_allclose(
        order.selected, np.where(selected, order.alternative, order.full)
    )


def policies(order, deletions):
    validate(order)
    verify_paths(order)
    multi = order.n >= 2
    positions = deletions.groupby(KEY).position.apply(lambda p: sorted(p))
    expected = (
        order[multi].set_index(KEY).n.sort_index().map(lambda n: list(range(1, n + 1)))
    )
    check(positions.equals(expected), "Missing or repeated deletion")
    joined = deletions.merge(
        order[KEY + ["full", "test", "n"]],
        on=KEY,
        validate="many_to_one",
        suffixes=("", "_base"),
    )
    for name in ["full", "test", "n"]:
        np.testing.assert_allclose(joined[name], joined[name + "_base"])
    eligible = deletions[
        (deletions.validation_gain > 0) & (deletions.calibration_gain > 0)
    ]
    best = eligible.sort_values(
        ["pooled_gain", "position"], ascending=[False, True]
    ).drop_duplicates(KEY)
    result = order.merge(
        best[KEY + ["position", "removed"]], on=KEY, how="left", validate="one_to_one"
    )
    result["pruned"] = result.removed.fillna(result.full)
    return result


def pooled(d, key):
    return np.sqrt(np.average(d[key] ** 2, weights=d.test))


def interval(d, method, control):
    index = np.random.default_rng(917).integers(len(d), size=(5000, len(d)))
    after = (d[method] ** 2 * d.test).to_numpy()[index].sum(1)
    before = (d[control] ** 2 * d.test).to_numpy()[index].sum(1)
    return np.quantile(100 * (np.sqrt(after / before) - 1), [0.025, 0.975])


def aggregate(folds, order):
    validate(folds)
    paired = folds.merge(
        order[KEY + ["test", "full", "n", "selected", "pruned"]],
        on=KEY,
        validate="one_to_one",
        suffixes=("", "_order"),
    )
    for key, other in [("test", "test_order"), ("gates", "n"), ("full", "full_order")]:
        np.testing.assert_allclose(paired[key], paired[other], rtol=1e-9, atol=1e-10)
    result = []
    for (group, task), d in paired.groupby(KEY[:2]):
        row = {
            "group": group,
            "task": task,
            "folds": len(d),
            "test": d.test.sum(),
            "active": (d.gates > 0).sum(),
        }
        for key in [
            *ARMS,
            *(a + "_cpu" for a in ARMS),
            "global_fit_extra",
            "selected",
            "pruned",
        ]:
            row[key] = pooled(d, key)
        for name, method, control in [
            ("fixed_pct", "full", "global_fit"),
            ("cpu_pct", "full_cpu", "global_fit_cpu"),
            ("extra_pct", "full_cpu", "global_fit_extra"),
            ("ridge_pct", "full", "ridge"),
            ("two_paths_pct", "selected", "full"),
            ("delete_pct", "pruned", "full"),
        ]:
            row[name] = 100 * (row[method] / row[control] - 1)
        if group in ("series", "pair"):
            row["low"], row["high"] = interval(d, "full_cpu", "global_fit_cpu")
        result.append(row)
    return pd.DataFrame(result)


def order_summary(order):
    rows = []
    for scope in ["all", "archive", "window", "series", "pair"]:
        d = order if scope == "all" else order[order.group == scope]
        for name, arm, subset in [
            ("enumeration", "reverse", d),
            ("different_first", "alternative", d.dropna(subset=["alternative"])),
            ("close_first", "alternative", d[d.gap_pct <= 1]),
            ("fixed_swap", "swap", d[d.n >= 2]),
            ("two_paths", "selected", d),
            ("delete", "pruned", d[d.n >= 2]),
        ]:
            if subset.empty:
                continue
            pct = 100 * (subset[arm] / subset.full - 1)
            rows.append(
                {
                    "group": scope,
                    "intervention": name,
                    "folds": len(subset),
                    "better": (pct < -1).sum(),
                    "within": (pct.abs() <= 1).sum(),
                    "worse": (pct > 1).sum(),
                    "best_pct": pct.min(),
                    "worst_pct": pct.max(),
                    "median_pct": pct.median(),
                    "median_abs_pct": pct.abs().median(),
                    "p90_abs_pct": pct.abs().quantile(0.9),
                }
            )
    return pd.DataFrame(rows)


def confirmation(frame):
    validate(frame, confirmation_jobs)
    verify_paths(frame)
    check(
        frame[["stage1", "alt_stage1", "stage2", "alt_stage2"]].ge(0).all().all()
        and frame.pair_iou.between(0, 1).all()
        and frame.alt_pair_iou.between(0, 1).all(),
        "Incomplete confirmation",
    )
    rows = []
    for task, d in frame.groupby("task"):
        check((d.stage1 <= d.alt_stage1).all(), "Wrong initial ranking")
        # The paired generator always provides 500 growth and 1000 test rows.
        methods = [
            "stage1",
            "alt_stage1",
            "stage2",
            "alt_stage2",
            "full",
            "alternative",
            "selected",
        ]
        row = {k: pooled(d, k) for k in methods}
        take = d.alt_selection < d.selection
        success = np.where(take, d.alt_pair_iou, d.pair_iou) > 0.8
        row.update(
            task=task,
            folds=len(d),
            overtake=(d.alt_stage2 < d.stage2).sum(),
            take=take.sum(),
            recovered=(d.pair_iou > 0.8).sum(),
            recovered_selected=success.sum(),
            change_pct=100 * (row["selected"] / row["full"] - 1),
        )
        row["low"], row["high"] = interval(d, "selected", "full")
        rows.append(row)
    return pd.DataFrame(rows).set_index("task")


def plot(summary, path):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.9), sharey=True)
    for ax, (name, row) in zip(axes, summary.iterrows(), strict=True):
        for prefix, color, marker in [("", "#145583", "o"), ("alt_", "#bd490c", "D")]:
            values = [row[prefix + step] for step in ("stage1", "stage2")]
            ax.plot(
                [1, 2],
                values,
                marker=marker,
                ms=7,
                color=color,
                lw=2.5,
                label="Alternative first choice" if prefix else "Greedy first choice",
            )
        ax.set(
            title=name.capitalize(),
            xlim=(0.7, 2.3),
            ylim=(0, 2.55),
            xticks=[1, 2],
            xticklabels=["Step 1", "Step 2"],
        )
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6)
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
        ax.text(
            0.5,
            -0.22,
            f"Alternative ahead in {int(row.overtake)}/{int(row.folds)} at step 2",
            transform=ax.transAxes,
            ha="center",
            fontsize=9,
        )
    axes[0].set_ylabel("Validation RMSE (lower is better)")
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="upper center", ncols=2, frameon=False
    )
    fig.subplots_adjust(left=0.08, right=0.985, bottom=0.2, top=0.8)
    fig.savefig(path, dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    root = parser.parse_args().directory
    folds = read(root / "folds.csv")
    verify_cpu(folds, read(root / "budget.csv"))
    order = policies(read(root / "order.csv"), read(root / "deletion.csv"))
    aggregate(folds, order).to_csv(
        root / "summary.csv", index=False, float_format="%.10g"
    )
    order_summary(order).to_csv(
        root / "order_summary.csv", index=False, float_format="%.10g"
    )
    replication = confirmation(read(root / "confirmation.csv"))
    replication.to_csv(root / "confirmation_summary.csv", float_format="%.10g")
    plot(replication, root / "growth.png")
