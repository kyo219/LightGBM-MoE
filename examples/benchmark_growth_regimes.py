"""Paired evaluation of split/merge regression against three earlier estimators."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import lightgbm_moe as lgb
import numpy as np
import pandas as pd
from benchmark_regimes import (
    KEY,
    SOURCES,
    archive,
    dataset,
    jobs,
    native,
    replay,
    rmse,
    source,
)
from lightgbm_moe import _regime_growth as growth
from report_expert_value import check, read, validate
from scipy.special import ndtr
from switching_tasks import load

SEEDS = range(73000, 73010)
HIDDEN = ("hidden_slopes3", "hidden_slopes4", "hidden_curves3")
VISIBLE = ("visible_slopes3", "visible_slopes4", "visible_curves4")
CONTROLS = ("one", "two", "iid3")
CASES = HIDDEN + VISIBLE + CONTROLS
MODES = ("static", "ordered")
REFERENCES = {
    "static": ("additive", "native", "regimes_static", "no_growth_static"),
    "ordered": ("additive", "native", "regimes_ordered", "lag", "no_growth_ordered"),
}
DISTRIBUTIONS = (
    "regimes_static",
    "regimes_ordered",
    "no_growth_static",
    "no_growth_ordered",
    *MODES,
)
ARMS = ("additive", "native", "lag", *DISTRIBUTIONS)
ACTIONS = ("split", "merge", "delete")


def plan():
    return [("synthetic", k, i) for k in CASES for i in SEEDS] + [
        j for j in jobs() if j[0] != "synthetic"
    ]


def synthetic(task, seed):
    rng = np.random.default_rng(seed)
    n = 9000
    x = rng.normal(size=(n, 5))
    cue, u, v, w, z = x.T
    k = {"one": 1, "two": 2}.get(task, 4 if task.endswith("4") else 3)
    if task in VISIBLE:
        state = (k * ndtr(cue)).astype(int)
    elif task == "iid3" or k == 1:
        state = rng.integers(k, size=n)
    else:
        jump = rng.integers(1, k, size=n) * (rng.random(n) < 0.04)
        jump[0] = rng.integers(k)
        state = np.cumsum(jump) % k
    if "curves" in task:
        functions = np.column_stack(
            [
                3 * np.sin(2 * v),
                3 * np.sign(w - 0.2),
                4 * np.maximum(u, 0) - 1.6,
                1.6 * (z**2 - 1),
            ]
        )[:, :k]
    else:
        slopes = {1: [2], 2: [-3, 3], 3: [-3, 0, 3], 4: [-4, -1.3, 1.3, 4]}
        functions = u[:, None] * slopes[k] + v[:, None]
    scale = np.linspace(0.3, 0.9, k)[state] if k > 1 else 0.6
    y = functions[np.arange(n), state] + scale * rng.normal(size=n)
    parts = np.split(np.arange(n), [4000, 5000, 7000])
    return x, y, parts, (functions, state), np.zeros(n, dtype=bool)


def lag_control(model, x, y, c, t, starts):
    # Same shared mean and AR(1) estimate as audit_regime_feedback.
    residual = y[c] - model.predict(x[c])
    keep = ~starts[c][1:]
    first, second = residual[:-1][keep], residual[1:][keep]
    slope = np.clip(first @ second / max(first @ first, 1e-24), -1, 1)
    mean = model.predict(x[t])
    last = np.r_[0, y[t[:-1]] - mean[:-1]]
    last[starts[t]] = 0
    return mean + slope * last, slope


def recovery(model, mode, dist, x, a, t, truth):
    """Match components on training inputs only, including folds with too few means."""
    functions, state = truth
    predictor = model.filter() if mode == "ordered" else model
    fitted = predictor.predict_distribution(x[a]).component_means
    cost = ((fitted[:, :, None] - functions[a, None, :]) ** 2).mean(axis=0)
    nearest = dist.component_means[:, cost.argmin(axis=0)]
    mapping = np.eye(cost.shape[1])[cost.argmin(axis=1)]
    label = (dist.probabilities @ mapping).argmax(axis=1)
    h = state[t]
    accuracy = np.mean([(label[h == j] == j).mean() for j in np.unique(h)])
    return accuracy, rmse(nearest - functions[t])


def paired_fit(x, y, parts):
    """Reuse exactly the same fitted alternatives, including the old binary model."""
    retained = {}
    select = growth._select

    def capture(branches, features, labels, history, mode):
        selected = select(branches, features, labels, history, mode)
        reduced = [
            m
            for m in branches
            if m.source not in {"input", "markov", "marginal", "constant"}
        ]
        retained[mode] = select(reduced, features, labels, [], mode)
        return selected

    with patch.object(growth, "_select", capture):
        full = lgb.fit_adaptive_regimes(x, y, **parts)
    if not retained:
        return full, full
    return full, lgb.AdaptiveRegimeRegressor(
        retained["static"], retained["ordered"], []
    )


def trial(job):
    group, task, i = job
    data = synthetic(task, i) if group == "synthetic" else dataset(job)
    x, y, (a, v, c, t), truth, starts = data
    check(np.all(np.diff(np.r_[a, v, c, t]) > 0), "Overlapping or unordered data")
    row = dict(zip(KEY, job, strict=True))
    row.update(train=len(a), validation=len(v), calibration=len(c), test=len(t))
    parts = {"validation": (x[v], y[v]), "calibration": (x[c], y[c])}
    additive = lgb.fit_experts(x[a], y[a], **parts)
    previous = lgb.fit_regimes(x[a], y[a], **parts)
    model, ablation = paired_fit(x[a], y[a], parts)
    means = {"additive": additive.predict(x[t])}
    means["native"], row["rounds"] = native(x, y, np.r_[a, v], c, t)
    means["lag"], row["coefficient"] = lag_control(previous._model, x, y, c, t, starts)
    row["adaptive_lag"] = model.selection["lag"]

    for action in ACTIONS:
        proposals = [step for step in model.history if step["action"] == action]
        row[action + "_proposed"] = len(proposals)
        row[action + "_accepted"] = sum(step["accepted"] for step in proposals)
    for prefix, fitted in [
        ("regimes_", previous),
        ("no_growth_", ablation),
        ("", model),
    ]:
        static = fitted.predict_distribution(x[t])
        np.testing.assert_allclose(static.mean, fitted.predict(x[t]))
        ordered = replay(fitted, x[t], y[t], starts[t])
        for mode, dist in zip(MODES, (static, ordered), strict=True):
            name = prefix + mode
            means[name] = dist.mean
            row[name + "_gate"] = fitted.selection[mode]
            row[name + "_nll"] = -dist.logpdf(y[t]).mean()
            if prefix == "regimes_":
                row[name + "_count"] = 2 if mode + "_experts" in fitted.selection else 1
            else:
                for field in ("_count", "_source"):
                    row[name + field] = fitted.selection[mode + field]
            if truth is not None:
                row[name + "_accuracy"], row[name + "_function"] = recovery(
                    fitted, mode, dist, x, a, t, truth
                )
    masks = {}
    if truth is not None:
        row["states"] = truth[0].shape[1]
        h = truth[1][t]
        change = np.r_[False, h[1:] != h[:-1]]
    elif group == "sensor":
        change = load(task, 0).switched[t]
    if truth is not None or group == "sensor":
        following = np.r_[False, change[:-1]] & ~change & ~starts[t]
        masks = {
            "switch": change,
            "following": following,
            "other": ~(change | following),
        }
        for label, mask in masks.items():
            row[label + "_n"] = mask.sum()
    for name, pred in means.items():
        error = pred - y[t]
        row[name] = rmse(error)
        for label, mask in masks.items():
            if mask.any():
                row[name + "_" + label] = rmse(error[mask])
    for mode, refs in REFERENCES.items():
        for ref in refs:
            row[mode + "_vs_" + ref] = row[mode] / row[ref]
        row[mode + "_nll_delta"] = row[mode + "_nll"] - row["regimes_" + mode + "_nll"]
    return row


def run(root, workers):
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        for row in pool.map(trial, plan()):
            rows.append(row)
            if len(rows) % 10 == 0:
                print(len(rows), flush=True)
    pd.DataFrame(rows).to_csv(root / "folds.csv", index=False, float_format="%.16g")


def pooled(values, counts):
    # Empty subsets have no RMSE. Exclude only folds with no matching rows.
    keep = counts > 0
    if not keep.any():
        return np.nan
    return np.sqrt(np.average(values[keep] ** 2, weights=counts[keep]))


def summarize(task, frame, arm):
    row = {"task": task, "arm": arm, "folds": len(frame), "test": frame.test.sum()}
    row["rmse"] = pooled(frame[arm], frame.test)
    if arm in DISTRIBUTIONS:
        count = frame[arm + "_count"]
        row.update(
            nll=np.average(frame[arm + "_nll"], weights=frame.test),
            separate=(count > 1).sum(),
            three_plus=(count >= 3).sum(),
            four_plus=(count >= 4).sum(),
        )
        if task in CASES:
            row.update(
                under=(count < frame.states).sum(),
                exact=(count == frame.states).sum(),
                over=(count > frame.states).sum(),
                accuracy=frame[arm + "_accuracy"].mean(),
                function_rmse=rmse(frame[arm + "_function"]),
            )
    if arm in MODES or arm.startswith("no_growth_"):
        sources = Counter(frame[arm + "_source"])
        row["sources"] = " ".join(f"{k}={v}" for k, v in sorted(sources.items()))
    for label in ("switch", "following", "other"):
        counts = frame[label + "_n"]
        if counts.notna().all():
            row[label + "_n"] = counts.sum()
            row[label] = pooled(frame[arm + "_" + label], counts)
    return row


def compare(scope, tasks, mode, ref, ix):
    # Each row of ix samples the same seeds across all synthetic conditions.
    # Score each task at its own scale before taking equal-weight means.
    row = {"scope": scope, "mode": mode, "reference": ref, "tasks": len(tasks)}
    frames = list(tasks.values())
    all_folds = pd.concat(frames, ignore_index=True)
    row["folds"] = len(all_folds)
    row["worst_ratio"] = (all_folds[mode] / all_folds[ref]).max()
    for metric in ("rmse", "nll"):
        if metric == "nll" and ref not in DISTRIBUTIONS:
            continue
        suffix = "" if metric == "rmse" else "_nll"
        a, b = mode + suffix, ref + suffix
        delta = all_folds[a] - all_folds[b]
        row[metric + "_wins"] = (delta < -1e-9).sum()
        row[metric + "_ties"] = (delta.abs() <= 1e-9).sum()
        row[metric + "_losses"] = (delta > 1e-9).sum()
        values, samples = [], []
        for f in frames:
            x, y, w = (f[k].to_numpy() for k in (a, b, "test"))
            if metric == "rmse":
                values.append(np.sqrt((x**2 @ w) / (y**2 @ w)))
                if ix is not None:
                    samples.append(np.sqrt((x[ix] ** 2).mean(1) / (y[ix] ** 2).mean(1)))
            else:
                values.append(np.average(x - y, weights=w))
                if ix is not None:
                    samples.append((x - y)[ix].mean(1))
        row["ratio" if metric == "rmse" else "nll_delta"] = np.mean(values)
        if samples:
            row[metric + "_lo"], row[metric + "_hi"] = np.quantile(
                np.mean(samples, axis=0), [0.025, 0.975]
            )
    return row


def report(root):
    data = read(root / "folds.csv")
    validate(data, plan)
    check(
        (data.loc[data.group == "synthetic", "test"] == 2000).all(),
        "Invalid seed weight",
    )
    required = [*ARMS, *(k + "_nll" for k in DISTRIBUTIONS)]
    check(
        np.isfinite(data[required]).all().all() and (data[list(ARMS)] > 0).all().all(),
        "Missing, zero or non-finite scores",
    )
    for mode in MODES:
        check(
            data[mode + "_source"].notna().all() and (data[mode + "_count"] >= 1).all(),
            "Missing growth decision",
        )
    tasks = {k: f.sort_values("fold") for k, f in data.groupby("task", sort=False)}
    summary = [summarize(k, f, arm) for k, f in tasks.items() for arm in ARMS]
    pd.DataFrame(summary).to_csv(
        root / "summary.csv", index=False, float_format="%.12g"
    )
    scopes = {
        "hidden": HIDDEN,
        "visible": VISIBLE,
        "multi": HIDDEN + VISIBLE,
        "controls": CONTROLS,
        "synthetic": CASES,
        "real": [k for k in tasks if k not in CASES],
    }
    ix = np.random.default_rng(933).integers(len(SEEDS), size=(5000, len(SEEDS)))
    for filename, groups in [
        ("comparisons", {k: [k] for k in tasks}),
        ("macro", scopes),
    ]:
        rows = []
        for label, keys in groups.items():
            subset = {k: tasks[k] for k in keys}
            for mode, refs in REFERENCES.items():
                for ref in refs:
                    rows.append(
                        compare(
                            label, subset, mode, ref, ix if keys[0] in CASES else None
                        )
                    )
        table = pd.DataFrame(rows)
        table.to_csv(root / f"{filename}.csv", index=False, float_format="%.12g")
        print(
            table.pivot(
                index="scope", columns=["mode", "reference"], values="ratio"
            ).round(4)
        )
    print(data.groupby("task")[[a + "_accepted" for a in ACTIONS]].sum())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if args.download:
        archive("beijing", download=True, sources=SOURCES).close()
        for name in ("sw-791.zip", "sw-357.zip"):
            source(name, download=True)
    if not args.report_only:
        run(args.directory, args.workers)
    report(args.directory)
