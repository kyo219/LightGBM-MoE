"""Evaluate automatic selection of the opening forecast on chronological splits."""

import argparse
import copy
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import benchmark_nonlinear_states as trees
import benchmark_online_regimes as online
import benchmark_regime_revision as revision
import benchmark_state_birth as states
import lightgbm_moe as lgb
import numpy as np
import pandas as pd
from benchmark_regimes import segments
from benchmark_without_em import MATCH, comparison, drift_comparison, paired, rmse
from moe_tasks import evaluate, sensor, synthetic

HISTORY = (*revision.PAST, *revision.SUITES)
TASKS = ("single", "scale", "iid", "iid3", "weak", "persistent", "curved", "late")
TRIALS = {"opening_dev": range(121700, 121703), "opening_test": range(126400, 126412)}
BASE = online.native.BASE


def groups(suite):
    if suite in HISTORY:
        return revision.jobs(suite)
    if suite == "sensor":
        return [
            [("sensor", f"shift_{shift}", month)]
            for shift in range(3)
            for month in (3, 5, 6, 8)
        ]
    return [[("synthetic", name, i)] for i in TRIALS[suite] for name in TASKS]


def sample(suite, job):
    if suite in TRIALS:
        return synthetic(*job[1:])
    if suite == "sensor":
        return sensor(int(job[1][-1]), job[2])
    if suite in revision.SUITES or suite in trees.NEW or suite in states.EXTRA:
        generator = (
            revision
            if suite in revision.SUITES
            else trees
            if suite in trees.NEW
            else states
        )
        return next(case[1:-1] for case in generator.series(job[2]) if case[0] == job)
    return online.sample(suite, job)


def score(suite, model, cases, additive=None):
    control = copy.copy(model)
    control._opening = control._calibration = None
    new = suite not in HISTORY
    path = (
        "compact"
        if model._opening
        else "calibration"
        if model._calibration
        else "unchanged"
    )
    rows = []
    for row, x, y, starts in cases:
        previous = evaluate(control, x, y, starts)
        current = (
            evaluate(model, x, y, starts, chunks=new)
            if new or model._extended
            else previous
        )
        result = {
            **row,
            "path": path,
            **{"previous_" + k: v for k, v in previous.items()},
            **current,
        }
        if additive is not None:
            pred = np.concatenate(
                [
                    additive.adaptive_stream().predict_then_observe(x[p], y[p])
                    for p in segments(np.arange(len(y)), starts)
                ]
            )
            result["adaptive_stream"] = rmse(pred - y)
        rows.append(result)
    return rows


def fit(suite, group):
    cases = []
    for job in group:
        x, y, parts, starts = sample(suite, job)
        a, v, c, t = parts
        if not cases:
            opts = {"validation": (x[v], y[v]), "calibration": (x[c], y[c])}
            model = lgb.fit_adaptive_regimes(x[a], y[a], **opts)
            additive = (
                lgb.fit_experts(x[a], y[a], **opts) if suite not in HISTORY else None
            )
            train = np.r_[a, v, c]
            features, labels = x[train], y[train]
        else:
            np.testing.assert_array_equal(x[np.r_[a, v, c]], features)
            np.testing.assert_array_equal(y[np.r_[a, v, c]], labels)
        row = online.native.identity(job, x, y, parts, starts)
        cases.append((row, x[t], y[t], starts[t]))
    return score(suite, model, cases, additive)


def reconcile(suite, data):
    if suite not in HISTORY:
        expected = [
            online.native.identity(job, *sample(suite, job))
            for group in groups(suite)
            for job in group
        ]
        paired(data, pd.DataFrame(expected))
        return data
    old = pd.read_csv(BASE / "regime_revision" / f"{suite}.csv")
    table = paired(
        data,
        old[[*MATCH, "birth", "birth_nll"]].rename(
            columns={"birth": "archive", "birth_nll": "archive_nll"}
        ),
    )
    if suite in online.DEVELOPMENT:
        ref = BASE / "without_em"
        prior = drift_comparison(ref) if suite == "drift" else comparison(ref, suite)
        columns = [
            k
            for k in ("native", "native_lag", "adaptive_stream", "single_ordered")
            if k in prior
        ]
        table = paired(table, prior[[*MATCH, *columns]])
    return table


def aggregate(suite, frame):
    rows = []
    for task, p in [("all", frame), *list(frame.groupby("task"))]:
        for ref in (
            "previous_rmse",
            "previous_nll",
            "adaptive_stream",
            "native",
            "native_lag",
            "single_ordered",
        ):
            if ref not in p:
                continue
            metric = "nll" if ref == "previous_nll" else "rmse"
            delta = p[metric] - p[ref]
            value = (
                online.native.pooled
                if metric == "rmse"
                else lambda x, size: np.average(x, weights=size)
            )
            previous = value(p[ref], p.test)
            actual = value(p[metric], p.test)
            rows.append(
                {
                    "suite": suite,
                    "task": task,
                    "reference": ref,
                    "n": len(p),
                    "wins": sum(delta < -1e-9),
                    "ties": sum(delta.abs() <= 1e-9),
                    "losses": sum(delta > 1e-9),
                    "previous": previous,
                    "current": actual,
                    "change": actual / previous - 1
                    if metric == "rmse"
                    else actual - previous,
                    "worst": (p.rmse / p[ref] - 1).max()
                    if metric == "rmse"
                    else delta.max(),
                }
            )
    return rows


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--workers", type=int, default=6)
    cli.add_argument(
        "--suite",
        choices=[*HISTORY, *TRIALS, "sensor", "all", "history"],
        default="opening_dev",
    )
    cli.add_argument("--report", action="store_true")
    args = cli.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    suites = (
        (*HISTORY, *TRIALS, "sensor")
        if args.suite == "all"
        else HISTORY
        if args.suite == "history"
        else (args.suite,)
    )
    results = []
    with ProcessPoolExecutor(args.workers) as pool:
        for suite in suites:
            file = args.out / f"{suite}.csv"
            if args.report:
                data = pd.read_csv(file)
                baseline = data.drop(
                    columns=[
                        "archive",
                        "archive_nll",
                        "native",
                        "native_lag",
                        "single_ordered",
                        "adaptive_stream",
                    ]
                    if suite in HISTORY
                    else [],
                    errors="ignore",
                )
                checked = reconcile(suite, baseline)
                pd.testing.assert_frame_equal(
                    data, checked, check_dtype=False, rtol=1e-10, atol=1e-11
                )
            else:
                batches = pool.map(partial(fit, suite), groups(suite))
                data = reconcile(
                    suite, pd.DataFrame([row for batch in batches for row in batch])
                )
                data.to_csv(file, index=False, float_format="%.17g")
            if not np.isfinite(data.select_dtypes("number")).all().all():
                raise ValueError("Invalid scores")
            results.extend(aggregate(suite, data))
            print(suite, len(data), data.path.value_counts().to_dict(), flush=True)
    if args.report:
        pd.DataFrame(results).to_csv(
            args.out / "comparisons.csv", index=False, float_format="%.12g"
        )


if __name__ == "__main__":
    main()
