"""Paired gate calibration study. Keep the same discovery and blend while varying activations."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import lightgbm_moe as lgb
import numpy as np
import pandas as pd
from benchmark_local_growth import reference
from benchmark_rediscovery import overlapping
from benchmark_refinement import NEW, fresh, work
from benchmark_replacement import (
    SYNTHETIC,
    compressor,
    dataset,
    leaf_count,
    tuned_model,
)
from lightgbm_moe import residual

PREVIOUS = Path(__file__).resolve().parents[1] / "bench_results/refinement/folds.csv"
WINDOWS = ("late_night", "late_night_current")
STRESS = ("overlap", "gap", "jitter")
SUITES = ("development", "holdout", "stress", "replication", "challenge")


def jobs(suite):
    if suite == "development":
        return work()
    if suite == "stress":
        return [("stress", k, i) for k in STRESS for i in range(18000, 18080)]
    if suite == "challenge":
        return [
            ("stress", k, i) for k in (*STRESS, "offset") for i in range(20000, 20080)
        ]
    repeat = suite == "replication"
    start = 19000 if repeat else 17000
    return [
        *(("window", k, i) for k in WINDOWS for i in range(3)),
        *(
            ("series", k, i)
            for k in (*SYNTHETIC, *NEW)
            for i in range(start, start + 20)
        ),
    ]


def data(group, task, fold, *, repeat=False):
    if group == "stress":
        x, y, _, (a, b, c, t) = overlapping(fold)
        if task in ("gap", "offset"):
            # Exclude a narrow band from training only, keeping selection intact.
            center = 1.8 if task == "gap" else 1.82
            a = a[(np.abs(x[a, :4] - center) > 0.03).all(axis=1)]
        if task == "jitter":
            rng = np.random.default_rng([fold, 1])
            x[:, :4] += rng.normal(scale=0.02, size=(len(y), 4))
        return x, y, (a, b, c, t)
    if task in WINDOWS:
        x, y, splits = compressor(0, 12000 if repeat else 9000)
        split = splits[fold]
        (left, b), (right, c) = split.inner
        if not task.endswith("_current"):
            x = x[:, :-1]
        return x, y, (np.intersect1d(left, right), b, c, split.test)
    return (dataset if group == "dev" else fresh)(task, fold)


def uniform(gate):
    """Same feasible cut interval with no selection labels and no soft adjustments."""
    curves = tuple(
        None if curve is None else ([curve[0][0], curve[0][-1]], [0.0, 1.0])
        for curve in gate.curves
    )
    return replace(gate, curves=curves, strength=0.0)


def trial(job):
    suite, group, task, fold = job
    x, y, (a, b, c, t) = data(group, task, fold, repeat=suite == "replication")
    indices = np.r_[a, b, c, t]
    assert len(indices) == np.unique(indices).size

    def fit():
        return lgb.fit_experts(
            x[a], y[a], validation=(x[b], y[b]), calibration=(x[c], y[c])
        )

    model = fit()
    row = {
        "group": group,
        "task": task,
        "fold": fold,
        "train": len(a),
        "test": len(t),
        "leaves": leaf_count(model),
    }
    assert row["leaves"] <= 4096
    row["path"] = "|".join(g.kind for g in model.gates)
    raw = model.contributions(x[t], calibrated=False)
    calibrated = model.contributions(x[t])
    np.testing.assert_array_equal(raw[:, 0], calibrated[:, 0])
    with TemporaryDirectory() as temp:
        path = Path(temp) / "fit.json"
        model.save_model(path)
        loaded = lgb.ExpertRegressor.load_model(path)
        for mode, parts in [(False, raw), (True, calibrated)]:
            np.testing.assert_allclose(
                loaded.contributions(x[t], calibrated=mode), parts, rtol=1e-9, atol=1e-9
            )

    def score(p):
        return np.sqrt(np.mean((p - y[t]) ** 2))

    hard = np.array([False, *(g.kind in ("axis", "region") for g in model.gates)])
    ramp = replace(model, gates=[uniform(g) for g in model.gates])
    row["uniform"] = score(ramp.predict(x[t]))
    row["hard"] = score(np.where(hard, calibrated, raw).sum(axis=1))
    row["soft"] = score(np.where(hard, raw, calibrated).sum(axis=1))
    row["tail_n"] = n = (len(t) + 99) // 100
    variants = {"raw": raw, "calibrated": calibrated}
    if suite in ("challenge", "replication"):
        variants["unguarded"] = calibrated
        if any(curve is None for gate in model.gates for curve in gate.curves):
            with patch.object(residual, "_wide_gap", return_value=False):
                other = fit()
            np.testing.assert_allclose(
                other.contributions(x[t], calibrated=False), raw, atol=1e-9
            )
            variants["unguarded"] = other.contributions(x[t])
    for name, parts in variants.items():
        prediction = parts.sum(axis=1)
        row[name] = score(prediction)
        loss = (prediction - y[t]) ** 2
        row[name + "_tail"] = np.sqrt(np.partition(loss, -n)[-n:].mean())
    gain = (raw.sum(axis=1) - y[t]) ** 2 - (calibrated.sum(axis=1) - y[t]) ** 2
    row["helped"] = np.sum(gain > 1e-10)
    row["hurt"] = np.sum(gain < -1e-10)
    row["saved"] = np.maximum(gain, 0).sum()
    row["added"] = np.maximum(-gain, 0).sum()
    if suite in ("holdout", "replication"):
        v = np.r_[b, c]
        row["reference"] = score(reference(x, y, a, v, t)[0])
        for name in ("moe", "single"):
            tree, rounds, _, _ = tuned_model(x[a], y[a], x[v], y[v], method=name)
            row[name] = score(tree.predict(x[t], num_iteration=rounds, num_threads=1))
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("suite", choices=SUITES)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--verify-previous", action="store_true")
    args = parser.parse_args()
    tasks = [(args.suite, *j) for j in jobs(args.suite)]
    print(lgb.__file__, flush=True)
    with ProcessPoolExecutor(args.workers) as pool:
        rows = []
        for result in pool.map(trial, tasks):
            rows.append(result)
            if len(rows) % 25 == 0:
                print(len(rows), "/", len(tasks), flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(args.out, index=False, float_format="%.12g")
    if args.verify_previous:
        previous = pd.read_csv(PREVIOUS, keep_default_na=False)
        np.testing.assert_array_equal(
            previous[["suite", "task", "fold"]], frame[["group", "task", "fold"]]
        )
        np.testing.assert_array_equal(previous.path_current, frame.path)
        np.testing.assert_array_equal(previous.leaves_current, frame.leaves)
        np.testing.assert_allclose(previous.current, frame.raw, rtol=1e-7)
