"""Measure repeated discovery, joint updates, replacement and pruning."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import process_time
from unittest.mock import patch

import lightgbm_moe as lgb
import numpy as np
import pandas as pd
from benchmark_automatic import (
    KEY,
    SOURCES,
    WINDOWS,
    archive,
    compressor,
    leaf_count,
    parts,
    sample,
)
from lightgbm_moe import _evolution
from lightgbm_moe.residual import _dense_fit as dense_fit
from previous_automatic import previous_fit
from report_expert_value import check, interval, pooled, read, validate
from scipy.optimize import linear_sum_assignment
from switching_tasks import source

ARMS = ("previous", "grow", "full")
ACTIONS = ("add", "refit", "replace", "drop")
MULTI = ("steps", "stepsmall", "tails")


def jobs():
    return [
        *(("multi", k, i) for k in (*MULTI, "trees") for i in range(46000, 46020)),
        *(
            ("hybrid", k, i)
            for k in ("trees", "weak", "strong")
            for i in range(47000, 47020)
        ),
        *(
            ("noise", k, 48000 + 100 * j + i)
            for j, k in enumerate(("clean", "jitter", "medium", "large"))
            for i in range(20)
        ),
        *((g, k, i) for g in ("day", "evening") for k in WINDOWS for i in range(9)),
    ]


def confirmation():
    return [
        (g, k, i) for g in ("day", "evening") for k in WINDOWS for i in range(9, 27)
    ]


def multiple(task, seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(10000, 14))
    y = x[:, 13] + rng.normal(scale=0.5, size=len(x))
    if task in MULTI:
        for j in range(6):
            mask = x[:, j] > (1.35 if task == "tails" else 0.9)
            y += mask * x[:, 6 + j] * (1 if task == "stepsmall" else 4)
    if task in ("stepsmall", "trees"):
        y += (
            4 * ((x[:, 9] > 0.5) & (x[:, 10] < 0.2))
            + 3 * (x[:, 8] > 1)
            - 6.0 * (x[:, 12] > 0.3)
        )
    return x, y, np.split(np.arange(len(y)), [5000, 6500, 8000])


def dataset(job):
    group, k, i = job
    if group == "multi":
        return multiple(k, i)
    if group in ("day", "evening"):
        x, y, splits = compressor(8 if group == "day" else 16, 24000 + 3000 * (i // 3))
        return (x[:, :-1] if k == "pressure" else x), y, parts(splits[i % 3])
    return sample(job)


def overlap(model, x, task):
    truth = (x[:, :6] > (1.35 if task == "tails" else 0.9)).astype(float)
    weights = model.gate_weights(x)
    intersection = truth.T @ weights
    union = truth.sum(axis=0)[:, None] + (1 - truth).T @ weights
    scores = intersection / union
    return scores[linear_sum_assignment(scores, maximize=True)].sum() / 6


def trial(job):
    x, y, (a, b, c, t) = dataset(job)
    assert len(np.unique(np.r_[a, b, c, t])) == len(a) + len(b) + len(c) + len(t)
    row = {**dict(zip(KEY, job, strict=True)), "test": len(t)}
    training = x[a], y[a]
    pairs = {"validation": (x[b], y[b]), "calibration": (x[c], y[c])}
    models = {}
    moves = _evolution._moves

    def additions(*args):
        return (m for m in moves(*args) if m.action == "add")

    for arm in np.random.default_rng(job[-1] + 917).permutation(ARMS):
        fit = previous_fit if arm == "previous" else dense_fit
        with patch.object(_evolution, "_moves", additions if arm == "grow" else moves):
            start = process_time()
            model = fit(*training, **pairs)
            row[arm + "_cpu"] = process_time() - start
        models[arm] = model
        row[arm + "_leaves"] = leaf_count(model)
        row[arm + "_gates"] = len(model.gates)
        loss = (model.predict(x[t]) - y[t]) ** 2
        n = (len(t) + 99) // 100
        row[arm] = np.sqrt(loss.mean())
        row[arm + "_tail"] = np.sqrt(np.partition(loss, -n)[-n:].mean())
        if job[0] == "multi" and job[1] in MULTI:
            row[arm + "_iou"] = overlap(model, x[t], job[1])

    model = models["full"]
    assert model.evolution[-1]["action"] == "stop"
    assert (
        model.evolution[-1]["count"]
        == len(model.gates)
        == sum(h["retained"] for h in model.history)
    )
    assert all(e["action"] == "add" for e in models["grow"].evolution[:-1])
    events = model.evolution[:-1]
    for e in events:
        assert all(
            e[k + "_mse_gain"] > 0
            for k in ["validation", "calibration", "pooled", "training"]
        )
    for action in ACTIONS:
        row[action] = sum(e["action"] == action for e in events)
    row["initial"] = sum(
        h["retained"] for h in models["previous"].history if "residual_fit" not in h
    )
    parts = model.contributions(x[t])
    np.testing.assert_allclose(
        parts[:, 0], models["previous"].contributions(x[t])[:, 0], atol=1e-9, rtol=1e-9
    )
    with TemporaryDirectory() as root:
        path = Path(root) / "model.json"
        model.save_model(path)
        loaded = lgb.ExpertRegressor.load_model(path)
        assert loaded.evolution == model.evolution and loaded.history == model.history
        np.testing.assert_allclose(
            parts, loaded.contributions(x[t]), atol=1e-9, rtol=1e-9
        )
    return row


def report(root, plan=jobs):
    d = read(root / "folds.csv")
    validate(d, plan)
    check(
        (d.initial + d["add"] - d["drop"] == d.full_gates).all(), "Gate count mismatch"
    )
    for k in ARMS:
        check(d[k + "_leaves"].between(0, 4096).all(), "Leaf budget exceeded")
        check(
            (d[k + "_cpu"].gt(0) & d[k + "_tail"].ge(d[k]) & d[k].gt(0)).all(),
            "Invalid metrics",
        )
    result = []
    for (group, task), v in d.groupby(["group", "task"], sort=False):
        change = v.full / v.previous - 1
        row = {
            "group": group,
            "task": task,
            "folds": len(v),
            "test": v.test.sum(),
            "win": (change < -1e-9).sum(),
            "loss": (change > 1e-9).sum(),
            "worst": 100 * change.max(),
            "changed": v[list(ACTIONS)].sum(axis=1).gt(0).sum(),
        }
        for action in ACTIONS:
            row[action] = v[action].sum()
        for k in ARMS:
            row[k] = pooled(v, k)
            row[k + "_tail"] = pooled(v, k + "_tail")
            row[k + "_cpu"] = v[k + "_cpu"].mean()
            row[k + "_gates"] = v[k + "_gates"].mean()
            if k + "_iou" in v:
                row[k + "_iou"] = v[k + "_iou"].mean()
        row["pct"] = 100 * (row["full"] / row["previous"] - 1)
        row["vs_grow"] = 100 * (row["full"] / row["grow"] - 1)
        if group not in ("day", "evening"):
            row["lo"], row["hi"] = interval(v, "full", "previous")
        result.append(row)
    summary = pd.DataFrame(result)
    summary.to_csv(root / "summary.csv", index=False, float_format="%.12g")
    print(
        summary[["group", "task", "pct", "vs_grow", "win", "loss", "worst", *ACTIONS]]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--confirmation", action="store_true")
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    if args.download:
        source("sw-791.zip", download=True)
        for name in ("air", "grade"):
            archive(name, download=True, sources=SOURCES).close()
    plan = confirmation if args.confirmation else jobs
    if not args.report_only:
        args.directory.mkdir(exist_ok=True, parents=True)
        with ProcessPoolExecutor(args.workers) as pool:
            rows = []
            for row in pool.map(trial, plan()):
                rows.append(row)
                if len(rows) % 20 == 0:
                    print(len(rows), flush=True)
        pd.DataFrame(rows).to_csv(
            args.directory / "folds.csv", index=False, float_format="%.16g"
        )
    report(args.directory, plan)
