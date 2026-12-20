"""Measure single-slope discovery, consolidation and dependence on initialization."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from time import process_time
from unittest.mock import patch

import lightgbm_moe as lgb
import numpy as np
import pandas as pd
from benchmark_evolution import (
    KEY,
    MULTI,
    WINDOWS,
    compressor,
    dataset,
    leaf_count,
    overlap,
    parts,
)
from benchmark_tasks import archive, load
from lightgbm_moe import _sparse
from lightgbm_moe.residual import (
    _dense_fit,
    _fit_experts,
    _iterative_fit,
    _residual_specialist,
)
from report_expert_value import check, interval, pooled, read, validate
from switching_tasks import source

ARCHIVE = ("turbine", "co", "bike", "casual", "registered", "power", "zone2", "zone3")
ACTIONS = ("sparse_add", "absorb", "exact", "approx")
ARMS = ("dense", "sparse", "full", "cold", "cold_full")


def jobs():
    return [
        *(("multi", k, i) for k in (*MULTI, "trees") for i in range(51000, 51020)),
        *(
            ("hybrid", k, i)
            for k in ("trees", "weak", "strong")
            for i in range(52000, 52020)
        ),
        *(("control", k, i) for k in ("null", "paired") for i in range(53000, 53020)),
        *(
            (g, k, i)
            for g, folds in (("day", range(9)), ("evening", (3, 4, 5, 8)))
            for k in WINDOWS
            for i in folds
        ),
        *(
            ("archive", k, i)
            for k in ARCHIVE
            for i in range(3 if k in ("turbine", "co") else 4)
        ),
    ]


@lru_cache(maxsize=3)
def _task(k):
    return load(k)


def inputs(job):
    g, k, i = job
    if g == "archive":
        d = _task(k)
        return d.x, d.y, parts(d.splits[i])
    if g in ("day", "evening"):
        x, y, splits = compressor(8 if g == "day" else 16, 51000 + 3000 * (i // 3))
        return (x[:, :-1] if k == "pressure" else x), y, parts(splits[i % 3])
    if g == "control":
        rng = np.random.default_rng(i)
        x = rng.normal(size=(10000, 14))
        y = rng.normal(scale=0.5, size=len(x))
        if k == "paired":
            y += (x[:, 0] > 0.9) * (x[:, 6] - x[:, 7])
        return x, y, np.split(np.arange(len(x)), [5000, 6500, 8000])
    return dataset(job)


def trial(job):
    x, y, (a, b, c, t) = inputs(job)
    assert min(map(len, (a, b, c, t))) > 0
    assert len(np.unique(np.r_[a, b, c, t])) == len(a) + len(b) + len(c) + len(t)
    row = {**dict(zip(KEY, job, strict=True)), "test": len(t)}
    train = x[a], y[a]
    args = {"validation": (x[b], y[b]), "calibration": (x[c], y[c])}

    def record(model, k):
        loss = (model.predict(x[t]) - y[t]) ** 2
        n = (len(t) + 99) // 100
        row[k] = np.sqrt(loss.mean())
        row[k + "_tail"] = np.sqrt(np.partition(loss, -n)[-n:].mean())
        row[k + "_gates"] = len(model.gates)
        if job[0] == "multi" and job[1] in MULTI:
            row[k + "_iou"] = overlap(model, x[t], job[1])

    fits = {}
    for name in np.random.default_rng(job[2] + 917).permutation(["dense", "full"]):
        fit = _iterative_fit if name == "full" else _dense_fit
        begin = process_time()
        model = fit(*train, **args)
        row[name + "_cpu"] = process_time() - begin
        fits[name] = model
        record(model, name)

    full = fits["full"]
    dense = fits["dense"]
    assert dense.evolution[:-1] == full.evolution[: len(dense.evolution) - 1]
    with (
        patch.object(_sparse, "_absorb", lambda model, fit, *a, **kw: fit),
        patch.object(_sparse, "_merge", lambda *a, **kw: None),
    ):
        _sparse._finish(dense, *train, **args)
    record(dense, "sparse")
    row["leaves"] = leaf_count(full)
    events = full.evolution[len(dense.evolution) - 1 : -1]
    assert full.evolution[-1]["action"] == "stop"
    assert (
        len(full.gates)
        == sum(h["retained"] for h in full.history)
        == full.evolution[-1]["count"]
    )
    row["sparse_add"] = sum(e["action"] == "sparse" for e in full.evolution)
    row["absorb"] = sum(e["action"] == "absorb" for e in events)
    row["exact"] = sum(e.get("exact", False) for e in events)
    row["approx"] = sum(e["action"] == "merge" for e in events) - row["exact"]
    if not row["absorb"] and not row["approx"]:
        np.testing.assert_allclose(
            dense.predict(x[t]), full.predict(x[t]), rtol=1e-9, atol=1e-9
        )
    with TemporaryDirectory() as root:
        path = Path(root) / "expert.json"
        full.save_model(path)
        restored = lgb.ExpertRegressor.load_model(path)
        assert full.evolution == restored.evolution and full.history == restored.history
        np.testing.assert_allclose(
            full.contributions(x[t]), restored.contributions(x[t]), rtol=1e-9, atol=1e-9
        )

    cold = _fit_experts(*train, **args, local=False)
    assert not cold.gates and "joint" not in cold.weights
    _residual_specialist(cold, *train, **args)
    record(cold, "cold")
    _sparse._finish(cold, *train, **args)
    record(cold, "cold_full")
    return row


def summarize(root):
    d = read(root / "folds.csv")
    validate(d, jobs)
    check(d.leaves.between(0, 4096).all(), "Leaf budget exceeded")
    check((d.sparse_gates == d.dense_gates + d.sparse_add).all(), "Invalid additions")
    check(
        (d.full_gates == d.sparse_gates - d.absorb - d.exact - d.approx).all(),
        "Invalid consolidation",
    )
    for k in ARMS:
        check(d[k].gt(0).all() and d[k + "_tail"].ge(d[k]).all(), "Invalid scores")
    rows = []
    for (group, task), v in d.groupby(["group", "task"], sort=False):
        ratio = v.full / v.dense - 1
        row = {
            "group": group,
            "task": task,
            "folds": len(v),
            "test": v.test.sum(),
            "win": (ratio < -1e-9).sum(),
            "loss": (ratio > 1e-9).sum(),
            "worst": 100 * ratio.max(),
        }
        for k in ARMS:
            row[k] = pooled(v, k)
            row[k + "_gates"] = v[k + "_gates"].mean()
            row[k + "_tail"] = pooled(v, k + "_tail")
            row[k + "_iou"] = v[k + "_iou"].mean()
        for k in ACTIONS:
            row[k] = v[k].sum()
        for key, k, old in [
            ("pct", "full", "dense"),
            ("vs_sparse", "full", "sparse"),
            ("cold_pct", "cold_full", "cold"),
        ]:
            row[key] = 100 * (row[k] / row[old] - 1)
            if group in ("multi", "hybrid", "control"):
                row[key + "_lo"], row[key + "_hi"] = interval(v, k, old)
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(root / "summary.csv", index=False, float_format="%.12g")
    print(
        summary[
            [
                "group",
                "task",
                "pct",
                "vs_sparse",
                "cold_pct",
                "win",
                "loss",
                "worst",
                *ACTIONS,
            ]
        ]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if args.download:
        source("sw-791.zip", download=True)
        for name in ("power", "turbine", "bike"):
            archive(name, download=True).close()
    if not args.report_only:
        args.directory.mkdir(exist_ok=True, parents=True)
        with ProcessPoolExecutor(args.workers) as pool:
            rows = []
            for row in pool.map(trial, jobs()):
                rows.append(row)
                if len(rows) % 20 == 0:
                    print(len(rows), flush=True)
        pd.DataFrame(rows).to_csv(
            args.directory / "folds.csv", index=False, float_format="%.16g"
        )
    summarize(args.directory)
