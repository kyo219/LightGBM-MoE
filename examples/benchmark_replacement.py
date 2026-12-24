"""Compare the residual regressor with two native MoE baselines on the same rows."""

import argparse
import zipfile
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import benchmark
import benchmark_tasks
import lightgbm_moe as lgb
import numpy as np
import pandas as pd
import switching_tasks
from adaptive_data import jobs
from benchmark_local_e2e import CONTROL, MULTI, split
from benchmark_local_growth import reference
from benchmark_rediscovery import overlapping

SYNTHETIC = (*CONTROL, *MULTI, "overlap", *switching_tasks.CONTROL)
EVENING = ("evening", "evening_current")
NIGHT = ("night", "night_current")
LATER = ("later", "later_current")


@lru_cache(maxsize=3)
def compressor(start, offset=0):
    with zipfile.ZipFile(switching_tasks.source("sw-791.zip")) as archive:
        frame = pd.read_csv(
            archive.open("MetroPT3(AirCompressor).csv"),
            parse_dates=["timestamp"],
            usecols=["timestamp", "TP3", "Motor_current", "DV_eletric"],
        )
    clock = frame.timestamp.dt
    data = frame.loc[clock.hour.between(start, start + 7) & clock.month.between(2, 8)]
    ordinal = data.groupby(data.timestamp.dt.month).cumcount()
    data = data.loc[ordinal.between(offset, offset + 2999)]
    assert len(data) == 7 * 3000
    breaks = ~data.timestamp.diff().dt.total_seconds().isin([9, 10]).to_numpy()
    idx, x, y, _, _ = switching_tasks.increments(
        data.TP3.to_numpy(),
        data.Motor_current.to_numpy(),
        data.DV_eletric.to_numpy(),
        breaks,
    )
    month = data.timestamp.dt.month.to_numpy()[idx]
    splits = switching_tasks.expanding(np.searchsorted(month, np.arange(3, 10)))
    return x, y, splits


def dataset(task, fold):
    if task in (*EVENING, *NIGHT, *LATER):
        x, y, splits = compressor(
            16 if task in EVENING else 0, 3000 if task in LATER else 0
        )
        s = splits[fold]
        (left, b), (right, c) = s.inner
        return (
            x if task.endswith("_current") else x[:, :-1],
            y,
            (np.intersect1d(left, right), b, c, s.test),
        )
    if task in switching_tasks.CONTROL:
        d = switching_tasks.synthetic(task, fold)
        return d.x, d.y, np.split(np.arange(len(d.y)), [3000, 3500, 4000])
    x, y, _, parts = overlapping(fold) if task == "overlap" else split(task, fold)
    return x, y, parts


def tuned_model(x, y, valid, labels, *, method="moe"):
    best = None
    for config in benchmark.GRID:
        cost = benchmark.cost(method, config[0])
        model = benchmark.models(method, config, x, y, 4096 // cost)[0]
        prev = 0
        for cap in benchmark.CHECKPOINTS:
            rounds = cap // cost
            for _ in range(prev, rounds):
                model.update()
            prev = rounds
            error = model.predict(valid, num_threads=1) - labels
            key = (np.mean(error**2), cap, config)
            if best is None or key < best[0]:
                best = key, model, rounds
    (_, cap, config), model, rounds = best
    return model, rounds, cap, config


def leaf_count(model):
    trees = [*model.trees.values(), *(g.rule for g in model.gates if g.kind == "tree")]
    trees.extend(
        model for gate in model.gates if gate.kind == "agreement" for model in gate.rule
    )
    return sum(t["num_leaves"] for m in trees for t in m.dump_model()["tree_info"])


def trial(job):
    task, fold = job
    x, y, (a, b, c, t) = dataset(task, fold)
    idx = np.concatenate([a, b, c, t])
    assert len(idx) == np.unique(idx).size
    v = np.r_[b, c]
    row = {
        "task": task,
        "fold": fold,
        "train": len(a),
        "growth": len(b),
        "calibration": len(c),
        "test": len(t),
    }
    predictions = {}
    predictions["reference"], row["reference_rounds"] = reference(x, y, a, v, t)
    start = perf_counter()
    native, n, cap, config = tuned_model(x[a], y[a], x[v], y[v])
    row["moe_fit_s"] = perf_counter() - start
    row["moe_cap"] = cap
    row["leaves"], row["rate"], row["minimum"] = config
    start = perf_counter()
    predictions["moe"] = native.predict(x[t], num_iteration=n, num_threads=1)
    row["moe_predict_s"] = perf_counter() - start
    text = native.model_to_string(num_iteration=n)
    row["moe_bytes"] = len(text.encode())
    restored = lgb.Booster(model_str=text)
    np.testing.assert_allclose(
        restored.predict(x[t], num_threads=1), predictions["moe"], atol=1e-8, rtol=1e-8
    )
    row["moe_leaves"] = restored._mixture_num_leaves()
    assert row["moe_leaves"] <= cap
    for name in ("shared", "residual"):
        start = perf_counter()
        model = lgb.fit_experts(
            x[a],
            y[a],
            validation=(x[b], y[b]),
            calibration=(x[c], y[c]),
            local=name == "residual",
        )
        row[name + "_fit_s"] = perf_counter() - start
        start = perf_counter()
        predictions[name] = model.predict(x[t])
        row[name + "_predict_s"] = perf_counter() - start
        row[name + "_leaves"] = leaf_count(model)
        assert row[name + "_leaves"] <= 4096
        if name == "residual":
            row["joint_weight"] = model.weights.get("joint", 0.0)
            row["gates"] = "|".join(g.kind for g in model.gates)
            row["experts"] = len(model.gates)
            with TemporaryDirectory() as folder:
                path = Path(folder) / "model.json"
                model.save_model(path)
                row["residual_bytes"] = path.stat().st_size
                restored = lgb.ExpertRegressor.load_model(path)
            np.testing.assert_allclose(
                restored.contributions(x[t]),
                model.contributions(x[t]),
                atol=1e-9,
                rtol=1e-9,
            )
    for method, p in predictions.items():
        row[method] = np.sqrt(np.mean((p - y[t]) ** 2))
    return row


def work_items():
    work = [j[:2] for j in jobs(True)]
    work.extend((task, i) for task in benchmark_tasks.AUDIT for i in range(5))
    work.extend(
        (task, i)
        for task in benchmark_tasks.EXTRA_TARGETS
        for i in range(len(benchmark_tasks.load(task).splits))
    )
    work.extend((task, i) for task in EVENING for i in range(3))
    work.extend((task, i) for task in SYNTHETIC for i in range(11000, 11020))
    return work


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=5)
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument("--confirm", action="store_true")
    stage.add_argument("--replicate", action="store_true")
    args = parser.parse_args()
    if args.replicate:
        work = [(task, i) for task in LATER for i in range(3)]
        work.extend((task, i) for task in SYNTHETIC for i in range(13000, 13020))
    elif args.confirm:
        work = [(task, i) for task in NIGHT for i in range(3)]
        work.extend((task, i) for task in SYNTHETIC for i in range(12000, 12020))
    else:
        work = work_items()
    with ProcessPoolExecutor(args.workers) as pool:
        rows = []
        for row in pool.map(trial, work):
            rows.append(row)
            if len(rows) % 20 == 0:
                print(f"{len(rows)}/{len(work)}", flush=True)
    pd.DataFrame(rows).to_csv(args.out, index=False, float_format="%.12g")
