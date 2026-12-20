"""Paired evaluation of cut revisions and credit assignment across experts."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import lightgbm_moe as lgb
import numpy as np
import pandas as pd
from benchmark_gate_trust import STRESS, WINDOWS, data
from benchmark_refinement import NEW, fresh
from benchmark_replacement import SYNTHETIC, compressor, leaf_count
from lightgbm_moe import residual

CROSSING = ("crossing", "opposing")
BOUNDARIES = (*STRESS, "offset", *CROSSING)
CASES = (("overlap", 15009), ("gap", 20048), ("offset", 20070))


def jobs():
    return [
        *(("case", k, i) for k, i in CASES),
        *(("boundary", k, i) for k in BOUNDARIES for i in range(22000, 22060)),
        *(("window", k, i) for k in WINDOWS for i in range(3)),
        *(("series", k, i) for k in (*SYNTHETIC, *NEW) for i in range(21000, 21020)),
    ]


def crossing(task, fold):
    rng = np.random.default_rng(fold)
    x = rng.normal(size=(6000, 10))
    # Concentrate half of each selection set and test set near both boundaries.
    x[4000::2, :4:2] = rng.uniform(1.775, 1.825, size=(1000, 2))
    strong = x[:, :2].max(axis=1) > 1.8
    weak = x[:, 2:4].max(axis=1) > 1.8
    first = 6 * x[:, 4:].sum(axis=1)
    second = 3 * (x[:, 4:] @ np.tile([1, -1], 3))
    if task == "opposing":
        second -= 0.7 * first
    y = 3 * x[:, 4] + x[:, 5] + rng.normal(scale=0.5, size=len(x))
    y += strong * first + weak * second
    return x, y, np.split(np.arange(len(x)), [4000, 4500, 5000])


def dataset(group, task, fold):
    if group == "window":
        x, y, splits = compressor(0, 15000)
        split = splits[fold]
        (left, b), (right, c) = split.inner
        if not task.endswith("_current"):
            x = x[:, :-1]
        return x, y, (np.intersect1d(left, right), b, c, split.test)
    if task in CROSSING:
        return crossing(task, fold)
    if group == "series":
        return fresh(task, fold)
    return data("stress", task, fold)


def fixed(gates, x, z, y, beta):
    return gates, beta


def conditional(off, on, others):
    return (off - on) * (off + on)


def trial(job):
    group, task, fold, previous = job
    x, y, (a, b, c, t) = dataset(group, task, fold)
    indices = np.r_[a, b, c, t]
    assert len(indices) == len(np.unique(indices))

    def fit():
        fit_model = lgb.fit_experts if previous else residual._fit_experts
        return fit_model(
            x[a],
            y[a],
            validation=(x[b], y[b]),
            calibration=(x[c], y[c]),
            **({} if previous else {"lookahead": False}),
        )

    def rmse(model):
        return np.sqrt(np.mean((model.predict(x[t]) - y[t]) ** 2))

    model = fit()
    prediction = model.predict(x[t])
    with TemporaryDirectory() as folder:
        path = Path(folder) / "model.json"
        model.save_model(path)
        restored = lgb.ExpertRegressor.load_model(path)
        np.testing.assert_allclose(
            restored.predict(x[t]), prediction, atol=1e-9, rtol=1e-9
        )
    loss = (prediction - y[t]) ** 2
    n = (len(t) + 99) // 100
    result = {
        "group": group,
        "task": task,
        "fold": fold,
        "test": len(t),
        "tail_n": n,
        "rmse": np.sqrt(loss.mean()),
        "tail": np.sqrt(np.partition(loss, -n)[-n:].mean()),
        "leaves": leaf_count(model),
        "gates": "|".join(g.kind for g in model.gates),
    }
    assert result["leaves"] <= 4096
    if task in CROSSING:
        strong = x[t, :2].max(axis=1) > 1.8
        weak = x[t, 2:4].max(axis=1) > 1.8
        for name, mask in (("neither", ~strong & ~weak), ("both", strong & weak)):
            result[name + "_n"] = mask.sum()
            result[name] = np.sqrt(loss[mask].mean())
    if not previous:
        revised = sum("previous_cuts" in step for step in model.history)
        result["revised"] = revised
        if group in ("case", "boundary"):
            result["credit_only"] = result["rmse"]
            result["revision_only"] = result["rmse"]
            if revised:
                with patch.object(residual, "_revisit", fixed):
                    result["credit_only"] = rmse(fit())
            if len(model.gates) > 1:
                with patch.object(residual, "_credit", conditional):
                    result["revision_only"] = rmse(fit())
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--previous", action="store_true")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    tasks = [(*job, args.previous) for job in jobs()]
    print(lgb.__file__, flush=True)
    with ProcessPoolExecutor(args.workers) as pool:
        rows = []
        for row in pool.map(trial, tasks):
            rows.append(row)
            if len(rows) % 50 == 0:
                print(len(rows), "/", len(tasks), flush=True)
    pd.DataFrame(rows).to_csv(args.out, index=False, float_format="%.12g")
