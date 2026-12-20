"""Compare greedy, bounded lookahead and two complete paths on the same splits."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from time import process_time
from unittest.mock import patch

import numpy as np
import pandas as pd
from audit_discovery_order import copy_gate, pair_quality
from benchmark_expert_value import (
    KEY,
    NEW,
    PAIRS,
    SYNTHETIC,
    WINDOWS,
    compressor,
    paired,
    rows,
)
from benchmark_joint_routing import BOUNDARIES, dataset
from benchmark_refinement import archive
from benchmark_replacement import leaf_count
from benchmark_tasks import grouped
from lightgbm_moe import residual as m

SOURCES = {
    "seoul": (
        "560/seoul+bike+sharing+demand",
        "139e9908f0a3544bb222386855c9ce107e96467306bb8e4ce936aab59e7baac4",
    ),
    "appliances": (
        "374/appliances+energy+prediction",
        "2fccf354445d886e7917620b0195db1f3e3e34d5a067a93b844694a4c561255a",
    ),
    "voice": (
        "189/parkinsons+telemonitoring",
        "2f82bb0ef96fa7d8d7edf4d97b89173e07c2cca7723440a64bc38918a83345df",
    ),
}


def jobs():
    return [
        *(("external", k, i) for k in SOURCES for i in range(5 if k == "voice" else 3)),
        *(("window", k, i) for k in WINDOWS for i in range(6)),
        *(("pair", k, i) for k in PAIRS for i in range(26000, 26040)),
        *(
            ("transfer", k, i)
            for k in ("rotated", "correlated")
            for i in range(26500, 26520)
        ),
        *(("series", k, i) for k in (*SYNTHETIC, *NEW) for i in range(27000, 27020)),
        *(("boundary", k, i) for k in BOUNDARIES for i in range(28000, 28010)),
    ]


def parts(split):
    (left, b), (right, c) = split.inner
    return np.intersect1d(left, right), b, c, split.test


@lru_cache(maxsize=3)
def external(task):
    with archive(task, sources=SOURCES) as source:
        if task == "voice":
            frame = pd.read_csv(source.open("parkinsons_updrs.data"))
            # Keep subjects disjoint and withhold both the ID and the related motor score.
            values = frame.drop(columns=["subject#", "motor_UPDRS", "total_UPDRS"])
            data = grouped(
                np.column_stack([values, frame.total_UPDRS]),
                frame[["subject#"]].to_numpy(),
            )
            return data.x, data.y, [parts(s) for s in data.splits]
        if task == "seoul":
            frame = pd.read_csv(source.open("SeoulBikeData.csv"), encoding="latin1")
            time = pd.to_datetime(frame.Date, format="%d/%m/%Y") + pd.to_timedelta(
                frame.Hour, unit="h"
            )
            features = pd.get_dummies(
                frame.drop(columns=["Date", "Rented Bike Count"]), dtype=float
            )
            target = frame["Rented Bike Count"]
        else:
            frame = pd.read_csv(source.open("energydata_complete.csv"))
            time = pd.to_datetime(frame.date)
            features = frame.drop(columns=["date", "Appliances", "rv1", "rv2"])
            features["hour"] = time.dt.hour
            target = frame.Appliances
    assert time.is_monotonic_increasing and time.is_unique
    features["weekday"] = time.dt.dayofweek
    blocks = np.array_split(np.arange(len(frame)), 8)
    return (
        features.to_numpy(dtype=float),
        target.to_numpy(dtype=float),
        [
            (np.concatenate(blocks[: i - 2]), *blocks[i - 2 : i + 1])
            for i in range(5, 8)
        ],
    )


def data(job):
    group, task, fold = job
    if group == "external":
        x, y, splits = external(task)
        return x, y, splits[fold]
    if group == "window":
        x, y, splits = compressor(0, 21000 + 3000 * (fold // 3))
        return (x[:, :-1] if task == "pressure" else x), y, parts(splits[fold % 3])
    if group == "transfer":
        x, y, splits = paired("balanced", fold)
        if task == "rotated":
            rotation, _ = np.linalg.qr(
                np.random.default_rng(fold + 10000).normal(size=(8, 8))
            )
            x = x @ rotation
        else:
            # Preserve the noise and the first effect while correlating the two switches.
            v = 4 * (x[:, 4] - x[:, 5])
            y -= v * (x[:, 1] > 0.8)
            x[:, 1] = 0.8 * x[:, 0] + 0.6 * x[:, 1]
            y += v * (x[:, 1] > 0.8)
        return x, y, splits
    if group == "boundary":
        return dataset(*job)
    return rows(job)


def trial(job):
    row, _, _ = reference(job, data(job))
    return row


def reference(job, sample):
    x, y, splits = sample
    a, b, c, t = splits
    assert len(np.unique(np.concatenate(splits))) == sum(map(len, splits))
    v = np.r_[b, c]
    forest, propose, runner_up = m._forest, m._propose, m._alternative
    challenger = []

    def record(openings):
        other = runner_up(openings)
        if other is not None:
            challenger.append(copy_gate(other.gate))
        return other

    @lru_cache(maxsize=8)
    def shared(name, config):
        return forest(x[a], y[a], name, config)

    def forced(*args, stage):
        return [challenger[0]] if stage == 0 else propose(*args, stage=stage)

    def fit(enabled):
        start = process_time()
        model = m._fit_experts(
            x[a],
            y[a],
            validation=(x[b], y[b]),
            calibration=(x[c], y[c]),
            lookahead=enabled,
        )
        elapsed = process_time() - start
        return model, elapsed

    def ahead():
        with patch.object(m, "_alternative", record):
            return fit("two_step")

    def greedy():
        with patch.object(
            m, "_forest", lambda x, y, name, config: shared(name, tuple(config))
        ):
            return fit(False)

    # Rotate the first timed fit, and share forests only within the full-search reference.
    if job[2] % 2:
        current, current_cpu = ahead()
        base, base_cpu = greedy()
    else:
        base, base_cpu = greedy()
        current, current_cpu = ahead()
    comparison = current.history[0].get("lookahead") if current.history else None
    assert bool(challenger) == bool(comparison)
    switched = bool(comparison and comparison["switched"])
    other = base
    extra = 0.0
    take = False
    if challenger:
        with (
            patch.object(
                m, "_forest", lambda x, y, name, config: shared(name, tuple(config))
            ),
            patch.object(m, "_propose", forced),
        ):
            other, extra = fit(False)
        start = process_time()
        take = np.mean((other.predict(x[v]) - y[v]) ** 2) < np.mean(
            (base.predict(x[v]) - y[v]) ** 2
        )
        extra += process_time() - start
        for key, model in [("greedy", base), ("alternative", other)]:
            np.testing.assert_allclose(
                comparison[key]["rmse"],
                [s["growth_rmse"] for s in model.history[:2]],
                rtol=1e-9,
            )
    np.testing.assert_allclose(
        current.predict(x[t]),
        (other if switched else base).predict(x[t]),
        rtol=1e-9,
        atol=1e-9,
    )
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "model.json"
        current.save_model(path)
        loaded = m.ExpertRegressor.load_model(path)
        assert loaded.history == current.history
        np.testing.assert_allclose(
            current.contributions(x[t]),
            loaded.contributions(x[t]),
            rtol=1e-9,
            atol=1e-9,
        )
    row = {
        **dict(zip(KEY, job, strict=True)),
        "test": len(t),
        "compared": bool(challenger),
        "switched": switched,
        "second_selected": bool(take),
        "greedy_cpu": base_cpu,
        "lookahead_cpu": current_cpu,
        "both_cpu": base_cpu + extra,
    }
    for name, model in [
        ("greedy", base),
        ("lookahead", current),
        ("both", other if take else base),
    ]:
        loss = (model.predict(x[t]) - y[t]) ** 2
        n = (len(t) + 99) // 100
        row[name] = np.sqrt(loss.mean())
        row[name + "_tail"] = np.sqrt(np.partition(loss, -n)[-n:].mean())
        row[name + "_gates"] = len(model.gates)
        row[name + "_leaves"] = leaf_count(model)
        assert row[name + "_leaves"] <= 4096
        if job[0] == "pair":
            row[name + "_iou"] = pair_quality(x[t], model)
    return row, base, other


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.download:
        for name in SOURCES:
            archive(name, download=True, sources=SOURCES).close()
    tasks = jobs()
    results = []
    with ProcessPoolExecutor(args.workers) as pool:
        for i, row in enumerate(pool.map(trial, tasks), 1):
            results.append(row)
            if i % 25 == 0:
                print(i, "/", len(tasks), flush=True)
    pd.DataFrame(results).to_csv(args.out, index=False, float_format="%.14g")
