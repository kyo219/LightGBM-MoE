"""Keep fitted experts identical across a matched test of the feature prior."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from unittest.mock import patch

import accuracy_tasks as tasks
import numpy as np
import pandas as pd
from benchmark_field import single_forecast
from benchmark_first_gate import EXTRA, GROUPED, route
from lightgbm_moe import _growing_train as train
from lightgbm_moe import growing
from lightgbm_moe._switching import _log_density


def regroup(name, i, seed=22007):
    data = tasks._load(name)
    group = np.full(len(data.y), -1)
    for part in data.splits:
        group[part.test] = part.blocks
    assert group.min() >= 0
    rng = np.random.default_rng(seed)
    fold = (rng.permutation(group.max() + 1) % 5)[group]
    relative = (fold - i) % 5
    parts = [
        rng.permutation(np.flatnonzero(mask))
        for mask in (relative >= 3, relative == 1, relative == 2, relative == 0)
    ]
    assert all(len(part) for part in parts)
    return data.x, data.y, parts


def trial(job):
    name, i, repeat = job
    if repeat:
        x, y, parts = regroup(name, i)
    else:
        x, y, parts, _ = tasks.sample(("grouped", name, i))
    a, b, c, d = parts
    info = {"task": name, "fold": i, "n": len(d), "status": "ineligible"}
    select = train._select
    gate = None

    def assess(z, t, validation, calibration):
        nonlocal gate
        m, h, local = select(z, t, validation, calibration)
        if (
            m.size == 2
            and not m.gate.temporal
            and not m.gate.cuts
            and not train.has_history(z)
        ):
            proposed = route(m, z, t)
            info["status"] = "no_cut"
            if proposed is not None:
                ref = train._rms(t - t.mean())
                for name_, (u, r) in zip(
                    ("valid", "confirm"), (validation, calibration)
                ):
                    delta = train._evaluate(proposed, u, r, ref) - train._evaluate(
                        m, u, r, ref
                    )
                    info[name_] = train._gain(delta)
                info["axis"] = proposed.gate.cuts[0][0]
                info["status"] = (
                    "validation"
                    if info["valid"] <= 0
                    else "confirmation"
                    if info["confirm"] <= 0
                    else "accepted"
                )
                if info["status"] == "accepted":
                    gate = proposed.gate
        return m, h, local

    with patch.object(train, "_select", assess):
        old = growing.fit(x[a], y[a], validation=(x[b], y[b]), calibration=(x[c], y[c]))
    model = old._model
    if gate is not None:
        model = replace(model, gate=gate)
    revised = growing.GrowingMoE(model, [], old._lag)
    for method, estimator in (("base", old), ("late", revised)):
        prediction = estimator.predict_distribution(x[d])
        info[method + "_sse"] = np.sum((y[d] - prediction.mean) ** 2)
        info[method + "_nll"] = -prediction.logpdf(y[d]).sum()
    if repeat:
        ix = np.concatenate(parts)
        mean, scale, _ = single_forecast(
            x[ix], y[ix], np.cumsum(list(map(len, parts)))[:3]
        )
        info["single_sse"] = np.sum((y[d] - mean) ** 2)
        info["single_nll"] = -_log_density(y[d] - mean, scale).sum()
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--repeat", action="store_true")
    args = parser.parse_args()
    jobs = [(n, i, args.repeat) for n in GROUPED + EXTRA for i in range(5)]
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = list(pool.map(trial, jobs))
    pd.DataFrame(rows).to_csv(args.output, index=False)
