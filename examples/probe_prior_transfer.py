"""Estimate cell proportions on validation rows with a training-only threshold."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import accuracy_tasks as tasks
import numpy as np
import pandas as pd
from benchmark_gate_replay import EXTRA, GROUPED, regroup, route
from lightgbm_moe import _growing_train as train
from lightgbm_moe import growing
from lightgbm_moe._growing_chain import Gate, cells


def proportions(prior, index, gamma):
    """Exclude each row's responsibility from its own validation forecast."""
    counts = np.tile(0.5 + 2 * prior, (2, 1))
    np.add.at(counts, index, gamma)
    held = counts[index] - gamma
    return counts / counts.sum(1, keepdims=True), held / held.sum(1, keepdims=True)


def anchored(table, frequencies, prior):
    """Shift both log odds equally to retain the refitted marginal prior."""
    odds = np.log(table[:, 0]) - np.log(table[:, 1])
    lo, hi = -80.0, 80.0
    for _ in range(60):
        mid = (lo + hi) / 2
        first = 1 / (1 + np.exp(-(odds + mid)))
        if frequencies @ first < prior[0]:
            lo = mid
        else:
            hi = mid
    return np.column_stack([first, 1 - first])


def trial(job):
    suite, name, i = job
    if suite in ("repeat", "fresh"):
        x, y, (a, b, c, d) = regroup(name, i, 22007 if suite == "repeat" else 22031)
    else:
        x, y, (a, b, c, d), _ = tasks.sample(("grouped", name, i))
    row = {"suite": suite, "task": name, "fold": i, "n": len(d), "accepted": False}
    select = train._select
    gate = constant = None

    def inspect(z, t, validation, calibration):
        nonlocal gate, constant
        m, h, local = select(z, t, validation, calibration)
        if m.size != 2 or m.gate.temporal or m.gate.cuts or train.has_history(z):
            return m, h, local
        proposal = route(m, z, t)
        if proposal is None:
            return m, h, local
        cuts = proposal.gate.cuts
        v, w = validation
        index = cells(cuts, v)
        gamma = m.posterior(v, w)
        table, q = proportions(m.gate.table[0], index, gamma)
        pooled, _ = proportions(m.gate.table[0], np.zeros_like(index), gamma)
        constant = Gate((), pooled[:1], 0.0)
        gate = Gate(cuts, table, 0.0)
        ref = train._rms(t - t.mean())
        delta = train._score(gate, q, *m.errors(v, w), ref) - train._evaluate(
            m, v, w, ref
        )
        row["valid"] = train._gain(delta)
        u, r = calibration
        row["confirm"] = train._gain(
            train._evaluate(replace(m, gate=gate), u, r, ref)
            - train._evaluate(m, u, r, ref)
        )
        row["accepted"] = row["valid"] > 0 and row["confirm"] > 0
        row["train_gap"] = abs(np.diff(proposal.gate.table[:, 0])[0])
        row["validation_gap"] = abs(np.diff(table[:, 0])[0])
        return m, h, local

    with patch.object(train, "_select", inspect):
        old = growing.fit(x[a], y[a], validation=(x[b], y[b]), calibration=(x[c], y[c]))
    if gate is None:
        pred = old.predict_distribution(x[d])
        row["base_sse"] = np.sum((pred.mean - y[d]) ** 2)
        row["base_nll"] = -pred.logpdf(y[d]).sum()
        return row
    candidate = growing.GrowingMoE(replace(old._model, gate=gate), [], old._lag)
    uniform = growing.GrowingMoE(replace(old._model, gate=constant), [], old._lag)
    index = cells(gate.cuts, x[np.concatenate([a, b, c])])
    freq = np.bincount(index, minlength=2) / len(index)
    fixed = replace(gate, table=anchored(gate.table, freq, old._model.gate.table[0]))
    centered = growing.GrowingMoE(replace(old._model, gate=fixed), [], old._lag)
    for key, estimator in (
        ("base", old),
        ("candidate", candidate),
        ("pooled", uniform),
        ("centered", centered),
    ):
        pred = estimator.predict_distribution(x[d])
        row[key + "_sse"] = np.sum((pred.mean - y[d]) ** 2)
        row[key + "_nll"] = -pred.logpdf(y[d]).sum()
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()
    jobs = []
    if args.fresh:
        jobs = [("fresh", name, i) for name in GROUPED + EXTRA for i in range(5)]
    for suite in () if args.fresh else ("late", "repeat"):
        trials = pd.read_csv(args.folder / (suite + ".csv"))
        jobs.extend(
            (suite, r.task, r.fold) for r in trials.itertuples() if pd.notna(r.axis)
        )
    with ProcessPoolExecutor(args.jobs) as pool:
        pd.DataFrame(list(pool.map(trial, jobs))).to_csv(
            args.folder / ("fresh.csv" if args.fresh else "transfer.csv"), index=False
        )
