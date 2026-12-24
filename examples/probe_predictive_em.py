"""Isolate assignment updates after the same two-way slope proposal, before selection."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import benchmark_field as field
import numpy as np
import pandas as pd
import predictive_tasks as tasks
from lightgbm_moe import _growing_train as train
from lightgbm_moe._growing_chain import Gate, expectation, maximize
from lightgbm_moe._growing_memory import design, linked
from lightgbm_moe._growing_scores import _split

ROUNDS = 24


def grow(initial, x, y, updates):
    """Stop *training* E and gate steps after 0, 6 or all 30 reassignments."""
    gate = Gate((), initial.mean(0, keepdims=True), 0.9)
    gamma = initial
    calls = 0

    def reassign(*args):
        nonlocal gamma, calls
        calls += 1
        if calls <= updates:
            gamma, flow = expectation(*args)
            return gamma, flow
        return gamma, None

    def transition(*args):
        nonlocal gate
        if calls <= updates:
            gate = maximize(*args)
        return gate

    with (
        patch.object(train, "expectation", reassign),
        patch.object(train, "maximize", transition),
    ):
        model, _, motion = train._rebuild(
            gate,
            gamma,
            x,
            y,
            (x[:0], y[:0]),
            reference=train._rms(y - y.mean()),
            rounds=ROUNDS,
        )
    if model is None or calls != 6 + ROUNDS or model.lengths() != [ROUNDS, ROUNDS]:
        raise RuntimeError("Incomplete paired trajectory")
    return model, gamma, sum(motion)


def trial(job):
    name, seed = job
    data = tasks.simulated(name, seed)
    a, v, c = data.cuts
    x, y = field.inputs(data, True, False)
    lag = linked(x[:a], y[:a])
    z = design(x[:a], lag, y=y[:a])
    valid = design(x[a:v], lag, y=y[a:v])
    test = design(x[c:], lag, y=y[c:])
    col = train._offset_column(z, y[:a])
    t = y if col is None else y - x[:, col]
    root = train._root(z, t[:a], valid, t[a:v])
    _, basis, _, _ = train._basis(z, history=True)
    side = train._direction(basis, t[:a] - root.means(z)[:, 0])
    if side is None:
        return [{"task": name, "seed": seed, "arm": "no_proposal"}]
    rows = []
    flips = np.random.default_rng(seed + 10000).choice(a, a // 4, replace=False)
    for corrupt in (False, True):
        group = side.copy()
        if corrupt:
            group[flips] = ~group[flips]
        initial = _split(np.ones((a, 1)), 0, group)
        for arm, steps in (("frozen", 0), ("affine", 6), ("trees", 6 + ROUNDS)):
            model, final, motion = grow(initial, z, t[:a], steps)
            means, _, prior, _ = field.frozen(model, test, t[c:])
            error = t[c:] - (prior * means).sum(1)
            correct = (final.argmax(1) == data.state[:a]).mean()
            rows.append(
                {
                    "task": name,
                    "seed": seed,
                    "arm": arm,
                    "corrupt": corrupt,
                    "n": len(error),
                    "sse": error @ error,
                    "movement": motion,
                    "train_accuracy": max(correct, 1 - correct),
                    "reassigned": (final.argmax(1) != initial.argmax(1)).mean(),
                }
            )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    jobs = [(name, seed) for seed in range(612820, 612830) for name in tasks.CASES[:4]]
    rows = []
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for job, result in zip(jobs, pool.map(trial, jobs), strict=True):
            rows.extend(result)
            print(*job, flush=True)
    pd.DataFrame(rows).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
