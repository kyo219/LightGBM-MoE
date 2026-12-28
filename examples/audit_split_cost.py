"""Measure the cost of rebuilding two experts at a known boundary."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch

import numpy as np
import pandas as pd
from benchmark_split_window import growing, sample, tr


def setup(x, side):
    gamma = tr._split(np.ones((len(x), 1)), 0, side)
    cuts = ((0, 0.0),)
    gate = tr.maximize(cuts, tr.cells(cuts, x), gamma, np.zeros_like(gamma))
    return gate, gamma


def replay(x, y, gate, gamma, rounds, updates):
    """Freeze both the fitted weights and the input gate after 'updates' E steps."""
    expectation, maximize = tr.expectation, tr.maximize
    count = 0

    def assign(*args):
        nonlocal count, gamma
        count += 1
        if count <= updates:
            gamma, copy = expectation(*args)
            return gamma, copy
        return gamma, None

    def redraw(*args):
        nonlocal gate
        if count <= updates:
            gate = maximize(*args)
        return gate

    with patch.object(tr, "expectation", assign), patch.object(tr, "maximize", redraw):
        model = tr._rebuild(
            gate,
            gamma,
            x,
            y,
            (x[:0], y[:0]),
            reference=tr._rms(y - y.mean()),
            rounds=rounds,
        )[0]
    assert count == 6 + rounds
    return model


def trial(job):
    name, seed = job
    x, y, (a, b, c, d), side = sample(name, seed)
    z = np.concatenate((a, b, c))
    axis = 0 if name == "same" else 4
    step = 8 * np.where(x[:, axis] > 0.7, 1, -1)
    truth = step + x[:, 3] + np.where(side, -2.5, 2.5) * x[:, 1]
    root = tr._root(x[a], y[a], x[b], y[b])
    gate, init = setup(x[a], side[a])
    model = tr._rebuild(
        gate, init, x[a], y[a], (x[b], y[b]), reference=tr._rms(y[a] - y[a].mean())
    )[0]
    n = max(model.lengths())

    def finalize(m):
        return tr._finalize(m, x[z], y[z], train_size=len(a), length=root.lengths()[0])[
            0
        ]

    rows = []

    def record(method, m, offset=0):
        p = growing.GrowingMoE(m, []).predict(x[d]) + offset
        err = (p - truth[d]) ** 2
        near = abs(x[d, axis] - 0.7) <= 0.05
        row = {
            "task": name,
            "fold": seed,
            "method": method,
            "rounds": n,
            "rmse": np.sqrt(np.mean((p - y[d]) ** 2)),
            "risk": err.mean(),
        }
        for label, mask in (
            ("left", ~side[d]),
            ("right", side[d]),
            ("near", near),
            ("far", ~near),
            ("left_far", ~side[d] & ~near),
            ("right_far", side[d] & ~near),
        ):
            row[label + "_n"] = mask.sum()
            row[label + "_ss"] = err[mask].sum()
        if m.trend is not None:
            row["step_slope"] = m.trend[1 + axis, -1]
        rows.append(row)
        return p

    record("root", finalize(root))
    p = record("em", finalize(model))
    gamma = model.posterior(x[z], y[z])
    for method, k in (("fixed", 0), ("affine", 6), ("full", 6 + n)):
        m = replay(x[z], y[z], model.gate, gamma, n, k)
        if method == "full":
            np.testing.assert_allclose(growing.GrowingMoE(m, []).predict(x[d]), p)
        else:
            record(method, m)
    hard = np.eye(2)[side[z].astype(int)]
    known = tr.Gate(gate.cuts, np.eye(2), 0.0)
    record("hard", replay(x[z], y[z], known, hard, n, 0))
    # Double the available training rows with an independent sample, keeping
    # the test rows, true membership rule and specialist budget fixed.
    extra, labels, _, groups = sample(name, seed + 10000)
    doubled = np.vstack((x[z], extra[: len(z)]))
    outcomes = np.r_[y[z], labels[: len(z)]]
    weights = np.vstack((hard, np.eye(2)[groups[: len(z)].astype(int)]))
    record("double", replay(doubled, outcomes, known, weights, n, 0))
    record("no_step", replay(x[z], y[z] - step[z], known, hard, n, 0), step[d])
    one = tr.Gate((), np.ones((1, 1)), 0.0)
    record("one", replay(x[z], y[z], one, np.ones((len(z), 1)), n, 0))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    jobs = [
        (name, start + i)
        for name in ("same", "axis")
        for start in (17401, 17501)
        for i in range(8)
    ]
    with ProcessPoolExecutor(args.jobs) as pool:
        pd.DataFrame([row for batch in pool.map(trial, jobs) for row in batch]).to_csv(
            args.output, index=False
        )
