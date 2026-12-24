"""Hold the first split and tree budget fixed, varying only the EM update cadence."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import accuracy_tasks as tasks
import numpy as np
import pandas as pd
from lightgbm_moe._growing_chain import Gate, expectation, maximize
from lightgbm_moe._growing_train import _advance, _edits, _rms, _root, _scales
from lightgbm_moe._switching import _log_density

TASKS = ("persistent", "persistent_tree", "scale")
STRIDES = (0, 48, 12, 4, 1)
ROUNDS = 48


def truth(name, seed, x):
    # Recover the simulation's hidden states solely for scoring the returned labels.
    rng = np.random.default_rng(seed)
    np.testing.assert_array_equal(x, rng.normal(size=x.shape))
    if name == "persistent_tree":
        rng.normal(size=len(x))
    return np.cumsum(rng.random(len(x)) < 0.045) % 2


def accuracy(membership, states):
    matches = np.mean(membership.argmax(1) == states)
    return max(matches, 1 - matches)


def grow(edit, initial, x, y, parts, *, stride):
    a, v, _, t = parts
    trees = list(edit.trees)
    errors = y[:, None] - np.column_stack([b.predict(x, num_threads=1) for b in trees])
    gamma = initial
    floor = 0.015 * _rms(y[a] - y[a].mean())
    index = np.zeros(len(a), int)
    q = maximize((), index, gamma, np.zeros_like(gamma))
    gate = Gate((), q.table, edit.stay)
    current = [b.current_iteration() for b in trees]
    tx, ty = x[a], y[a]
    start = perf_counter()
    for step in range(1, ROUNDS + 1):
        for j in range(2):
            errors[:, j] -= _advance(
                trees, j, tx, ty, gamma[:, j], first=step == 1, data=x
            )
        scales = _scales(errors[a], gamma, floor)
        if stride and step % stride == 0:
            gamma, copy = expectation(gate, index, errors[a], scales)
            gate = maximize((), index, gamma, copy)
    for b, count in zip(trees, current, strict=True):
        if b.current_iteration() != count + ROUNDS:
            raise ValueError("Unmatched tree budget")
    seconds = perf_counter() - start
    calibrated = scales.copy()
    for _ in range(3):
        held, _ = expectation(gate, np.zeros(len(v), int), errors[v], calibrated)
        calibrated = np.sqrt(
            ((held * errors[v] ** 2).sum(0) + 10 * scales**2) / (held.sum(0) + 10)
        )
    priors, _, lp = gate.infer(
        gate.probabilities(x[t]), _log_density(errors[t], calibrated)
    )
    rmse = np.sqrt(np.mean(np.sum(priors * errors[t], axis=1) ** 2))
    return gamma, {
        "rmse": rmse,
        "nll": -np.mean(lp),
        "seconds": seconds,
        "stay": gate.stay,
    }


def trial(job):
    name, seed = job
    x, y, parts, _ = tasks.sample(("synthetic", name, seed))
    a, v, _, _ = parts
    root = _root(x[a], y[a], x[v], y[v])
    edit = next((e for e in _edits(root, x[a], y[a]) if e.seed == "persistent"), None)
    rows = []
    for corrupt in (False, True):
        for stride in STRIDES:
            row = {
                "task": name,
                "seed": seed,
                "corrupt": corrupt,
                "stride": stride,
                "detected": edit is not None,
            }
            if edit is not None:
                initial = edit.weights.copy()
                if corrupt:
                    ix = np.random.default_rng([seed, 71]).choice(
                        len(a), len(a) // 4, replace=False
                    )
                    initial[ix] = initial[ix, ::-1]
                gamma, scores = grow(edit, initial, x, y, parts, stride=stride)
                states = truth(name, seed, x)[a]
                row.update(
                    scores,
                    initial=accuracy(initial, states),
                    final=accuracy(gamma, states),
                    movement=abs(gamma - initial).sum() / len(a) / 2,
                    changed=np.mean(initial.argmax(1) != gamma.argmax(1)),
                )
            rows.append(row)
    return rows


def summarize(df):
    expected = {
        (name, i, noise, s)
        for name in TASKS
        for i in range(298100, 298110)
        for noise in (False, True)
        for s in STRIDES
    }
    keys = df.set_index(["task", "seed", "corrupt", "stride"]).index
    if (
        not keys.is_unique
        or set(keys) != expected
        or df.groupby(["task", "seed"]).detected.nunique().max() != 1
    ):
        raise ValueError("Incomplete frequency comparison")
    rows = []
    for (name, corrupt, stride), frame in df.groupby(["task", "corrupt", "stride"]):
        scored = frame[frame.detected]
        row = {
            "task": name,
            "corrupt": corrupt,
            "stride": stride,
            "detected": len(scored),
        }
        if len(scored):
            cols = ["initial", "final", "movement", "changed", "nll", "seconds", "rmse"]
            if not np.isfinite(scored[cols]).all().all():
                raise ValueError("Missing matched-control score")
            row.update(scored[cols].mean().to_dict())
            row["rmse"] = np.sqrt((scored.rmse**2).mean())
        rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("growing-output"))
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    jobs = [(name, i) for name in TASKS for i in range(298100, 298110)]
    args.output.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        results = pd.DataFrame([r for batch in pool.map(trial, jobs) for r in batch])
    results.to_csv(args.output / "membership.csv", index=False)
    stats = summarize(results)
    stats.to_csv(args.output / "cadence.csv", index=False)
    print(stats.round(5).to_string(index=False))
