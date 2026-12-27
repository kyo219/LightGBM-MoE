"""Damage the initial assignment, then vary only when responsibilities are updated. Trees and steps are matched."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import heterogeneous_tasks as tasks
import numpy as np
import pandas as pd
from heterogeneous_baselines import distributed

from lightgbm_moe import _growing_path as path
from lightgbm_moe import _growing_train as tr
from lightgbm_moe import growing

SCHEDULES = {"never": (False, False), "trees": (False, True), "affine": (True, False), "always": (True, True)}
STEPS, ROUNDS = 40, 40


def run(problem, trunk, gamma, schedule):
    first, later = schedule
    state = path._begin(problem, trunk, gamma)
    update = state.expect
    if not first:
        state.expect = lambda: 0.0
    if path._settle(state, STEPS) is None:
        return None
    settled = state.gamma if first else gamma
    state.expect = update if later else lambda: 0.0
    kinds = [("shared", 0)] + [(kind, k) for kind in ("mean", "noise") for k in range(2)] + [("gate", 1)]
    for _ in range(ROUNDS):
        for item in kinds:
            state.boost(*item)
        state.expect()
    return state, settled


def trial(job):
    name, seed, rows = job
    x, y, parts, state, _ = tasks.sample(name, seed, rows)
    fit, test = np.concatenate(parts[:3]), parts[3]
    block = np.repeat(np.arange(3), [len(p) for p in parts[:3]])
    problem = path._Problem(x[fit], y[fit], block, tr._params(len(fit)))
    trunk = path._effects(problem)
    truth = state[fit] == 1
    coin = np.random.default_rng([seed, 1]).random(len(fit))

    def accuracy(gamma):
        hit = np.mean((gamma[:, 1] > 0.5) == truth)
        return max(hit, 1 - hit)

    out = []
    for flipped in (0.0, 0.25, 0.4, 0.5):
        side = np.where(coin < flipped, ~truth, truth)
        gamma = np.where(side, 0.9, 0.1)
        gamma = np.column_stack([1 - gamma, gamma])
        for label, schedule in SCHEDULES.items():
            row = {"task": name, "seed": seed, "flipped": flipped, "update": label, "start": accuracy(gamma)}
            result = run(problem, trunk, gamma, schedule)
            if result is not None:
                fitted, settled = result
                model = path._freeze(path._replay(problem, fitted.tape, 2))
                row.update(distributed(growing.GrowingMoE(model, []), x[test], y[test], state[test]))
                row.update(affine_accuracy=accuracy(settled), accuracy=accuracy(fitted.gamma))
            out.append(row)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    parser.add_argument("--seeds", type=int, default=6)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    names = [n for n in tasks.NAMES if n not in ("nested", "uniform", "smooth")]
    work = [(n, s, 1500) for n in names for s in range(100, 100 + args.seeds)]
    with ProcessPoolExecutor(args.jobs) as pool:
        pd.DataFrame([r for rows in pool.map(trial, work) for r in rows]).to_csv(args.output, index=False)
