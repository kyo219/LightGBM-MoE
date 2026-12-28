"""How optimistic is the evidence for a split, and which rows should judge it?"""

import argparse
from concurrent.futures import ProcessPoolExecutor

import heterogeneous_tasks as tasks
import numpy as np
import pandas as pd

from lightgbm_moe import _growing_path as path
from lightgbm_moe._growing_train import _params


def grow(problem):
    """One expert and a mixture grown on the same rows. The mixture may be None."""
    trunk = path._effects(problem)
    return path._alone(problem, trunk, [])[0], path._mixture(problem, trunk, [])


def copy(problem, state, block):
    """The copy that never trained on one block, rebuilt from the record so it can predict new rows."""
    first = next(gamma for _, gamma, _ in state.tape if gamma is not None and gamma.shape[1] == state.size)

    class Part:
        x, y = problem.x, problem.y

        def state(self, *_, **__):
            fits = [np.flatnonzero(problem.block != block)]
            params = path._parameters(len(problem.y), problem.x.shape[1], problem.root)
            blank = np.zeros(len(problem.y), dtype=int)
            return path._State(problem.x, problem.y, blank, gamma=first, params=params, fits=fits)

    return path._freeze(path._replay(Part(), state.tape, state.size))


def optimism(job):
    """Gain of the mixture on the rows that guided growth and on rows nobody has seen."""
    name, seed = job
    x, y, parts, _, _ = tasks.sample(name, seed)
    z, d = np.concatenate(parts[:3]), parts[3]
    block = np.repeat(np.arange(3), [len(p) for p in parts[:3]])
    problem = path._Problem(x[z], y[z], block, _params(len(z)))
    one, found = grow(problem)
    row = {"task": name, "seed": seed, "experts": 1}
    if found is None:
        return row
    mixture = found[0]
    row["experts"] = len(mixture.alive)
    row["held"] = (mixture.likelihood() - one.likelihood()).mean()

    def score(model):
        return path._density(model, x[d], y[d])[0]

    copies = [score(copy(problem, mixture, b)) - score(copy(problem, one, b)) for b in range(3)]
    row["copies"] = np.mean(copies)
    freeze = [score(path._freeze(path._replay(problem, s.tape, s.size))) for s in (mixture, one)]
    row["refit"] = (freeze[0] - freeze[1]).mean()
    return row


def verdict(job):
    """One population whose noise varies smoothly. Does each rule add experts?"""
    _, seed = job
    rng = np.random.default_rng(1000 + seed)
    x = rng.normal(size=(1200, 4))
    sd = 0.3 + 0.9 / (1 + np.exp(-3 * x[:, 2]))
    y = 2 * x[:, 0] + np.sin(2 * x[:, 1]) + sd * rng.normal(size=len(x))
    problem = path._Problem(x, y, np.repeat(np.arange(3), (700, 250, 250)), _params(len(y)))
    one, found = grow(problem)
    row = {"task": "smooth", "seed": seed, "same_rows": False}
    if found is not None:
        gain, keep = path._supported(found[0].likelihood(), found[0].squares(), one.likelihood(), one.squares())
        row["same_rows"] = keep and gain > 2 * np.log(len(y))
    parts = [score for score, _ in path._trial(problem, [])]
    row["one_part"] = path._gain(parts[0][0]) > 0 and path._gain(parts[0][1]) <= 0
    row["five_parts"] = path._verdict(*np.concatenate(parts, axis=1), len(parts))
    looks = (path._verdict(*np.concatenate(parts[:m], axis=1), m) for m in range(1, len(parts) + 1))
    row["early"], row["looks"] = next((v, m) for m, v in enumerate(looks, 1) if v is not None)
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    parser.add_argument("--study", choices=("optimism", "verdict"), required=True)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.study == "optimism":
        study, jobs = optimism, [(name, seed) for seed in range(20, 24) for name in tasks.NAMES]
    else:
        study, jobs = verdict, [("smooth", seed) for seed in range(40)]
    with ProcessPoolExecutor(args.jobs) as pool:
        pd.DataFrame(pool.map(study, jobs)).to_csv(args.output, index=False)
