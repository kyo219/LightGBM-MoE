"""Inspect the first split and the source of constant gates on grouped tasks."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import accuracy_tasks as tasks
import numpy as np
import pandas as pd
from benchmark_local_partition import GROUPED
from lightgbm_moe import growing


def trial(job):
    task, fold = job
    x, y, (a, b, c, _), _ = tasks.sample(("grouped", task, fold))
    fitted = growing.fit(x[a], y[a], validation=(x[b], y[b]), calibration=(x[c], y[c]))
    h = fitted.history
    first = [e for e in h if e.get("step") == 0]
    seeds = [e["seed"] for e in first]
    winner = next((e["seed"] for e in first if e["accepted"]), "none")

    def accepted(name):
        return any(e["action"] == name and e["accepted"] for e in h)

    gate = [e for e in first if e["seed"] in ("input", "paired")]
    return {
        "task": task,
        "fold": fold,
        "train": len(a),
        "candidates": len(first),
        "seeds": " ".join(seeds),
        "best_gain": max((e.get("gain", -np.inf) for e in first), default=np.nan),
        "feature_candidates": len(gate),
        "feature_gain": max((e.get("gain", -np.inf) for e in gate), default=np.nan),
        "winner": winner,
        "rediscovered": accepted("rediscover"),
        "pruned": accepted("prune_gate"),
        "confirmed": accepted("confirm"),
        "final": fitted.n_experts,
        "cuts": len(fitted._model.gate.cuts),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = list(pool.map(trial, [(n, i) for n in GROUPED for i in range(5)]))
    pd.DataFrame(rows).to_csv(args.output, index=False)
