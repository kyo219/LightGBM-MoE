"""Post-hoc diagnostic. Shift the target of every tree, holding the design fixed.

This alternative never competes with the level fit. Dataset, tree parameters,
memory, state discovery and reporting are those of benchmark_specialization.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import benchmark_field as field
import numpy as np
import pandas as pd
import specialization_tasks as tasks
from lightgbm_moe import _growing_train as train
from lightgbm_moe import growing
from lightgbm_moe._growing_memory import design, lag_column, linked, prepare


def level(model, col):
    """Translate all emissions to levels without modifying any tree or gate."""
    trend = model.trend
    if trend is None:
        trend = np.zeros((model.width + 1, model.size))
    else:
        trend = trend.copy()
    trend[col + 1] += 1
    return replace(model, trend=trend)


def trial(data):
    x, y = field.inputs(data, True, False)
    a, v, c = data.cuts
    col = lag_column(x[:a], y[:a], 1)
    if col is None or not np.array_equal(x[:, col], data.lag[:, 0]):
        raise ValueError("The first lag must be an observed input for this diagnostic")
    lag = linked(x[:a], y[:a])
    z, _, val, cal = prepare(x[:a], y[:a], (x[a:v], y[a:v]), (x[v:c], y[v:c]), lag)
    prefix = np.vstack([z, val[0], cal[0]])
    test = design(x[c:], lag, y=y[c:])
    delta = y[:c] - x[:c, col]
    valid = val[0], delta[a:v]
    confirm = cal[0], delta[v:c]
    model, history = train._search(z, delta[:a], valid, confirm)
    rounds = history[0]["trees"]
    root = train._root(z, delta[:a], *valid)
    if root.lengths() != [rounds]:
        raise ValueError("Root mismatch")

    def refit(tree, single):
        # Innovations and response use the original units of X and y.
        pre = level(tree, col)
        ar = train._innovations(pre, val, cal, [])
        split = (
            None
            if single
            else train._lag_split(
                pre, ar, z, y[:a], validation=val, calibration=cal, history=[]
            )
        )

        def calibrate(m):
            if split is not None:
                return train._clone_lag(m, *split)
            return replace(m, innovation=ar)

        law = train.response(calibrate(pre), z, y[:a], val, cal, history=[])
        fitted, _ = train._finalize(tree, prefix, delta, train_size=a, length=rounds)
        return replace(calibrate(level(fitted, col)), response=law)

    rows = []

    def add(method, m, dist):
        rows.append(
            dict(
                task=data.name,
                fold=data.number,
                start=data.origin,
                sha256=data.fingerprint(),
                method=method,
                experts=m.size,
                adjusted=m.response is not None,
                **field.score(y[c:], dist.mean, -dist.logpdf(y[c:])),
            )
        )

    fitted = refit(model, False)
    for name, m in [("delta_root", refit(root, True)), ("delta_fixed", fitted)]:
        means, scales, prior, _ = field.frozen(m, test, y[c:])
        add(name, m, growing._distribution(means, prior, scales))
    stream = growing.GrowingMoE(fitted, history, lag).filter()
    add("delta_online", fitted, stream.predict_then_observe(x[c:], y[c:]))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    jobs = [d for name in (*tasks.FRESH, *field.tasks.LENGTH) for d in tasks.load(name)]
    reference = pd.read_csv(args.folder / "v4.csv").query("method=='lgbm_change'")
    with ProcessPoolExecutor(args.workers) as pool:
        rows = []
        for run in pool.map(trial, jobs):
            rows.extend(run)
            print(run[0]["task"], run[0]["fold"], flush=True)
    frame = pd.DataFrame(rows)
    keys = ["task", "fold", "sha256", "start", "n"]
    if len(frame.merge(reference, on=keys, validate="many_to_one")) != len(frame):
        raise ValueError("Mismatched forecasts")
    frame.to_csv(args.folder / "offset.csv", index=False)
    sums = pd.concat([frame, reference]).groupby(["task", "method"])[["n", "sse"]].sum()
    print(np.sqrt(sums.sse / sums.n).unstack().round(5).to_string())
