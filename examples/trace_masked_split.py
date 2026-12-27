"""Follow stable partitions after the first one on a masked XOR and a negative control."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from benchmark_early_split import branch, data, detect, growing, tr


def axes(proposal):
    return tuple(j for j, _ in proposal[0]) if proposal is not None else ()


def trial(job):
    name, seed, amplitude = job
    x, y, parts, state = data(name, seed, "synthetic")
    y += amplitude * np.sin(2 * x[:, 4])
    a, b, c, d = parts
    root = tr._root(x[a], y[a], x[b], y[b])
    length = root.lengths()[0]
    z = np.concatenate(parts[:3])
    initial = detect(x[a], y[a] - y[a].mean())
    previous = None
    rows = []
    first = changed = None
    for n in [0, *(1 << i for i in range((length - 1).bit_length())), length]:
        proposal = (
            initial
            if n == 0
            else detect(
                x[a], y[a] - root.trees[0].predict(x[a], num_iteration=n, num_threads=1)
            )
        )
        stable = (
            n > 1
            and n < length
            and proposal is not None
            and axes(previous) == axes(proposal)
            and np.count_nonzero(previous[1] != proposal[1]) <= np.sqrt(len(a))
        )
        if stable and first is None:
            first = proposal
        if stable and changed is None and axes(proposal) != axes(initial):
            changed = proposal
        rows.append(
            {
                "task": name,
                "amplitude": amplitude,
                "seed": seed,
                "trees": n,
                "axes": " ".join(map(str, axes(proposal))),
                "stable": stable,
            }
        )
        previous = proposal
    for method, candidate in [
        ("zero", initial),
        ("first", first),
        ("changed", changed),
        ("late", previous),
        ("root", None),
        ("current", None),
    ]:
        if method == "current":
            status = "reference"
            m = growing.fit(
                x[a], y[a], validation=(x[b], y[b]), calibration=(x[c], y[c])
            )
        else:
            model, status, _ = branch(candidate, root, x, y, parts)
            model, _ = tr._finalize(model, x[z], y[z], train_size=len(a), length=length)
            m = growing.GrowingMoE(model, [])
        pred = m.predict_distribution(x[d])
        q = m.predict_proba(x[d])
        group = state[d]
        rows[-1].update(
            {
                method + "_status": status,
                method + "_rmse": np.sqrt(np.mean((pred.mean - y[d]) ** 2)),
                method + "_nll": -pred.logpdf(y[d]).mean(),
                method + "_gap": abs(q[group].mean(0) - q[~group].mean(0)).sum() / 2
                if name == "xor"
                else None,
            }
        )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.jobs) as pool:
        jobs = [
            (name, i, amplitude)
            for amplitude in (6, 12)
            for name in ("xor", "homogeneous")
            for i in range(17201, 17209)
        ]
        pd.DataFrame([r for batch in pool.map(trial, jobs) for r in batch]).to_csv(
            args.output, index=False
        )
