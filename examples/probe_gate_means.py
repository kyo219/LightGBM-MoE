"""Isolate the test error changed by memory of the gate in a frozen v5.1 fit."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm_moe import growing
from lightgbm_moe._growing_memory import design
from replicate_specialization import diagnostic_jobs, field, fixed_results


def trial(job):
    group, data = job
    x, y = field.inputs(data, True, False)
    a, v, c = data.cuts
    fitted = growing.fit(
        x[:a], y[:a], validation=(x[a:v], y[a:v]), calibration=(x[v:c], y[v:c])
    )
    model = fitted._model
    target = y[c:]
    z = design(x[c:], fitted._lag, y=target)
    means, scales, prior, q = field.frozen(model, z, target)
    full = growing._distribution(means, prior, scales)
    reset = growing._distribution(means, q, scales)
    # Turning off the transition must leave all conditional forecasts intact.
    independent = replace(model, gate=replace(model.gate, stay=0, matrix=None))
    check = field.frozen(independent, z, target)
    for value, reference in zip(check[:3], (means, scales, q), strict=True):
        np.testing.assert_allclose(value, reference, rtol=1e-11, atol=1e-12)
    # Direct contribution of gate memory, with no post-observation assignment.
    shift = np.sum((prior - q) * means, axis=1)
    residual = target - reset.mean
    gain = 2 * shift @ residual - shift @ shift
    base = residual @ residual
    error = target - full.mean
    np.testing.assert_allclose(base - gain, error @ error, rtol=1e-10, atol=1e-12)
    tol = 1.0e-9 * np.maximum(1, abs(means).max(1))
    return {
        "group": group,
        "task": data.name,
        "fold": data.number,
        "sha256": data.fingerprint(),
        "n": len(target),
        "experts": model.size,
        "mean_gap": int((np.ptp(means, axis=1) > tol).sum()),
        "prior_gap": int((np.max(abs(prior - q), axis=1) > 1.0e-9).sum()),
        "shifted": int((abs(shift) > tol).sum()),
        "shift_ss": shift @ shift,
        "cross": shift @ residual,
        "reset_sse": base,
        "sse": error @ error,
        "reset_nll": -reset.logpdf(target).sum(),
        "nll": -full.logpdf(target).sum(),
    }


def summarize(results, folder):
    keys = ["group", "task", "fold", "sha256", "n"]
    ref = fixed_results(folder).set_index(keys).sort_index()
    current = results.set_index(keys).sort_index()
    pd.testing.assert_index_equal(ref.index, current.index)
    if len(current) != 39:
        raise ValueError("Missing results")
    np.testing.assert_allclose(
        ref[["sse", "nll_sum"]], current[["sse", "nll"]], rtol=1e-10, atol=1e-11
    )
    g = results.groupby(["group", "task"]).sum(numeric_only=True)
    g["rmse_change_pct"] = 100 * (np.sqrt(g.sse / g.reset_sse) - 1)
    g["nll_change"] = (g.nll - g.reset_nll) / g.n
    print(
        g[["n", "mean_gap", "prior_gap", "shifted", "rmse_change_pct", "nll_change"]]
        .round(5)
        .to_string()
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    jobs = diagnostic_jobs()
    with ProcessPoolExecutor(5) as pool:
        rows = []
        for row in pool.map(trial, jobs):
            print(row["task"], row["fold"], flush=True)
            rows.append(row)
    frame = pd.DataFrame(rows)
    summarize(frame, args.folder)
    frame.to_csv(args.folder / "gate_means.csv", index=False)
