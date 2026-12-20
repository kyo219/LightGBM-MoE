"""Leave out one retained expert and recompute the regression and blend."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from audit_discovery_order import copy_gate
from benchmark_expert_value import KEY, fit, jobs, rows
from lightgbm_moe import residual as m


def refit(gates):
    """Use the retained rule structures, including accepted cut revisions."""

    def fixed_path(
        x, y, z, valid, labels, *, zv, growth_rows, lookahead, boundary_noise
    ):
        blocks = [z, *(z * gate.weight(x, z)[:, None] for gate in gates)]
        scale = max(y.std(), 1e-8)
        beta = m._ridge(np.column_stack(blocks), (y - y.mean()) / scale)
        coefficients = (scale * beta).reshape(len(gates) + 1, -1)
        coefficients[0, -1] += y.mean()
        return [(list(map(copy_gate, gates)), coefficients, [])], None

    return fixed_path


def trial(job):
    x, y, parts = rows(job)
    a, b, c, t = parts
    forest = m._forest

    @lru_cache(maxsize=8)
    def shared(name, config):
        return forest(x[a], y[a], name, config)

    def evaluate(model):
        return [np.mean((model.predict(x[idx]) - y[idx]) ** 2) for idx in (b, c, t)]

    with patch.object(
        m, "_forest", lambda x, y, name, config: shared(name, tuple(config))
    ):
        base = fit(x, y, parts, "full")
        with patch.object(m, "_joint", refit(base.gates)):
            check = fit(x, y, parts, "full")
        for idx in (b, c, t):
            np.testing.assert_allclose(
                check.predict(x[idx]), base.predict(x[idx]), rtol=1e-9, atol=1e-9
            )
        validation, calibration, test = evaluate(base)
        results = []
        for i, gate in enumerate(base.gates):
            subset = base.gates[:i] + base.gates[i + 1 :]
            with patch.object(m, "_joint", refit(subset)):
                alternative = fit(x, y, parts, "full")
            left, right, loss = evaluate(alternative)
            results.append(
                {
                    **dict(zip(KEY, job, strict=True)),
                    "test": len(t),
                    "n": len(base.gates),
                    "position": i + 1,
                    "kind": gate.kind,
                    "remaining": len(alternative.gates),
                    "full": np.sqrt(test),
                    "removed": np.sqrt(loss),
                    "validation_gain": validation - left,
                    "calibration_gain": calibration - right,
                    "pooled_gain": (
                        len(b) * (validation - left) + len(c) * (calibration - right)
                    )
                    / (len(b) + len(c)),
                }
            )
        return results


def multi(order):
    # Do not use scores to decide which folds are eligible.
    keys = list(order[KEY].itertuples(index=False, name=None))
    if sorted(keys) != sorted(jobs()):
        raise ValueError("Expected exactly the preregistered folds")
    return list(order.loc[order.n >= 2, KEY].itertuples(index=False, name=None))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    tasks = multi(pd.read_csv(args.directory / "order.csv", keep_default_na=False))
    results = []
    with ProcessPoolExecutor(args.workers) as pool:
        for i, records in enumerate(pool.map(trial, tasks), start=1):
            results.extend(records)
            if i % 25 == 0:
                print(i, "/", len(tasks), flush=True)
    pd.DataFrame(results).to_csv(
        args.directory / "deletion.csv", index=False, float_format="%.15g"
    )
