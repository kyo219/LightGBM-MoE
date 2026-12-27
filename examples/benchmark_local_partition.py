"""Compare a local split with the same search stopped before the split."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
from unittest.mock import patch

import accuracy_tasks as tasks
import benchmark_tasks as tab
import numpy as np
import pandas as pd
from benchmark_field import single_forecast
from benchmark_late_partition import REAL
from benchmark_paired_gate import sample
from lightgbm_moe import _growing_train as train
from lightgbm_moe import growing
from lightgbm_moe._switching import _log_density

GROUPED = (*REAL, "rent", "grade", "machines", "fires")


def nested(name, seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(6400, 6))
    right = x[:, 0] > 0
    hidden = x[:, 2] * x[:, 3] > 0
    strength = {"nested": 2.0, "weak": 1.0, "simple": 0.0}[name]
    y = (
        np.where(right, 4 * x[:, 1], -4 * x[:, 1])
        + x[:, 5]
        + np.where(right, np.where(hidden, strength, -strength) * x[:, 4], 0.0)
    )
    y += np.where(
        right & (strength > 0), np.where(hidden, 0.4, 0.9), 0.45
    ) * rng.normal(size=len(x))
    return x, y, right, hidden


def trial(job):
    name, seed = job
    right = None
    if name in GROUPED:
        x, y, parts, _ = tasks.sample(("grouped", name, seed))
        index = np.concatenate(parts)
        x, y = x[index], y[index]
        a, b, c = np.cumsum(list(map(len, parts)))[:3]
    elif name == "xor":
        x, y, _ = sample(name, seed)
        a, b, c = 3000, 3800, 4800
    else:
        x, y, right, hidden = nested(name, seed)
        a, b, c = 3200, 4000, 4800
        right, hidden = right[c:], hidden[c:]
    t, truth = x[c:], y[c:]
    rows = []

    def record(method, mean, lp, elapsed, k=1, event="none", gap=None):
        groups = {"all": np.ones(len(t), bool)}
        if right is not None:
            groups.update(left=~right, right=right)
        for group, mask in groups.items():
            rows.append(
                {
                    "task": name,
                    "seed": seed,
                    "group": group,
                    "method": method,
                    "n": mask.sum(),
                    "sse": ((truth[mask] - mean[mask]) ** 2).sum(),
                    "nll": -lp[mask].sum(),
                    "experts": k,
                    "edit": event,
                    "gap": gap if group == "right" else None,
                    "seconds": elapsed,
                }
            )

    start = perf_counter()
    mean, scale, _ = single_forecast(x, y, (a, b, c))
    record("single", mean, _log_density(truth - mean, scale), perf_counter() - start)

    def evaluate(method):
        start = perf_counter()
        model = growing.fit(
            x[:a], y[:a], validation=(x[a:b], y[a:b]), calibration=(x[b:c], y[b:c])
        )
        elapsed = perf_counter() - start
        events = [e for e in model.history if e["action"] == "local"]
        action = (
            "accepted"
            if any(e["accepted"] for e in events)
            else ("rejected" if events else "none")
        )
        d = model.predict_distribution(t)
        gap = None
        if right is not None:
            p = model.predict_proba(t)
            gap = abs(p[right & hidden].mean(0) - p[right & ~hidden].mean(0)).sum() / 2
        record(method, d.mean, d.logpdf(truth), elapsed, model.n_experts, action, gap)

    with patch.object(train, "_local_partition", return_value=None):
        evaluate("previous")
    evaluate("local")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--download", action="store_true")
    parser.add_argument(
        "--suite",
        choices=["real", "synthetic", "dev", "extra", "holdout"],
        required=True,
    )
    args = parser.parse_args()
    if args.suite == "real":
        if args.download:
            for name in GROUPED:
                tab.archive(
                    name, True, sources=tasks.EXTRA if name in tasks.EXTRA else None
                ).close()
        jobs = [(name, i) for i in range(5) for name in GROUPED]
    elif args.suite == "dev":
        jobs = [("xor", 15202)] + [("nested", i) for i in range(301, 304)]
    else:
        start = {"synthetic": 16201, "extra": 16301, "holdout": 16401}[args.suite]
        jobs = [
            (name, i)
            for name in ("nested", "weak", "simple")
            for i in range(start, start + 4)
        ]
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = [row for batch in pool.map(trial, jobs) for row in batch]
    pd.DataFrame(rows).to_csv(args.output, index=False)
