"""Measure late gate changes and replay the search with its first joint proposal withheld."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch

import accuracy_tasks as tasks
import benchmark_tasks as tab
import numpy as np
import pandas as pd
from benchmark_field import single_forecast
from benchmark_paired_gate import sample
from lightgbm_moe import _growing_train as train
from lightgbm_moe import growing
from lightgbm_moe._switching import _log_density

REAL = ("airfoil", "abalone", "wine", "yacht", "mpg")


def initial_trial(job):
    rediscover = train._rediscover

    def limited(current, *args):
        return current if current.size > 2 else rediscover(current, *args)

    with patch.object(train, "_rediscover", limited):
        return trial(job)


@patch.object(train, "_local_partition", new=lambda *args: None)
def trial(job):
    name, seed = job
    if name in REAL:
        x, y, parts, _ = tasks.sample(("grouped", name, seed))
        index = np.concatenate(parts)
        x, y = x[index], y[index]
        a, b, c = np.cumsum(list(map(len, parts)))[:3]
        group = None
    else:
        x, y, state = sample(name, seed)
        a, b, c = 3000, 3800, 4800
        group = state[c:] if name != "homogeneous" else None
    test, truth = x[c:], y[c:]
    rows = []

    def record(method, mean, logp, k, gap, action):
        rows.append(
            {
                "task": name,
                "fold": seed,
                "method": method,
                "n": len(truth),
                "sse": np.sum((mean - truth) ** 2),
                "nll_sum": -np.sum(logp),
                "experts": k,
                "gap": gap,
                "edit": action,
            }
        )

    def fit():
        return growing.fit(
            x[:a], y[:a], validation=(x[a:b], y[a:b]), calibration=(x[b:c], y[b:c])
        )

    def evaluate(method, m):
        event = next((e for e in m.history if e["action"] == "rediscover"), None)
        action = (
            "absent"
            if event is None
            else ("accepted" if event["accepted"] else "rejected")
        )
        d = m.predict_distribution(test)
        p = m.predict_proba(test)
        gap = (
            None
            if group is None
            else abs(p[group].mean(0) - p[~group].mean(0)).sum() / 2
        )
        record(method, d.mean, d.logpdf(truth), m.n_experts, gap, action)

    mean, scale, _ = single_forecast(x, y, (a, b, c))
    record("single", mean, _log_density(truth - mean, scale), 1, None, "absent")
    with patch.object(train, "_rediscover", lambda current, *args: current):
        evaluate("previous", fit())
    evaluate("late", fit())
    if name == "xor":
        edits = train._edits

        def withheld(*args):
            return (edit for edit in edits(*args) if edit.seed != "paired")

        with patch.object(train, "_edits", withheld):
            with patch.object(train, "_rediscover", lambda current, *args: current):
                evaluate("no_pair", fit())
            evaluate("late_only", fit())
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--download", action="store_true")
    parser.add_argument(
        "--suite",
        choices=["real", "synthetic", "dev", "extra", "initial"],
        required=True,
    )
    args = parser.parse_args()
    if args.suite == "real":
        if args.download:
            for name in REAL:
                with tab.archive(
                    name, True, sources=tasks.EXTRA if name in tasks.EXTRA else None
                ):
                    pass
        jobs = [(name, i) for i in range(5) for name in REAL]
    elif args.suite == "extra":
        jobs = [("xor", i) for i in range(15201, 15205)]
    elif args.suite == "dev":
        jobs = [("xor", i) for i in (14306, 14308)]
    else:
        jobs = [
            (name, i)
            for name in ("xor", "shift", "scale", "axis", "homogeneous")
            for i in range(15101, 15105)
        ]
    with ProcessPoolExecutor(args.jobs) as pool:
        run = initial_trial if args.suite == "initial" else trial
        rows = [row for batch in pool.map(run, jobs) for row in batch]
    pd.DataFrame(rows).to_csv(args.output, index=False)
