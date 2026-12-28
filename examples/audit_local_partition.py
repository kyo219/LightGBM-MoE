"""Trace why the local edit is skipped on grouped data, before the final refit."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch

import accuracy_tasks as tasks
import pandas as pd
from benchmark_local_partition import GROUPED
from lightgbm_moe import _growing_train as train
from lightgbm_moe import growing


def trial(job):
    name, fold = job
    x, y, parts, _ = tasks.sample(("grouped", name, fold))
    (a, b, c, _) = parts
    row = {"task": name, "fold": fold, "stage": "root"}
    search = train._local_partition

    def trace(model, x, y, validation, history):
        gate = model.gate
        row.update(experts=model.size, cuts=len(gate.cuts))
        if not gate.cuts:
            row["stage"] = "no_input_gate"
        elif (
            gate.temporal
            or model.size + 2 > train.LIMIT
            or len(gate.cuts) + 2 >= train.LIMIT
        ):
            row["stage"] = "capacity_or_memory"
        else:
            g = train._boundary(gate, x, y)
            owner = g.probabilities(x).argmax(1)
            held = g.probabilities(validation[0]).argmax(1)
            enough = any(
                (owner == k).sum() >= 160 and (held == k).sum() >= 40
                for k in range(model.size)
            )
            row["stage"] = "no_valid_pair" if enough else "support"
        branch = search(model, x, y, validation, history)
        events = [e for e in history if e["action"] == "local"]
        if events:
            row.update(
                stage="validation" if branch is None else "confirmation",
                gain=max(e["gain"] for e in events),
            )
        return branch

    with patch.object(train, "_local_partition", trace):
        fitted = growing.fit(
            x[a], y[a], validation=(x[b], y[b]), calibration=(x[c], y[c])
        )
    if any(e["action"] == "local" and e["accepted"] for e in fitted.history):
        row["stage"] = "accepted"
    row["final"] = fitted.n_experts
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.jobs) as pool:
        result = list(
            pool.map(trial, [(name, i) for name in GROUPED for i in range(5)])
        )
    pd.DataFrame(result).to_csv(args.output, index=False)
