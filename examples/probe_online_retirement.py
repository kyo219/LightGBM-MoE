"""Replay the same trained child against each possible retirement on motor fold 5."""

import argparse
from pathlib import Path
from unittest.mock import patch

import benchmark_field as field
import numpy as np
import pandas as pd
import predictive_tasks as tasks
from lightgbm_moe import _growing_online as online
from lightgbm_moe import growing


def replay(data, fitted):
    x, y = field.inputs(data, True, False)
    c = data.cuts[-1]
    test, truth = x[c:], y[c:]
    original = online._attach
    timer = fitted._model.gate.duration.component
    child = None
    support = None
    rows = []

    # Capture the child trained by v6 with its original assignment weights.
    def capture(model, gate, keep, trained):
        nonlocal child
        child = trained
        return original(model, gate, keep, trained)

    for retired in [None, *range(fitted.n_experts)]:
        stream = fitted.filter()

        def choose(
            model, z, t, usage, *, stream=stream, retired=retired, support=support
        ):
            if stream.observed != 128:
                return None, {"action": "review", "accepted": False}
            if retired is None:
                with patch.object(online, "_attach", capture):
                    updated, event = online.revise(model, z, t, usage)
                assert updated is not None and event["retired"] == timer
                return updated, event
            keep = np.delete(np.arange(model.size), retired)
            gate = online._admit(model.gate, keep, support)
            return original(model, gate, keep, child), {
                "action": "replace",
                "accepted": True,
                "retired": retired,
            }

        with (
            patch.object(growing, "revise", choose),
            patch.object(growing, "mature", return_value=None),
        ):
            result = stream.predict_then_observe(test, truth)
        if retired is None:
            support = stream.history[1]["support"]
            reference = result
            continue
        if retired == timer:
            np.testing.assert_allclose(result.mean, reference.mean, atol=1e-10)
        err = result.mean - truth
        rows.append(
            {
                "retired": retired,
                "original": retired == timer,
                "n": len(err),
                "sse": err @ err,
                "rmse": np.sqrt(np.mean(err**2)),
                "nll": -result.logpdf(truth).mean(),
            }
        )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    d = next(d for d in tasks.motor() if d.number == 5)
    x, y = field.inputs(d, True, False)
    a, v, c = d.cuts
    m = growing.fit(
        x[:a], y[:a], validation=(x[a:v], y[a:v]), calibration=(x[v:c], y[v:c])
    )
    replay(d, m).to_csv(args.output, index=False)
