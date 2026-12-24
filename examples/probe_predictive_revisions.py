"""Locate changes to issued forecasts after online edits in the held-out motor runs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import benchmark_field as field
import numpy as np
import pandas as pd
import predictive_tasks as tasks
from benchmark_predictive import frozen
from lightgbm_moe import growing
from lightgbm_moe._growing_memory import design


def trace(data):
    x, y = field.inputs(data, True, False)
    a, v, c = data.cuts
    fit = growing.fit(
        x[:a], y[:a], validation=(x[a:v], y[a:v]), calibration=(x[v:c], y[v:c])
    )
    stream = fit.filter()
    z = design(x[c:], fit._lag, y=y[c:])
    target = y[c:]
    base = frozen(fit._model, z, target)["fixed"]
    pred = stream.predict_then_observe(x[c:], target)
    rows = []
    edits = [e for e in stream.history if e["accepted"] or e.get("refitted")]
    boundaries = [0] + [e["observed"] for e in edits] + [len(target)]
    timer = fit._model.gate.duration
    for event, start, stop in zip(
        [{}] + edits, boundaries[:-1], boundaries[1:], strict=True
    ):
        if start == stop:
            continue
        ix = slice(start, stop)
        if start == 0:
            np.testing.assert_allclose(
                pred.mean[ix], base.mean[ix], rtol=1e-9, atol=1e-9
            )
        old = base.mean[ix] - target[ix]
        new = pred.mean[ix] - target[ix]
        rows.append(
            {
                "fold": data.number,
                "sha256": data.fingerprint(),
                "start": start,
                "stop": stop,
                "action": "refit"
                if event.get("refitted")
                else event.get("action", "initial"),
                "experts_at_start": fit.n_experts,
                "duration_at_start": timer.component if timer else None,
                "retired": event.get("retired"),
                "shared": event.get("shared"),
                "parent": event.get("parent"),
                "duration_retained_at_end": stream.model._model.gate.duration
                is not None,
                "fixed_sse": old @ old,
                "online_sse": new @ new,
                "fixed_nll": -base.logpdf(target)[ix].sum(),
                "online_nll": -pred.logpdf(target)[ix].sum(),
            }
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=2) as pool:
        df = pd.DataFrame([r for rows in pool.map(trace, tasks.motor()) for r in rows])
    actual = df.groupby("sha256").sum(numeric_only=True)
    saved = pd.read_csv(args.folder / "v6.csv").query("task=='motor'")
    for name in ("online", "fixed"):
        ref = saved[saved.method == name].set_index("sha256").sort_index()
        pd.testing.assert_index_equal(ref.index, actual.index)
        for metric, source in (("sse", "sse"), ("nll", "nll_sum")):
            np.testing.assert_allclose(
                actual[f"{name}_{metric}"], ref[source], rtol=1e-9, atol=1e-9
            )
    df.to_csv(args.folder / "revisions.csv", index=False)


if __name__ == "__main__":
    main()
