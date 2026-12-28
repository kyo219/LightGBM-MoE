"""Paired controls for the incremental effect of state-dependent conditional means."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import benchmark_field as field
import lightgbm
import numpy as np
import pandas as pd
import specialization_tasks as tasks
from lightgbm_moe import _growing_train as train
from lightgbm_moe import growing
from lightgbm_moe._growing_memory import design, prepare
from lightgbm_moe._switching import _log_density, _rms

OLD = ("previous", "lightgbm", "lgbm_change", "v4")
NEW = ("v5", "root", "fixed", "tied", "rotated", "off", "reset")


def fit(data, x, *, old):
    a, v, c = data.cuts
    y = data.y
    valid, cal = (x[a:v], y[a:v]), (x[v:c], y[v:c])
    if old:
        return growing.fit(x[:a], y[:a], validation=valid, calibration=cal), None

    from lightgbm_moe import _growing_response as response

    tied = None

    def trace(model, z, target, validation, calibration, *, history):
        nonlocal tied
        law = response.response(
            model, z, target, validation, calibration, history=history
        )
        if law is not None:
            # Reuse the exact same pre-refit model and admission decision.
            tied = response._fit(model, law[0], *validation, shared=True)
        return law

    with patch.object(train, "response", trace):
        model = growing.fit(x[:a], y[:a], validation=valid, calibration=cal)
    return model, tied


def single_root(x, y, cuts, parts, rounds):
    """Same root budget, residual AR and mean adjustment. Keep only one state."""
    a, _, c = cuts
    z, _, valid, cal = parts
    root = train._root(z, y[:a], *valid)
    if root.lengths() != [rounds]:
        raise ValueError("Root mismatch")
    ar = train._innovations(root, valid, cal, [])
    law = train.response(replace(root, innovation=ar), z, y[:a], valid, cal, history=[])
    root, _ = train._finalize(root, x[:c], y[:c], train_size=a, length=rounds)
    return replace(root, innovation=ar, response=law)


def trial(job):
    data, old = job
    x, y = field.inputs(data, True, False)
    a, v, c = data.cuts
    m, tied = fit(data, x, old=old)
    parts = prepare(x[:a], y[:a], (x[a:v], y[a:v]), (x[v:c], y[v:c]), m._lag)
    test = design(x[c:], m._lag, y=y[c:])
    z = np.vstack([parts[0], parts[2][0], parts[3][0], test])
    actual = y[c:]
    rows = []

    def add(name, pred, loss, **info):
        rows.append(
            dict(
                task=data.name,
                fold=data.number,
                start=data.origin,
                sha256=data.fingerprint(),
                method=name,
                **field.score(actual, pred, loss),
                **info,
            )
        )

    stream = m.filter()
    dist = stream.predict_then_observe(x[c:], actual)
    add(
        "v4" if old else "v5",
        dist.mean,
        -dist.logpdf(actual),
        experts=m.n_experts,
        revisions=sum(h["accepted"] for h in stream.history),
    )
    if old:
        previous = data.lag[:, 0]
        sigma = _rms(y[v:c] - previous[v:c])
        add("previous", previous[c:], -_log_density(actual - previous[c:], sigma)[:, 0])
        for name, offset in (("lightgbm", np.zeros_like(y)), ("lgbm_change", previous)):
            pred, scale, _ = field.single_forecast(z, y - offset, data.cuts)
            pred += offset[c:]
            add(name, pred, -_log_density(actual - pred, scale)[:, 0])
        return rows

    model = m._model
    law = model.response
    rotated = None if law is None else (law[0], np.roll(law[1], 1, axis=0))
    controls = {
        "root": single_root(z, y, data.cuts, parts, m.history[0]["trees"]),
        "fixed": model,
        "tied": replace(model, response=tied),
        "rotated": replace(model, response=rotated),
        "off": replace(model, response=None),
        "reset": replace(model, gate=replace(model.gate, stay=0, matrix=None)),
    }
    for name, candidate in controls.items():
        means, scales, prior, _ = field.frozen(candidate, test, actual)
        forecast = growing._distribution(means, prior, scales)
        # Compare individual regression functions before any residual AR.
        raw = candidate.means(test)
        distinct = np.ptp(raw, axis=1) > 1e-9 * np.maximum(1, abs(raw).max(axis=1))
        add(
            name,
            forecast.mean,
            -forecast.logpdf(actual),
            experts=candidate.size,
            adjusted=candidate.response is not None,
            distinct=int(distinct.sum()),
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--v4", action="store_true")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if (
        args.v4 == hasattr(train, "response")
        or hasattr(train, "_offset_column")
        or lightgbm.__version__ != "4.6.0"
    ):
        raise ValueError("Use the matching wheel and lightgbm==4.6.0")
    jobs = [
        (d, args.v4)
        for name in (*tasks.FRESH, *field.tasks.LENGTH)
        for d in tasks.load(name, download=args.download)
    ]
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        for result in pool.map(trial, jobs):
            print(result[0]["task"], result[0]["fold"], flush=True)
            rows.extend(result)
    pd.DataFrame(rows).to_csv(
        args.output / ("v4.csv" if args.v4 else "v5.csv"), index=False
    )


if __name__ == "__main__":
    main()
