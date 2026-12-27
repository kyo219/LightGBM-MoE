"""Isolate two changes to online structure edits without changing the public estimator."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import benchmark_field as field
import lightgbm
import numpy as np
import pandas as pd
import predictive_tasks as tasks
from benchmark_predictive import frozen
from lightgbm_moe import _growing_online as online
from lightgbm_moe import growing
from lightgbm_moe._growing_memory import design
from lightgbm_moe._switching import _log_density

STARTS = (67444, 268524, 467042, 662478, 869957, 1045136, 1253263, 1447658)


def credit(model, z, y):
    """One block of starting credit, based only on the labelled fitting period."""
    if model.size == 1:
        return np.zeros(1)
    errors, scales = model.errors(z, y)
    prior, _, _ = model.gate.infer(
        model.gate.sequence(z)[0], _log_density(errors, scales)
    )
    full = np.sum((prior * errors).sum(1) ** 2)
    out = np.zeros(model.size)
    for k in range(model.size):
        other = np.delete(prior, k, axis=1)
        weights = other / other.sum(1, keepdims=True)
        without = np.sum((weights * np.delete(errors, k, axis=1)).sum(1) ** 2)
        if without > full:
            out[k] = 1 - full / without
    return out


def guard(candidate, x, y, lag):
    """Compare the issued mixture with persistence on the final, untouched tail."""
    if lag is None or not np.array_equal(x[1:, lag], y[:-1]) or np.ptp(y) == 0:
        return False
    hold = min(len(y), online.WINDOW) // 5
    z = x[-2 * hold :]
    t = y[-2 * hold :]
    err, sc = candidate.errors(z, t)
    prior, _, _ = candidate.gate.infer(
        candidate.gate.sequence(z)[0], _log_density(err, sc)
    )
    loss = (prior * err).sum(1) ** 2
    baseline = (t - z[:, lag]) ** 2
    return bool(loss[hold:].sum() > baseline[hold:].sum())


def guarded_revision(lag):
    # Intercept the screened candidate before the final refit uses confirmation rows.
    evaluate = online._evaluate

    def revise(model, x, y, usage):
        blocked = False

        def score(trial, *args, **kwargs):
            nonlocal blocked
            if trial is not model:
                blocked = guard(trial, x, y, lag)
            return evaluate(trial, *args, **kwargs)

        with patch.object(online, "_evaluate", score):
            updated, event = online.revise(model, x, y, usage)
        if updated is not None and not event["shared"] and blocked:
            return None, dict(event, accepted=False, veto=True)
        return updated, event

    return revise


def compare(data, model, *, controls):
    x, y = field.inputs(data, True, False)
    a, v, c = data.cuts
    target = y[c:]
    spans = ((0, a), (a, v), (v, c), (c, len(y)))
    z = np.vstack([design(x[i:j], model._lag, y=y[i:j]) for i, j in spans])
    value = credit(model._model, z[v:c], y[v:c])
    rows = []

    def add(name, mean, nll, **extra):
        rows.append(
            {
                "task": data.name,
                "fold": data.number,
                "start": data.origin,
                "sha256": data.fingerprint(),
                "method": name,
                **field.score(target, mean, nll),
                **extra,
            }
        )

    fixed = frozen(model._model, z[c:], target)["fixed"]
    add("fixed", fixed.mean, -fixed.logpdf(target))
    for name in ("v6", "credit", "guard", "both"):
        stream = model.filter()
        if name in ("credit", "both"):
            stream._usage = value.copy()
        rule = (
            guarded_revision(model._lag) if name in ("guard", "both") else online.revise
        )
        with patch.object(growing, "revise", rule):
            pred = stream.predict_then_observe(x[c:], target)
        edits = [e for e in stream.history if e["accepted"]]
        if not edits:
            np.testing.assert_allclose(pred.mean, fixed.mean, atol=1e-9)
        add(
            name,
            pred.mean,
            -pred.logpdf(target),
            vetoes=sum(e.get("veto", False) for e in stream.history),
            edits=len(edits),
            events=" ".join(
                f"{e['observed']}/{e.get('retired', 'add')}" for e in edits
            ),
        )
    if controls:
        level = data.lag[:, 0]
        clock = np.vstack([tasks.durations(y[:a], level[i:j]) for i, j in spans])
        for suffix, features in (("", z), ("_age", np.column_stack([z, clock]))):
            for name, offset in (("level", np.zeros(len(y))), ("change", level)):
                pred, scale, _ = field.single_forecast(features, y - offset, data.cuts)
                mean = pred + offset[c:]
                add(name + suffix, mean, -_log_density(target - mean, scale)[:, 0])
    return rows


def trial(data):
    x, y = field.inputs(data, True, False)
    a, v, c = data.cuts
    model = growing.fit(
        x[:a], y[:a], validation=(x[a:v], y[a:v]), calibration=(x[v:c], y[v:c])
    )
    return compare(
        data, model, controls=data.name == "motor" and data.number >= len(tasks.MOTOR)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--dev", action="store_true")
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    if lightgbm.__version__ != "4.6.0":
        parser.error("Use upstream 4.6.0")
    if args.dev:
        jobs = list(tasks.motor(download=args.download)) + list(
            tasks.electric(download=args.download)
        )
    else:
        with patch.object(tasks, "MOTOR", tasks.MOTOR + STARTS):
            jobs = [
                d
                for d in tasks.motor(download=args.download)
                if d.number >= len(tasks.MOTOR) - len(STARTS)
            ]
    rows = []
    with ProcessPoolExecutor(args.jobs) as pool:
        for result in pool.map(trial, jobs):
            rows.extend(result)
            print(result[0]["task"], result[0]["fold"], flush=True)
    pd.DataFrame(rows).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
