"""Paired one-step forecasts. See bench_results/field/plan.ja.md for the fixed protocol."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import benchmark_single as single
import field_tasks as tasks
import lightgbm as upstream
import numpy as np
import pandas as pd
from lightgbm_moe import _growing_train as train
from lightgbm_moe import growing
from lightgbm_moe._growing_memory import design, prepare
from lightgbm_moe._switching import _log_density, _rms


def single_forecast(z, y, cuts):
    """Use the existing upstream grid, with untouched scale calibration rows."""
    a, v, c = cuts
    choice = single.select(z[:v], y[:v], a)
    initial = single.train_single(z[:v], y[:v], choice)
    scale = _rms(y[v:c] - single.forecast(initial, z[v:c]))
    model = single.train_single(z[:c], y[:c], choice)
    return single.forecast(model, z[c:]), scale, choice


def frozen(model, x, y):
    """Issue pre-observation probabilities in expert order, without any revisions."""
    if getattr(model, "innovation", None) is not None:
        means, scales, _ = model.forecast(x, y)
    else:
        means, scales = model.means(x), model.sigma(x)
    q = model.gate.probabilities(x)
    timed = model.gate.sequence(x)[0] if hasattr(model.gate, "sequence") else q
    prior, _, _ = model.gate.infer(timed, _log_density(y[:, None] - means, scales))
    return means, scales, prior, q


def identify(prob, labels, test):
    """Name states on calibration data alone. Equal class priors, ties to zero."""
    positive = labels == 1
    if positive.all() or not positive.any():
        return np.full(len(test), positive[0])
    support = prob[positive].mean(axis=0) - prob[~positive].mean(axis=0)
    return test @ (support > 1e-12) > 0.5


def score(y, mean, nll, state=None, predicted=None):
    error = y - mean
    stats = {
        "n": len(y),
        "sse": error @ error,
        "sae": abs(error).sum(),
        "nll_sum": np.sum(nll),
    }
    if predicted is not None:
        for i in range(2):
            rows = state == i
            stats[f"n{i}"] = rows.sum()
            stats[f"correct{i}"] = (predicted[rows] == i).sum()
    return stats


def inputs(data, lags, changes):
    if changes:
        if not lags:
            raise ValueError("Change forecasts require the previous measurement")
        # An invertible change of coordinates of the same three known levels.
        level, one, two = data.lag.T
        return np.column_stack([data.x, level, level - one, one - two]), data.y - level
    return (np.column_stack([data.x, data.lag]) if lags else data.x), data.y


def trial(job):
    data, lags, candidate, changes = job
    a, v, c = data.cuts
    x, y = inputs(data, lags, changes)
    validation, calibration = (x[a:v], y[a:v]), (x[v:c], y[v:c])
    m = growing.fit(x[:a], y[:a], validation=validation, calibration=calibration)
    z, _, (zv, t), (zc, _) = prepare(x[:a], y[:a], validation, calibration, m._lag)
    test = design(x[c:], m._lag, y=y[c:])
    prefix = np.vstack([z, zv, zc])
    actual = y[c:]
    rows = []

    def add(method, mean, nll, *, assignment=None, **extra):
        state = data.state[c:] if data.state is not None else None
        stats = score(actual, mean, nll, state, assignment)
        rows.append(
            dict(
                task=data.name,
                fold=data.number,
                start=data.origin,
                lags=lags,
                changes=changes,
                sha256=data.fingerprint(),
                method=method,
                **stats,
                **extra,
            )
        )

    def normal(name, mean, scale, **info):
        add(name, mean, -_log_density(actual - mean, scale)[:, 0], **info)

    root = train._root(z, y[:a], zv, t)
    rounds = root.lengths()[0]
    if rounds != m.history[0]["trees"]:
        raise ValueError("Mismatched root budget")
    if candidate:
        law = train._innovations(root, (zv, t), (zc, y[v:c]), [])
        root, _ = train._finalize(root, prefix, y[:c], train_size=a, length=rounds)
        root_ar = replace(root, innovation=law)
        means, scales, _, _ = frozen(root_ar, test, actual)
        normal(
            "root_ar",
            means[:, 0],
            np.broadcast_to(scales, means.shape)[:, 0],
            ar=law is not None,
        )
        label = "candidate"
    else:
        offset = data.lag[:, 0] if changes else np.zeros(len(y))
        naive = data.lag[:, 0] - offset
        normal("previous", naive[c:], _rms(y[v:c] - naive[v:c]))
        normal(
            "constant",
            data.y[:c].mean() - offset[c:],
            _rms(data.y[v:c] - data.y[:v].mean()),
        )
        pred, scale, (_, rounds, config) = single_forecast(
            np.vstack([prefix, test]), y, data.cuts
        )
        normal("lgbm", pred, scale, config=config, rounds=rounds)
        root, _ = train._finalize(
            root, prefix, y[:c], train_size=a, length=m.history[0]["trees"]
        )
        normal("root", root.means(test)[:, 0], root.scales[0])
        label = "v31"

    stream = m.filter()
    forecast = stream.predict_then_observe(x[c:], actual)
    info = {
        "experts": m.n_experts,
        "ar": getattr(m._model, "innovation", None) is not None,
        "ar_split": any(
            h.get("seed") == "innovation" and h["accepted"] for h in m.history
        ),
        "calibration_positive": np.nan
        if data.state is None
        else int(data.state[v:c].sum()),
    }
    add(
        label,
        forecast.mean,
        -forecast.logpdf(actual),
        revisions=sum(h["accepted"] for h in stream.history),
        **info,
    )

    # Both counterfactuals keep the original experts and all label-derived
    # history. Only the prior over the current state is changed.
    means, scales, prior, independent = frozen(m._model, test, actual)
    if data.state is not None:
        mapping = frozen(m._model, zc, y[v:c])[2]
    for suffix, prob in (("_fixed", prior), ("_reset", independent)):
        assignment = (
            None if data.state is None else identify(mapping, data.state[v:c], prob)
        )
        dist = growing._distribution(means, prob, scales)
        add(
            label + suffix,
            dist.mean,
            -dist.logpdf(actual),
            assignment=assignment,
            **info,
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("field-output"))
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--candidate", action="store_true")
    parser.add_argument(
        "--changes", action="store_true", help="Supplementary change-target comparison"
    )
    args = parser.parse_args()
    if args.candidate != hasattr(train, "_innovations"):
        raise ValueError(
            "Use --candidate only in the innovation experiment environment"
        )
    if upstream.__version__ != "4.6.0":
        raise ValueError("Reference requires lightgbm==4.6.0")
    args.output.mkdir(parents=True, exist_ok=True)
    jobs = [
        (data, lags, args.candidate, args.changes)
        for name in tasks.LENGTH
        for data in tasks.load(name, download=args.download)
        for lags in ((True,) if args.changes else (True, False))
    ]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(trial, jobs):
            rows.extend(result)
            print(*(result[0][key] for key in ("task", "fold", "lags")), flush=True)
    name = "candidate" if args.candidate else "reference"
    if args.changes:
        name += "_changes"
    pd.DataFrame(rows).to_csv(args.output / f"{name}.csv", index=False)


if __name__ == "__main__":
    main()
