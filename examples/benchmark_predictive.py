"""Evaluate two installed wheels separately, with identical chronological splits."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import benchmark_field as field
import lightgbm
import numpy as np
import pandas as pd
import predictive_tasks as tasks
from lightgbm_moe import _growing_train as train
from lightgbm_moe import growing
from lightgbm_moe._growing_memory import design
from lightgbm_moe._switching import _log_density, _rms


def frozen(model, x, y):
    """Keep all expert histories, including AR innovations, identical across arms."""
    mu, scale, _ = model.forecast(x, y)
    gate = model.gate
    q = gate.probabilities(x)
    logp = _log_density(y[:, None] - mu, scale)
    timed = gate.sequence(x)[0] if hasattr(gate, "sequence") else q
    prior, _, _ = gate.infer(timed, logp)
    # Keep the same transition law but do not supply the observed run length.
    untimed, _, _ = gate.infer(q, logp)
    return {
        name: growing._distribution(mu, p, scale)
        for name, p in (("fixed", prior), ("reset", q), ("no_age", untimed))
    }


def trial(data):
    a, v, c = data.cuts
    x, y = field.inputs(data, True, False)
    target = y[c:]
    key = data.fingerprint()
    real = data.name in ("motor", "electric")
    new = hasattr(train, "_contrast")
    rows = []

    def fit():
        return growing.fit(
            x[:a], y[:a], validation=(x[a:v], y[a:v]), calibration=(x[v:c], y[v:c])
        )

    def add(method, mean, nll, **extra):
        scores = field.score(target, mean, nll)
        if not np.isfinite(list(scores.values())).all():
            raise ValueError(f"Non-finite score for {key} {method}")
        rows.append(
            dict(
                task=data.name,
                fold=data.number,
                start=data.origin,
                sha256=key,
                method=method,
                **scores,
                **extra,
            )
        )

    model = fit()
    blocks = ((0, a), (a, v), (v, c), (c, len(y)))
    z = np.vstack([design(x[i:j], model._lag, y=y[i:j]) for i, j in blocks])
    arms = frozen(model._model, z[c:], target)
    fixed, reset = arms["fixed"], arms["reset"]
    difference = np.abs(fixed.mean - reset.mean)
    moved = difference > 1e-9 * np.maximum(1, abs(reset.mean))
    changed = np.abs(fixed.probabilities - reset.probabilities).sum(1) > 1e-9
    accepted = [e for e in model.history if e.get("accepted")]
    contrast = [e for e in accepted if e.get("seed") == "contrast"]
    movement = contrast[0]["movement"] if contrast else []
    delta = fixed.mean - reset.mean
    info = {
        "experts": model.n_experts,
        "contrast": int(bool(contrast)),
        "duration": int(any(e.get("seed") == "duration" for e in accepted)),
        "shift": int(any(e["action"] == "prior_shift" for e in accepted)),
        "rounds": len(movement),
        "movement": sum(movement),
        "prior_changed": changed.sum(),
        "shifted": moved.sum(),
        "abs_shift": difference.sum(),
        "alignment": delta @ (target - reset.mean),
        "energy": delta @ delta,
    }
    if data.state is not None:
        # Identify the experts on calibration rows only. Distribution slots
        # are sorted by scale, so use priors in model order for this check.
        cal = field.frozen(model._model, z[v:c], y[v:c])[2]
        prior = field.frozen(model._model, z[c:], target)[2]
        assignment = field.identify(cal, data.state[v:c], prior)
        for state in (0, 1):
            mask = data.state[c:] == state
            info[f"n{state}"] = mask.sum()
            info[f"correct{state}"] = (assignment[mask] == state).sum()
    for name, dist in arms.items():
        add(name, dist.mean, -dist.logpdf(target), **(info if name == "fixed" else {}))

    stream = model.filter()
    dist = stream.predict_then_observe(x[c:], target)
    revisions = sum(e["accepted"] for e in stream.history)
    if not revisions:
        np.testing.assert_allclose(dist.mean, fixed.mean, atol=1e-9, rtol=1e-9)
    add("online", dist.mean, -dist.logpdf(target), revisions=revisions)
    if new:
        return rows

    # v5.1 without state births still learns conditional variance and response laws.
    with (
        patch.object(train, "_edits", return_value=()),
        patch.object(train, "_lag_split", return_value=None),
    ):
        root = fit()
    assert root.n_experts == 1 and root._lag == model._lag
    one = frozen(root._model, z[c:], target)["fixed"]
    add("one", one.mean, -one.logpdf(target))
    if not real:
        return rows

    level = data.lag[:, 0]
    scale = _rms(y[v:c] - level[v:c])
    add("previous", level[c:], -_log_density(target - level[c:], scale)[:, 0])
    designs = {"": z}
    if data.name == "motor":
        clock = np.vstack([tasks.durations(y[:a], level[i:j]) for i, j in blocks])
        designs["_age"] = np.column_stack([z, clock])
    for suffix, features in designs.items():
        for name, offset in (("level", np.zeros(len(y))), ("change", level)):
            pred, scale, (_, rounds, config) = field.single_forecast(
                features, y - offset, data.cuts
            )
            mean = pred + offset[c:]
            add(
                name + suffix,
                mean,
                -_log_density(target - mean, scale)[:, 0],
                config=config,
                rounds=rounds,
            )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", choices=["v51", "v6"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--download", action="store_true")
    parser.add_argument(
        "--dev",
        action="store_true",
        help="Use only the development periods and seed 0.",
    )
    args = parser.parse_args()
    if (args.wheel == "v6") != hasattr(
        train, "_contrast"
    ) or lightgbm.__version__ != "4.6.0":
        parser.error("Check growing model and upstream LightGBM versions")
    data = list(tasks.motor(download=args.download, dev=args.dev))
    data.extend(tasks.electric(download=args.download, dev=args.dev))
    data.extend(
        tasks.simulated(case, seed)
        for case in tasks.CASES
        for seed in ([0] if args.dev else tasks.SEEDS)
    )
    rows = []
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for d, result in zip(data, pool.map(trial, data), strict=True):
            print(args.wheel, d.name, d.number, flush=True)
            rows.extend(result)
    pd.DataFrame(rows).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
