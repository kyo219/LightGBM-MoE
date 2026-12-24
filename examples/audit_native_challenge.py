"""Run the historical C++ EM package on the same rows, with and without lags."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import lightgbm_moe as lgb
import numpy as np
import pandas as pd
from audit_growth_regimes import original

KEY = ["group", "task", "fold", "test"]


def diagnose(job):
    """Compare single methods after fitting, without using test scores to select."""
    import benchmark_regimes as binary
    from benchmark_guarded_regimes import frozen
    from benchmark_native_challenge import identity, replay, sample
    from lightgbm_moe import _regime_growth as growth

    if hasattr(growth, "_regime_refit"):
        raise RuntimeError("Activate the 67664b70 package")
    x, y, parts, starts = sample(job)
    a, v, c, t = parts
    row = identity(job, x, y, parts, starts)
    available = []
    combine = growth._combine

    def capture(static, ordered, *args, **kwargs):
        available.extend(ordered)
        return combine(static, ordered, *args, **kwargs)

    with patch.object(growth, "_combine", capture):
        model = lgb.fit_adaptive_regimes(
            x[a], y[a], validation=(x[v], y[v]), calibration=(x[c], y[c])
        )
    row["ordered"] = binary.rmse(replay(model, x[t], y[t], starts[t]).mean - y[t])
    with patch("lightgbm_moe._regime_model.update_weights", frozen):
        row["frozen"] = binary.rmse(replay(model, x[t], y[t], starts[t]).mean - y[t])

    def score(branch):
        pred = np.concatenate(
            [
                branch.distribution(x[g], y[g])[0].mean
                for g in binary.segments(t, starts)
            ]
        )
        return binary.rmse(pred - y[t])

    row["best_single"], row["source"], row["count"] = min(
        (score(b), b.source, b.count) for b in available
    )
    return row


def prior_losses(directory, workers):
    from benchmark_native_challenge import history, run

    prior = history()
    lost = prior[prior.ordered > prior.native + 1e-9]
    path = directory / "diagnosis.csv"
    run(path, diagnose, list(lost[KEY[:3]].itertuples(index=False, name=None)), workers)
    df = pd.read_csv(path).merge(
        lost, on=KEY, validate="one_to_one", suffixes=("", "_ref")
    )
    if len(df) != len(lost):
        raise ValueError("Missing historical losses")
    np.testing.assert_allclose(df.ordered, df.ordered_ref, rtol=1e-11, atol=1e-12)
    print(df[["task", "fold", "native", "ordered", "frozen", "best_single", "source"]])


def variants(job):
    """Re-run selection for each omission. All variants see the same rows."""
    from benchmark_guarded_regimes import frozen
    from benchmark_native_challenge import binary, identity, replay, sample
    from lightgbm_moe import _regime_growth as growth

    x, y, parts, starts = sample(job)
    a, v, c, t = parts
    row = identity(job, x, y, parts, starts)
    combine = growth._combine
    before = {}

    def capture(static, ordered, features, target, history, *, audit):
        result = combine(static, ordered, features, target, history, audit=audit)
        before["pre_refit"] = result[0]
        before["no_smooth"] = combine(
            static,
            [b for b in ordered if b.source != "smooth"],
            features,
            target,
            [],
            audit=False,
        )
        return result

    with patch.object(growth, "_combine", capture):
        model, no_ar_em, no_growth = growth._fit_guarded(
            x[a], y[a], validation=(x[v], y[v]), calibration=(x[c], y[c]), audit=True
        )
    fit = np.r_[a, v, c]
    no_smooth = growth._regime_refit.finish(
        before["no_smooth"], x[fit], y[fit], len(c), len(c) - 3 * len(c) // 5
    )

    def score(candidate):
        return binary.rmse(replay(candidate, x[t], y[t], starts[t]).mean - y[t])

    row.update(
        ordered=score(model),
        no_ar_em=score(no_ar_em),
        no_growth=score(no_growth),
        pre_refit=score(before["pre_refit"]),
        no_smooth=score(no_smooth),
    )
    with patch("lightgbm_moe._regime_model.update_weights", frozen):
        row["frozen"] = score(model)
    return row


def ablate(directory, workers):
    from benchmark_native_challenge import fresh, history, run

    prior = history()
    lost = prior[prior.ordered > prior.native + 1e-9]
    jobs = list(lost[KEY[:3]].itertuples(index=False, name=None))
    run(directory / "variants.csv", variants, jobs + fresh(), workers)


def explicit_lags(job):
    """Post-hoc control using the same lagged design matrix on both sides."""
    from benchmark_native_challenge import binary, features, identity, replay, sample

    x, y, parts, starts = sample(job)
    a, v, c, t = parts
    row = identity(job, x, y, parts, starts)
    z = features(x, y, parts, starts)
    model = lgb.fit_adaptive_regimes(
        z[a], y[a], validation=(z[v], y[v]), calibration=(z[c], y[c])
    )
    row["static_lag"] = binary.rmse(model.predict(z[t]) - y[t])
    row["ordered_lag"] = binary.rmse(replay(model, z[t], y[t], starts[t]).mean - y[t])
    return row


def retry_lag_losses(directory, workers):
    """Only re-test development cases lost to the lagged EM. Do not pool with wins."""
    from benchmark_native_challenge import combine, run

    data = combine(directory, "replay").merge(
        pd.read_csv(directory / "original.csv"),
        on=["suite", *KEY, "dataset_sha256"],
        validate="one_to_one",
    )
    subset = data.loc[data.ordered > data.original_lag + 1e-9, KEY[:3]]
    run(
        directory / "retry.csv",
        explicit_lags,
        list(subset.itertuples(index=False, name=None)),
        workers,
    )


def export(folder):
    # Only the current environment needs the data loaders.
    from benchmark_lagged_inputs import features
    from benchmark_native_challenge import identity, jobs, sample

    for suite in ("fresh", "replay"):
        root = folder / suite
        root.mkdir(parents=True)
        for index, job in enumerate(jobs(suite)):
            group, task, fold = job
            x, y, parts, starts = sample(job)
            digest = identity(job, x, y, parts, starts)["dataset_sha256"]
            z = features(x, y, parts, starts)
            a, v, c, _ = parts
            # Discard unused archive rows before passing data to the old wheel.
            ix = np.concatenate(parts)
            train, calibration, test = np.split(
                np.arange(len(ix)), [len(a) + len(v), len(a) + len(v) + len(c)]
            )
            for design, label in ((x, "raw"), (z, "lag")):
                np.savez(
                    root / f"{index:03}-{label}.npz",
                    group=group,
                    task=task,
                    fold=fold,
                    x=design[ix],
                    y=y[ix],
                    train=train,
                    calibration=calibration,
                    test=test,
                    dataset_sha256=digest,
                )


def both(path):
    raw = original(path)
    lag = original(path.with_name(path.name.replace("-raw.npz", "-lag.npz")))
    assert all(raw[key] == lag[key] for key in KEY)
    with np.load(path) as f:
        raw["dataset_sha256"] = f["dataset_sha256"].item()
    raw.update(
        suite=path.parent.name,
        original_lag=lag["original"],
        lag_rounds=lag["original_rounds"],
    )
    return raw


def reference(directory, folder, workers):
    if hasattr(lgb, "fit_experts"):
        raise RuntimeError("Activate the 3cba944c wheel")
    print(lgb.__file__, flush=True)
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        for row in pool.map(both, sorted(folder.glob("*/*-raw.npz"))):
            rows.append(row)
            if len(rows) % 25 == 0:
                print(len(rows), flush=True)
    pd.DataFrame(rows).to_csv(
        directory / "original.csv", index=False, float_format="%.16g"
    )


def summary(directory):
    from benchmark_native_challenge import combine, metrics

    original_scores = pd.read_csv(directory / "original.csv")
    variations = pd.read_csv(directory / "variants.csv")
    diagnosis = pd.read_csv(directory / "diagnosis.csv")
    if set(original_scores.suite) != {"fresh", "replay"}:
        raise ValueError("Unexpected suite")
    rows = []
    losses = []
    effects = []
    checked = 0
    for suite in ("fresh", "replay"):
        data = combine(directory, suite)
        ref = original_scores[original_scores.suite == suite]
        joined = data.merge(
            ref, on=["suite", *KEY, "dataset_sha256"], validate="one_to_one"
        )
        if len(joined) != len(data) or len(joined) != len(ref):
            raise ValueError("Missing reference or mismatched rows")
        np.testing.assert_allclose(
            joined.native, joined.original, rtol=1e-11, atol=1e-12
        )
        if suite == "fresh":
            lags = pd.read_csv(directory / "lags.csv")
            joined = joined.merge(
                lags,
                on=[*KEY, "dataset_sha256"],
                validate="one_to_one",
                suffixes=("", "_lagged"),
            )
            if len(joined) != len(data) or len(lags) != len(data):
                raise ValueError("Unmatched lagged design")
            np.testing.assert_allclose(
                joined.native_lag, joined.original_lag, rtol=1e-11, atol=1e-12
            )
            np.testing.assert_array_equal(joined.native_rounds, joined.original_rounds)
            np.testing.assert_array_equal(joined.native_lag_rounds, joined.lag_rounds)
        joined["better_native"] = joined[["original", "original_lag"]].min(axis=1)
        lost = joined.ordered_ref > joined.original + 1e-9
        track = joined if suite == "fresh" else joined[lost]
        if suite == "replay":
            subset = joined[joined.ordered > joined.original_lag + 1e-9]
            retry = pd.read_csv(directory / "retry.csv")
            lagged = subset.merge(
                retry, on=[*KEY, "dataset_sha256"], validate="one_to_one"
            )
            if len(lagged) != len(subset) or len(lagged) != len(retry):
                raise ValueError("Unmatched development losses against lagged EM")
            rows.append(
                metrics(suite, "lag_losses", lagged, "ordered_lag", "original_lag")
            )
            prior = track.merge(
                diagnosis,
                on=[*KEY, "dataset_sha256"],
                validate="one_to_one",
                suffixes=("", "_old"),
            )
            if len(prior) != len(track) or len(prior) != len(diagnosis):
                raise ValueError("Unmatched historical diagnosis")
            np.testing.assert_allclose(
                prior.ordered_ref, prior.ordered_old, rtol=1e-11, atol=1e-12
            )
        trials = track.merge(
            variations,
            on=[*KEY, "dataset_sha256"],
            validate="one_to_one",
            suffixes=("", "_trial"),
        )
        if len(trials) != len(track):
            raise ValueError("Missing ablation or mismatched rows")
        checked += len(trials)
        np.testing.assert_allclose(
            trials.ordered, trials.ordered_trial, rtol=1e-11, atol=1e-12
        )
        for scope, data in [
            ("all" if suite == "fresh" else "previous_losses", trials),
            *list(trials.groupby("task")),
        ]:
            for name in [
                "no_growth",
                "no_ar_em",
                "no_smooth",
                "pre_refit",
                "frozen",
                "no_floor",
            ]:
                effects.append(metrics(suite, scope, data, "ordered", name))
        for mode, ref in [
            ("ordered", "original"),
            ("ordered", "original_lag"),
            ("static", "original"),
        ]:
            before = joined[mode + "_ref"]
            after = joined[mode]
            for i in joined.index[
                (before > joined[ref] + 1e-9) | (after > joined[ref] + 1e-9)
            ]:
                losses.append(
                    {
                        "suite": suite,
                        "mode": mode,
                        "reference": ref,
                        "task": joined.task[i],
                        "fold": joined.fold[i],
                        "baseline": joined[ref][i],
                        "previous": before[i],
                        "updated": after[i],
                        "previous_loss": before[i] > joined[ref][i] + 1e-9,
                        "updated_loss": after[i] > joined[ref][i] + 1e-9,
                    }
                )
        for label, group in [
            ("all", joined),
            ("measured", joined[joined.group != "synthetic"]),
            ("synthetic", joined[joined.group == "synthetic"]),
        ]:
            for name in ["original", "original_lag", "better_native"]:
                rows.append(metrics(suite, label, group, "ordered", name))
            if suite == "fresh":
                for mode in ["static_lag", "ordered_lag"]:
                    rows.append(metrics(suite, label, group, mode, "original_lag"))
                rows.append(metrics(suite, label, group, "ordered_lag", "ordered"))
    if checked != len(variations):
        raise ValueError("Unexpected ablation rows")
    pd.DataFrame(losses).to_csv(
        directory / "losses.csv", index=False, float_format="%.16g"
    )
    pd.DataFrame(effects).to_csv(
        directory / "effects.csv", index=False, float_format="%.12g"
    )
    df = pd.DataFrame(rows)
    df.to_csv(directory / "sensitivity.csv", index=False, float_format="%.12g")
    print(df.round(6).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--export", type=Path)
    mode.add_argument("--original", type=Path)
    mode.add_argument("--diagnose", action="store_true")
    mode.add_argument("--ablate", action="store_true")
    mode.add_argument("--lags", action="store_true")
    mode.add_argument("--retry", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.retry:
        retry_lag_losses(args.directory, args.workers)
    elif args.lags:
        from benchmark_native_challenge import fresh, run

        run(args.directory / "lags.csv", explicit_lags, fresh(), args.workers)
    elif args.ablate:
        ablate(args.directory, args.workers)
    elif args.diagnose:
        prior_losses(args.directory, args.workers)
    elif args.export:
        export(args.export)
    elif args.original:
        reference(args.directory, args.original, args.workers)
    else:
        summary(args.directory)
