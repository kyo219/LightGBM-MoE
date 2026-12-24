"""Compare the original additive estimator and the adaptive algorithm without latent states."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import lightgbm_moe as lgb
import numpy as np
import pandas as pd

KEY = ["group", "task", "fold"]
MATCH = [*KEY, "train", "validation", "calibration", "test", "dataset_sha256"]


def export(folder, suite):
    """Prepare identical chronological blocks for the pre-switching wheel."""
    from benchmark_native_challenge import features, identity, jobs, sample

    folder.mkdir(parents=True, exist_ok=True)
    for i, job in enumerate(jobs(suite)):
        x, y, parts, starts = sample(job)
        z = features(x, y, parts, starts)
        ix = np.concatenate(parts)
        np.savez(
            folder / f"{i:03}.npz",
            **identity(job, x, y, parts, starts),
            x=x[ix],
            z=z[ix],
            y=y[ix],
            starts=starts[ix],
        )


def rmse(error):
    return np.sqrt(np.mean(error**2))


def growth_version(job):
    """Fill the remaining historical comparison on the 66 later splits."""
    from benchmark_native_challenge import identity, replay, sample
    from lightgbm_moe import _regime_growth

    if hasattr(_regime_growth, "_fit_guarded"):
        raise RuntimeError("Use the 35f72407 package")
    x, y, parts, starts = sample(job)
    a, v, c, t = parts
    model = lgb.fit_adaptive_regimes(
        x[a], y[a], validation=(x[v], y[v]), calibration=(x[c], y[c])
    )
    return {
        **identity(job, x, y, parts, starts),
        "growth_static": rmse(model.predict(x[t]) - y[t]),
        "growth_ordered": rmse(replay(model, x[t], y[t], starts[t]).mean - y[t]),
    }


def blocks(file):
    with np.load(file) as data:
        row = {name: data[name].item() for name in MATCH}
        x, z, y, starts = (data[k] for k in ("x", "z", "y", "starts"))
    cuts = np.cumsum([row[k] for k in ("train", "validation", "calibration")])
    return row, x, z, y, starts, np.split(np.arange(len(y)), cuts)


def first(file):
    """Use the first replacement for the original native EM, with default settings."""
    if hasattr(lgb, "AdaptiveStream"):
        raise RuntimeError("Use the c2b375a4 package")
    row, x, _, y, _, (a, v, c, t) = blocks(file)
    model = lgb.fit_experts(
        x[a], y[a], validation=(x[v], y[v]), calibration=(x[c], y[c])
    )
    row["first"] = rmse(model.predict(x[t]) - y[t])
    return row


def legacy(file):
    """Run only with the original additive and online correction classes."""
    if hasattr(lgb, "fit_regimes"):
        raise RuntimeError("Use the f41c93d7 package for this comparison")
    row, x, z, y, starts, (a, v, c, t) = blocks(file)
    groups = np.split(t, np.flatnonzero(starts[t][1:]) + 1)
    for suffix, design in [("", x), ("_lag", z)]:
        model = lgb.fit_experts(
            design[a], y[a], validation=(design[v], y[v]), calibration=(design[c], y[c])
        )
        row["fixed" + suffix] = rmse(model.predict(design[t]) - y[t])
        for method in ("monitor", "adaptive_stream"):
            pred = np.concatenate(
                [
                    getattr(model, method)().predict_then_observe(design[k], y[k])
                    for k in groups
                ]
            )
            row[method + suffix] = rmse(pred - y[t])
    return row


def ablate(job):
    """Keep one state, reselect the remaining methods and retain online updates."""
    from benchmark_native_challenge import identity, replay, sample
    from lightgbm_moe import _regime_growth as growth
    from lightgbm_moe import _regimes, _switching

    x, y, parts, starts = sample(job)
    a, v, c, t = parts
    row = identity(job, x, y, parts, starts)
    # Remove both generations of multi-state regression, the latent scale
    # mixture and the native C++ EM candidate before fitting and selection.
    with (
        patch.object(growth._Search, "grow", lambda self, root, mode: root),
        patch.object(_regimes._Fit, "candidates", lambda self: ()),
        patch.object(_switching, "_select", lambda x, error: ("normal", None)),
        patch.object(growth._regime_refit, "_native", lambda *args: None),
    ):
        model = lgb.fit_adaptive_regimes(
            x[a], y[a], validation=(x[v], y[v]), calibration=(x[c], y[c])
        )
    allowed = {
        "previous",
        "single",
        "linear_ar",
        "autoregressive",
        "additive",
        "additive_ar",
        "intercept",
        "direct",
        "randomized",
        "arx",
        "recent",
        "robust",
        "lag_tree",
    }
    considered = [r for r in model.history if r["action"] == "select"]
    if (
        len(considered) != len(model.history)
        or not considered
        or any(r["source"] not in allowed or r["count"] != 1 for r in considered)
    ):
        raise AssertionError("Unexpected latent candidate")
    for name, dist in [
        ("static", model.predict_distribution(x[t])),
        ("ordered", replay(model, x[t], y[t], starts[t])),
    ]:
        row["single_" + name] = rmse(dist.mean - y[t])
        row["single_" + name + "_nll"] = -dist.logpdf(y[t]).mean()
    return row


def drift(task):
    """Replay the original online-discovery experiment with immediate feedback."""
    from benchmark_adaptive_stream import CASES, inputs
    from benchmark_native_challenge import identity

    name, i = task
    jobs = (
        [("synthetic", case, i) for case in CASES]
        if name == "synthetic"
        else [("air", name, i)]
    )
    rows = []
    for job in jobs:
        x, y, parts = inputs(job)
        a, v, c, t = parts
        if not rows:
            kwargs = {"validation": (x[v], y[v]), "calibration": (x[c], y[c])}
            current = lgb.fit_adaptive_regimes(x[a], y[a], **kwargs)
            old = lgb.fit_experts(x[a], y[a], **kwargs)
            design, fit_y = x, y[: t[0]]
        else:
            # The nine counterfactuals differ only after deployment.
            np.testing.assert_array_equal(x, design)
            np.testing.assert_array_equal(y[: t[0]], fit_y)
        row = identity(job, x, y, parts, np.zeros(len(y), bool))
        row["ordered"] = rmse(
            current.filter().predict_then_observe(x[t], y[t]).mean - y[t]
        )
        row["static"] = rmse(current.predict(x[t]) - y[t])
        row["fixed"] = rmse(old.predict(x[t]) - y[t])
        row["adaptive_stream"] = rmse(
            old.adaptive_stream().predict_then_observe(x[t], y[t]) - y[t]
        )
        rows.append(row)
    return rows


def run(path, function, tasks, workers):
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        for i, row in enumerate(pool.map(function, tasks), 1):
            rows.append(row)
            if i % 5 == 0:
                print(f"{path.name} {i}/{len(tasks)}", flush=True)
    pd.DataFrame(rows).to_csv(path, index=False, float_format="%.16g")


def paired(frame, other, keys=MATCH):
    merged = frame.merge(other, on=keys, validate="one_to_one")
    if len(merged) != len(frame) or len(merged) != len(other):
        raise ValueError("Baseline and model used different rows")
    return merged


def comparison(root, suite):
    from benchmark_native_challenge import BASE, GUARD, combine

    folder = BASE / "native_challenge"
    frame = combine(folder, suite)
    frame = paired(frame, pd.read_csv(root / f"first_{suite}.csv"))
    frame = paired(frame, pd.read_csv(root / f"legacy_{suite}.csv"))
    frame = paired(frame, pd.read_csv(root / f"single_{suite}.csv"))
    if suite == "fresh":
        frame = paired(frame, pd.read_csv(root / "growth.csv"))
        frame = paired(frame, pd.read_csv(folder / "lags.csv"))
    else:
        # 215 splits include the earlier two-state and growing models. For
        # the remaining 144 use their original two-state synthetic replays.
        keys = [*KEY, "test"]
        modes = ["static", "ordered"]
        guard = pd.read_csv(GUARD / "folds.csv")
        raw = pd.read_csv(GUARD / "replay.csv")
        old = raw[[*keys, "additive"]]
        for prefix, path in [
            ("binary", "regimes/folds.csv"),
            ("growth", "regime_growth/replay.csv"),
        ]:
            data = pd.read_csv(BASE / path)
            cols = {name: f"{prefix}_{name}" for name in modes}
            synthetic = data[data.group == "synthetic"]
            old = paired(old, synthetic[[*keys, *modes]].rename(columns=cols), keys)
        names = {"regimes": "binary", "previous": "growth"}
        mapped = {f"{k}_{m}": f"{v}_{m}" for k, v in names.items() for m in modes}
        prior = guard[[*keys, "additive", *mapped]].rename(columns=mapped)
        frame = paired(frame, pd.concat([prior, old], ignore_index=True), keys)
    np.testing.assert_allclose(frame.fixed, frame.additive, rtol=1e-11, atol=1e-12)
    return frame


def drift_comparison(root):
    from benchmark_native_challenge import BASE

    keys = [*KEY, "test"]
    original = pd.read_csv(BASE / "adaptive_stream/folds.csv")
    frame = paired(
        pd.read_csv(root / "drift.csv"),
        original[[*keys, "fixed", "adaptive1"]].rename(columns={"fixed": "old_fixed"}),
        keys,
    )
    np.testing.assert_allclose(frame.fixed, frame.old_fixed, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(
        frame.adaptive_stream, frame.adaptive1, rtol=1e-11, atol=1e-12
    )
    return frame


def report(root):
    from benchmark_native_challenge import metrics, pooled

    scores, ranking = [], []
    for suite in ("fresh", "replay", "drift"):
        if suite == "drift":
            frame = drift_comparison(root)
            arms = {"static": ["fixed"], "ordered": ["fixed", "adaptive_stream"]}
        else:
            frame = comparison(root, suite)
            arms = {
                mode: [
                    "first",
                    "fixed",
                    "native",
                    "binary_" + mode,
                    "growth_" + mode,
                    mode + "_ref",
                    "single_" + mode,
                ]
                for mode in ("ordered", "static")
            }
            arms["ordered"] += ["monitor", "adaptive_stream"]
        scopes = [
            ("all", frame),
            ("measured", frame[frame.group != "synthetic"]),
            ("synthetic", frame[frame.group == "synthetic"]),
        ]
        for scope, part in [*scopes, *list(frame.groupby("task"))]:
            for mode, refs in arms.items():
                models = [mode, *refs]
                if (
                    not np.isfinite(part[models]).all().all()
                    or (part[models] <= 0).any().any()
                ):
                    raise ValueError("Expected positive, finite RMSEs")
                for ref in refs:
                    score = metrics(suite, scope, part, mode, ref)
                    if ref == "single_" + mode:
                        score["nll_difference"] = np.mean(
                            [
                                np.average(
                                    g[mode + "_nll"] - g[ref + "_nll"], weights=g.test
                                )
                                for _, g in part.groupby("task")
                            ]
                        )
                    scores.append(score)
                if scope not in {"all", "measured", "synthetic"}:
                    continue
                # One shared denominator per task, to keep all versions comparable.
                risks = np.array(
                    [
                        [pooled(group[name], group.test) for name in models]
                        for _, group in part.groupby("task")
                    ]
                )
                relative = risks / risks[:, [models.index("fixed")]]
                best = part[models].min(axis=1)
                for i, name in enumerate(models):
                    ranking.append(
                        {
                            "suite": suite,
                            "scope": scope,
                            "mode": mode,
                            "method": name,
                            "ratio_to_fixed": relative[:, i].mean(),
                            "tasks": len(risks),
                            "best_tasks": (
                                risks[:, i] <= risks.min(axis=1) + 1e-9
                            ).sum(),
                            "folds": len(part),
                            "best_folds": (part[name] <= best + 1e-9).sum(),
                        }
                    )
            if suite != "drift":
                for ref in ("fixed_lag", "monitor_lag", "adaptive_stream_lag"):
                    scores.append(metrics(suite, scope, part, "ordered", ref))
                    if suite == "fresh":
                        scores.append(metrics(suite, scope, part, "ordered_lag", ref))

    df = pd.DataFrame(scores)
    df.to_csv(root / "comparisons.csv", index=False, float_format="%.12g")
    table = pd.DataFrame(ranking).sort_values(
        ["suite", "scope", "mode", "ratio_to_fixed"]
    )
    table.to_csv(root / "ranking.csv", index=False, float_format="%.12g")
    print(
        df[(df.scope == "all") & (df["mode"] == "ordered")]
        .round(5)
        .to_string(index=False)
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--suite", choices=("fresh", "replay"), default="fresh")
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--export", type=Path)
    modes.add_argument("--first", type=Path)
    modes.add_argument("--legacy", type=Path)
    modes.add_argument("--growth", action="store_true")
    modes.add_argument("--drift", action="store_true")
    modes.add_argument("--ablate", action="store_true")
    modes.add_argument("--report", action="store_true")
    args = parser.parse_args()
    root = args.directory
    root.mkdir(parents=True, exist_ok=True)
    if args.export:
        export(args.export, args.suite)
    elif args.growth:
        from benchmark_native_challenge import fresh

        run(root / "growth.csv", growth_version, fresh(), args.workers)
    elif args.drift:
        from benchmark_adaptive_stream import COLUMNS, SEEDS, STATIONS

        tasks = [("synthetic", seed) for seed in SEEDS]
        tasks.extend((name, i) for name in COLUMNS for i in range(len(STATIONS)))
        with ProcessPoolExecutor(args.workers) as pool:
            rows = []
            for part in pool.map(drift, tasks):
                rows.extend(part)
                print("drift", len(rows), flush=True)
        pd.DataFrame(rows).to_csv(root / "drift.csv", index=False, float_format="%.16g")
    elif args.first:
        run(
            root / f"first_{args.suite}.csv",
            first,
            sorted(args.first.glob("*.npz")),
            args.workers,
        )
    elif args.legacy:
        run(
            root / f"legacy_{args.suite}.csv",
            legacy,
            sorted(args.legacy.glob("*.npz")),
            args.workers,
        )
    elif args.ablate:
        from benchmark_native_challenge import jobs

        run(root / f"single_{args.suite}.csv", ablate, jobs(args.suite), args.workers)
    else:
        report(root)


if __name__ == "__main__":
    main()
