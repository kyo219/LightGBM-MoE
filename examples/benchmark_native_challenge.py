"""Compare the adaptive model with the original EM on matched time splits."""

import argparse
import json
import zipfile
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

import benchmark_regimes as binary
import lightgbm_moe as lgb
import numpy as np
import pandas as pd
from benchmark_agreement import STATIONS, _station
from benchmark_growth_regimes import pooled, replay
from benchmark_guarded_regimes import KEY, identity, inputs, run
from benchmark_lagged_inputs import features
from switching_tasks import expanding, increments, source

BASE = Path(__file__).resolve().parents[1] / "bench_results"
GUARD = BASE / "regime_guard"
SEEDS = range(77000, 77005)
BINARY = ("visible", "hidden", "equal")
MULTIPLE = (
    "hidden_slopes3",
    "hidden_slopes4",
    "visible_curves4",
    "hidden_arx3",
    "hidden_arx4",
)


def fresh():
    return [
        *(("synthetic", name, i) for name in (*BINARY, *MULTIPLE) for i in SEEDS),
        *(("air", "PM10", i) for i in range(4, len(STATIONS))),
        *(("air", "PM2.5_short", i) for i in range(len(STATIONS))),
        *(
            ("sensor", task, i)
            for task in ("evening", "evening_current")
            for i in range(3)
        ),
    ]


def history():
    keep = [*KEY, "test", "native", "static", "ordered", "static_nll", "ordered_nll"]
    guard = pd.read_csv(GUARD / "folds.csv")
    two = pd.read_csv(GUARD / "replay.csv").merge(
        pd.read_csv(BASE / "regimes/folds.csv")[[*KEY, "test", "native"]],
        on=[*KEY, "test"],
        validate="one_to_one",
    )
    assert len(guard) == 215 and len(two) == 144
    return pd.concat([guard[keep + ["dataset_sha256"]], two[keep]], ignore_index=True)


@lru_cache(maxsize=1)
def evening():
    with zipfile.ZipFile(source("sw-791.zip")) as z:
        frame = pd.read_csv(
            z.open("MetroPT3(AirCompressor).csv"),
            parse_dates=["timestamp"],
            usecols=["timestamp", "TP3", "Motor_current", "DV_eletric"],
        )
    clock = frame.timestamp.dt
    days = frame.loc[clock.hour.between(16, 23) & clock.month.between(2, 8)]
    data = days.groupby(days.timestamp.dt.month).head(3000)
    dt = data.timestamp.diff().dt.total_seconds()
    t, x, y, _, starts = increments(
        data.TP3.to_numpy(),
        data.Motor_current.to_numpy(),
        data.DV_eletric.to_numpy(),
        ~dt.isin([9, 10]).to_numpy(),
    )
    month = data.timestamp.dt.month.to_numpy()[t]
    return x, y, starts, expanding(np.searchsorted(month, np.arange(3, 10)))


def sample(job):
    group, task, i = job
    if group == "synthetic" and (i in binary.SEEDS or task in BINARY):
        x, y, parts, _, starts = binary.synthetic(task, i)
    elif task == "PM2.5_short":
        x, y, q = _station(STATIONS[i])
        t = np.flatnonzero(q == 10)
        a, v, c = np.split(np.flatnonzero(q < 10)[-8000:], [4800, 6000])
        parts, starts = (a, v, c, t), np.zeros(len(y), bool)
    elif task in ("evening", "evening_current"):
        x, y, starts, splits = evening()
        if task == "evening":
            x = x[:, :-1]
        train, cal = splits[i].inner[-1]
        a, v = np.split(train[-6000:], [4800])
        parts = (a, v, max(binary.segments(cal, starts), key=len), splits[i].test)
    else:
        x, y, parts, starts = inputs(job)
    assert np.all(np.diff(np.concatenate(parts)) > 0)
    return x, y, parts, starts


def fit(x, y, opts):
    """Keep a static ablation from identical searches before final refitting."""
    from lightgbm_moe import _regime_growth as growth
    from lightgbm_moe._regime_model import AdaptiveRegimeRegressor, _Portfolio

    original = growth._select
    simpler = None

    def capture(candidates, c, labels, log, mode):
        nonlocal simpler
        if mode == "static" and any(b.source == "native" for b in candidates):
            simpler = original(
                [b for b in candidates if b.source != "native"], c, labels, [], mode
            )
        return original(candidates, c, labels, log, mode)

    with patch.object(growth, "_select", capture):
        model = lgb.fit_adaptive_regimes(x, y, **opts)
    static = model
    if simpler is not None:
        v, vy = opts["validation"]
        c, cy = opts["calibration"]
        static = growth._regime_refit.finish(
            AdaptiveRegimeRegressor(simpler, simpler, []),
            np.vstack([x, v, c]),
            np.r_[y, vy, cy],
            len(c),
            len(c) - 3 * len(c) // 5,
        )
    ordered = model
    if isinstance(model._ordered, _Portfolio) and model._ordered.loss_floor:
        ordered = AdaptiveRegimeRegressor(
            model._static, replace(model._ordered, loss_floor=0.0), []
        )
    return model, static, ordered


def score(job, baseline=False):
    x, y, parts, starts = sample(job)
    a, v, c, t = parts
    row = identity(job, x, y, parts, starts)
    opts = {"validation": (x[v], y[v]), "calibration": (x[c], y[c])}
    if baseline:
        model = lgb.fit_adaptive_regimes(x[a], y[a], **opts)
    else:
        model, unanchored, unbounded = fit(x[a], y[a], opts)
        row["no_anchor"] = binary.rmse(unanchored.predict(x[t]) - y[t])
        row["no_floor"] = binary.rmse(
            replay(unbounded, x[t], y[t], starts[t]).mean - y[t]
        )
        row["loss_floor"] = getattr(model._ordered, "loss_floor", 0.0)
    for mode, dist in [
        ("static", model.predict_distribution(x[t])),
        ("ordered", replay(model, x[t], y[t], starts[t])),
    ]:
        row[mode] = binary.rmse(dist.mean - y[t])
        row[mode + "_nll"] = -dist.logpdf(y[t]).mean()
        if not baseline:
            lo, hi = dist.interval()
            row[mode + "_coverage90"] = np.mean((y[t] >= lo) & (y[t] <= hi))
            row[mode + "_members"] = json.dumps(
                model.selection[mode + "_members"], separators=(",", ":")
            )
    if baseline:
        for key, design in [
            ("native", x),
            ("native_lag", features(x, y, parts, starts)),
        ]:
            mu, row[key + "_rounds"] = binary.native(design, y, np.r_[a, v], c, t)
            row[key] = binary.rmse(mu - y[t])
        mean = lgb.fit_experts(x[a], y[a], **opts).predict(x[t])
        row["additive"] = binary.rmse(mean - y[t])
        old = lgb.fit_regimes(x[a], y[a], **opts)
        row["binary_static"] = binary.rmse(old.predict(x[t]) - y[t])
        row["binary_ordered"] = binary.rmse(
            replay(old, x[t], y[t], starts[t]).mean - y[t]
        )
    return row


def previous(job):
    return score(job, True)


def jobs(suite):
    if suite == "fresh":
        return fresh()
    return list(history()[KEY].itertuples(index=False, name=None))


def combine(root, suite):
    ref = history() if suite == "replay" else pd.read_csv(root / "baseline.csv")
    scores = pd.read_csv(root / f"{suite}.csv")
    expected = set(jobs(suite))
    for frame in (ref, scores):
        if (
            len(frame) != len(expected)
            or set(frame[KEY].itertuples(index=False, name=None)) != expected
        ):
            raise ValueError(f"Unexpected {suite} splits")
    cols = [*KEY, "test"]
    if suite == "fresh":
        cols += ["train", "validation", "calibration"]
    out = scores.merge(ref, on=cols, validate="one_to_one", suffixes=("", "_ref"))
    digest = out.dataset_sha256_ref
    if (
        len(out) != len(ref)
        or not (out.dataset_sha256 == digest.fillna(out.dataset_sha256)).all()
        or digest.isna().sum() != (144 if suite == "replay" else 0)
    ):
        raise ValueError("Candidate and reference used different rows")
    out = out.drop(columns="dataset_sha256_ref")
    out.insert(0, "suite", suite)
    return out


def metrics(suite, name, f, mode, ref):
    delta = f[mode] - f[ref]
    ratio = f[mode] / f[ref]
    worst = f.loc[ratio.idxmax()]
    tasks = list(f.groupby("task"))
    result = {
        "suite": suite,
        "scope": name,
        "mode": mode,
        "reference": ref,
        "tasks": len(tasks),
        "folds": len(f),
        "wins": (delta < -1e-9).sum(),
        "ties": (abs(delta) <= 1e-9).sum(),
        "losses": (delta > 1e-9).sum(),
        "ratio": np.mean(
            [pooled(g[mode], g.test) / pooled(g[ref], g.test) for _, g in tasks]
        ),
        "worst": ratio.max(),
        "case": f"{worst.task}/{worst.fold}",
    }
    if ref == mode + "_ref":
        result["nll_difference"] = np.mean(
            [
                np.average(g[mode + "_nll"] - g[mode + "_nll_ref"], weights=g.test)
                for _, g in tasks
            ]
        )
    return result


def report(root):
    rows = []
    for suite in ("fresh", "replay"):
        data = combine(root, suite)
        if (
            not np.isfinite(
                data[
                    [
                        "native",
                        "static",
                        "ordered",
                        "static_nll",
                        "ordered_nll",
                        "no_anchor",
                        "no_floor",
                    ]
                ]
            )
            .all()
            .all()
        ):
            raise ValueError("Nonfinite score")
        scopes = {
            "all": data,
            "synthetic": data[data.group == "synthetic"],
            "measured": data[data.group != "synthetic"],
        }
        scopes.update(dict(list(data.groupby("task"))))
        for scope, frame in scopes.items():
            for mode in ("static", "ordered"):
                refs = [
                    "native",
                    mode + "_ref",
                    "no_anchor" if mode == "static" else "no_floor",
                ]
                if suite == "fresh":
                    refs += ["additive", "binary_" + mode]
                    if mode == "ordered":
                        refs.append("native_lag")
                for ref in refs:
                    rows.append(metrics(suite, scope, frame, mode, ref))
    df = pd.DataFrame(rows)
    df.to_csv(root / "comparisons.csv", index=False, float_format="%.12g")
    print(df[df.scope.isin(["all", "measured"])].round(5).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--baseline", action="store_true")
    actions.add_argument("--suite", choices=["fresh", "replay"])
    actions.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if args.baseline:
        from lightgbm_moe import _regime_growth

        if hasattr(_regime_growth, "_regime_refit"):
            parser.error("Use the previous 67664b70 package to generate baselines")
        run(args.directory / "baseline.csv", previous, fresh(), args.workers)
    elif args.suite:
        run(args.directory / f"{args.suite}.csv", score, jobs(args.suite), args.workers)
    else:
        report(args.directory)
