"""Compare guarded regime forecasts with frozen scores from 35f72407."""

import argparse
import hashlib
import json
import zipfile
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

import benchmark_growth_regimes as prior
import lightgbm_moe as lgb
import numpy as np
import pandas as pd
from benchmark_agreement import STATIONS, _station
from benchmark_regimes import KEY, dataset, native, rmse, segments
from lightgbm_moe import _regime_growth
from report_expert_value import check, read, validate
from switching_tasks import expanding, increments, source

SEEDS = range(75000, 75005)
ARX = {"hidden_arx3": (0.75, -0.6, 0.25), "hidden_arx4": (-0.65, 0.8, -0.3, 0.5)}
SENSORS = ("night_pressure", "night_current", "humidity")
DEV = Path(__file__).resolve().parents[1] / "bench_results/regime_growth/folds.csv"
SIZES = ["train", "validation", "calibration", "test"]
MODES = ("static", "ordered")
PREFIXES = ("", "no_ar_em_", "no_growth_")
POINT = ("additive", "native", "lag")
COMPARATORS = ("regimes_", "previous_", *PREFIXES[1:], "frozen_")


def fresh():
    return [
        *(("synthetic", task, i) for task in (*prior.CASES, *ARX) for i in SEEDS),
        *(("air", "PM10", i) for i in range(4)),
        *(("sensor", task, i) for task in SENSORS for i in range(3)),
    ]


@lru_cache(maxsize=1)
def night():
    # Match switching_tasks.metro apart from the time of day.
    with zipfile.ZipFile(source("sw-791.zip")) as z:
        frame = pd.read_csv(
            z.open("MetroPT3(AirCompressor).csv"),
            parse_dates=["timestamp"],
            usecols=["timestamp", "TP3", "Motor_current", "DV_eletric"],
        )
    clock = frame.timestamp.dt
    days = frame.loc[clock.hour.between(0, 7) & clock.month.between(2, 8)]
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


@lru_cache(maxsize=1)
def humidity():
    with zipfile.ZipFile(source("sw-357.zip")) as z:
        frames = [
            pd.read_csv(z.open(k), index_col=0)
            for k in sorted(z.namelist())
            if k.endswith(".txt")
        ]
    data = pd.concat(frames, ignore_index=True).sort_values("date")
    minute = pd.to_datetime(data.date).dt.round("min")
    _, x, y, _, starts = increments(
        data.Humidity.to_numpy(),
        data[["Temperature", "CO2", "Light"]].to_numpy(),
        data.Occupancy.to_numpy(),
        minute.diff().ne(pd.Timedelta(minutes=1)).to_numpy(),
    )
    return x, y, starts, expanding(np.linspace(0, len(y), 7, dtype=int))


def inputs(job):
    group, task, i = job
    if group == "synthetic":
        if task in ARX:
            x, y, parts, (_, h), starts = prior.synthetic("hidden_slopes" + task[-1], i)
            phi = np.asarray(ARX[task])[h]
            for j in range(1, len(y)):
                y[j] += phi[j] * y[j - 1]
        else:
            x, y, parts, _, starts = prior.synthetic(task, i)
    elif task == "PM10":
        features, pm25, q = _station(STATIONS[i])
        x, y = features.copy(), features[:, 1]
        x[:, 1] = pm25
        t = np.flatnonzero(q == 15)
        a, v, c = np.split(np.flatnonzero(q < 15)[-8000:], [4800, 6000])
        parts, starts = (a, v, c, t), np.zeros(len(y), dtype=bool)
    elif task in SENSORS:
        x, y, starts, splits = humidity() if task == "humidity" else night()
        if task == "night_pressure":
            x = x[:, :-1]
        train, valid = splits[i].inner[-1]
        a, v = np.split(train[-6000:], [4800])
        c = max(segments(valid, starts), key=len)
        parts = a, v, c, splits[i].test
    else:
        x, y, parts, _, starts = dataset(job)
    check(np.all(np.diff(np.concatenate(parts)) > 0), "Overlapping or unordered data")
    return x, y, parts, starts


def identity(job, x, y, parts, starts):
    row = dict(zip(KEY, job, strict=True))
    row.update(zip(SIZES, map(len, parts), strict=True))
    digest = hashlib.sha256()
    for ix in parts:
        for values in (ix, x[ix], y[ix], starts[ix]):
            digest.update(np.ascontiguousarray(values))
    row["dataset_sha256"] = digest.hexdigest()
    return row


def score(row, prefix, model, x, y, starts):
    static = model.predict_distribution(x)
    np.testing.assert_allclose(static.mean, model.predict(x))
    ordered = prior.replay(model, x, y, starts)
    for mode, dist in zip(MODES, (static, ordered), strict=True):
        name = prefix + mode
        row[name] = rmse(dist.mean - y)
        row[name + "_nll"] = -dist.logpdf(y).mean()
        if prefix != "regimes_":
            for key in ("_source", "_count"):
                row[name + key] = model.selection[mode + key]
        if not prefix:
            row[name + "_members"] = json.dumps(
                model.selection[mode + "_members"],
                separators=(",", ":"),
                allow_nan=False,
            )


def baseline(job):
    x, y, parts, starts = inputs(job)
    a, v, c, t = parts
    row = identity(job, x, y, parts, starts)
    blocks = {"validation": (x[v], y[v]), "calibration": (x[c], y[c])}
    additive = lgb.fit_experts(x[a], y[a], **blocks)
    row["additive"] = rmse(additive.predict(x[t]) - y[t])
    em, row["rounds"] = native(x, y, np.r_[a, v], c, t)
    row["native"] = rmse(em - y[t])
    old = lgb.fit_regimes(x[a], y[a], **blocks)
    lag, row["coefficient"] = prior.lag_control(old._model, x, y, c, t, starts)
    row["lag"] = rmse(lag - y[t])
    score(row, "regimes_", old, x[t], y[t], starts[t])
    previous = lgb.fit_adaptive_regimes(x[a], y[a], **blocks)
    score(row, "previous_", previous, x[t], y[t], starts[t])
    return row


def run(path, worker, jobs, workers):
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        for row in pool.map(worker, jobs):
            rows.append(row)
            if len(rows) % 5 == 0:
                print(path.name, len(rows), "/", len(jobs), flush=True)
    pd.DataFrame(rows).to_csv(path, index=False, float_format="%.16g")


SUITES = {"fresh": fresh, "dev": prior.plan}


def frozen(initial, scale, means, y, state=None, *, loss_floor=0.0):
    """Keep method weights fixed, leaving component filters and lag updates intact."""
    return np.broadcast_to(initial, means.shape), state


def trial(job):
    x, y, parts, starts = inputs(job)
    a, v, c, t = parts
    row = identity(job, x, y, parts, starts)
    models = _regime_growth._fit_guarded(
        x[a], y[a], validation=(x[v], y[v]), calibration=(x[c], y[c]), audit=True
    )
    for prefix, model in zip(PREFIXES, models, strict=True):
        score(row, prefix, model, x[t], y[t], starts[t])
    with patch("lightgbm_moe._regime_model.update_weights", frozen):
        score(row, "frozen_", models[0], x[t], y[t], starts[t])
    return row


def references(root, suite):
    if suite == "fresh":
        return read(root / "baseline.csv")
    data = read(DEV)
    cols = [*KEY, *SIZES, *POINT, "rounds", "coefficient"]
    renamed = {}
    for mode in MODES:
        cols.extend(["regimes_" + mode, "regimes_" + mode + "_nll"])
        for suffix in ("", "_nll", "_source", "_count"):
            renamed[mode + suffix] = "previous_" + mode + suffix
    return data[[*cols, *renamed]].rename(columns=renamed)


def assemble(root, suite):
    paths = sorted((root / "parts").glob(f"{suite}-*-of-*.csv"))
    if not paths:
        # A published report needs only the merged folds, without scratch shards.
        data = read(root / "folds.csv")
        data = data[data.suite == suite]
        validate(data, SUITES[suite])
        return data
    scores = pd.concat([read(path) for path in paths], ignore_index=True)
    old = references(root, suite)
    for frame in (old, scores):
        validate(frame, SUITES[suite])
    on = [*KEY, *SIZES]
    if suite == "fresh":
        on.append("dataset_sha256")
    merged = old.merge(scores, on=on, validate="one_to_one")
    check(len(merged) == len(old), "Different baseline and candidate data")
    merged.insert(0, "suite", suite)
    return merged


def summarize(suite, task, d, arm):
    row = {
        "suite": suite,
        "task": task,
        "arm": arm,
        "folds": len(d),
        "test": d.test.sum(),
    }
    row["rmse"] = prior.pooled(d[arm], d.test)
    if arm not in POINT:
        row["nll"] = np.average(d[arm + "_nll"], weights=d.test)
    if arm + "_source" in d:
        sources = d[arm + "_source"].value_counts().sort_index()
        row["sources"] = " ".join(f"{key}={value}" for key, value in sources.items())
        count = d[arm + "_count"]
        row["separate"] = (count > 1).sum()
        row["three_plus"] = (count > 2).sum()
    return row


def comparison(suite, scope, tasks, mode, ref, ix):
    row = {
        "suite": suite,
        "scope": scope,
        "mode": mode,
        "reference": ref,
        "tasks": len(tasks),
    }
    folds = pd.concat(tasks, ignore_index=True)
    row["folds"] = len(folds)
    for key in ("rmse", "nll"):
        if key == "nll" and ref in POINT:
            break
        suffix = "_nll" if key == "nll" else ""
        a, b = mode + suffix, ref + suffix
        delta = folds[a] - folds[b]
        row[key + "_wins"] = (delta < -1e-9).sum()
        row[key + "_ties"] = (delta.abs() <= 1e-9).sum()
        row[key + "_losses"] = (delta > 1e-9).sum()
        relative = folds[a] / folds[b] if key == "rmse" else delta
        worst = folds.loc[relative.idxmax()]
        name = "ratio" if key == "rmse" else "nll_delta"
        row["worst_" + name] = relative.max()
        row["worst_" + key + "_fold"] = f"{worst.task}/{worst.fold}"
        values, samples = [], []
        for d in tasks:
            x, y, w = (d[column].to_numpy() for column in (a, b, "test"))
            if key == "rmse":
                numerator, denominator = x**2 * w, y**2 * w
                power = 0.5
            else:
                numerator, denominator = (x - y) * w, w
                power = 1
            values.append((numerator.sum() / denominator.sum()) ** power)
            if ix is not None:
                samples.append((numerator[ix].sum(1) / denominator[ix].sum(1)) ** power)
        row[name] = np.mean(values)
        if samples:
            row[key + "_lo"], row[key + "_hi"] = np.quantile(
                np.mean(samples, axis=0), [0.025, 0.975]
            )
    return row


def report(data, root):
    summary, paired, macro = [], [], []
    arms = [*POINT, *(p + m for p in ("", *COMPARATORS) for m in MODES)]
    scores = [*arms, *(a + "_nll" for a in arms if a not in POINT)]
    check(
        np.isfinite(data[scores]).all().all() and (data[arms] > 0).all().all(),
        "Invalid scores",
    )
    for suite, frame in data.groupby("suite", sort=False):
        validate(frame, SUITES[suite])
        tasks = {k: v.sort_values("fold") for k, v in frame.groupby("task", sort=False)}
        synthetic = frame.loc[frame.group == "synthetic", "task"].unique()
        real = frame.loc[frame.group != "synthetic", "task"].unique()
        groups = {
            "hidden": prior.HIDDEN,
            "visible": prior.VISIBLE,
            "controls": prior.CONTROLS,
            "synthetic": synthetic,
            "real": real,
            "all": tuple(tasks),
        }
        if suite == "fresh":
            groups["arx"] = tuple(ARX)
        n = len(SEEDS if suite == "fresh" else prior.SEEDS)
        ix = np.random.default_rng(933).integers(n, size=(5000, n))
        for k, d in tasks.items():
            summary.extend(summarize(suite, k, d, arm) for arm in arms)
        for rows, scopes in [(paired, {k: [k] for k in tasks}), (macro, groups)]:
            for label, names in scopes.items():
                subset = [tasks[k] for k in names]
                bootstrap = ix if all(k in synthetic for k in names) else None
                for mode in MODES:
                    for ref in (*POINT, *(p + mode for p in COMPARATORS)):
                        rows.append(
                            comparison(suite, label, subset, mode, ref, bootstrap)
                        )
    for name, records in [
        ("summary", summary),
        ("comparisons", paired),
        ("macro", macro),
    ]:
        table = pd.DataFrame(records)
        table.to_csv(root / f"{name}.csv", index=False, float_format="%.12g")
    print(
        table.pivot(
            index=["suite", "scope", "mode"], columns="reference", values="ratio"
        )
        .round(4)
        .to_string()
    )


def evaluate(args):
    root = args.directory
    suites = list(SUITES) if args.suite == "all" else [args.suite]
    if not args.report_only:
        part, total = map(int, (args.part or "1/1").split("/"))
        for suite in suites:
            jobs = SUITES[suite]()
            check(1 <= part <= total <= len(jobs), "Invalid shard")
            path = root / "parts" / f"{suite}-{part}-of-{total}.csv"
            run(path, trial, jobs[part - 1 :: total], args.workers)
        if args.part or args.suite != "all":
            return
    merged = pd.concat([assemble(root, suite) for suite in suites], ignore_index=True)
    report(merged, root)
    merged.to_csv(root / "folds.csv", index=False, float_format="%.16g")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--baseline", action="store_true", help="Score fresh baselines using 35f72407"
    )
    mode.add_argument(
        "--report-only",
        action="store_true",
        help="Merge suite shards and recompute reports",
    )
    parser.add_argument("--suite", choices=["dev", "fresh", "all"], default="all")
    parser.add_argument("--part", help="Run one shard, for example 1/3")
    args = parser.parse_args()
    if args.part and (args.baseline or args.report_only):
        parser.error("--part applies to new model scoring only")
    if args.baseline and args.suite == "dev":
        parser.error("dev uses the saved scores from 35f72407")
    if args.baseline:
        check(
            not hasattr(_regime_growth, "_fit_guarded"),
            "--baseline needs the previous 35f72407 package",
        )
        run(args.directory / "baseline.csv", baseline, fresh(), args.workers)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
