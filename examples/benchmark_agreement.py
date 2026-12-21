"""Test whether residual patterns transfer across selection periods and out of sample."""

import argparse
import io
import zipfile
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from time import process_time

import benchmark_tree_first as prior
import lightgbm_moe as lgb
import numpy as np
import pandas as pd
from benchmark_evolution import KEY, leaf_count
from benchmark_refinement import archive
from benchmark_sparse import _task
from lightgbm_moe._agreement import _learn
from report_expert_value import check, interval, pooled, read, validate

SOURCES = {
    "beijing": (
        "501/beijing+multi+site+air+quality+data",
        "b04da438b2f331ac0ffd45aebdfec0d20d2367feb5f6948c4b1f7ce1191e33c4",
    ),
    "steel": (
        "851/steel+industry+energy+consumption",
        "d82d28b33780ff1582507fcf08ae764ff648af459d58234370c551e62aadeaef",
    ),
}
STATIONS = (
    "Aotizhongxin",
    "Changping",
    "Dingling",
    "Dongsi",
    "Guanyuan",
    "Gucheng",
    "Huairou",
    "Nongzhanguan",
    "Shunyi",
    "Tiantan",
    "Wanliu",
    "Wanshouxigong",
)
CASES = ("persistent", "one", "opposite", "reverse", "stable")
ARMS = ("before", "always", "average", "latest", "auto")


def jobs():
    return [
        *(("beijing", k, i) for k in ("same", "transfer") for i in range(48)),
        *(("steel", k, i) for k in ("1h", "24h") for i in range(6)),
        *(("earlier", k, i) for k in ("power", "zone2", "zone3") for i in range(4)),
        *(("shift", k, i) for k in CASES for i in range(64000, 64010)),
        *prior.jobs(),
    ]


@lru_cache(maxsize=1)
def _beijing():
    with archive("beijing", sources=SOURCES) as outer:
        return outer.read("PRSA2017_Data_20130301-20170228.zip")


@lru_cache(maxsize=3)
def _station(name):
    with zipfile.ZipFile(io.BytesIO(_beijing())) as z:
        file = f"PRSA_Data_20130301-20170228/PRSA_Data_{name}_20130301-20170228.csv"
        columns = [
            "hour",
            "PM10",
            "SO2",
            "NO2",
            "CO",
            "O3",
            "TEMP",
            "PRES",
            "DEWP",
            "RAIN",
            "WSPM",
        ]
        frame = pd.read_csv(z.open(file)).dropna(subset=[*columns, "PM2.5"])
    # Quarter 0 starts in March 2013. Preserve gaps after dropping missing rows.
    quarter = ((frame.year - 2013) * 12 + frame.month - 3) // 3
    return (
        frame[columns].to_numpy(dtype=float),
        frame["PM2.5"].to_numpy(),
        quarter.to_numpy(),
    )


def _air(task, fold):
    site, period = divmod(fold, 4)
    start = 12 + period
    source = site if task == "same" else (site + 1) % len(STATIONS)
    x0, y0, q0 = _station(STATIONS[source])
    x, y, q = _station(STATIONS[site])
    early, later = q0 < start - 2, (q >= start - 2) & (q <= start)
    bounds = np.cumsum([early.sum(), (q == start - 2).sum(), (q == start - 1).sum()])
    values = np.r_[y0[early], y[later]]
    return (
        np.vstack([x0[early], x[later]]),
        values,
        np.split(np.arange(len(values)), bounds),
    )


@lru_cache(maxsize=2)
def _steel(task):
    with archive("steel", sources=SOURCES) as z:
        d = pd.read_csv(z.open("Steel_industry_data.csv"))
    # Each day's last 15-minute interval is marked 00:00 of the same date.
    # Keep file order and use interval starts as the clock.
    time = pd.to_datetime(d.date, format="%d/%m/%Y %H:%M")
    time += pd.to_timedelta(
        (time.dt.hour.eq(0) & time.dt.minute.eq(0)).astype(int), unit="D"
    )
    time -= pd.Timedelta(minutes=15)
    assert time.diff().dropna().eq(pd.Timedelta(minutes=15)).all()
    horizon = 4 if task == "1h" else 96
    ix = np.arange(7 * 96, len(d))
    lags = np.array([horizon, horizon + 1, horizon + 4, 2 * 96, 7 * 96])
    usage = d.Usage_kWh.to_numpy()
    x = np.column_stack([time.dt.dayofweek, time.dt.hour, time.dt.minute])[ix]
    return (
        np.column_stack([x, usage[ix[:, None] - lags]]),
        usage[ix],
        time.dt.month.to_numpy()[ix],
        horizon,
    )


def _shift(task, seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(9000, 8))
    y = x[:, 4] + (x[:, 5] > 0.3) * 1.5 + rng.normal(scale=0.6, size=len(x))
    delta = 1.0 * ((x[:, 0] > 0.15) & (x[:, 1] < 0))
    delta -= (x[:, 2] > 0.25) & (x[:, 3] > 0.2)
    if task == "stable":
        y[:4000] += delta[:4000]
    y[4000:5500] += delta[4000:5500]
    if task != "one":
        y[5500:7000] += delta[5500:7000] * (-1 if task == "opposite" else 1)
    y[7000:] += delta[7000:] * (-1 if task == "reverse" else 1)
    return x, y, np.split(np.arange(len(y)), [4000, 5500, 7000])


def inputs(job):
    g, k, i = job
    if g == "beijing":
        return _air(k, i)
    if g == "steel":
        x, y, month, horizon = _steel(k)
        a = np.flatnonzero(month < 5 + i)[:-horizon]
        b = np.flatnonzero(month == 5 + i)[:-horizon]
        c = np.flatnonzero(month == 6 + i)[:-horizon]
        return x, y, (a, b, c, np.flatnonzero(month == 7 + i))
    if g == "earlier":
        task = _task(k)
        # Four four-week test blocks ending before the old evaluation starts.
        week = 7 * 144
        end = task.splits[0].test[0] - (3 - i) * 4 * week
        a, b, c, t = np.split(np.arange(end), end - np.array([12, 8, 4]) * week)
        return task.x, task.y, (a[:-6], b[:-6], c[:-6], t)
    if g == "shift":
        return _shift(k, i)
    return prior.inputs(job)


def trial(job):
    x, y, (a, b, c, t) = inputs(job)
    assert min(map(len, (a, b, c, t))) >= 64
    assert len(np.unique(np.r_[a, b, c, t])) == sum(map(len, (a, b, c, t)))
    row = {**dict(zip(KEY, job, strict=True)), "test": len(t)}
    args = {"validation": (x[b], y[b]), "calibration": (x[c], y[c])}
    fits = {}
    for name in np.random.default_rng(job[2] + 917).permutation(["before", "auto"]):
        fit = lgb.fit_experts if name == "auto" else prior.previous_fit
        begin = process_time()
        fits[name] = fit(x[a], y[a], **args)
        row[name + "_cpu"] = process_time() - begin

    before, auto = fits["before"], fits["auto"]
    row["base_path"] = auto.selection["path"]
    row["base_reason"] = auto.selection["reason"]
    row["decision"] = auto.selection["agreement"]
    row.update(auto.selection["agreement_checks"])
    accepted = row["decision"] == "accepted"
    row["leaves"] = leaf_count(auto)
    row["gates"] = len(auto.gates)
    assert (
        len(auto.gates) == len(before.gates) + accepted == auto.evolution[-1]["count"]
    )
    assert sum(h["retained"] for h in auto.history) == len(auto.gates)
    assert before.selection.items() <= auto.selection.items()

    # Replay on the predecessor's frozen errors. Controls share both forests.
    p, q = (
        _learn(x[i], y[i] - before.predict(x[i])).predict(x[t], num_threads=1)
        for i in (b, c)
    )
    change = np.median([p, q, np.zeros_like(p)], axis=0)
    row["coverage"] = np.mean(change != 0)
    base, parts = before.contributions(x[t]), auto.contributions(x[t])
    np.testing.assert_allclose(parts[:, : base.shape[1]], base, rtol=1e-9, atol=1e-9)
    if accepted:
        np.testing.assert_allclose(parts[:, -1], change, rtol=1e-9, atol=1e-9)
        np.testing.assert_array_equal(auto.gate_weights(x[t])[:, -1], change != 0)
    with TemporaryDirectory() as root:
        path = Path(root) / "auto.json"
        auto.save_model(path)
        restored = lgb.ExpertRegressor.load_model(path)
        assert restored.selection == auto.selection and restored.history == auto.history
        assert restored.evolution == auto.evolution
        np.testing.assert_allclose(
            restored.contributions(x[t]), parts, rtol=1e-9, atol=1e-9
        )

    old = base.sum(1)
    for name, prediction in [
        ("before", old),
        ("always", old + change),
        ("average", old + (p + q) / 2 if accepted else old),
        ("latest", old + q if accepted else old),
        ("auto", parts.sum(1)),
    ]:
        loss = (prediction - y[t]) ** 2
        n = (len(loss) + 99) // 100
        row[name] = np.sqrt(loss.mean())
        row[name + "_tail"] = np.sqrt(np.partition(loss, -n)[-n:].mean())
    return row


def summarize(root):
    d = read(root / "folds.csv")
    validate(d, jobs)
    check(d.leaves.between(0, 4096).all(), "Leaf budget exceeded")
    active = d.decision.eq("accepted")
    check(
        np.allclose(d.auto, np.where(active, d.always, d.before), atol=1e-9, rtol=1e-9),
        "Incorrect veto",
    )
    check(
        (~active | (d.validation.eq("accepted") & d.calibration.eq("accepted"))).all(),
        "Invalid acceptance",
    )
    rows = []
    for (group, task), v in d.groupby(["group", "task"], sort=False):
        ratio = v.auto / v.before - 1
        row = {
            "group": group,
            "task": task,
            "folds": len(v),
            "test": v.test.sum(),
            "selected": v.decision.eq("accepted").sum(),
            "win": (ratio < -1e-9).sum(),
            "loss": (ratio > 1e-9).sum(),
            "worst": 100 * ratio.max(),
            "cpu_ratio": v.auto_cpu.sum() / v.before_cpu.sum(),
        }
        for k in ARMS:
            row[k] = pooled(v, k)
            row[k + "_pct"] = 100 * (row[k] / row["before"] - 1)
            n = (v.test + 99) // 100
            row[k + "_tail"] = np.sqrt(np.average(v[k + "_tail"] ** 2, weights=n))
        if group == "shift":
            row["lo"], row["hi"] = interval(v, "auto", "before")
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(root / "summary.csv", index=False, float_format="%.12g")
    print(
        summary[
            [
                "group",
                "task",
                "selected",
                "win",
                "loss",
                "auto_pct",
                "always_pct",
                "average_pct",
                "latest_pct",
                "worst",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if args.download:
        for name in SOURCES:
            archive(name, download=True, sources=SOURCES).close()
        prior.source("sw-791.zip", download=True)
        for name in ("power", "turbine", "bike"):
            prior.archive(name, download=True).close()
    if not args.report_only:
        args.directory.mkdir(exist_ok=True, parents=True)
        with ProcessPoolExecutor(args.workers) as pool:
            rows = []
            for row in pool.map(trial, jobs()):
                rows.append(row)
                if len(rows) % 20 == 0:
                    print(len(rows), flush=True)
        pd.DataFrame(rows).to_csv(
            args.directory / "folds.csv", index=False, float_format="%.16g"
        )
    summarize(args.directory)
