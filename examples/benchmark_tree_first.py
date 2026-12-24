"""Compare joint discovery with learning experts from shared tree residuals."""

import argparse
import zipfile
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from time import process_time

import benchmark_sparse as prior
import lightgbm_moe as lgb
import numpy as np
import pandas as pd
from benchmark_boundary_noise import synthetic
from benchmark_evolution import KEY, MULTI, leaf_count, overlap, parts
from benchmark_lookahead import data as transfer
from benchmark_tasks import archive
from lightgbm_moe import _sparse, _tree_first, residual
from report_expert_value import check, interval, pooled, read, validate
from switching_tasks import expanding, increments, source

SENSORS = ("Motor_current", "TP2", "Oil_temperature")
ARMS = ("prior", "cold", "trees", "residual", "backfit", "auto")


def jobs():
    return [
        *(("multi", k, i) for k in MULTI for i in range(57000, 57020)),
        *(("multi", "trees", i) for i in range(57000, 57010)),
        *(("hybrid", k, i) for k in ("strong", "weak") for i in range(58000, 58015)),
        *(("hybrid", "trees", i) for i in range(58000, 58010)),
        *(
            ("noise", k, 59000 + 100 * j + i)
            for j, k in enumerate(("clean", "jitter", "rotated"))
            for i in range(10)
        ),
        *(
            ("transfer", k, i)
            for k in ("rotated", "correlated")
            for i in range(60000, 60010)
        ),
        *(("control", k, i) for k in ("null", "paired") for i in range(61000, 61010)),
        *(j for j in prior.jobs() if j[0] in ("day", "evening", "archive")),
        *(("target", "TEY", i) for i in range(3)),
        *(("target", k, i) for k in SENSORS for i in range(9)),
    ]


@lru_cache(maxsize=1)
def daytime():
    with zipfile.ZipFile(source("sw-791.zip")) as z:
        frame = pd.read_csv(
            z.open("MetroPT3(AirCompressor).csv"),
            parse_dates=["timestamp"],
            usecols=["timestamp", "TP3", "DV_eletric", *SENSORS],
        )
    clock = frame.timestamp.dt
    day = frame.loc[clock.hour.between(8, 15) & clock.month.between(2, 8)]
    return day.groupby(day.timestamp.dt.month).head(9000)


def inputs(job):
    g, k, i = job
    if g == "noise":
        return synthetic(k, i)[:3]
    if g == "transfer":
        return transfer(job)
    if g != "target":
        return prior.inputs(job)
    if k == "TEY":
        # The first nine sensors exclude both emissions. Remove the new target.
        d = prior._task("turbine")
        return np.delete(d.x, 7, axis=1), d.x[:, 7], parts(d.splits[i])
    day = daytime()
    block = day.groupby(day.timestamp.dt.month).cumcount() // 3000
    data = day.loc[block == i // 3]
    breaks = ~data.timestamp.diff().dt.total_seconds().isin([9, 10]).to_numpy()
    ix, x, y, _, _ = increments(
        data[k].to_numpy(), data.TP3.to_numpy(), data.DV_eletric.to_numpy(), breaks
    )
    month = data.timestamp.dt.month.to_numpy()[ix]
    splits = expanding(np.searchsorted(month, np.arange(3, 10)))
    return x, y, parts(splits[i % 3])


def previous_fit(x, y, *, validation, calibration):
    """Reproduce the fit before the nonlinear residual expert."""
    return _tree_first._automatic(residual._prepare(x, y, validation, calibration))


def trial(job):
    x, y, (a, b, c, t) = inputs(job)
    assert min(map(len, (a, b, c, t))) > 0
    assert len(np.unique(np.r_[a, b, c, t])) == len(a) + len(b) + len(c) + len(t)
    row = {**dict(zip(KEY, job, strict=True)), "test": len(t)}
    train = x[a], y[a]
    args = {"validation": (x[b], y[b]), "calibration": (x[c], y[c])}

    def record(model, name):
        loss = (model.predict(x[t]) - y[t]) ** 2
        n = (len(t) + 99) // 100
        row[name] = np.sqrt(loss.mean())
        row[name + "_tail"] = np.sqrt(np.partition(loss, -n)[-n:].mean())
        row[name + "_gates"] = len(model.gates)
        if job[0] == "multi" and job[1] in MULTI:
            row[name + "_iou"] = overlap(model, x[t], job[1])

    fits = {}
    for name in np.random.default_rng(job[2] + 917).permutation(["prior", "auto"]):
        fit = previous_fit if name == "auto" else residual._iterative_fit
        begin = process_time()
        fits[name] = fit(*train, **args)
        row[name + "_cpu"] = process_time() - begin
        record(fits[name], name)
    # Replay each stage independently of public selection and timing.
    data = residual._prepare(*train, **args)
    forests = residual._shared_forests(*train, data.valid, data.labels)
    cold = residual._initial(data, forests, local=False)
    residual._residual_specialist(cold, *train, **args)
    _sparse._finish(cold, *train, **args)
    record(cold, "cold")
    pilot = _tree_first._start(data, forests)
    assert not pilot.gates and not pilot.coefficients.any()
    record(pilot, "trees")
    _tree_first._specialize(data, pilot)
    record(pilot, "residual")
    candidate = _tree_first._refit(data, pilot)
    record(candidate, "backfit")

    auto = fits["auto"]
    row.update(auto.selection)
    row["leaves"] = leaf_count(auto)
    assert (
        len(auto.gates)
        == sum(h["retained"] for h in auto.history)
        == auto.evolution[-1]["count"]
    )
    assert row["path"] in ("tree_first", "joint")
    chosen = candidate if row["path"] == "tree_first" else fits["prior"]
    assert chosen.evolution == auto.evolution
    with TemporaryDirectory() as root:
        path = Path(root) / "expert.json"
        auto.save_model(path)
        restored = lgb.ExpertRegressor.load_model(path)
        assert restored.selection == auto.selection
        assert restored.history == auto.history and restored.evolution == auto.evolution
        actual = auto.contributions(x[t])
        for model in (chosen, restored):
            np.testing.assert_allclose(
                model.contributions(x[t]), actual, rtol=1e-9, atol=1e-9
            )
    return row


def summarize(root):
    d = read(root / "folds.csv")
    validate(d, jobs)
    check(d.leaves.between(0, 4096).all(), "Leaf budget exceeded")
    chosen = d.path == "tree_first"
    check(
        np.allclose(d.auto, np.where(chosen, d.backfit, d.prior), rtol=1e-9),
        "Invalid selection",
    )
    check(
        (d.tree_first_count == d.backfit_gates).all()
        and (d.joint_count == d.prior_gates).all(),
        "Invalid counts",
    )
    for k in ARMS:
        check(d[k].gt(0).all() and d[k + "_tail"].ge(d[k]).all(), "Invalid scores")
    rows = []
    for (group, task), v in d.groupby(["group", "task"], sort=False):
        ratio = v.auto / v.prior - 1
        row = {
            "group": group,
            "task": task,
            "folds": len(v),
            "test": v.test.sum(),
            "selected": v.path.eq("tree_first").sum(),
            "win": (ratio < -1e-9).sum(),
            "loss": (ratio > 1e-9).sum(),
            "worst": 100 * ratio.max(),
            "cpu_ratio": v.auto_cpu.sum() / v.prior_cpu.sum(),
        }
        for k in ARMS:
            row[k] = pooled(v, k)
            row[k + "_gates"] = v[k + "_gates"].mean()
            n = (v.test + 99) // 100
            row[k + "_tail"] = np.sqrt(np.average(v[k + "_tail"] ** 2, weights=n))
            row[k + "_iou"] = v[k + "_iou"].mean()
        for key, k, old in [
            ("pct", "auto", "prior"),
            ("unguarded", "backfit", "prior"),
            ("retrain", "backfit", "residual"),
        ]:
            row[key] = 100 * (row[k] / row[old] - 1)
            if group in ("multi", "hybrid", "noise", "transfer", "control"):
                row[key + "_lo"], row[key + "_hi"] = interval(v, k, old)
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(root / "summary.csv", index=False, float_format="%.12g")
    print(
        summary[
            [
                "group",
                "task",
                "selected",
                "pct",
                "unguarded",
                "retrain",
                "win",
                "loss",
                "worst",
                "cpu_ratio",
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
        source("sw-791.zip", download=True)
        for name in ("power", "turbine", "bike"):
            archive(name, download=True).close()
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
