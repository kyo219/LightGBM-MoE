"""Disjoint-period follow-up. See mean_specialization/replication-plan.ja.md."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import benchmark_field as field
import benchmark_specialization as bench
import lightgbm
import numpy as np
import pandas as pd
import specialization_tasks as tasks
from lightgbm_moe import _growing_train as train
from lightgbm_moe import growing
from lightgbm_moe._growing_memory import design, prepare


def intervals(data):
    # Include measurements that were only used to construct the lag columns.
    return data.origin - data.cuts[2] - 3, data.origin + len(data.y) - data.cuts[2]


def blocks(name):
    original = [intervals(d) for d in tasks.load(name)]
    fresh = list(tasks.load(name, replication=True))
    n = 150 if name == "beijing" else 600
    if len(fresh) != 3:
        raise ValueError("Expected three periods")
    tests = []
    for data in fresh:
        a, b = intervals(data)
        if b - data.origin != n or any(
            a < end and start < b for start, end in original
        ):
            raise ValueError("Wrong length or overlap with the earlier study")
        if any(abs(d - data.origin) < n for d in tests):
            raise ValueError("Overlapping tests")
        tests.append(data.origin)
    return fresh


def diagnostic_jobs():
    """Revisit the initial and non-overlapping periods with identical inputs."""
    jobs = [
        ("initial", d)
        for name in (*tasks.FRESH, *field.tasks.LENGTH)
        for d in tasks.load(name)
    ]
    jobs.extend(("repeat", d) for name in tasks.FRESH for d in blocks(name))
    return jobs


def fixed_results(folder):
    """Frozen v5.1 forecasts from the two existing studies."""
    main = (
        pd.read_csv(folder / "offset.csv")
        .query("method=='delta_fixed'")
        .assign(group="initial")
    )
    repeat = (
        pd.read_csv(folder / "replication_v51.csv")
        .query("method=='fixed'")
        .assign(group="repeat")
    )
    return pd.concat([main, repeat])


def trial(data):
    if not hasattr(train, "_offset_column"):
        # Run exactly the same pre-observation protocol and official baselines.
        scores = bench.trial((data, True))
        assert scores[0]["method"] == "v4"
        scores[0]["method"] = "v5"
        return scores
    x, y = field.inputs(data, True, False)
    a, v, c = data.cuts
    validation, calibration = (x[a:v], y[a:v]), (x[v:c], y[v:c])
    model = growing.fit(x[:a], y[:a], validation=validation, calibration=calibration)
    z, _, valid, cal = prepare(x[:a], y[:a], validation, calibration, model._lag)
    col = model.history[0].get("offset_column")
    labels = y[:c] if col is None else y[:c] - x[:c, col]
    tree = train._root(z, labels[:a], valid[0], labels[a:v])
    rounds = model.history[0]["trees"]
    if tree.lengths() != [rounds]:
        raise ValueError("Different root budgets")
    pre = train._level(tree, col)
    ar = train._innovations(pre, valid, cal, [])
    law = train.response(replace(pre, innovation=ar), z, y[:a], valid, cal, history=[])
    fitted, _ = train._finalize(
        tree, np.vstack([z, valid[0], cal[0]]), labels, train_size=a, length=rounds
    )
    single = replace(train._level(fitted, col), innovation=ar, response=law)
    test = design(x[c:], model._lag, y=y[c:])
    actual = y[c:]
    rows = []

    def add(method, m, dist):
        rows.append(
            dict(
                task=data.name,
                fold=data.number,
                start=data.origin,
                sha256=data.fingerprint(),
                method=method,
                experts=m.size,
                offset=col is not None,
                **field.score(actual, dist.mean, -dist.logpdf(actual)),
            )
        )

    add("v51", model._model, model.filter().predict_then_observe(x[c:], actual))
    for name, m in [("root", single), ("fixed", model._model)]:
        means, scales, prior, _ = field.frozen(m, test, actual)
        add(name, m, growing._distribution(means, prior, scales))
    return rows


def summarize(folder):
    rows = pd.concat(
        [
            pd.read_csv(folder / f"replication_{version}.csv")
            for version in ("v5", "v51")
        ]
    )
    methods = ["previous", "lightgbm", "lgbm_change", "v5", "v51", "root", "fixed"]
    expected = pd.MultiIndex.from_product([tasks.FRESH, range(3), methods])
    actual = rows.set_index(["task", "fold", "method"]).index
    if (
        not actual.is_unique
        or len(actual) != len(expected)
        or not expected.isin(actual).all()
    ):
        raise ValueError("Incorrect set of forecasts")
    if (
        (rows.groupby(["task", "fold"])[["sha256", "start", "n"]].nunique() != 1)
        .any()
        .any()
    ):
        raise ValueError("Unpaired observations")
    g = rows.groupby(["task", "method"])[["n", "sse", "sae", "nll_sum"]].sum()
    result = g.assign(rmse=np.sqrt(g.sse / g.n), mae=g.sae / g.n, nll=g.nll_sum / g.n)[
        ["n", "rmse", "mae", "nll"]
    ]
    result.to_csv(folder / "replication.csv")
    print(result.rmse.unstack()[methods].round(5).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if args.summarize:
        summarize(args.folder)
    else:
        if not hasattr(train, "response") or lightgbm.__version__ != "4.6.0":
            raise ValueError("Use v5 or v5.1 and lightgbm==4.6.0")
        version = "v51" if hasattr(train, "_offset_column") else "v5"
        jobs = [d for name in tasks.FRESH for d in blocks(name)]
        with ProcessPoolExecutor(args.workers) as pool:
            rows = []
            for scores in pool.map(trial, jobs):
                print(scores[0]["task"], scores[0]["fold"], flush=True)
                rows.extend(scores)
        pd.DataFrame(rows).to_csv(
            args.folder / f"replication_{version}.csv", index=False
        )
