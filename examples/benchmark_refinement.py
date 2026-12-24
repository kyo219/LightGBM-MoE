"""Run the same splits under two installed versions of lightgbm_moe."""

import argparse
import hashlib
import io
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import benchmark_tasks
import lightgbm_moe as lgb
import numpy as np
import pandas as pd
from benchmark_local_growth import reference
from benchmark_replacement import (
    SYNTHETIC,
    compressor,
    dataset,
    leaf_count,
    tuned_model,
)
from scipy.special import expit

PREVIOUS = Path(__file__).resolve().parents[1] / "bench_results/replacement"
SOURCES = {
    "mpg": (
        "9/auto+mpg",
        "5fc1507522b73b8050d3aa45df51eefe1b666ae5f428a5f1347b6483339f1003",
    ),
    "heat": (
        "242/energy+efficiency",
        "499441eee27929a4b00417f58fd8c63c9cc14b8a71520cd0dd27fcb626738351",
    ),
    "estate": (
        "477/real+estate+valuation+data+set",
        "aa437bdac3ca23200258a0a58d251c0af90651aeaf7c7a07aaa714f0f9f25e2c",
    ),
}
WINDOWS = ("next", "next_current")
NEW = ("band", "shifted", "smooth")


def archive(name, download=False, *, sources=SOURCES):
    slug, digest = sources[name]
    path = benchmark_tasks.CACHE / (slug.split("/")[0] + ".zip")
    if not path.exists() and download:
        with urllib.request.urlopen(
            f"https://archive.ics.uci.edu/static/public/{slug}.zip", timeout=90
        ) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() == digest:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
    if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(
            f"Missing or changed UCI archive for {name}. Check the source and --download option"
        )
    return zipfile.ZipFile(path)


@lru_cache(maxsize=3)
def grouped(name):
    with archive(name) as source:
        if name == "mpg":
            data = np.genfromtxt(source.open("auto-mpg.data"), usecols=range(8))
            data = data[np.isfinite(data).all(axis=1)]
            x, y = data[:, 1:], data[:, 0]
            key = x
        elif name == "heat":
            data = pd.read_excel(io.BytesIO(source.read("ENB2012_data.xlsx"))).dropna(
                how="all"
            )
            x, y = data.iloc[:, :8], data["Y1"]
            key = x.iloc[:, :5]
        else:
            data = pd.read_excel(
                io.BytesIO(source.read("Real estate valuation data set.xlsx"))
            )
            x, y = data.iloc[:, 1:7], data.iloc[:, 7]
            key = x.iloc[:, -2:]
    return benchmark_tasks.grouped(
        np.column_stack([x, y]).astype(float), np.asarray(key)
    )


def fresh(task, fold):
    if task in SOURCES:
        d = grouped(task)
        x, y, split = d.x, d.y, d.splits[fold]
    elif task in WINDOWS:
        x, y, splits = compressor(0, 6000)
        if task == "next":
            x = x[:, :-1]
        split = splits[fold]
    elif task in NEW:
        rng = np.random.default_rng(fold)
        x = rng.normal(size=(6000, 8))
        gate = {
            "band": np.abs(x[:, 0] - 0.4) < 0.3,
            "shifted": (x[:, 0] - 0.45) * (x[:, 1] + 0.7) < 0,
            "smooth": expit(2 * x[:, 0] - x[:, 1]),
        }[task]
        y = x[:, 2] + 3 * (2 * gate - 1) * x[:, 3] + rng.normal(scale=0.5, size=len(x))
        return x, y, np.split(np.arange(len(y)), [4000, 4500, 5000])
    else:
        return dataset(task, fold)
    (left, b), (right, c) = split.inner
    return x, y, (np.intersect1d(left, right), b, c, split.test)


def work():
    dev = pd.read_csv(PREVIOUS / "split.csv", keep_default_na=False)
    jobs = [("dev", r.task, r.fold) for r in dev.itertuples()]
    jobs.extend(("external", k, i) for k in SOURCES for i in range(5))
    jobs.extend(("window", k, i) for k in WINDOWS for i in range(3))
    for name, tasks in (("series", SYNTHETIC), ("new", NEW)):
        jobs.extend((name, k, i) for k in tasks for i in range(15000, 15020))
    return jobs


def trial(job):
    suite, task, fold, previous = job
    x, y, (a, b, c, t) = (dataset if suite == "dev" else fresh)(task, fold)
    indices = np.r_[a, b, c, t]
    assert len(indices) == np.unique(indices).size
    row = {
        "suite": suite,
        "task": task,
        "fold": fold,
        "train": len(a),
        "growth": len(b),
        "calibration": len(c),
        "test": len(t),
    }
    start = perf_counter()
    model = lgb.fit_experts(
        x[a], y[a], validation=(x[b], y[b]), calibration=(x[c], y[c])
    )
    row["fit_s"] = perf_counter() - start
    row["leaves"] = leaf_count(model)
    assert row["leaves"] <= 4096
    row["path"] = "|".join(g.kind for g in model.gates)
    with TemporaryDirectory() as temp:
        path = Path(temp) / "experts.json"
        model.save_model(path)
        row["bytes"] = path.stat().st_size
        loaded = lgb.ExpertRegressor.load_model(path)
    np.testing.assert_allclose(
        loaded.contributions(x[t]), model.contributions(x[t]), rtol=1e-9, atol=1e-9
    )

    def score(prediction):
        return np.sqrt(np.mean((prediction - y[t]) ** 2))

    row["rmse"] = score(model.predict(x[t]))
    if not previous and suite != "dev":
        valid = np.r_[b, c]
        row["reference"] = score(reference(x, y, a, valid, t)[0])
        for method in ("moe", "single"):
            tree, n, _, _ = tuned_model(x[a], y[a], x[valid], y[valid], method=method)
            row[method] = score(tree.predict(x[t], num_iteration=n, num_threads=1))
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--previous", action="store_true")
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    for task in SOURCES:
        archive(task, download=args.download).close()
    jobs = [(*item, args.previous) for item in work()]
    print(lgb.__version__, lgb.__file__, flush=True)
    with ProcessPoolExecutor(args.workers) as pool:
        rows = []
        for row in pool.map(trial, jobs):
            rows.append(row)
            if len(rows) % 50 == 0:
                print(len(rows), "/", len(jobs), flush=True)
    pd.DataFrame(rows).to_csv(args.out, index=False, float_format="%.12g")
