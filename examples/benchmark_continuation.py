"""Compare adaptive continuation with a fixed decision and an unpruned search."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from time import process_time
from unittest.mock import patch

import benchmark_lookahead as previous
import numpy as np
import pandas as pd
from benchmark_expert_value import NEW, SYNTHETIC, WINDOWS
from benchmark_joint_routing import BOUNDARIES
from benchmark_refinement import archive
from benchmark_replacement import compressor, leaf_count
from benchmark_tasks import grouped
from lightgbm_moe import residual as m

SOURCES = {
    "machines": (
        "29/computer+hardware",
        "5043f19d06e6dbfd4b9640596c92eb26d6fdecabeefab98437fb07a27d748b70",
    ),
    "fires": (
        "162/forest+fires",
        "abd40d6142b5e30fea73ff7292f91dcdd8b64bf3b3f36e20f96c37f5d14f06fb",
    ),
    "garments": (
        "597/productivity+prediction+of+garment+employees",
        "446026846b37d73800d1fd01b852ceaf95f086f15a626802d784154f63885bc2",
    ),
}
CASES = [
    ("transfer", "correlated", 26511),
    ("pair", "opposed", 26029),
    ("boundary", "opposing", 28002),
]


def jobs():
    return [
        *(
            ("external", k, i)
            for k in SOURCES
            for i in range(3 if k == "garments" else 5)
        ),
        *(("window", k, i) for k in WINDOWS for i in range(9)),
        *(
            ("pair", k, i)
            for k in ("opposed", "balanced", "unequal")
            for i in range(29000, 29100 if k == "opposed" else 29030)
        ),
        *(
            ("transfer", k, i)
            for k in ("correlated", "rotated")
            for i in range(29500, 29600 if k == "correlated" else 29530)
        ),
        *(("mixed", "varying", i) for i in range(30000, 30080)),
        *(("series", k, i) for k in (*SYNTHETIC, *NEW) for i in range(31000, 31015)),
        *(("boundary", k, i) for k in BOUNDARIES for i in range(32000, 32020)),
    ]


@lru_cache(maxsize=3)
def external(task):
    with archive(task, sources=SOURCES) as f:
        if task == "machines":
            a = pd.read_csv(f.open("machine.data"), header=None)
            # Exclude model IDs and the published estimate of the target.
            d = grouped(
                a.iloc[:, 2:9].to_numpy(dtype=float), a[[0]].to_numpy(dtype=str)
            )
        elif task == "fires":
            a = pd.read_csv(f.open("forestfires.csv"))
            features = pd.get_dummies(a.drop(columns=["area"]), dtype=float)
            d = grouped(
                np.column_stack([features, np.log1p(a.area)]), a[["X", "Y"]].to_numpy()
            )
        else:
            a = pd.read_csv(f.open("garments_worker_productivity.csv"))
            dates = pd.to_datetime(a.date, format="%m/%d/%Y")
            # Use scheduled inputs. Omit quantities reported after production.
            features = a[
                ["team", "targeted_productivity", "smv", "no_of_workers"]
            ].copy()
            features["finishing"] = a.department.str.strip().eq("finishing")
            features["weekday"] = dates.dt.dayofweek
            blocks = [
                np.flatnonzero(dates.isin(days))
                for days in np.array_split(np.sort(dates.unique()), 8)
            ]
            return (
                features.to_numpy(dtype=float),
                a.actual_productivity.to_numpy(),
                [
                    (np.concatenate(blocks[: i - 2]), *blocks[i - 2 : i + 1])
                    for i in range(5, 8)
                ],
            )
    return d.x, d.y, [previous.parts(s) for s in d.splits]


def data(job):
    group, k, i = job
    if group == "external":
        x, y, splits = external(k)
        return x, y, splits[i]
    if group == "window":
        x, y, splits = compressor(0, 27000 + 3000 * (i // 3))
        return x[:, :-1] if k == "pressure" else x, y, previous.parts(splits[i % 3])
    if group == "mixed":
        rng = np.random.default_rng(i)
        rho, theta, strength = rng.uniform([0, -1, 0.5], [0.9, 0, 1.5])
        x = rng.normal(size=(6000, 8))
        x[:, 1] = rho * x[:, 0] + np.sqrt(1 - rho**2) * x[:, 1]
        u = x[:, 2] + x[:, 3]
        v = theta * u + np.sqrt(1 - theta**2) * (x[:, 4] - x[:, 5])
        y = (
            x[:, 6]
            + 4 * (u * (x[:, 0] > 0.8) + strength * v * (x[:, 1] > 0.8))
            + rng.normal(scale=0.5, size=len(x))
        )
        return x, y, np.split(np.arange(len(x)), [4000, 4500, 5000])
    return previous.data(job)


def trace(model):
    return model.history[0].get("lookahead", {}) if model.history else {}


def trial(job):
    sample = data(job)
    x, y, (a, b, c, t) = sample

    def fit():
        start = process_time()
        model = m._fit_experts(
            x[a], y[a], validation=(x[b], y[b]), calibration=(x[c], y[c])
        )
        return model, process_time() - start

    def unpruned():
        with patch.object(m, "_continue_both", lambda *args: True):
            return fit()

    # Rotate timed calls and keep the three independent fits separate.
    methods = [lambda: previous.reference(job, sample), fit, unpruned]
    order = np.random.default_rng(job[2] + 103).permutation(3)
    results = {i: methods[i]() for i in order}
    row, base, other = results[0]
    row["other"] = np.sqrt(np.mean((other.predict(x[t]) - y[t]) ** 2))
    for name, (model, cpu) in [("adaptive", results[1]), ("unpruned", results[2])]:
        info = trace(model)
        extra = info.get("continuation")
        chosen = info.get("switched", False)
        initial = extra["initial_switch"] if extra else chosen
        assert bool(info) == row["compared"] and initial == row["switched"]
        reference = other if chosen else base
        np.testing.assert_allclose(
            model.predict(x[t]), reference.predict(x[t]), rtol=1e-9, atol=1e-9
        )
        loss = (model.predict(x[t]) - y[t]) ** 2
        n = (len(t) + 99) // 100
        row[name] = np.sqrt(loss.mean())
        row[name + "_tail"] = np.sqrt(np.partition(loss, -n)[-n:].mean())
        row[name + "_cpu"] = cpu
        row[name + "_leaves"] = leaf_count(model)
        assert row[name + "_leaves"] <= 4096
        row[name + "_continued"] = bool(extra)
        row[name + "_selected"] = chosen
        if job[0] == "pair":
            row[name + "_iou"] = previous.pair_quality(x[t], model)
        if extra:
            for key, path in [("greedy", base), ("alternative", other)]:
                np.testing.assert_allclose(
                    extra[key]["rmse"],
                    [s["growth_rmse"] for s in path.history],
                    rtol=1e-9,
                )
    adaptive = results[1][0]
    with TemporaryDirectory() as tmp:
        dest = Path(tmp) / "fit.json"
        adaptive.save_model(dest)
        loaded = m.ExpertRegressor.load_model(dest)
        assert loaded.history == adaptive.history
        np.testing.assert_allclose(
            loaded.contributions(x[t]),
            adaptive.contributions(x[t]),
            atol=1e-9,
            rtol=1e-9,
        )
    for name, model in [("first", base), ("second", other)]:
        if name == "second" and not row["compared"]:
            continue
        for j, step in enumerate(model.history, 1):
            row[f"{name}_{j}"] = step["growth_rmse"]
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.download:
        for name in SOURCES:
            archive(name, download=True, sources=SOURCES).close()
    args.directory.mkdir(exist_ok=True, parents=True)
    tasks = CASES + jobs()
    outcomes = []
    with ProcessPoolExecutor(args.workers) as pool:
        for i, row in enumerate(pool.map(trial, tasks), 1):
            outcomes.append(row)
            if i % 50 == 0:
                print(i, "/", len(tasks), flush=True)
    for name, group in [
        ("cases", outcomes[: len(CASES)]),
        ("folds", outcomes[len(CASES) :]),
    ]:
        pd.DataFrame(group).to_csv(
            args.directory / (name + ".csv"), index=False, float_format="%.14g"
        )
