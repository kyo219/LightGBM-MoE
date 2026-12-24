"""Compare the growth winner with both final ensembles on untouched splits."""

import argparse
import io
import zipfile
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from time import process_time
from unittest.mock import patch

import benchmark_continuation as previous
import numpy as np
import pandas as pd
from audit_discovery_order import copy_gate
from benchmark_expert_value import KEY, NEW, SYNTHETIC, WINDOWS
from benchmark_joint_routing import BOUNDARIES
from benchmark_lookahead import parts
from benchmark_refinement import archive
from benchmark_replacement import compressor, leaf_count
from benchmark_tasks import grouped
from lightgbm_moe import residual as m

SOURCES = {
    "auto": (
        "10/automobile",
        "0360d2379d2d505540f0c43bfe0ada96244ad2662faf9dada1629824948294ec",
    ),
    "rent": (
        "183/communities+and+crime",
        "f0dcda420cdecc4dcf58939f6e6e637969d14ac8f95da1abde495088714c5038",
    ),
    "naval": (
        "316/condition+based+maintenance+of+naval+propulsion+plants",
        "91a3815da80b5ab7e2d5b82ac82f1c2cbf89182c7a65bcdf240db1e014423cb9",
    ),
    "grade": (
        "320/student+performance",
        "82ae9d66437b9808df42e8c89d2bb179c46e9cfbcf06f38abc1d20b3b747e177",
    ),
    "air": (
        "360/air+quality",
        "d4a64013fb385288a8a48d9d193ca7079b2e1bbddf6f8d458feb8c08ab2b8a2a",
    ),
}


def jobs():
    return [
        *(("external", k, i) for k in ("auto", "rent", "grade") for i in range(5)),
        *(("external", k, i) for k in ("CO", "NO2") for i in range(3)),
        *(("simulation", "naval", i) for i in range(5)),
        *(("window", k, i) for k in WINDOWS for i in range(6)),
        *(("mixed", "varying", i) for i in range(33000, 33050)),
        *(("pair", "opposed", i) for i in range(33100, 33150)),
        *(("transfer", "correlated", i) for i in range(33200, 33250)),
        *(
            ("hybrid", k, i)
            for k in ("weak", "strong", "trees")
            for i in range(33300, 33330)
        ),
        *(("series", k, i) for k in (*SYNTHETIC, *NEW) for i in range(34000, 34010)),
        *(("boundary", k, i) for k in BOUNDARIES for i in range(35000, 35020)),
    ]


@lru_cache(maxsize=6)
def external(task):
    air = task in ("CO", "NO2", "NOx")
    if task == "portuguese":
        task, subject = "grade", "student-por.csv"
    else:
        subject = "student-mat.csv"
    with archive("air" if air else task, sources=SOURCES) as f:
        if air:
            df = pd.read_csv(f.open("AirQualityUCI.csv"), sep=";", decimal=",")
            target = task + "(GT)"
            sensors = [
                "PT08.S1(CO)",
                "PT08.S2(NMHC)",
                "PT08.S3(NOx)",
                "PT08.S4(NO2)",
                "PT08.S5(O3)",
                "T",
                "RH",
                "AH",
            ]
            df = df[["Date", *sensors, target]].replace(-200, np.nan).dropna()
            days = pd.to_datetime(df.Date, format="%d/%m/%Y")
            assert days.is_monotonic_increasing
            blocks = [
                np.flatnonzero(days.isin(group))
                for group in np.array_split(days.unique(), 8)
            ]
            return (
                df[sensors].to_numpy(),
                df[target].to_numpy(),
                [
                    (np.concatenate(blocks[: j - 2]), *blocks[j - 2 : j + 1])
                    for j in range(5, 8)
                ],
            )
        if task == "auto":
            cols = [9, 10, 11, 12, 13, 16, 20, 21, 22, 23, 24, 25]
            df = pd.read_csv(
                f.open("automobile/imports-85.data"), header=None, na_values="?"
            ).dropna(subset=cols)
            values, groups = df[cols].to_numpy(dtype=float), df[[2]].to_numpy(dtype=str)
        elif task == "grade":
            with zipfile.ZipFile(io.BytesIO(f.read("student.zip"))) as inner:
                df = pd.read_csv(inner.open(subject), sep=";")
            # Already observed term grades and schoolwork, no end-of-year absences.
            values = df[
                ["traveltime", "studytime", "failures", "G1", "G2", "G3"]
            ].to_numpy(dtype=float)
            groups = values[:, :-1]
        elif task == "naval":
            raw = np.loadtxt(f.open("UCI CBM Dataset/data.txt"))
            # Hold out pairs of simulated decay coefficients. Neither is an input.
            values, groups = raw[:, :17], raw[:, 16:]
        else:
            assert task == "rent"
            df = pd.read_csv(f.open("communities.data"), header=None, na_values="?")
            # Predict RentMedian from local housing stock and income, grouped by state.
            values, groups = (
                df[[5, 6, 17, *range(69, 84), 88]].to_numpy(dtype=float),
                df[[0]].to_numpy(),
            )
        d = grouped(values, groups)
        return d.x, d.y, [parts(s) for s in d.splits]


def data(job):
    group, k, i = job
    if group in ("external", "simulation"):
        x, y, splits = external(k)
        return x, y, splits[i]
    if group == "window":
        x, y, splits = compressor(0, 36000 + 3000 * (i // 3))
        return (x[:, :-1] if k == "pressure" else x), y, parts(splits[i % 3])
    if group == "hybrid":
        # Hold the common, piecewise-constant signal and noise fixed across strengths.
        rng = np.random.default_rng(i)
        x = rng.normal(size=(6000, 10))
        common = (
            3 * (x[:, 6] > 0)
            - 5.0 * (x[:, 7] > 0.4)
            + 4.0 * ((x[:, 8] < 0) & (x[:, 9] > 0))
        )
        local = (x[:, 0] > 0.8) * (x[:, 2] + x[:, 3]) + (x[:, 1] > 0.8) * (
            x[:, 4] - x[:, 5]
        )
        y = (
            common
            + {"weak": 1.0, "strong": 4.0, "trees": 0.0}[k] * local
            + rng.normal(scale=0.5, size=len(x))
        )
        return x, y, np.split(np.arange(len(x)), [4000, 4500, 5000])
    return previous.data(job)


def trial(job):
    x, y, (a, b, c, t) = data(job)
    assert len(np.unique(np.r_[a, b, c, t])) == len(a) + len(b) + len(c) + len(t)
    row = {**dict(zip(KEY, job, strict=True)), "test": len(t)}
    v = np.r_[b, c]

    def fit(**kwargs):
        return m._fit_experts(
            x[a], y[a], validation=(x[b], y[b]), calibration=(x[c], y[c]), **kwargs
        )

    modes = {
        "growth": {"lookahead": True},
        "blend": {"lookahead": "blend"},
        "shared": {"local": False},
    }
    fits = {}
    alternative = m._alternative
    openings = []

    def record(steps):
        runner = alternative(steps)
        if runner is not None:
            openings.append(copy_gate(runner.gate))
        return runner

    with patch.object(m, "_alternative", record):
        for name in np.random.default_rng(job[2] + 283).permutation(list(modes)):
            start = process_time()
            fits[name] = fit(**modes[name])
            row[name + "_cpu"] = process_time() - start
    info = previous.trace(fits["blend"])
    old = previous.trace(fits["growth"])
    assert bool(old) == bool(info) == bool(openings)
    row["compared"] = bool(info)
    row["growth_selected"] = old.get("switched", False)
    row["blend_selected"] = info.get("switched", False)
    other = fits["growth"]
    if info:
        meta = info["blend"]
        assert meta["growth_switched"] == old["switched"]
        # Independently fit the competing path by fixing its first proposal.
        if old["switched"]:
            other = fit(lookahead=False)
        else:
            propose = m._propose

            def force(*args, stage):
                if stage == 0:
                    return [openings[0]]
                return propose(*args, stage=stage)

            with patch.object(m, "_propose", force):
                other = fit(lookahead=False)
        for challenger, model in [
            (old["switched"], fits["growth"]),
            (not old["switched"], other),
        ]:
            key = "alternative" if challenger else "greedy"
            np.testing.assert_allclose(
                info["continuation"][key]["rmse"],
                [step["growth_rmse"] for step in model.history],
                rtol=1e-9,
            )
        # Recompute all scores from independently fitted predictions.
        errors = [model.predict(x[v]) - y[v] for model in (fits["growth"], other)]
        for key, e in zip(("incumbent", "challenger"), errors, strict=True):
            for metric, score in [
                ("rmse", np.sqrt(np.mean(e**2))),
                ("calibration_rmse", np.sqrt(np.mean(e[len(b) :] ** 2))),
                ("calibration_mae", np.mean(abs(e[len(b) :]))),
            ]:
                np.testing.assert_allclose(
                    score, meta[key][metric], rtol=1e-8, atol=1e-10
                )
                row[key + "_" + metric] = score
        diff = np.abs(errors[0]) - np.abs(errors[1])
        row["mae_gain"] = diff.mean()
        row["mae_se"] = diff.std(ddof=1) / np.sqrt(len(v))
        row["replaced"] = meta["replaced"]
        row["pooled_replaced"] = row["challenger_rmse"] < row["incumbent_rmse"]
    else:
        row["replaced"] = row["pooled_replaced"] = False
    fits["other"] = other
    fits["pooled"] = other if row["pooled_replaced"] else fits["growth"]
    expected = other if row["replaced"] else fits["growth"]
    np.testing.assert_allclose(
        expected.predict(x[t]), fits["blend"].predict(x[t]), rtol=1e-9, atol=1e-9
    )
    for name, model in fits.items():
        pred = model.predict(x[t])
        loss = (pred - y[t]) ** 2
        n = (len(t) + 99) // 100
        row[name] = np.sqrt(loss.mean())
        row[name + "_tail"] = np.sqrt(np.partition(loss, -n)[-n:].mean())
        row[name + "_gates"] = len(model.gates)
        row[name + "_leaves"] = leaf_count(model)
        assert row[name + "_leaves"] <= 4096
    with TemporaryDirectory() as tmp:
        dest = Path(tmp) / "model.json"
        model = fits["blend"]
        model.save_model(dest)
        restored = m.ExpertRegressor.load_model(dest)
        assert restored.history == model.history
        np.testing.assert_allclose(
            restored.contributions(x[t]),
            model.contributions(x[t]),
            rtol=1e-9,
            atol=1e-9,
        )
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
    results = []
    tasks = jobs()
    with ProcessPoolExecutor(args.workers) as pool:
        for i, row in enumerate(pool.map(trial, tasks), 1):
            results.append(row)
            if i % 25 == 0:
                print(i, "/", len(tasks), flush=True)
    pd.DataFrame(results).to_csv(
        args.directory / "folds.csv", index=False, float_format="%.16g"
    )
