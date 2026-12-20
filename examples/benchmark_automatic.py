"""Compare the data-only API with the two stages that preceded it."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import process_time

import lightgbm_moe as lgb
import numpy as np
import pandas as pd
from benchmark_blend_selection import (
    KEY,
    SOURCES,
    WINDOWS,
    archive,
    compressor,
    data,
    leaf_count,
    parts,
)
from benchmark_boundary_noise import original_rules, synthetic
from lightgbm_moe.residual import _fit_experts
from previous_automatic import previous_fit
from report_expert_value import check, interval, pooled, read, validate
from switching_tasks import source


def jobs():
    return [
        *(
            (group, k, i)
            for group in ("night", "day", "evening")
            for k in WINDOWS
            for i in range(9)
        ),
        *(
            ("external", k, i)
            for k, n in (("NOx", 3), ("portuguese", 5))
            for i in range(n)
        ),
        *(
            ("hybrid", k, i)
            for k in ("trees", "weak", "strong")
            for i in range(41000, 41020)
        ),
        *(
            ("noise", k, 42000 + j * 100 + i)
            for j, k in enumerate(("clean", "jitter", "medium"))
            for i in range(20)
        ),
    ]


def sample(job):
    group, k, i = job
    if group in ("night", "day", "evening"):
        start = {"night": 0, "day": 8, "evening": 16}[group]
        offset = (48000 if group == "night" else 15000) + 3000 * (i // 3)
        x, y, splits = compressor(start, offset)
        return (x[:, :-1] if k == "pressure" else x), y, parts(splits[i % 3])
    if group == "noise":
        return synthetic(k, i)[:3]
    return data(job)


@original_rules()
def trial(job):
    x, y, (a, b, c, t) = sample(job)
    assert len(np.unique(np.r_[a, b, c, t])) == len(a) + len(b) + len(c) + len(t)
    row = {**dict(zip(KEY, job, strict=True)), "test": len(t)}
    fits = {}
    for name in np.random.default_rng(job[-1] + 917).permutation(
        ["previous", "width", "auto"]
    ):
        fit = previous_fit if name == "auto" else _fit_experts
        # Replay the four-argument call at 6d359bb8.
        extra = {"boundary_noise": True} if name == "width" else {}
        train, target = x[a], y[a]
        selection = {"validation": (x[b], y[b]), "calibration": (x[c], y[c])}
        start = process_time()
        model = fit(train, target, **selection, **extra)
        row[name + "_cpu"] = process_time() - start
        fits[name] = model
        row[name + "_leaves"] = leaf_count(model)
        row[name + "_gates"] = len(model.gates)
        loss = (model.predict(x[t]) - y[t]) ** 2
        n = (len(t) + 99) // 100
        row[name] = np.sqrt(loss.mean())
        row[name + "_tail"] = np.sqrt(np.partition(loss, -n)[-n:].mean())
    model = fits["auto"]
    extra_gate = bool(model.history and "residual_fit" in model.history[-1])
    row["added"] = extra_gate
    row["smooth"] = any(h["retained"] and "boundary_noise" in h for h in model.history)
    base = fits["width"]
    assert model.history[: len(base.history)] == base.history
    parts_before = base.contributions(x[t])
    contributions = model.contributions(x[t])
    assert contributions.shape[1] == parts_before.shape[1] + int(extra_gate)
    np.testing.assert_allclose(
        contributions[:, : parts_before.shape[1]], parts_before, atol=1e-9, rtol=1e-9
    )
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "auto.json"
        model.save_model(path)
        loaded = lgb.ExpertRegressor.load_model(path)
        assert model.history == loaded.history
        np.testing.assert_allclose(
            contributions, loaded.contributions(x[t]), atol=1e-9, rtol=1e-9
        )
    return row


def summarize(out):
    d = read(out / "folds.csv")
    validate(d, jobs)
    for key in ("previous", "width", "auto"):
        check(
            d[key + "_leaves"].between(0, 4096).all()
            and d[key + "_gates"].between(0, 4).all(),
            "Budget exceeded",
        )
        check(
            d[key + "_cpu"].gt(0).all() and d[key + "_tail"].ge(d[key]).all(),
            "Invalid metrics",
        )
    check(
        (d.auto_gates == d.width_gates + d.added.astype(int)).all(),
        "Unexpected gate count",
    )
    np.testing.assert_allclose(d.auto[~d.added], d.width[~d.added], rtol=1e-10)
    summary = []
    for (group, task), sub in d.groupby(["group", "task"], sort=False):
        row = {
            "group": group,
            "task": task,
            "folds": len(sub),
            "test": sub.test.sum(),
            "added": sub.added.sum(),
            "smooth": sub.smooth.sum(),
        }
        for key in ("previous", "width", "auto"):
            row[key] = pooled(sub, key)
            row[key + "_tail"] = pooled(
                sub.assign(test=(sub.test + 99) // 100), key + "_tail"
            )
        for baseline in ("previous", "width"):
            row["vs_" + baseline] = 100 * (row["auto"] / row[baseline] - 1)
            row["worst_vs_" + baseline] = 100 * ((sub.auto / sub[baseline]).max() - 1)
            if group in ("noise", "hybrid"):
                row[baseline + "_lo"], row[baseline + "_hi"] = interval(
                    sub, "auto", baseline
                )
        summary.append(row)
    table = pd.DataFrame(summary)
    table.to_csv(out / "summary.csv", index=False, float_format="%.12g")
    print(
        table[
            [
                "group",
                "task",
                "added",
                "smooth",
                "vs_previous",
                "vs_width",
                "worst_vs_previous",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )
    print(
        "CPU seconds",
        d[["previous_cpu", "width_cpu", "auto_cpu"]].sum().round(3).to_dict(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if args.download:
        for name in ("air", "grade"):
            archive(name, download=True, sources=SOURCES).close()
        source("sw-791.zip", download=True)
    out = args.directory
    if not args.report_only:
        out.mkdir(parents=True, exist_ok=True)
        rows = []
        with ProcessPoolExecutor(args.workers) as pool:
            for i, row in enumerate(pool.map(trial, jobs()), 1):
                rows.append(row)
                if i % 20 == 0:
                    print(i, len(jobs()), flush=True)
        pd.DataFrame(rows).to_csv(out / "folds.csv", index=False, float_format="%.16g")
    summarize(out)
