"""Test whether post-blend discovery works with no initial local regression."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import lightgbm_moe as lgb
import numpy as np
import pandas as pd
from benchmark_automatic import jobs as old_jobs
from benchmark_automatic import sample
from benchmark_evolution import KEY, MULTI, dataset, jobs, overlap
from confirm_automatic import confirmation
from lightgbm_moe.residual import _fit_experts, _residual_specialist
from previous_automatic import previous_fit
from report_expert_value import pooled, read, validate


def cold_jobs():
    return [job for job in jobs() if job[0] in ("multi", "day", "evening")]


def cold(job):
    x, y, (a, b, c, t) = dataset(job)
    args = {"validation": (x[b], y[b]), "calibration": (x[c], y[c])}
    # Exclude the whole joint path before learning blend weights. Its
    # intercept, global slopes and fitted gates cannot leak into this fit.
    model = _fit_experts(x[a], y[a], **args, local=False)
    assert not model.gates and "joint" not in model.weights
    before = model.predict(x[t])
    _residual_specialist(model, x[a], y[a], **args)
    row = {
        **dict(zip(KEY, job, strict=True)),
        "test": len(t),
        "shared": np.sqrt(np.mean((before - y[t]) ** 2)),
        "cold": np.sqrt(np.mean((model.predict(x[t]) - y[t]) ** 2)),
        "experts": len(model.gates),
    }
    if job[0] == "multi" and job[1] in MULTI:
        row["iou"] = overlap(model, x[t], job[1])
    return row


def old_trials():
    return old_jobs() + confirmation()


def replay(job):
    x, y, (a, b, c, t) = sample(job)
    args = {"validation": (x[b], y[b]), "calibration": (x[c], y[c])}
    row = {**dict(zip(KEY, job, strict=True)), "test": len(t)}
    for name, fit in (("previous", previous_fit), ("full", lgb.fit_experts)):
        model = fit(x[a], y[a], **args)
        row[name] = np.sqrt(np.mean((model.predict(x[t]) - y[t]) ** 2))
    return row


def report(root):
    d = read(root / "cold.csv")
    validate(d, cold_jobs)
    for (group, k), v in d.groupby(["group", "task"], sort=False):
        print(
            group,
            k,
            "shared / cold / mean experts / mean IoU",
            *np.round(
                [
                    pooled(v, "shared"),
                    pooled(v, "cold"),
                    v.experts.mean(),
                    v.iou.mean(),
                ],
                5,
            ),
        )
    d = read(root / "replay.csv")
    validate(d, old_trials)
    old = Path(__file__).resolve().parents[1] / "bench_results" / "automatic"
    historical = pd.concat(
        [read(old / f"{k}.csv") for k in ("revision", "confirmation")]
    )
    joined = d.merge(
        historical[KEY + ["test", "final"]], on=KEY + ["test"], validate="one_to_one"
    )
    assert len(joined) == len(d)
    np.testing.assert_allclose(joined.previous, joined.final, atol=1e-9, rtol=1e-9)
    delta = d.full / d.previous - 1
    print("Replay wins / losses", (delta < -1e-9).sum(), (delta > 1e-9).sum())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if not args.report_only:
        args.directory.mkdir(exist_ok=True, parents=True)
        with ProcessPoolExecutor(args.workers) as pool:
            for name, run, plan in (
                ("cold", cold, cold_jobs),
                ("replay", replay, old_trials),
            ):
                df = pd.DataFrame(pool.map(run, plan()))
                validate(df, plan)
                df.to_csv(
                    args.directory / f"{name}.csv", index=False, float_format="%.16g"
                )
    report(args.directory)
