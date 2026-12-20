"""Replay the development comparison and verify the revised rule on fresh rows."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import lightgbm_moe as lgb
import numpy as np
import pandas as pd
from benchmark_automatic import KEY, jobs, leaf_count, sample
from benchmark_boundary_noise import original_rules
from lightgbm_moe.residual import _fit_experts
from previous_automatic import previous_fit
from report_expert_value import interval, pooled, read, validate


def confirmation():
    return [
        ("noise", k, 43000 + j * 100 + i)
        for j, k in enumerate(("clean", "jitter", "medium", "large"))
        for i in range(30)
    ]


def score(job):
    x, y, (a, b, c, t) = sample(job)
    assert len(np.unique(np.r_[a, b, c, t])) == len(a) + len(b) + len(c) + len(t)
    args = {"validation": (x[b], y[b]), "calibration": (x[c], y[c])}

    def rmse(model):
        return np.sqrt(np.mean((model.predict(x[t]) - y[t]) ** 2))

    model = previous_fit(x[a], y[a], **args)
    assert len(model.gates) <= 4 and leaf_count(model) <= 4096
    row = {
        **dict(zip(KEY, job, strict=True)),
        "test": len(t),
        "final": rmse(model),
        "adjusted": any(h["retained"] and "boundary_noise" in h for h in model.history),
        "added": bool(model.history and "residual_fit" in model.history[-1]),
    }
    if job in confirmation():
        row["previous"] = rmse(_fit_experts(x[a], y[a], **args))
        with original_rules():
            row["partial"] = rmse(previous_fit(x[a], y[a], **args))
        with TemporaryDirectory() as root:
            path = Path(root) / "auto.json"
            model.save_model(path)
            restored = lgb.ExpertRegressor.load_model(path)
            assert model.history == restored.history
            np.testing.assert_allclose(
                restored.contributions(x[t]),
                model.contributions(x[t]),
                atol=1e-9,
                rtol=1e-9,
            )
    return row


def report(root):
    d = read(root / "confirmation.csv")
    validate(d, confirmation)
    for task, s in d.groupby("task", sort=False):
        change = 100 * (s.final / s.previous - 1)
        print(
            task,
            "adjusted",
            s.adjusted.sum(),
            "RMSE",
            *[round(pooled(s, k), 5) for k in ("previous", "partial", "final")],
            "change %",
            round(100 * (pooled(s, "final") / pooled(s, "previous") - 1), 3),
            "interval",
            interval(s, "final", "previous").round(3),
            "worst %",
            round(change.max(), 3),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if not args.report_only:
        args.directory.mkdir(exist_ok=True, parents=True)
        with ProcessPoolExecutor(args.workers) as pool:
            for prefix, plan in (("confirmation", confirmation), ("revision", jobs)):
                scores = pd.DataFrame(pool.map(score, plan()))
                validate(scores, plan)
                scores.to_csv(
                    args.directory / f"{prefix}.csv", index=False, float_format="%.16g"
                )
                print(prefix, len(scores), flush=True)
    report(args.directory)
