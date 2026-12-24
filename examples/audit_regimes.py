"""Isolate the effects of temporal initialization and subsequent EM reassignment."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import lightgbm_moe as lgb
import numpy as np
import pandas as pd
from benchmark_regimes import KEY, plan, rmse, synthetic
from lightgbm_moe._regimes import _choose, _Fit, _temporal_start
from lightgbm_moe._switching import _persistent, _rms
from report_expert_value import read, validate


def jobs():
    return [job for job in plan() if job[1] in ("hidden", "mixed", "curves")]


def frozen(fit):
    # Give the fixed-assignment baseline all four starts, both types of
    # conditional regression, gate learning and an optimized persistence.
    for seed in (*fit.starts(), ("temporal", _temporal_start(fit.x, fit.y))):
        for pattern in ((False, False), (False, True), (True, False), (True, True)):
            for mode in ("constant", "input"):
                fitted = fit.refine(
                    seed[1], seed=seed, routing=mode, boosted=pattern, rounds=1
                )
                if fitted is None:
                    continue
                law = fitted[2]
                yield law
                if mode == "constant":
                    error = fit.y[:, None] - law.experts.predict(fit.x)
                    rho = _persistent(law, fit.x, error).persistence
                    yield replace(law, persistence=rho)


def audit(job):
    _, task, i = job
    x, y, (a, v, c, t), _, _ = synthetic(task, i)
    b, d = np.split(v, 2)
    base = lgb.fit_experts(
        x[a], y[a], validation=(x[b], y[b]), calibration=(x[d], y[d])
    )
    pooled = base.fit_switching(x[c], y[c])
    train = np.r_[a, v]
    z = x[train]
    center, scale = z.mean(axis=0), z.std(axis=0)
    design = np.column_stack([np.ones(len(z)), (z - center) / scale])
    fit = _Fit(
        z, y[train], center, scale, design, 1e-3 * _rms(y[train] - y[train].mean())
    )
    candidates = list(fit.candidates())
    pools = {
        "no_temporal": [m for m in candidates if m.experts.start != "temporal"],
        "fixed": frozen(fit),
        "full": candidates,
    }
    row = dict(zip(KEY, job, strict=True))
    row["test"] = len(t)
    for name, choices in pools.items():
        selected = _choose(base, x[c], y[c], choices)
        law = selected.get("ordered", pooled._ordered)
        dist = pooled._forecast(law, x[t], target=y[t])[0]
        row[name] = rmse(dist.mean - y[t])
        row[name + "_nll"] = -dist.logpdf(y[t]).mean()
        row[name + "_start"] = "shared" if law.experts is None else law.experts.start
    return row


def report(root):
    rows = read(root / "audit.csv")
    validate(rows, jobs)
    source = read(root / "folds.csv")
    validate(source, plan)
    joined = rows.merge(source, on=KEY, validate="one_to_one")
    for suffix in ("", "_nll"):
        np.testing.assert_allclose(
            joined["full" + suffix], joined["ordered" + suffix], rtol=1e-8, atol=1e-9
        )
    table = []
    for task, d in rows.groupby("task"):
        row = {"task": task, "folds": len(d)}
        for method in ("fixed", "no_temporal", "full"):
            row[method] = rmse(d[method])
            row[method + "_nll"] = d[method + "_nll"].mean()
            if method != "full":
                row["full_wins_vs_" + method] = int((d.full < d[method] - 1e-9).sum())
        table.append(row)
    result = pd.DataFrame(table)
    result.to_csv(root / "audit_summary.csv", index=False, float_format="%.12g")
    print(result.round(4).to_string(index=False))


def run(root, workers):
    with ProcessPoolExecutor(workers) as pool:
        results = []
        for r in pool.map(audit, jobs()):
            results.append(r)
            if len(results) % 8 == 0:
                print(len(results), flush=True)
    pd.DataFrame(results).to_csv(root / "audit.csv", index=False, float_format="%.16g")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if not args.report_only:
        run(args.directory, args.workers)
    report(args.directory)
