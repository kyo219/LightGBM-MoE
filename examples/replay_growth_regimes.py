"""Replay all older two-state synthetic splits without changing the estimator."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import lightgbm_moe as lgb
import numpy as np
import pandas as pd
from benchmark_regimes import KEY, plan, rmse, synthetic
from report_expert_value import check, read, validate


def jobs():
    return [j for j in plan() if j[0] == "synthetic"]


def evaluate(job):
    _, task, seed = job
    x, y, (a, v, c, t), _, _ = synthetic(task, seed)
    parts = {"validation": (x[v], y[v]), "calibration": (x[c], y[c])}
    model = lgb.fit_adaptive_regimes(x[a], y[a], **parts)
    additive = lgb.fit_experts(x[a], y[a], **parts)
    row = dict(zip(KEY, job, strict=True))
    row.update(test=len(t), additive=rmse(additive.predict(x[t]) - y[t]))
    for mode, dist in [
        ("static", model.predict_distribution(x[t])),
        ("ordered", model.filter().predict_then_observe(x[t], y[t])),
    ]:
        row[mode] = rmse(dist.mean - y[t])
        row[mode + "_nll"] = -dist.logpdf(y[t]).mean()
        row[mode + "_count"] = model.selection[mode + "_count"]
        row[mode + "_source"] = model.selection[mode + "_source"]
    return row


def report(root):
    data = read(root / "replay.csv")
    validate(data, jobs)
    original = read(
        Path(__file__).resolve().parents[1] / "bench_results/regimes/folds.csv"
    )
    validate(original, plan)
    paired = data.merge(
        original, on=[*KEY, "test"], suffixes=("", "_previous"), validate="one_to_one"
    )
    check(len(paired) == len(data), "Missing historical test size")
    rows = []
    for task, f in paired.groupby("task", sort=False):
        for mode in ("static", "ordered"):
            row = {"task": task, "mode": mode}
            for name in ("additive", "native", mode + "_previous", mode):
                key = "current" if name == mode else name.removeprefix(mode + "_")
                row[key] = rmse(f[name])
            row["nll_delta"] = np.mean(f[mode + "_nll"] - f[mode + "_nll_previous"])
            row["ratio"] = row["current"] / row["previous"]
            rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(root / "replay_summary.csv", index=False, float_format="%.12g")
    print(table[table["mode"] == "ordered"].round(4).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if not args.report_only:
        records = []
        with ProcessPoolExecutor(args.workers) as pool:
            for result in pool.map(evaluate, jobs()):
                records.append(result)
                if len(records) % 16 == 0:
                    print(len(records), flush=True)
        pd.DataFrame(records).to_csv(
            args.directory / "replay.csv", index=False, float_format="%.16g"
        )
    report(args.directory)
