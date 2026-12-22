"""Post-hoc control for improvements from recent residuals on measured and synthetic series."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import lightgbm_moe as lgb
import numpy as np
import pandas as pd
from benchmark_regimes import KEY, dataset, plan, rmse, segments
from report_expert_value import read, validate
from switching_tasks import load


def jobs():
    return [
        j
        for j in plan()
        if j[0] != "synthetic" or j[1] in ("hidden", "mixed", "curves")
    ]


def evaluate(job):
    x, y, (a, v, c, t), _, starts = dataset(job)
    b, d = np.split(v, [len(v) // 2])
    base = lgb.fit_experts(
        x[a], y[a], validation=(x[b], y[b]), calibration=(x[d], y[d])
    )
    e = y[c] - base.predict(x[c])
    keep = ~starts[c][1:]
    first, second = e[:-1][keep], e[1:][keep]
    slope = np.clip((first @ second) / max(first @ first, 1e-24), -1, 1)
    r = y[t] - base.predict(x[t])
    lag = np.zeros_like(r)
    for ix in segments(np.arange(len(t)), starts[t]):
        lag[ix[1:]] = r[ix[:-1]]
    row = dict(zip(KEY, job, strict=True))
    row.update(
        test=len(t),
        base=rmse(r),
        coefficient=slope,
        lag=rmse(r - slope * lag),
        last=rmse(r - lag),
    )
    if job[1] == "metro":
        model = lgb.fit_regimes(
            x[a], y[a], validation=(x[v], y[v]), calibration=(x[c], y[c])
        )
        errors = np.empty(len(t))
        for ix in segments(np.arange(len(t)), starts[t]):
            errors[ix] = (
                model.filter().predict_then_observe(x[t[ix]], y[t[ix]]).mean - y[t[ix]]
            )
        change = load("metro", 0).switched[t]
        row.update(
            ordered_rmse=rmse(errors),
            switch_n=int(change.sum()),
            base_switch=rmse(r[change]),
            ordered_switch=rmse(errors[change]),
            base_other=rmse(r[~change]),
            ordered_other=rmse(errors[~change]),
        )
    return row


def report(root):
    f = read(root / "feedback.csv")
    validate(f, jobs)
    other = read(root / "folds.csv")
    validate(other, plan)
    joined = f.merge(other, on=[*KEY, "test"], validate="one_to_one")
    assert len(joined) == len(f)
    np.testing.assert_allclose(joined.base, joined.shared, rtol=1e-8)
    metro = joined[joined.task == "metro"]
    np.testing.assert_allclose(metro.ordered, metro.ordered_rmse, rtol=1e-8)
    for name, d in joined.groupby("task"):
        losses = {
            k: np.sqrt(np.average(d[k] ** 2, weights=d.test))
            for k in ("shared", "ordered", "last", "lag")
        }
        print(
            name,
            losses,
            "wins over lag",
            int((d.ordered < d.lag - 1e-9).sum()),
            "of",
            len(d),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if not args.report_only:
        with ProcessPoolExecutor(args.workers) as pool:
            rows = list(pool.map(evaluate, jobs()))
        pd.DataFrame(rows).to_csv(
            args.directory / "feedback.csv", index=False, float_format="%.16g"
        )
    report(args.directory)
