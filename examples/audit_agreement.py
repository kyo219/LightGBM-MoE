"""Locate the first veto on the old real splits and separate model from residual source."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import benchmark_agreement as experiment
import lightgbm_moe as lgb
import numpy as np
import pandas as pd
from benchmark_tree_first import KEY, inputs, jobs
from lightgbm_moe import _agreement, _sparse, _tree_first, residual
from lightgbm_moe._evolution import _gain
from lightgbm_moe.local_growth import pred
from report_expert_value import check, read

STAGES = ("no_rule", "mse", "outlier_or_mae", "penalty", "refit", "accepted")


def subset():
    return [j for j in jobs() if j[0] in ("day", "evening", "archive", "target")]


def _screen(error, h, n, split):
    a = slice(n, n + split)
    b = slice(n + split, None)
    left = error[a] - h[a] @ residual._ridge(h[b], error[b])
    right = error[b] - h[b] @ residual._ridge(h[a], error[a])
    pairs = [(error[a], left), (error[b], right)]
    if any(np.sum(r * r - s * s) <= 0 for r, s in pairs):
        return "mse"
    if not all(_gain(r, s) for r, s in pairs):
        return "outlier_or_mae"
    if not all(_sparse._transfer(r, s) for r, s in pairs):
        return "penalty"
    pooled = error - h @ residual._ridge(h, error)
    savings = error**2 - pooled**2
    if min(savings[:n].mean(), savings[n:].mean()) <= 0:
        return "refit"
    return "accepted"


def _stage(data, error):
    x = np.vstack([data.x, data.valid])
    z = residual._design(x, data.center, data.scale)
    n = len(data.x)
    rules = _sparse._directions(x[:n], z[:n], error[:n], set())
    stages = []
    for (axis, cut, right), j in rules:
        h = z[:, j] * ((x[:, axis] > cut) == right)
        stages.append(_screen(error, h[:, None], n, data.split))
    return max(stages, key=STAGES.index, default="no_rule")


def _nonlinear(data, error):
    a, b = error[: data.split], error[data.split :]
    x, cal = data.validation[0], data.calibration[0]
    left = pred(_agreement._learn(cal, b), x)
    right = pred(_agreement._learn(x, a), cal)
    return _agreement._evidence(a, left) == _agreement._evidence(b, right) == "accepted"


def audit(job, data, pilot_error, final_error):
    n = len(data.x)
    return {
        **dict(zip(KEY, job, strict=True)),
        "train_ratio": np.sqrt(
            np.mean(pilot_error[:n] ** 2) / np.mean(pilot_error[n:] ** 2)
        ),
        "tree_slope": _stage(data, pilot_error),
        "final_slope": _stage(data, final_error),
        "tree_nonlinear": _nonlinear(data, pilot_error[n:]),
        "final_nonlinear": _nonlinear(data, final_error[n:]),
    }


def trial(job):
    x, y, (a, b, c, _) = inputs(job)
    data = residual._prepare(x[a], y[a], (x[b], y[b]), (x[c], y[c]))
    trees = _tree_first._start(
        data, residual._shared_forests(data.x, data.y, data.valid, data.labels)
    )
    final = _tree_first._automatic(data)
    rows = np.vstack([data.x, data.valid])
    target = np.r_[data.y, data.labels]
    return audit(job, data, target - trees.predict(rows), target - final.predict(rows))


def _selected_real(frame):
    real = frame.group.isin(
        ["beijing", "steel", "earlier", "day", "evening", "archive", "target"]
    )
    return frame[real & frame.decision.eq("accepted")]


def _alignment(job):
    """Compare residuals with the applied correction, without changing the fit."""
    x, y, (a, b, c, t) = experiment.inputs(job)
    model = lgb.fit_experts(
        x[a], y[a], validation=(x[b], y[b]), calibration=(x[c], y[c])
    )
    assert model.selection["agreement"] == "accepted"
    first, second = model.gates[-1].rule
    row = dict(zip(KEY, job, strict=True))
    for stage, i in [("validation", b), ("calibration", c), ("test", t)]:
        parts = model.contributions(x[i])
        error = y[i] - parts[:, :-1].sum(1)
        if stage == "test":
            change = parts[:, -1]
            active = change != 0
            row["active"] = active.sum()
            row["test"] = len(t)
            row["better"] = (np.abs(error - change) < np.abs(error)).sum()
            if active.any():
                row["mean_residual"] = error[active].mean()
                row["mean_correction"] = change[active].mean()
        else:
            change = pred(second if stage == "validation" else first, x[i])
        energy = change @ change
        row[stage + "_alignment"] = change @ error / energy if energy else np.nan
        row[stage + "_pct"] = 100 * (
            np.linalg.norm(error - change) / np.linalg.norm(error) - 1
        )
    return row


def report(root):
    d = read(root / "audit.csv")
    ref = read(root / "folds.csv")
    check(set(map(tuple, d[KEY].values)) == set(subset()), "Unexpected audit split")
    both = d.merge(ref, on=KEY, validate="one_to_one")
    check(len(both) == len(subset()), "Missing audit split")
    check(
        (both.tree_slope.eq("accepted") == both.base_reason.ne("no_local_slope")).all(),
        "Invalid first veto",
    )
    check(
        (both.final_nonlinear == both.decision.isin(["accepted", "leaf_budget"])).all(),
        "Invalid agreement check",
    )
    alignment = read(root / "alignment.csv")
    selected = _selected_real(ref)
    actual = selected.merge(alignment, on=KEY + ["test"], validate="one_to_one")
    check(len(actual) == len(selected) == len(alignment), "Missing alignment split")
    np.testing.assert_allclose(actual.active / actual.test, actual.coverage)
    np.testing.assert_allclose(
        actual.test_pct, 100 * (actual.auto / actual.before - 1), atol=1e-9
    )
    print(pd.crosstab(both.tree_slope, both.decision))
    print(pd.crosstab(both.final_slope, both.decision))
    print(pd.crosstab(both.tree_nonlinear, both.decision))
    print("Median train/selection RMSE ratio", both.train_ratio.median())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if not args.report_only:
        with ProcessPoolExecutor(args.workers) as pool:
            pd.DataFrame(list(pool.map(trial, subset()))).to_csv(
                args.directory / "audit.csv", index=False, float_format="%.16g"
            )
            selected = _selected_real(read(args.directory / "folds.csv"))
            items = selected[KEY].itertuples(index=False, name=None)
            pd.DataFrame(list(pool.map(_alignment, items))).to_csv(
                args.directory / "alignment.csv", index=False, float_format="%.16g"
            )
    report(args.directory)
