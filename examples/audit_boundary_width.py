"""Post-hoc check of fitted gate widths against known Gaussian input error."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from benchmark_boundary_noise import (
    KEY,
    LEVELS,
    inputs,
    jobs,
    m,
    original_rules,
    synthetic,
)
from report_expert_value import check, pooled, read


@original_rules()
def measure(job):
    x, y, (a, b, c, t), _, _ = inputs(job)
    model = m._fit_experts(
        x[a],
        y[a],
        validation=(x[b], y[b]),
        calibration=(x[c], y[c]),
        lookahead="blend",
        boundary_noise=True,
    )
    keep = [entry for entry in model.history if entry["retained"]]
    sd = LEVELS[job[1]]
    v = 1 / (1 + sd**2)
    truth = 1.8 / v
    rows = []
    for i, (gate, entry) in enumerate(zip(model.gates, keep, strict=True)):
        if "boundary_noise" not in entry:
            continue
        terms, _ = gate.conditions()
        gains = entry["boundary_noise"]["log_gains"]
        for k, (term, gain, curve) in enumerate(
            zip(terms, gains, gate.curves, strict=True)
        ):
            if gain is None:
                continue
            j, cut, _ = term
            knots = curve[0]
            assert len(knots) == 33
            rows.append(
                {
                    **dict(zip(KEY, job, strict=True)),
                    "gate": i,
                    "term": k,
                    "feature": j,
                    "gain": gain,
                    "cut": cut,
                    "center": knots[16],
                    "width": knots[20] - knots[16],
                    "true_center": truth if j < 4 else None,
                    "true_width": sd / np.sqrt(v) if j < 4 else None,
                }
            )
    return np.sqrt(np.mean((model.predict(x[t]) - y[t]) ** 2)), rows


def report(out, tasks, scores):
    folds = read(out / "folds.csv").set_index(KEY)
    np.testing.assert_allclose(folds.loc[tasks, "full"], scores, rtol=1e-9)
    widths = read(out / "widths.csv")
    check(not widths.duplicated([*KEY, "gate", "term"]).any(), "Duplicate fitted width")
    for name in LEVELS:
        sub = widths[widths.task == name]
        valid = sub[sub.feature < 4]
        print(
            name,
            "fits",
            sub.fold.nunique(),
            "terms",
            len(sub),
            "other features",
            len(sub) - len(valid),
        )
        if len(valid):
            print(
                "true width",
                valid.true_width.iloc[0],
                "quartiles",
                valid.width.quantile([0.25, 0.5, 0.75]).round(5).tolist(),
                "mean absolute error of old/new center",
                np.round(
                    [
                        abs(valid.cut - valid.true_center).mean(),
                        abs(valid.center - valid.true_center).mean(),
                    ],
                    5,
                ),
            )


@original_rules()
def retest(item):
    """Freeze each regression and draw ten more blocks from the same generator."""
    job = tuple(item[k] for k in KEY)
    x, y, (a, b, c, t), _, _ = inputs(job)
    fits = {}
    for name in ("blend", "full"):
        model = m._fit_experts(
            x[a],
            y[a],
            validation=(x[b], y[b]),
            calibration=(x[c], y[c]),
            lookahead="blend",
            boundary_noise=name == "full",
        )
        np.testing.assert_allclose(
            item[name], np.mean((model.predict(x[t]) - y[t]) ** 2) ** 0.5, rtol=1e-9
        )
        fits[name] = model
    rows = []
    for block in range(10):
        xx, yy, parts, _, _ = synthetic(job[1], [40000, job[2], block])
        test = parts[-1]
        row = {**dict(zip(KEY, job, strict=True)), "block": block, "test": len(test)}
        for name, model in fits.items():
            row[name] = np.sqrt(np.mean((model.predict(xx[test]) - yy[test]) ** 2))
            row[name + "_switched"] = model.history[0]["lookahead"]["switched"]
        rows.append(row)
    return rows


def losses(out, workers):
    d = read(out / "folds.csv")
    items = d[d.full > d.blend].to_dict("records")
    with ProcessPoolExecutor(workers) as pool:
        blocks = pd.DataFrame([r for rows in pool.map(retest, items) for r in rows])
    blocks.to_csv(out / "retest.csv", index=False, float_format="%.16g")
    for fold, sub in blocks.groupby("fold"):
        print(
            fold,
            "RMSE change %",
            round(100 * (pooled(sub, "full") / pooled(sub, "blend") - 1), 2),
            "worse blocks",
            int((sub.full > sub.blend).sum()),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    tasks = [job for job in jobs() if job[0] == "noise"]
    with ProcessPoolExecutor(args.workers) as pool:
        scores, rows = zip(*pool.map(measure, tasks), strict=True)
    pd.DataFrame([r for split in rows for r in split]).to_csv(
        args.directory / "widths.csv", index=False, float_format="%.16g"
    )
    report(args.directory, tasks, scores)
    losses(args.directory, args.workers)
