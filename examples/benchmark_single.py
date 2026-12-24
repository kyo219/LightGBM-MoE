"""Paired regression tests against official LightGBM. See bench_results/single_lgbm/plan.ja.md."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

import accuracy_tasks as tasks
import lightgbm as single
import lightgbm_moe as moe
import numpy as np
from moe_tasks import identity

# Leaves, minimum examples per leaf, learning rate, L2. First row is upstream's default.
GRID = (
    (31, 20, 0.10, 0.0),
    (7, 5, 0.05, 0.1),
    (15, 5, 0.10, 0.0),
    (15, 20, 0.05, 1.0),
    (31, 5, 0.05, 0.1),
    (31, 40, 0.05, 1.0),
    (63, 10, 0.10, 0.0),
    (63, 20, 0.05, 0.1),
)
STEP = 192
WINDOW = 1536


def parameters(config):
    leaves, rows, rate, penalty = GRID[config]
    return {
        "objective": "regression",
        "num_threads": 1,
        "verbosity": -1,
        "num_leaves": leaves,
        "min_data_in_leaf": rows,
        "learning_rate": rate,
        "lambda_l2": penalty,
    }


def history(x, y, starts):
    """Only past outcomes within the same sequence are visible at an origin."""
    out = np.full((len(y), x.shape[1] + 4), np.nan)
    segment = np.cumsum(starts)
    for j, lag in enumerate((1, 2, 4, 8)):
        same = segment[lag:] == segment[:-lag]
        out[lag:, j] = np.where(same, y[:-lag], np.nan)
        if lag == 1:
            out[1:, 4:] = np.where(same[:, None], x[:-1], np.nan)
    return np.column_stack([x, out])


def select(x, y, cut):
    # Split before constructing the test forecast. Calibration rows score
    # each iteration, using all training and validation rows to grow trees.
    best = None
    for i in range(len(GRID)):
        train = single.Dataset(x[:cut], label=y[:cut])
        cal = single.Dataset(x[cut:], label=y[cut:], reference=train)
        b = single.train(
            parameters(i),
            train,
            num_boost_round=1000,
            valid_sets=[cal],
            valid_names=["cal"],
            callbacks=[single.early_stopping(80, verbose=False)],
        )
        candidate = float(b.best_score["cal"]["l2"]), b.best_iteration, i
        if not np.isfinite(candidate[0]) or candidate[1] < 1:
            raise ValueError("Invalid calibration score")
        if best is None or candidate < best:
            best = candidate
    return best


def train_single(x, y, choice):
    _, iterations, config = choice
    return single.train(
        parameters(config), single.Dataset(x, label=y), num_boost_round=iterations
    )


def forecast(booster, x):
    return booster.predict(x, num_threads=1)


def segments(starts):
    return np.split(np.arange(len(starts)), np.flatnonzero(starts[1:]) + 1)


def rolling(booster, choice, x, y, test, labels, starts):
    """Refit one booster per block, using outcomes strictly before its first row."""
    result = np.empty(len(test))
    for ix in segments(starts):
        for offset in range(0, len(ix), STEP):
            if not offset:
                current = booster
            else:
                past = ix[max(offset - WINDOW, 0) : offset]
                n = WINDOW - len(past)
                tx = np.concatenate([x[max(0, len(x) - n) :], test[past]])
                ty = np.concatenate([y[max(0, len(y) - n) :], labels[past]])
                current = train_single(tx, ty, choice)
            block = ix[offset : offset + STEP]
            result[block] = forecast(current, test[block])
    return result


def score(row, method, pred, target):
    if pred.shape != target.shape or not np.isfinite(pred).all():
        raise ValueError(f"Invalid forecasts from {method}")
    errors = pred - target
    row[method + "_rmse"] = float(np.sqrt(np.mean(errors**2)))
    row[method + "_mae"] = float(np.mean(np.abs(errors)))


def evaluate(job, data):
    _, name, _ = job
    x, y, parts, starts = data
    train, valid, cal, test = parts
    idx = np.concatenate(parts)
    if np.any((idx < 0) | (idx >= len(y))):
        raise ValueError(f"Invalid index in {job}")
    if len(idx) != len(np.unique(idx)) or (
        job[0] != "grouped" and (np.diff(idx) <= 0).any()
    ):
        raise ValueError(f"Overlapping or out-of-order rows in {job}")
    row = identity(job, *data)
    before = np.concatenate([train, valid, cal])
    tx, ty, z, target = x[before], y[before], x[test], y[test]
    cut = len(train) + len(valid)
    now = perf_counter()
    model = moe.fit_moe(
        x[train],
        y[train],
        validation=(x[valid], y[valid]),
        calibration=(x[cal], y[cal]),
    )
    row["moe_fit_s"] = perf_counter() - now
    score(row, "moe", model.predict(z), target)
    now = perf_counter()
    default = train_single(tx, ty, (0, 100, 0))
    row["default_fit_s"] = perf_counter() - now
    score(row, "default", forecast(default, z), target)
    now = perf_counter()
    choice = select(tx, ty, cut)
    booster = train_single(tx, ty, choice)
    row["tuned_fit_s"] = perf_counter() - now
    row["rounds"], row["config"] = choice[1:]
    score(row, "tuned", forecast(booster, z), target)
    if name not in tasks.ORDERED:
        return row

    reset = starts[test]
    now = perf_counter()
    pred = np.concatenate(
        [
            model.filter().predict_then_observe(z[ix], target[ix]).mean
            for ix in segments(reset)
        ]
    )
    row["filter_s"] = perf_counter() - now
    score(row, "filter", pred, target)
    now = perf_counter()
    lagged = history(tx, ty, starts[before])
    alternative = select(lagged, ty, cut)
    row["use_history"] = int(alternative[0] < choice[0])
    if row["use_history"]:
        tx, z, choice = lagged, history(z, target, reset), alternative
        booster = train_single(tx, ty, choice)
    row["ordered_fit_s"] = row["tuned_fit_s"] + perf_counter() - now
    row["ordered_rounds"], row["ordered_config"] = choice[1:]
    score(row, "ordered", forecast(booster, z), target)
    now = perf_counter()
    pred = rolling(booster, choice, tx, ty, z, target, reset)
    row["rolling_s"] = perf_counter() - now
    score(row, "rolling", pred, target)
    return row


def trial(job):
    return evaluate(job, tasks.sample(job))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--download", action="store_true", help="Cache the pinned sources, then exit."
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, default=Path("single-output"))
    args = parser.parse_args()
    if args.download:
        tasks.download()
        return
    if single.__version__ != "4.6.0":
        raise ValueError("Install lightgbm==4.6.0 to use the reference grid")
    jobs = list(tasks.jobs())
    rows = {}
    args.output.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        futures = {pool.submit(trial, job): job for job in jobs}
        for future in as_completed(futures):
            job = futures[future]
            rows[job] = future.result()
            print(f"{len(rows)}/{len(jobs)}", *job, flush=True)
    with (args.output / "folds.csv").open("w", newline="") as f:
        fields = list(dict.fromkeys(k for job in jobs for k in rows[job]))
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows[job] for job in jobs)


if __name__ == "__main__":
    main()
