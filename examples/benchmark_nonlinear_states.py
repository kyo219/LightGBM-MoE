"""Paired chronological replay of online state creation with and without tree emissions."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from benchmark_online_regimes import batches, load, native
from benchmark_state_birth import CASES as LINEAR_CASES
from benchmark_state_birth import EXTRA, OLD, comparison, evaluate, prepare
from benchmark_without_em import MATCH, paired
from lightgbm_moe._regime_model import _FILTER_FORMAT

HISTORY = (*OLD, *EXTRA)
NEW = {"curves_dev": range(102100, 102108), "curves_test": range(108100, 108120)}
CASES = (
    "stable",
    "noise",
    "linear",
    "stairs",
    "curved",
    "interaction",
    "mixed",
    "recurring",
    "competing",
    "fast",
)


def series(seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(9296, 8))
    parts = np.split(np.arange(len(x)), [3200, 4200, 5200])
    t = parts[-1]
    mean = 1.4 * x[:, 0] - 0.8 * x[:, 1]
    y = mean + 0.6 * rng.normal(size=len(x))
    onset = int(rng.integers(650, 900))
    old = y[t]
    e = rng.normal(size=len(t))
    u, v, w = x[t, 2:5].T
    slow = np.cumsum(rng.random(len(t)) < 0.025) % 2 == 1
    fast = np.cumsum(rng.random(len(t)) < 0.22) % 2 == 1
    jump = 3 * np.sign(u - 0.25) + 1.7 * (v > 0) + 0.55 * e
    curved = 3.2 * np.sin(2.5 * w) + 1.2 * abs(v) - 1 + 0.85 * e
    variants = {
        "stable": old,
        "noise": mean[t] + 1.9 * e,
        "linear": 2.8 * u - 1.7 * v + 1.1 + 1.35 * e,
        "stairs": jump,
        "curved": curved,
        "interaction": 3 * u * np.sign(v) + 0.75 * e,
        "mixed": -2.3 * u + 3.5 * (abs(w) - 0.8) + 0.65 * e,
        "recurring": np.where(slow, jump, old),
        "competing": np.where(slow, jump, curved),
        "fast": np.where(fast, curved, old),
    }
    for task in CASES:
        outcome = y.copy()
        outcome[t[onset:]] = variants[task][onset:]
        yield (
            ("synthetic", task, seed),
            x,
            outcome,
            parts,
            np.zeros(len(x), bool),
            onset,
        )


def groups(suite):
    if suite in HISTORY and suite not in EXTRA:
        return batches(suite)
    cases, seeds = (CASES, NEW[suite]) if suite in NEW else (LINEAR_CASES, EXTRA[suite])
    return [[("synthetic", name, seed) for name in cases] for seed in seeds]


def score(args):
    path, jobs = args
    model, cases = load(path, jobs)
    return [
        {
            **row,
            **evaluate(
                model, x, y, starts, "birth", row.get("onset", 0), track_trees=True
            ),
        }
        for row, x, y, starts in cases
    ]


def check_chunks(args):
    """Replay identical labels in different calls on a fresh stream."""
    index, path, jobs = args
    model, cases = load(path, jobs)
    rows = []
    for case, (row, x, y, _) in enumerate(cases):
        full = model.filter().predict_then_observe(x, y)
        expected = np.column_stack([full.mean, full.std, full.logpdf(y)])
        stream = model.filter()
        rng = np.random.default_rng(300 + index * len(cases) + case)
        observed = []
        start = 0
        while start < len(y):
            size = 1 if index == 0 else int(rng.choice([1, 9, 44, 65, 173, 513]))
            part = slice(start, start + size)
            d = stream.predict_then_observe(x[part], y[part])
            observed.append(np.column_stack([d.mean, d.std, d.logpdf(y[part])]))
            start += size
        error = np.abs(np.vstack(observed) - expected).max(axis=0)
        rows.append(
            {
                **{key: row[key] for key in MATCH},
                "calls": len(observed),
                "max_mean": error[0],
                "max_std": error[1],
                "max_logpdf": error[2],
            }
        )
    return rows


def benchmark(suite, args, pool):
    path = args.cache / suite
    tasks = [(path / f"{i:03d}.pkl", group) for i, group in enumerate(groups(suite))]
    if args.check_chunks:
        checks = pool.map(check_chunks, [(i, *task) for i, task in enumerate(tasks)])
        data = pd.DataFrame([row for block in checks for row in block])
        paired(data, pd.read_csv(args.check_chunks / f"{suite}.csv")[MATCH])
        data.to_csv(
            args.check_chunks / "chunk_check.csv", index=False, float_format="%.17g"
        )
        errors = data.filter(regex="^max_").max()
        print(errors)
        np.testing.assert_allclose(errors, 0, atol=1e-8)
        return
    if args.prepare:
        path.mkdir(parents=True, exist_ok=True)
        list(
            pool.map(
                partial(prepare, generate=series),
                [(p, group[0][2]) for p, group in tasks],
            )
        )
        return
    data = pd.DataFrame([row for block in pool.map(score, tasks) for row in block])
    keys = [*MATCH, "onset"] if suite in EXTRA or suite in NEW else MATCH
    metrics = [c for c in data if c.startswith("birth")]
    diagnostics = ["states", "regressions", "first", "trees", "first_tree"]
    if suite in HISTORY:
        archive = pd.read_csv(native.BASE / "state_birth" / f"{suite}.csv")
        reference = archive[[*keys, *metrics]].rename(
            columns=lambda c: c.replace("birth", "previous")
        )
        data = paired(data[[*keys, *metrics, *diagnostics]], reference, keys)
    if args.verify:
        for key in metrics:
            np.testing.assert_allclose(
                data[key],
                data[key.replace("birth", "previous")],
                rtol=1e-10,
                atol=1e-11,
            )
        assert not data.trees.any()
    else:
        data.to_csv(args.score / f"{suite}.csv", index=False, float_format="%.17g")
    print(suite, len(data), flush=True)


def report(suites, root):
    rows = []
    for suite in suites:
        data = pd.read_csv(root / f"{suite}.csv")
        keys = [*MATCH, "onset"] if suite in EXTRA or suite in NEW else MATCH
        if suite in NEW:
            expected = [
                {**native.identity(job, x, y, parts, starts), "onset": onset}
                for seed in NEW[suite]
                for job, x, y, parts, starts, onset in series(seed)
            ]
            paired(data, pd.DataFrame(expected), keys)
        else:
            archive = pd.read_csv(native.BASE / "state_birth" / f"{suite}.csv")
            cols = [c for c in archive if c.startswith("birth")]
            check = paired(
                data,
                archive[[*keys, *cols]].rename(
                    columns=lambda c: c.replace("birth", "ref")
                ),
                keys,
            )
            for key in cols:
                np.testing.assert_allclose(
                    check[key.replace("birth", "previous")],
                    check[key.replace("birth", "ref")],
                    rtol=1e-10,
                    atol=1e-11,
                )
        if (
            not np.isfinite(data.select_dtypes("number")).all().all()
            or not data.trees.between(0, data.states - data.regressions).all()
            or not data.first_tree.between(0, data.test).all()
            or not (data.first_tree.eq(0) == data.trees.eq(0)).all()
            or not data.filter(regex="coverage90$")
            .apply(lambda c: c.between(0, 1))
            .all()
            .all()
        ):
            raise ValueError("Invalid state results")
        for name, part in data.groupby("task"):
            for period in ["", "_post"] if "onset" in keys else [""]:
                row = comparison(suite, name, part, period)
                row["with_trees"] = (part.trees > 0).sum()
                rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(root / "comparisons.csv", index=False, float_format="%.12g")
    print(
        table.loc[
            (table.period == "post") & table.suite.isin(NEW),
            [
                "suite",
                "task",
                "with_trees",
                "rmse_wins",
                "rmse_losses",
                "rmse_ratio",
                "nll_wins",
                "nll_losses",
                "previous_nll",
                "birth_nll",
                "birth_coverage90",
            ],
        ]
        .round(4)
        .to_string(index=False)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "cache", type=Path, nargs="?", help="Trusted scratch files only"
    )
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument(
        "--suite", choices=(*HISTORY, *NEW, "history", "all"), default="curves_dev"
    )
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--prepare", action="store_true")
    actions.add_argument("--verify", action="store_true")
    actions.add_argument("--report", type=Path)
    actions.add_argument("--score", type=Path)
    actions.add_argument("--check-chunks", type=Path)
    args = parser.parse_args()
    if args.check_chunks and args.suite != "curves_test":
        parser.error("Chunk replay uses curves_test")
    if (args.prepare or args.verify) and _FILTER_FORMAT != "adaptive-regime-filter-v4":
        parser.error("Use the previous wheel (b441b603) to prepare or verify")
    if args.prepare and args.suite not in NEW:
        parser.error("Prepare curves_dev or curves_test with b441b603")
    if not args.report and not args.cache:
        parser.error("Supply a cache directory")
    if args.score:
        args.score.mkdir(parents=True, exist_ok=True)
    suites = (
        (*HISTORY, *NEW)
        if args.suite == "all"
        else HISTORY
        if args.suite == "history"
        else (args.suite,)
    )
    if args.report:
        report(suites, args.report)
        return
    with ProcessPoolExecutor(args.workers) as pool:
        for suite in suites:
            benchmark(suite, args, pool)


if __name__ == "__main__":
    main()
