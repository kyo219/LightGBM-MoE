"""Evaluate changes to deployed Markov states against the frozen three-slot filter."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import lightgbm_moe as lgb
import numpy as np
import pandas as pd
from benchmark_nonlinear_states import HISTORY, NEW, check_chunks, groups
from benchmark_online_regimes import load, native
from benchmark_state_birth import comparison, evaluate, prepare
from benchmark_without_em import MATCH, paired

PAST = (*HISTORY, *NEW)
SUITES = {"revision_dev": range(115200, 115208), "revision_test": range(118600, 118620)}
CASES = (
    "unchanged",
    "return",
    "outliers",
    "variance",
    "rotate",
    "replace",
    "split",
    "alternating",
    "curves",
    "temporary",
)
PRIMARY = ("rotate", "replace", "split", "alternating", "curves", "temporary")
MOVES = ("refit", "split", "merge", "replace")


def series(seed):
    """Let different regressions occupy the available states before the last change."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(10576, 8))
    parts = np.split(np.arange(len(x)), [3200, 4200, 5200])
    t = parts[-1]
    y = 1.4 * x[:, 0] - 0.8 * x[:, 1] + 0.6 * rng.normal(size=len(x))
    a, b, c, d, u, v, g, h = x[t].T
    e = rng.normal(size=len(t))
    clock = np.arange(len(t))
    onset = int(rng.integers(2880, 3072))
    first = 3 * c - 2 * d + 0.5 + 0.8 * e
    second = -3 * u + 2 * v - 1 + 0.45 * e
    third = 2 * g + 2.6 * h + e
    prefix = np.select(
        [clock < 384, clock < 1216, clock < 2048], [y[t], first, second], default=third
    )
    flip = np.cumsum(rng.random(len(t)) < 0.022) % 2 == 1
    fourth = -2.7 * c - 2.1 * v + 1.6 * u + 0.6 * e
    fifth = 1.8 * a - 3.2 * b + 1.4 + 1.2 * e
    curved = 3 * np.cos(2.8 * d) - 1.1 * c + 0.8 * e
    stairs = 2.7 * np.sign(g - 0.1) + 2.2 * (h > 0.35) - 0.8 + 0.5 * e
    outcomes = {
        "unchanged": third,
        "return": np.choose(((clock - onset) // 160) % 3, [first, second, third]),
        "outliers": third + (rng.random(len(t)) < 0.008) * 10 * e,
        "variance": third + 1.5 * e,
        "rotate": 3.6 * g + 0.4 * h + 0.8 * e,
        "replace": fourth,
        "split": np.where(flip, fourth, fifth),
        "alternating": np.where(flip, third, curved),
        "curves": np.where(flip, curved, stairs),
        "temporary": np.where(clock < onset + 850, fourth, third),
    }
    for task in CASES:
        z = y.copy()
        z[t] = np.where(clock < onset, prefix, outcomes[task])
        yield ("synthetic", task, seed), x, z, parts, np.zeros(len(x), bool), onset


def jobs(suite):
    if suite in PAST:
        return groups(suite)
    return [[("synthetic", name, seed) for name in CASES] for seed in SUITES[suite]]


def score(args):
    path, keys, verify = args
    model, cases = load(path, keys)
    rows = []
    at_change = {}
    if path.parent.name in SUITES:
        first, features, targets, _ = cases[0]
        idx = slice(0, first["onset"])
        stream = model.filter()
        stream.observe(features[idx], targets[idx])
        at_change = {"at_change": len(stream.states)}
        if not verify:
            at_change.update({f"prior_{k}": v for k, v in stream.state_updates.items()})
    for row, x, y, starts in cases:
        if at_change:
            np.testing.assert_array_equal(targets[idx], y[idx])
            np.testing.assert_array_equal(features[idx], x[idx])
        scores = evaluate(
            model,
            x,
            y,
            starts,
            "birth",
            row.get("onset", 0),
            track_trees=True,
            track_updates=not verify,
        )
        rows.append({**row, **scores, **at_change})
    return rows


def run(args, suite, pool):
    root = args.cache / suite
    tasks = [
        (root / f"{i:03d}.pkl", keys, args.verify) for i, keys in enumerate(jobs(suite))
    ]
    if args.check_chunks:
        batches = [(i, path, keys) for i, (path, keys, _) in enumerate(tasks)]
        checks = pool.map(check_chunks, batches)
        data = pd.DataFrame([row for group in checks for row in group])
        paired(data, pd.read_csv(args.check_chunks / f"{suite}.csv")[MATCH])
        errors = data.filter(regex="^max_").to_numpy()
        np.testing.assert_allclose(errors, 0, atol=1e-8)
        data.to_csv(
            args.check_chunks / "chunk_check.csv", index=False, float_format="%.17g"
        )
        print("Maximum errors", errors.max(axis=0))
        return
    if args.prepare:
        root.mkdir(parents=True, exist_ok=True)
        list(
            pool.map(
                partial(prepare, generate=series),
                [(path, keys[0][2]) for path, keys, _ in tasks],
            )
        )
        return
    data = pd.DataFrame([row for block in pool.map(score, tasks) for row in block])
    keys = [*MATCH, "onset"] if "onset" in data else MATCH
    metrics = [c for c in data if c.startswith("birth")]
    if suite in PAST:
        reference = pd.read_csv(native.BASE / "nonlinear_states" / f"{suite}.csv")
        source = reference[[*keys, *metrics]].rename(
            columns=lambda c: c.replace("birth", "previous")
        )
        data = paired(
            data[
                [
                    *keys,
                    *metrics,
                    "states",
                    "regressions",
                    "trees",
                    "first",
                    "first_tree",
                    *(() if args.verify else MOVES),
                ]
            ],
            source,
            keys,
        )
    if args.verify:
        for c in metrics:
            np.testing.assert_allclose(
                data[c], data[c.replace("birth", "previous")], rtol=1e-10, atol=1e-11
            )
    else:
        data.to_csv(args.score / f"{suite}.csv", index=False, float_format="%.17g")
    print(suite, len(data), flush=True)


def primary_results(suite, data):
    rows = []
    for label, group in (("all", data), ("at_capacity", data[data.at_change == 3])):
        if group.empty:
            continue
        selected = group[group.task.isin(PRIMARY)]
        if (
            set(selected.task) != set(PRIMARY)
            or selected.groupby("fold").size().ne(len(PRIMARY)).any()
        ):
            raise ValueError("Inconsistent primary cases")
        cells = [
            comparison(suite, task, p, "_post") for task, p in selected.groupby("task")
        ]
        rows.append(
            {
                "subset": label,
                "seeds": selected.fold.nunique(),
                "mean_rmse_ratio": np.mean([c["rmse_ratio"] for c in cells]),
                **{
                    k: sum(c[k] for c in cells)
                    for k in (
                        "rmse_wins",
                        "rmse_ties",
                        "rmse_losses",
                        "nll_wins",
                        "nll_ties",
                        "nll_losses",
                    )
                },
                **{
                    k: np.mean([c[k] for c in cells])
                    for k in (
                        "previous_nll",
                        "birth_nll",
                        "previous_coverage90",
                        "birth_coverage90",
                        "previous_width",
                        "birth_width",
                    )
                },
            }
        )
    return pd.DataFrame(rows)


def report(root, suites):
    summary = []
    for suite in suites:
        data = pd.read_csv(root / f"{suite}.csv")
        keys = [*MATCH, "onset"] if "onset" in data else MATCH
        if suite in PAST:
            previous = pd.read_csv(native.BASE / "nonlinear_states" / f"{suite}.csv")
            cols = [c for c in previous if c.startswith("birth")]
            check = paired(
                data,
                previous[[*keys, *cols]].rename(
                    columns=lambda c: c.replace("birth", "ref")
                ),
                keys,
            )
            for c in cols:
                np.testing.assert_allclose(
                    check[c.replace("birth", "previous")],
                    check[c.replace("birth", "ref")],
                    rtol=1e-10,
                    atol=1e-11,
                )
        else:
            expected = [
                {**native.identity(job, x, y, parts, starts), "onset": onset}
                for seed in SUITES[suite]
                for job, x, y, parts, starts, onset in series(seed)
            ]
            paired(data, pd.DataFrame(expected), keys)
        if (
            not np.isfinite(data.select_dtypes("number")).all().all()
            or (data[list(MOVES)] < 0).any().any()
        ):
            raise ValueError("Invalid replay results")
        if suite in SUITES:
            primary = primary_results(suite, data)
            primary.to_csv(
                root / f"{suite}_primary.csv", index=False, float_format="%.12g"
            )
            print(suite, primary.round(5).to_string(index=False), sep="\n")
        for task, part in data.groupby("task"):
            for period in ["", "_post"] if "onset" in keys else [""]:
                row = comparison(suite, task, part, period)
                counts = part[list(MOVES)]
                if suite in SUITES:
                    row["full_at_change"] = part.at_change.eq(3).sum()
                    if period:
                        counts = counts - part[["prior_" + m for m in MOVES]].set_axis(
                            MOVES, axis=1
                        )
                if (counts < 0).any().any():
                    raise ValueError("Update counts disagree with prefix")
                row.update(counts.sum().to_dict())
                row["revised"] = (counts.sum(axis=1) > 0).sum()
                summary.append(row)
    result = pd.DataFrame(summary)
    result.to_csv(root / "comparisons.csv", index=False, float_format="%.12g")
    print(
        result.loc[
            (result.period == "post") & result.suite.isin(SUITES),
            [
                "suite",
                "task",
                "rmse_ratio",
                "rmse_wins",
                "rmse_losses",
                "nll_wins",
                "nll_losses",
                "previous_nll",
                "birth_nll",
                "revised",
                *MOVES,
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
        "--suite", choices=(*PAST, *SUITES, "history", "all"), default="revision_dev"
    )
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--prepare", action="store_true")
    actions.add_argument("--verify", action="store_true")
    actions.add_argument("--score", type=Path)
    actions.add_argument("--report", type=Path)
    actions.add_argument("--check-chunks", type=Path)
    args = parser.parse_args()
    if (args.prepare or args.verify) and hasattr(
        lgb.AdaptiveRegimeFilter, "state_updates"
    ):
        parser.error("Use 9d5eb210 for reference forecasts")
    if args.check_chunks and args.suite != "revision_test":
        parser.error("Use revision_test for the chunk replay")
    if args.prepare and args.suite not in SUITES:
        parser.error("Prepare revision_dev or revision_test")
    if not args.report and not args.cache:
        parser.error("Supply a cache directory")
    if args.score:
        args.score.mkdir(parents=True, exist_ok=True)
    suites = (
        (*PAST, *SUITES)
        if args.suite == "all"
        else PAST
        if args.suite == "history"
        else (args.suite,)
    )
    if args.report:
        report(args.report, suites)
        return
    with ProcessPoolExecutor(args.workers) as pool:
        for suite in suites:
            run(args, suite, pool)


if __name__ == "__main__":
    main()
