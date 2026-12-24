"""Compare the same fitted model with and without online latent state creation."""

import argparse
import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import lightgbm_moe as lgb
import numpy as np
import pandas as pd
from benchmark_online_regimes import DEVELOPMENT, EVALUATIONS, batches, load, native
from benchmark_regimes import segments
from benchmark_without_em import MATCH, paired, rmse

CASES = (
    "stable",
    "spikes",
    "wider",
    "quieter",
    "temporary",
    "local_noise",
    "replacement",
    "recurring",
    "two_new",
    "fast",
)
EXTRA = {"pilot": range(92100, 92108), "test": range(96100, 96120)}
OLD = (*DEVELOPMENT, *EVALUATIONS)


def series(seed):
    """All scenarios share the same training data. All changes are confined to the test period."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(9296, 8))
    a, v, c, t = np.split(np.arange(len(x)), [3200, 4200, 5200])
    y = 1.4 * x[:, 0] - 0.8 * x[:, 1] + 0.6 * rng.normal(size=len(x))
    z = x[t]
    shift = rng.integers(650, 900)
    time = np.arange(len(t))
    changed = time >= shift
    new_noise = rng.normal(size=len(t))
    old = y[t]
    first = 2.8 * z[:, 2] - 1.7 * z[:, 3] + 1.1 + 1.35 * new_noise
    second = -2.1 * z[:, 2] + 1.8 * z[:, 4] - 0.8 + 0.35 * new_noise
    law = 1.4 * z[:, 0] - 0.8 * z[:, 1]
    switch = np.cumsum(rng.random(len(t)) < 0.025) % 2 == 1
    fast = np.cumsum(rng.random(len(t)) < 0.22) % 2 == 1
    wide = law + 1.7 * new_noise
    variants = {
        "stable": old,
        "spikes": old + (rng.random(len(t)) < 0.006) * new_noise * 12,
        "wider": wide,
        "quieter": law + 0.21 * new_noise,
        "temporary": np.where(time < shift + 1400, wide, old),
        "local_noise": np.where(z[:, 5] > 0.3, wide, old),
        "replacement": first,
        "recurring": np.where(switch, first, old),
        "two_new": np.where(switch, first, second),
        "fast": np.where(fast, first, old),
    }
    for task in CASES:
        outcome = y.copy()
        outcome[t] = np.where(changed, variants[task], old)
        yield (
            ("synthetic", task, seed),
            x,
            outcome,
            (a, v, c, t),
            np.zeros(len(x), bool),
            int(shift),
        )


def evaluate(
    model, x, y, starts, mode, skip=0, *, track_trees=False, track_updates=False
):
    means, logp, covered, widths = [], [], [], []
    laws = []
    updates = {}
    for block in segments(np.arange(len(y)), starts):
        stream = model.filter()
        d = stream.predict_then_observe(x[block], y[block])
        means.extend(d.mean)
        logp.extend(d.logpdf(y[block]))
        pit = d.cdf(y[block])
        covered.extend((0.05 <= pit) & (pit <= 0.95))
        if skip:
            lo, hi = d.interval(0.90)
            widths.extend(hi - lo)
        if mode == "birth":
            laws.extend(stream.states)
            if track_updates:
                for move, count in stream.state_updates.items():
                    updates[move] = updates.get(move, 0) + count
    row = {
        mode: rmse(np.asarray(means) - y),
        mode + "_nll": -np.mean(logp),
        mode + "_coverage90": np.mean(covered),
    }
    if skip:
        row.update(
            {
                mode + "_post": rmse(np.asarray(means)[skip:] - y[skip:]),
                mode + "_post_nll": -np.mean(logp[skip:]),
                mode + "_post_coverage90": np.mean(covered[skip:]),
                mode + "_post_width": np.mean(widths[skip:]),
            }
        )
    if mode == "birth":
        row.update(
            states=len(laws),
            regressions=sum(law["kind"] == "regression" for law in laws),
            first=min((law["created_at"] for law in laws), default=0),
        )
        row.update(updates)
        if track_trees:
            trees = [law["created_at"] for law in laws if law["kind"] == "tree"]
            row.update(trees=len(trees), first_tree=min(trees, default=0))
    return row


def prepare(args, generate=series):
    path, seed = args
    cases = []
    for job, x, y, parts, starts, onset in generate(seed):
        a, v, c, t = parts
        if not cases:
            model = lgb.fit_adaptive_regimes(
                x[a], y[a], validation=(x[v], y[v]), calibration=(x[c], y[c])
            )
            history = y[: t[0]]
        else:
            np.testing.assert_array_equal(history, y[: t[0]])
        row = native.identity(job, x, y, parts, starts)
        row["onset"] = onset
        row.update(evaluate(model, x[t], y[t], starts[t], "previous", onset))
        cases.append((row, x[t], y[t], starts[t]))
    with path.open("wb") as out:
        pickle.dump((model, cases), out, protocol=5)


def score(args):
    path, jobs, baseline = args
    model, cases = load(path, jobs)
    result = []
    for row, x, y, starts in cases:
        result.append(
            {
                **row,
                **evaluate(
                    model,
                    x,
                    y,
                    starts,
                    "previous" if baseline else "birth",
                    row.get("onset", 0),
                ),
            }
        )
    return result


def run(suite, args, pool):
    path = args.cache / suite
    if suite in EXTRA:
        tasks = [
            (
                path / f"{i:03d}.pkl",
                [("synthetic", name, seed) for name in CASES],
                args.verify,
            )
            for i, seed in enumerate(EXTRA[suite])
        ]
        if args.prepare:
            path.mkdir(parents=True, exist_ok=True)
            list(
                pool.map(
                    prepare,
                    [
                        (task[0], seed)
                        for task, seed in zip(tasks, EXTRA[suite], strict=True)
                    ],
                )
            )
            return
    else:
        tasks = [
            (path / f"{i:03d}.pkl", group, args.verify)
            for i, group in enumerate(batches(suite))
        ]
    rows = []
    for i, results in enumerate(pool.map(score, tasks), 1):
        rows.extend(results)
        if i % 20 == 0 or i == len(tasks):
            print(suite, i, len(tasks), flush=True)
    data = pd.DataFrame(rows)
    if args.verify:
        source = pd.read_csv(native.BASE / "online_revision" / f"{suite}.csv")
        for metric in ("", "_nll", "_coverage90"):
            check = paired(
                data[[*MATCH, "previous" + metric]], source[[*MATCH, "online" + metric]]
            )
            np.testing.assert_allclose(
                check["previous" + metric],
                check["online" + metric],
                rtol=1e-10,
                atol=1e-11,
            )
        return
    if suite in OLD:
        archive = pd.read_csv(native.BASE / "online_revision" / f"{suite}.csv")
        cols = ["online", "online_nll", "online_coverage90"]
        data = paired(
            data[
                [
                    *MATCH,
                    "birth",
                    "birth_nll",
                    "birth_coverage90",
                    "states",
                    "regressions",
                    "first",
                ]
            ],
            archive[[*MATCH, *cols]].rename(
                columns={c: c.replace("online", "previous") for c in cols}
            ),
        )
    data.to_csv(args.score / f"{suite}.csv", index=False, float_format="%.17g")


def validate(suite, data):
    if suite in EXTRA:
        expected = []
        for seed in EXTRA[suite]:
            for job, x, y, parts, starts, onset in series(seed):
                expected.append(
                    {**native.identity(job, x, y, parts, starts), "onset": onset}
                )
        paired(data, pd.DataFrame(expected), [*MATCH, "onset"])
    else:
        source = pd.read_csv(native.BASE / "online_revision" / f"{suite}.csv")
        for metric in ("", "_nll", "_coverage90"):
            check = paired(
                data[[*MATCH, "previous" + metric]], source[[*MATCH, "online" + metric]]
            )
            np.testing.assert_allclose(
                check["previous" + metric],
                check["online" + metric],
                rtol=1e-10,
                atol=1e-11,
            )
    for key in data:
        if key.startswith(("birth", "previous")):
            if not np.isfinite(data[key]).all():
                raise ValueError(f"Invalid {key}")
            if key.endswith("coverage90") and not data[key].between(0, 1).all():
                raise ValueError(f"Invalid {key}")
    if (
        not data.regressions.between(0, data.states).all()
        or not data["first"].between(0, data.test).all()
    ):
        raise ValueError("Invalid state counts")


def comparison(suite, name, part, period):
    size = part.test if not period else part.test - part.onset

    def average(key):
        return np.average(part[key], weights=size)

    a, b = "birth" + period, "previous" + period
    score = {
        "suite": suite,
        "task": name,
        "period": period.lstrip("_") or "full",
        "folds": len(part),
        "with_states": (part.states > 0).sum(),
        "with_regression": (part.regressions > 0).sum(),
    }
    for field, key in (("rmse", ""), ("nll", "_nll")):
        delta = part[a + key] - part[b + key]
        score[field + "_wins"] = (delta < -1e-9).sum()
        score[field + "_ties"] = (abs(delta) <= 1e-9).sum()
        score[field + "_losses"] = (delta > 1e-9).sum()
        score[field + "_worst_delta"] = delta.max()
        score[field + "_worst_fold"] = part.loc[delta.idxmax(), "fold"]
    for field in ("previous", "birth"):
        key = field + period
        score[field + "_rmse"] = native.pooled(part[key], size)
        score[field + "_nll"] = average(key + "_nll")
        score[field + "_coverage90"] = average(key + "_coverage90")
        if period:
            score[field + "_width"] = average(key + "_width")
    score["rmse_ratio"] = score["birth_rmse"] / score["previous_rmse"]
    return score


def report(suites, root):
    rows = []
    for suite in suites:
        data = pd.read_csv(root / f"{suite}.csv")
        validate(suite, data)
        for name, part in data.groupby("task"):
            rows.append(comparison(suite, name, part, ""))
            if suite in EXTRA:
                rows.append(comparison(suite, name, part, "_post"))
    table = pd.DataFrame(rows)
    table.to_csv(root / "comparisons.csv", index=False, float_format="%.12g")
    print(table[table.period == "post"].round(4).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "cache",
        type=Path,
        nargs="?",
        help="Only use trusted caches produced by this study",
    )
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument(
        "--suite", choices=(*OLD, *EXTRA, "old", "all"), default="pilot"
    )
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--prepare", action="store_true")
    actions.add_argument("--verify", action="store_true")
    actions.add_argument("--report", type=Path)
    actions.add_argument("--score", type=Path)
    args = parser.parse_args()
    if args.prepare and (
        args.suite not in EXTRA or hasattr(lgb.AdaptiveRegimeFilter, "states")
    ):
        parser.error("Prepare pilot or test with ed94ca42")
    if not args.report and not args.cache:
        parser.error("Supply a cache folder")
    if args.verify and (
        args.suite not in (*OLD, "old") or hasattr(lgb.AdaptiveRegimeFilter, "states")
    ):
        parser.error("Verify old suites with ed94ca42")
    if args.score:
        args.score.mkdir(parents=True, exist_ok=True)
    suites = (
        (*OLD, *EXTRA)
        if args.suite == "all"
        else OLD
        if args.suite == "old"
        else (args.suite,)
    )
    if args.report:
        report(suites, args.report)
        return
    with ProcessPoolExecutor(args.workers) as pool:
        for suite in suites:
            run(suite, args, pool)


if __name__ == "__main__":
    main()
