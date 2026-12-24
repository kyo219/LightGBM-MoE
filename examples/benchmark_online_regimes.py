"""Paired prequential evaluation of post-deployment regime discovery."""

import argparse
import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import benchmark_adaptive_stream as drift
import benchmark_native_challenge as native
import lightgbm_moe as lgb
import numpy as np
import pandas as pd
from benchmark_regimes import segments
from benchmark_without_em import KEY, MATCH, paired, rmse

DEVELOPMENT = ("fresh", "drift", "replay")
SEEDS = range(79000, 79005)
EVALUATIONS = {"holdout": SEEDS, "replication": range(89100, 89110)}
SWITCHING = (*native.BINARY, *native.MULTIPLE)
MIXED = ("mixed_stable", "mixed_slope", "mixed_ramp")
LEGACY = ("fixed", "adaptive_stream")


def batches(suite):
    """One fit per sequence of identical pre-deployment data."""
    if suite in EVALUATIONS:
        groups = [(case,) for case in SWITCHING] + [drift.CASES, MIXED]
        return [
            [("synthetic", case, i) for case in group]
            for group in groups
            for i in EVALUATIONS[suite]
        ]
    if suite == "drift":
        return [
            *([("synthetic", case, i) for case in drift.CASES] for i in drift.SEEDS),
            *([job] for job in drift.jobs() if job[0] == "air"),
        ]
    return [[job] for job in native.jobs(suite)]


def mixed(task, seed):
    """A persistent hidden slope and a second relation appearing only at deployment."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(12000, 7))
    jumps = rng.integers(1, 3, size=len(x)) * (rng.random(len(x)) < 0.033)
    jumps[0] = rng.integers(3)
    state = np.cumsum(jumps) % 3
    y = np.array([-2.5, 0.5, 2.5])[state] * x[:, 1] + x[:, 2]
    y += rng.normal(scale=0.55, size=len(x))
    parts = np.split(np.arange(len(x)), [4000, 5000, 7000])
    t = parts[-1]
    clock = np.arange(len(t))
    slope = -3.0 * (x[t, 5] < -0.45) * x[t, 4]
    if task == "mixed_slope":
        y[t] += (clock >= 913) * slope
    elif task == "mixed_ramp":
        ramp = np.clip((clock - 913) / 1000, 0, 1)
        y[t] += np.where(clock < 3317, ramp, -1) * slope
    return x, y, parts, np.zeros(len(x), bool)


def sample(suite, job):
    if suite in EVALUATIONS and job[1] in MIXED:
        return mixed(*job[1:])
    if suite == "drift" or (suite in EVALUATIONS and job[1] in drift.CASES):
        x, y, parts = drift.inputs(job)
        return x, y, parts, np.zeros(len(y), bool)
    return native.sample(job)


def evaluate(model, x, y, starts, mode):
    means, logp, covered = [], [], []
    count = 0
    for block in segments(np.arange(len(y)), starts):
        stream = model.filter()
        d = stream.predict_then_observe(x[block], y[block])
        means.append(d.mean)
        logp.append(d.logpdf(y[block]))
        # Equal-tailed intervals of a continuous mixture need no quantile inversion.
        pit = d.cdf(y[block])
        covered.append((0.05 <= pit) & (pit <= 0.95))
        if mode == "online":
            count += stream.discoveries
    return {
        mode: rmse(np.concatenate(means) - y),
        mode + "_nll": -np.concatenate(logp).mean(),
        mode + "_coverage90": np.concatenate(covered).mean(),
        **({"discoveries": count} if mode == "online" else {}),
    }


def prepare(args):
    path, suite, jobs = args
    if path.exists():
        return [row for row, *_ in load(path, jobs)[1]]
    cases = []
    for job in jobs:
        x, y, parts, starts = sample(suite, job)
        a, v, c, t = parts
        if not cases:
            opts = {"validation": (x[v], y[v]), "calibration": (x[c], y[c])}
            model = lgb.fit_adaptive_regimes(x[a], y[a], **opts)
            if suite in EVALUATIONS:
                old = lgb.fit_experts(x[a], y[a], **opts)
            fit_x, fit_y = x, y[: t[0]]
        else:
            np.testing.assert_array_equal(x, fit_x)
            np.testing.assert_array_equal(y[: t[0]], fit_y)
        row = native.identity(job, x, y, parts, starts)
        row.update(evaluate(model, x[t], y[t], starts[t], "frozen"))
        if suite in EVALUATIONS:
            row["fixed"] = rmse(old.predict(x[t]) - y[t])
            pred = old.adaptive_stream().predict_then_observe(x[t], y[t])
            row["adaptive_stream"] = rmse(pred - y[t])
        cases.append((row, x[t], y[t], starts[t]))
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as out:
        pickle.dump((model, cases), out, protocol=5)
    tmp.replace(path)
    return [row for row, *_ in cases]


def load(path, jobs):
    """Only read trusted scratch files created by --prepare."""
    with path.open("rb") as src:
        model, cases = pickle.load(src)
    if [tuple(row[k] for k in KEY) for row, *_ in cases] != jobs:
        raise ValueError(f"Unexpected splits in {path}")
    return model, cases


def score(args):
    path, _, jobs = args
    model, cases = load(path, jobs)
    return [
        {**row, **evaluate(model, x, y, starts, "online")}
        for row, x, y, starts in cases
    ]


def validate(suite, data):
    """Reconcile the old wheel, each data digest, and the archived comparisons."""
    if suite in EVALUATIONS:
        expected = [
            native.identity(job, *sample(suite, job))
            for group in batches(suite)
            for job in group
        ]
        data = paired(data, pd.DataFrame(expected))
    else:
        root = native.BASE / "without_em"
        names = ["ordered"]
        if suite == "drift":
            baseline = pd.read_csv(root / "drift.csv")
        else:
            orig = native.combine(native.BASE / "native_challenge", suite)
            names += ["ordered_nll", "ordered_coverage90"]
            legacy = pd.read_csv(root / f"legacy_{suite}.csv")
            baseline = paired(orig[MATCH + names], legacy)
        other = baseline[[*MATCH, *names, *LEGACY]]
        if "fixed" in data:
            # A saved score table must also agree with the original additive rows.
            other = other.rename(columns={c: c + "_ref" for c in LEGACY})
            names = [*names, *(c + "_ref" for c in LEGACY)]
        data = paired(data, other)
        for key in names:
            field = key.replace("ordered", "frozen").removesuffix("_ref")
            np.testing.assert_allclose(data[field], data[key], rtol=1e-11, atol=1e-12)
        data = data.drop(columns=names)

    modes = ["frozen"]
    if "online" in data:
        modes.append("online")
        n = data.discoveries
        if not (n.between(0, data.test) & (n % 1 == 0)).all():
            raise ValueError("Invalid discovery count")
    if "first" in data:
        modes.append("first")
    points = [*modes, *LEGACY]
    if not np.isfinite(data[points]).all().all() or (data[points] <= 0).any().any():
        raise ValueError("Invalid RMSE")
    for mode in modes:
        coverage = data[mode + "_coverage90"]
        if (
            not coverage.between(0, 1).all()
            or not np.isfinite(data[mode + "_nll"]).all()
        ):
            raise ValueError("Invalid predictive score")
    return data


def comparison(suite, scope, data, mode, ref):
    result = native.metrics(suite, scope, data, mode, ref)
    tasks = [part for _, part in data.groupby("task")]

    def macro(name):
        return np.mean([np.average(g[name], weights=g.test) for g in tasks])

    if len(tasks) == 1:
        result["rmse"] = native.pooled(data[mode], data.test)
        result["reference_rmse"] = native.pooled(data[ref], data.test)
    result["nll"] = macro(mode + "_nll")
    result["coverage90"] = macro(mode + "_coverage90")
    if ref in ("frozen", "first"):
        result["nll_difference"] = result["nll"] - macro(ref + "_nll")
        result["coverage90_difference"] = result["coverage90"] - macro(
            ref + "_coverage90"
        )
    if mode == "online":
        result["discoveries"] = data.discoveries.sum()
        result["folds_with_discoveries"] = (data.discoveries > 0).sum()
    return result


def report(root, suites):
    rows = []
    for suite in suites:
        data = pd.read_csv(root / f"{suite}.csv")
        if "online" not in data:
            raise ValueError("Missing online scores")
        data = validate(suite, data)
        references = list(LEGACY)
        if suite in ("fresh", "replay"):
            original = pd.read_csv(native.BASE / "native_challenge" / "original.csv")
            keys = [*KEY, "test", "dataset_sha256"]
            extra = ["original", "original_lag"]
            data = paired(
                data, original.loc[original.suite == suite, keys + extra], keys
            )
            references.extend(extra)
        scopes = {"all": data}
        if suite == "drift" or suite in EVALUATIONS:
            focus = ("slope", "rare", "steps", "both", "flip")
            scopes["new_relations"] = data[data.task.isin(focus)]
        if suite in EVALUATIONS:
            for k, names in [
                ("switching", SWITCHING),
                ("drift", drift.CASES),
                ("mixed", MIXED),
            ]:
                scopes[k] = data[data.task.isin(names)]
        else:
            scopes["synthetic"] = data[data.group == "synthetic"]
            scopes["measured"] = data[data.group != "synthetic"]
        for name, part in [*scopes.items(), *data.groupby("task")]:
            if "first" in part:
                rows.append(comparison(suite, name, part, "online", "first"))
                rows.append(comparison(suite, name, part, "first", "adaptive_stream"))
            rows.append(comparison(suite, name, part, "online", "frozen"))
            for ref in references:
                for mode in ("online", "frozen"):
                    rows.append(comparison(suite, name, part, mode, ref))
    frame = pd.DataFrame(rows)
    frame.to_csv(root / "comparisons.csv", index=False, float_format="%.12g")
    print(frame[frame.scope == "all"].round(5).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "cache", type=Path, nargs="?", help="Trusted local scratch directory"
    )
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument(
        "--suite",
        choices=(*DEVELOPMENT, *EVALUATIONS, "all", "revision"),
        help="Default: three development suites",
    )
    parser.add_argument(
        "--first",
        type=Path,
        help="Pair --score with the original discovery version on these splits",
    )
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument(
        "--prepare", action="store_true", help="Fit with the pre-discovery package"
    )
    actions.add_argument(
        "--score", type=Path, metavar="RESULTS", help="Score with discovery enabled"
    )
    actions.add_argument(
        "--report", type=Path, metavar="RESULTS", help="Recompute comparisons from CSVs"
    )
    args = parser.parse_args()
    suites = DEVELOPMENT
    if args.suite == "all":
        suites = (*DEVELOPMENT, "holdout")
    elif args.suite == "revision":
        suites = (*DEVELOPMENT, *EVALUATIONS)
    elif args.suite:
        suites = (args.suite,)
    if args.first and not args.score:
        parser.error("--first requires --score")
    if args.report:
        report(args.report, suites)
        return
    if args.cache is None:
        parser.error("Supply a cache directory")
    if args.prepare and hasattr(lgb.AdaptiveRegimeFilter, "discoveries"):
        parser.error("--prepare needs the pre-discovery package")
    if args.score:
        args.score.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        for suite in suites:
            folder = args.cache / suite
            if args.prepare:
                folder.mkdir(parents=True, exist_ok=True)
            tasks = [
                (folder / f"{i:03}.pkl", suite, g) for i, g in enumerate(batches(suite))
            ]
            rows = []
            for i, result in enumerate(
                pool.map(prepare if args.prepare else score, tasks), 1
            ):
                rows.extend(result)
                if i % 5 == 0 or i == len(tasks):
                    print(suite, i, len(tasks), flush=True)
            data = validate(suite, pd.DataFrame(rows))
            if args.first:
                original = validate(suite, pd.read_csv(args.first / f"{suite}.csv"))
                for key in ("frozen", *LEGACY):
                    check = paired(data[[*MATCH, key]], original[[*MATCH, key]])
                    np.testing.assert_allclose(
                        check[key + "_x"], check[key + "_y"], rtol=1e-11, atol=1e-12
                    )
                names = {
                    "online": "first",
                    "online_nll": "first_nll",
                    "online_coverage90": "first_coverage90",
                    "discoveries": "first_discoveries",
                }
                data = paired(data, original[[*MATCH, *names]].rename(columns=names))
            if args.score:
                data.to_csv(
                    args.score / f"{suite}.csv", index=False, float_format="%.17g"
                )


if __name__ == "__main__":
    main()
