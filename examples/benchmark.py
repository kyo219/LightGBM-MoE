"""Run the preregistered regression benchmark. See docs/moe/benchmark-protocol.ja.md."""

import argparse
import itertools
import json
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np
from benchmark_tasks import AUDIT, CONTROLS, SOURCES, TASKS, archive, control, load

import lightgbm_moe as lgb

CAPS = (512, 4096)
CHECKPOINTS = (128, 256, 512, 1024, 2048, 4096)
GRID = tuple(itertools.product((8, 24), (0.05, 0.15), (5, 30)))
MODELS = ("single", "pair", "moe")
FOLDS = {"bike": 4, "power": 4, "turbine": 3}


def cost(method, leaves):
    return {"single": leaves, "pair": 2 * leaves, "moe": 2 * leaves + 4}[method]


def models(method, config, x, y, rounds):
    leaves, rate, minimum = config
    params = {
        "objective": "regression",
        "num_threads": 1,
        "verbosity": -1,
        "seed": 917,
        "learning_rate": rate,
        "num_leaves": leaves,
        "min_data_in_leaf": minimum,
        "num_iterations": rounds,
        "force_col_wise": True,
    }
    if method == "moe":
        params.update(boosting="mixture", mixture_num_experts=2, mixture_gate_num_leaves=4)
    if method == "pair":
        params.update(bagging_fraction=0.8, bagging_freq=1)
    return [
        lgb.Booster(dict(params, seed=seed), lgb.Dataset(x, label=y))
        for seed in ((917, 918) if method == "pair" else (917,))
    ]


def predict(boosters, x):
    return np.mean([b.predict(x, num_threads=1) for b in boosters], axis=0)


def curve(method, config, data, train, valid, *, center=False):
    per_round = cost(method, config[0])
    offset = data.y[train].mean() if center else 0.0
    boosters = models(method, config, data.x[train], data.y[train] - offset, CHECKPOINTS[-1] // per_round)
    scores = []
    previous = 0
    for cap in CHECKPOINTS:
        end = cap // per_round
        for _ in range(previous, end):
            for b in boosters:
                b.update()
        pred = predict(boosters, data.x[valid]) + offset
        scores.append(np.sqrt(np.mean((pred - data.y[valid]) ** 2)))
        previous = end
    return scores


def search(method, data, split, *, center=False):
    scores = np.array([[curve(method, config, data, a, b, center=center) for a, b in split.inner] for config in GRID])
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite validation score")
    return scores.mean(axis=1)


def choose(scores, cap):
    # Sort by the budget first for exact ties.
    return min(
        (float(row[j]), checkpoint, config)
        for config, row in zip(GRID, scores, strict=True)
        for j, checkpoint in enumerate(CHECKPOINTS)
        if checkpoint <= cap
    )


def fit(method, data, split, choice, *, center=False):
    score, budget, config = choice
    rounds = budget // cost(method, config[0])
    x, test = data.x[split.train], data.x[split.test]
    start = perf_counter()
    offset = data.y[split.train].mean() if center else 0.0
    boosters = models(method, config, x, data.y[split.train] - offset, rounds)
    for _ in range(rounds):
        for b in boosters:
            b.update()
    fit_s = perf_counter() - start
    start = perf_counter()
    prediction = predict(boosters, test) + offset
    prediction_s = perf_counter() - start
    out = {method: prediction}
    if method == "moe":
        b = boosters[0]
        leaves = b._mixture_num_leaves()
        weights = b.predict_regime_proba(x).mean(axis=0)
        experts = b.predict_expert_pred(test) + offset
        gate = b.predict_regime_proba(test)
        np.testing.assert_allclose(prediction, (gate * experts).sum(axis=1), atol=1e-8)
        out["fixed"] = experts @ weights
    else:
        leaves = sum(tree["num_leaves"] for b in boosters for tree in b.dump_model()["tree_info"])
    if leaves > budget:
        raise ValueError(f"{leaves} actual leaves exceed budget {budget}")
    stats = {
        "inner_rmse": score,
        "budget": budget,
        "rounds": rounds,
        "leaves": leaves,
        "max_leaves": config[0],
        "rate": config[1],
        "min_rows": config[2],
        "fit_s": fit_s,
        "predict_s": prediction_s,
    }
    return out, stats


def baselines(data, split):
    tr, te = split.train, split.test
    x = np.column_stack([np.ones(len(data.y)), data.x])
    coef = np.linalg.lstsq(x[tr], data.y[tr], rcond=None)[0]
    return {
        "mean": np.full(len(te), data.y[tr].mean()),
        "linear": x[te] @ coef,
        **{name: values[te] for name, values in data.naive.items()},
    }


@lru_cache(maxsize=2)
def cached(name):
    return load(name)


def evaluate(name, fold, folder, center=False):
    if name in CONTROLS:
        data = control(name, 1801 + fold)
        split = data.splits[0]
    else:
        data = cached(name)
        split = data.splits[fold]
    if not np.isfinite(data.x).all() or not np.isfinite(data.y).all():
        raise ValueError(f"Invalid data in {name}")
    predictions = {}
    details = []
    curves = {}
    for method in MODELS:
        start = perf_counter()
        scores = search(method, data, split, center=center)
        curves[method] = (scores.tolist(), perf_counter() - start)
    for cap in CAPS:
        out = baselines(data, split)
        fits = {}
        for method in MODELS:
            scores, elapsed = curves[method]
            pred, stats = fit(method, data, split, choose(scores, cap), center=center)
            out.update(pred)
            fits[method] = dict(stats, search_s=elapsed)
        winner = "moe" if fits["moe"]["inner_rmse"] < fits["single"]["inner_rmse"] else "single"
        out["selected"] = out[winner]
        for label, pred in out.items():
            err = pred - data.y[split.test]
            if not np.isfinite(err).all():
                raise ValueError(f"Non-finite error for {label}")
            row = dict(
                task=name,
                fold=fold,
                cap=cap,
                centered=center,
                method=label,
                train=len(split.train),
                test=len(err),
                rmse=float(np.sqrt(np.mean(err**2))),
                mae=float(np.mean(np.abs(err))),
                selected=winner if label == "selected" else "",
                **fits.get(label, {}),
            )
            if data.rare is not None:
                rare = err[data.rare[split.test]]
                row.update(rare_n=len(rare), rare_rmse=float(np.sqrt(np.mean(rare**2))))
            details.append(row)
            predictions[f"{cap}_{label}"] = err**2
    path = Path(folder) / f"{name}-{fold}"
    path.with_suffix(".json").write_text(json.dumps([details, curves], allow_nan=False))
    np.savez(path.with_suffix(".npz"), blocks=split.blocks, **predictions)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--download", action="store_true", help="Download missing UCI archives, verify hashes and exit")
    p.add_argument("--tasks", nargs="+", choices=(*TASKS, *AUDIT), default=TASKS)
    p.add_argument("--jobs", type=int, default=1, help="Concurrent folds, one CPU thread per fit")
    p.add_argument("--center", action="store_true", help="Exploratory run with per-fit target centering")
    p.add_argument("--output", type=Path, default=Path("benchmark-output"))
    args = p.parse_args()
    if args.download:
        for name in args.tasks:
            if name in SOURCES or name in AUDIT:
                with archive(name, download=True):
                    print(f"{name} verified")
        return
    from benchmark_report import report

    tasks = list(dict.fromkeys(args.tasks))
    with tempfile.TemporaryDirectory() as folder:
        with ProcessPoolExecutor(args.jobs) as pool:
            jobs = {
                pool.submit(evaluate, name, i, folder, args.center): (name, i)
                for name in tasks
                for i in range(FOLDS.get(name, 5))
            }
            for completed, future in enumerate(as_completed(jobs), start=1):
                future.result()
                print(f"{completed}/{len(jobs)} {jobs[future]}", flush=True)
        report(
            Path(folder), args.output / ("centered" if args.center else "raw"), list(jobs.values()), GRID, CHECKPOINTS
        )


if __name__ == "__main__":
    main()
