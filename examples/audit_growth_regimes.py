"""Check the original native wheel and one update per structure proposal."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import lightgbm_moe as lgb
import numpy as np
import pandas as pd
from benchmark import CHECKPOINTS, cost, models, predict


def export(folder):
    from benchmark_growth_regimes import dataset, plan, synthetic

    folder.mkdir(parents=True)
    for i, job in enumerate(plan()):
        group, task, fold = job
        data = synthetic(task, fold) if group == "synthetic" else dataset(job)
        x, y, (a, v, c, t), _, _ = data
        np.savez(
            folder / f"{i:03}.npz",
            group=group,
            task=task,
            fold=fold,
            x=x,
            y=y,
            train=np.r_[a, v],
            calibration=c,
            test=t,
        )


def original(path):
    # No imports from newer versions of lightgbm_moe in this process.
    with np.load(path) as f:
        x, y, train, c, t = (
            f[name] for name in ("x", "y", "train", "calibration", "test")
        )
        row = {k: f[k].item() for k in ("group", "task", "fold")}
    offset = y[train].mean()
    size = cost("moe", 8)
    boosters = models(
        "moe", (8, 0.1, 20), x[train], y[train] - offset, CHECKPOINTS[-1] // size
    )
    best = np.inf
    for i in range(1, CHECKPOINTS[-1] // size + 1):
        boosters[0].update()
        if i in {n // size for n in CHECKPOINTS}:
            mse = np.mean((predict(boosters, x[c]) + offset - y[c]) ** 2)
            if mse < best:
                best = mse
                predictions = predict(boosters, x[t]) + offset
                rounds = i
    return {
        **row,
        "test": len(t),
        "original": np.sqrt(np.mean((predictions - y[t]) ** 2)),
        "original_rounds": rounds,
    }


def one_step(job):
    from benchmark_growth_regimes import KEY, MODES, recovery, rmse, synthetic
    from lightgbm_moe import _regime_growth as growth

    class SingleStep(growth._Search):
        def fit(self, r, mode, rounds):
            # A single weighted fit and posterior calculation. The next
            # split can still use that posterior, as in the full procedure.
            return super().fit(r, mode, 1)

    _, task, seed = job
    x, y, (a, v, c, t), truth, _ = synthetic(task, seed)
    with patch.object(growth, "_Search", SingleStep):
        model = lgb.fit_adaptive_regimes(
            x[a], y[a], validation=(x[v], y[v]), calibration=(x[c], y[c])
        )
    row = {**dict(zip(KEY, job, strict=True)), "test": len(t)}
    for mode, dist in zip(
        MODES,
        [
            model.predict_distribution(x[t]),
            model.filter().predict_then_observe(x[t], y[t]),
        ],
        strict=True,
    ):
        name = mode + "_once"
        row[name] = rmse(dist.mean - y[t])
        row[name + "_nll"] = -dist.logpdf(y[t]).mean()
        row[name + "_accuracy"], row[name + "_function"] = recovery(
            model, mode, dist, x, a, t, truth
        )
        row[name + "_count"] = model.selection[mode + "_count"]
        row[name + "_source"] = model.selection[mode + "_source"]
    return row


def inspect_losses(job):
    from benchmark_growth_regimes import KEY, MODES, dataset, replay, rmse
    from lightgbm_moe import _regime_growth as growth

    x, y, (a, v, c, t), _, starts = dataset(job)
    select = growth._select
    baselines = {}

    def capture(branches, features, labels, history, mode):
        baselines[mode] = branches[0]
        return select(branches, features, labels, history, mode)

    with patch.object(growth, "_select", capture):
        model = lgb.fit_adaptive_regimes(
            x[a], y[a], validation=(x[v], y[v]), calibration=(x[c], y[c])
        )
    previous = lgb.AdaptiveRegimeRegressor(
        baselines["static"], baselines["ordered"], []
    )
    rows = []
    for mode in MODES:
        candidates = [
            s for s in model.history if s["action"] == "select" and s["mode"] == mode
        ]
        for selected, predictor in ((False, previous), (True, model)):
            details = (
                next(s for s in candidates if s["accepted"])
                if selected
                else candidates[0]
            )
            dist = (
                predictor.predict_distribution(x[t])
                if mode == "static"
                else replay(predictor, x[t], y[t], starts[t])
            )
            rows.append(
                {
                    **dict(zip(KEY, job, strict=True)),
                    "mode": mode,
                    "selected": selected,
                    "source": details["source"],
                    "count": details["count"],
                    "confirmation": details["rmse"],
                    "confirmation_nll": details["nll"],
                    "test_rmse": rmse(dist.mean - y[t]),
                    "test_nll": -dist.logpdf(y[t]).mean(),
                }
            )
    return rows


def worst(root, workers):
    # Diagnostic only. Inspect the worst measured ratio to the published
    # two-state model in each task and each deployment mode.
    from benchmark_growth_regimes import KEY, MODES

    data = pd.read_csv(root / "folds.csv")
    chosen = set()
    for _, frame in data[data.group != "synthetic"].groupby("task"):
        for mode in MODES:
            i = (frame[mode] / frame["regimes_" + mode]).idxmax()
            chosen.add(tuple(frame.loc[i, KEY]))
    with ProcessPoolExecutor(workers) as pool:
        out = pd.DataFrame(
            [row for rows in pool.map(inspect_losses, sorted(chosen)) for row in rows]
        )
    check = out[out.selected].merge(data, on=KEY, validate="many_to_one")
    np.testing.assert_allclose(
        check.test_rmse,
        np.where(check["mode"] == "static", check.static, check.ordered),
    )
    out.to_csv(root / "failures.csv", index=False, float_format="%.12g")


def combine(root):
    from benchmark_growth_regimes import CASES, KEY, MODES, plan, rmse
    from report_expert_value import check, read, validate

    data = read(root / "folds.csv")
    prior = read(root / "original.csv")
    audit = read(root / "one_step.csv")
    validate(data, plan)
    validate(prior, plan)
    validate(audit, lambda: [j for j in plan() if j[0] == "synthetic"])
    paired = data.merge(prior, on=[*KEY, "test"], validate="one_to_one")
    check(len(paired) == len(data), "Original test size mismatch")
    print("Native max RMSE difference", (paired.native - paired.original).abs().max())
    print("Different selected budgets", (paired.rounds != paired.original_rounds).sum())
    paired = data.merge(audit, on=[*KEY, "test"], validate="one_to_one")
    check(len(paired) == len(audit), "Single-step test size mismatch")
    rows = []
    for task in CASES:
        f = paired[paired.task == task]
        for mode in MODES:
            once = mode + "_once"
            rows.append(
                {
                    "task": task,
                    "mode": mode,
                    "once": rmse(f[once]),
                    "full": rmse(f[mode]),
                    "once_function": rmse(f[once + "_function"]),
                    "full_function": rmse(f[mode + "_function"]),
                    "once_exact": (f[once + "_count"] == f.states).sum(),
                    "full_exact": (f[mode + "_count"] == f.states).sum(),
                    "nll_delta": (f[mode + "_nll"] - f[once + "_nll"]).mean(),
                }
            )
    table = pd.DataFrame(rows)
    table.to_csv(root / "refinement.csv", index=False, float_format="%.12g")
    print(table[table["mode"] == "ordered"].round(4).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--original",
        type=Path,
        help="Run under the pre-PR wheel, commit 3cba944c",
    )
    parser.add_argument("--export", type=Path)
    parser.add_argument("--failures", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if args.export:
        export(args.export)
    elif args.failures:
        worst(args.directory, args.workers)
    elif args.report_only:
        combine(args.directory)
    else:
        if args.original:
            if hasattr(lgb, "fit_experts"):
                raise RuntimeError("Activate the original pre-PR wheel")
            jobs = sorted(args.original.glob("*.npz"))
        else:
            from benchmark_growth_regimes import plan

            jobs = [j for j in plan() if j[0] == "synthetic"]
        method = original if args.original else one_step
        with ProcessPoolExecutor(args.workers) as pool:
            records = list(pool.map(method, jobs))
        filename = "original.csv" if args.original else "one_step.csv"
        pd.DataFrame(records).to_csv(
            args.directory / filename, index=False, float_format="%.16g"
        )
        print(lgb.__file__, len(records))
