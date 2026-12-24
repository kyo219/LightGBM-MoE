"""Ablate residual discovery under paired starts."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import lightgbm_moe as lgb
import numpy as np
import pandas as pd
from residual_discovery import grow
from switching_tasks import load


def run(job):
    task, fold = job
    d = load("visible" if task in ("masked", "curved", "late") else task, fold)
    split = d.splits[0]
    y = d.y.copy()
    state = d.state.copy()
    if task == "masked":
        y += 30 * d.x[:, 2]
    if task == "curved":
        # Two disjoint outer regions, no single linear boundary.
        state = abs(d.x[:, 3]) > 0.67
        y += 6 * (state.astype(float) - d.state) * d.x[:, 1]
    features = d.x
    if task == "late":
        features = np.column_stack([d.x, (d.x[:, 2] > 0).astype(float)])
        y += 200 * features[:, -1]
    x, train = features[split.train], y[split.train]
    rng = np.random.default_rng(5050 + fold)
    rows = []
    for init, start in [
        ("uniform", np.full(len(x), 0.5)),
        ("random", rng.integers(0, 2, len(x))),
        ("kmeans", None),
        ("auto", None),
    ]:
        for strategy in (
            ("baseline", "probe", "raw", "once")
            if task in ("masked", "late")
            else ("baseline", "probe")
        ):
            params = {
                "boosting": "mixture",
                "objective": "regression",
                "mixture_init": "auto" if init == "auto" else "kmeans_features",
                "seed": 917,
                "verbosity": -1,
                "num_threads": 1,
                "force_col_wise": True,
                "num_leaves": 8,
                "min_data_in_leaf": 5,
                "learning_rate": 0.15,
                "num_iterations": 204,
            }
            m = lgb.Booster(params, lgb.Dataset(x, label=train))
            checks = () if strategy == "baseline" else (16, 40, 80)
            if strategy == "once":
                checks = (16,)
            events = grow(m, x, train, 204, start, checks, raw=strategy == "raw")
            if task == "late":
                prefix = m.predict(features[split.test], num_iteration=40)
                if strategy == "baseline":
                    baseline_prefix = prefix
                elif not any(ok and t < 40 for t, g, j, ok in events):
                    np.testing.assert_array_equal(prefix, baseline_prefix)
            r = m.get_responsibilities()[:, 1]
            if init == "uniform" and not any(ok for t, g, j, ok in events):
                np.testing.assert_array_equal(r, 0.5)
            assert m.current_iteration() == 204
            p = m.predict_regime_proba(features[split.test])[:, 1]
            reverse = np.mean((r > 0.5) == state[split.train]) < 0.5
            acc = np.mean(((p > 0.5) ^ reverse) == state[split.test])
            pred = m.predict(features[split.test])
            rmse = np.mean((pred - y[split.test]) ** 2) ** 0.5
            if fold % 10 == 0:
                restored = lgb.Booster(model_str=m.model_to_string())
                np.testing.assert_allclose(
                    restored.predict(features[split.test]), pred, atol=1e-9
                )
            rows.append(
                {
                    "task": task,
                    "fold": fold,
                    "init": init,
                    "method": strategy,
                    "rmse": rmse,
                    "accuracy": acc if task != "constant" else np.nan,
                    "triggers": "|".join(str(t) for t, g, j, ok in events if ok),
                    "gains": "|".join(f"{g:.4f}" for t, g, j, ok in events),
                    "axes": "|".join(str(j) for t, g, j, ok in events),
                }
            )
    return rows


def real_runs():
    source = (
        Path(__file__).resolve().parents[1] / "bench_results/switching_v1/folds.csv"
    )
    table = pd.read_csv(source)
    rows = []
    for row in table.query(
        "method == 'moe' and task in ['metro', 'metro_current', 'office', 'gnp']"
    ).itertuples():
        d = load(row.task, 0)
        s = d.splits[row.fold]
        x, y = d.x[s.train], d.y[s.train]
        params = {
            "boosting": "mixture",
            "objective": "regression",
            "seed": 917,
            "verbosity": -1,
            "num_threads": 1,
            "force_col_wise": True,
            "num_leaves": int(row.max_leaves),
            "min_data_in_leaf": int(row.min_rows),
            "learning_rate": row.rate,
            "num_iterations": int(row.rounds),
        }
        for name, checks in [("baseline", ()), ("probe", (16, 40, 80))]:
            m = lgb.Booster(params, lgb.Dataset(x, label=y))
            history = grow(m, x, y, int(row.rounds), checks=checks)
            err = m.predict(d.x[s.test]) - d.y[s.test]
            rmse = np.sqrt(np.mean(err**2))
            if name == "baseline":
                np.testing.assert_allclose(rmse, row.rmse, rtol=1e-6)
            rows.append(
                {
                    "task": row.task,
                    "fold": row.fold,
                    "method": name,
                    "rounds": int(row.rounds),
                    "rmse": rmse,
                    "triggers": "|".join(str(t) for t, g, j, ok in history if ok),
                    "gains": "|".join(f"{g:.4f}" for t, g, j, ok in history),
                }
            )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--first", type=int, default=200)
    ap.add_argument("--count", type=int, default=10)
    ap.add_argument("--out", type=Path, default=Path("discovery.csv"))
    ap.add_argument("--real", action="store_true")
    ap.add_argument("--late", action="store_true")
    args = ap.parse_args()
    if args.real:
        real_runs().to_csv(args.out, index=False)
        raise SystemExit
    jobs = [
        (task, i)
        for task in ("visible", "masked", "curved", "constant", "latent")
        for i in range(args.first, args.first + args.count)
    ]
    if args.late:
        jobs = [("late", i) for i in range(args.first, args.first + args.count)]
    with ProcessPoolExecutor(4) as pool:
        df = pd.DataFrame([row for batch in pool.map(run, jobs) for row in batch])
    df.to_csv(args.out, index=False)
