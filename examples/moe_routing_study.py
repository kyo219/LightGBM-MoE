"""Paired routing study. Run with PYTHONPATH=python-package python examples/moe_routing_study.py."""

import argparse
import csv
import itertools
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

import lightgbm_moe as lgb

BUDGET = 720
SEEDS = range(101, 111)
METHODS = ("single", "ensemble", "uniform", "kmeans_features", "interaction")


def generate(task, seed):
    if task in ("vix", "gdp", "synthetic"):
        import benchmark

        if task == "synthetic":
            return benchmark.generate_synthetic_data(seed=seed)
        cache = "vix_VIX.csv" if task == "vix" else "fred_GDPC1.csv"
        if not (Path(__file__).parent / "data_cache" / cache).is_file():
            raise FileNotFoundError(cache)
        return benchmark.generate_vix_data() if task == "vix" else benchmark.generate_fred_gdp_data()
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(4000, 6))
    gate = x[:, 0] > 0
    if task == "shifted":
        gate = x[:, 4] > 0.45
    elif task == "oblique":
        gate = (x[:, 0] + x[:, 3]) > 0
    elif task == "tilted":
        gate = x[:, 5] - 0.6 * x[:, 3] > 0.35
    elif task == "soft":
        gate = rng.random(len(x)) < 1 / (1 + np.exp(-2 * (x[:, 0] + x[:, 3])))
    elif task == "control":
        gate = np.ones(len(x), dtype=bool)
    elif task != "switch":
        raise ValueError(task)
    y = 3 * np.where(gate, x[:, 1], -x[:, 1]) + x[:, 2] + rng.normal(scale=0.5, size=len(x))
    return x, y, gate.astype(int) if task != "control" else None


def fit(x, y, seed, method, leaves, *, rate, k=2, gate_leaves=2, rounds=None, frozen=False):
    params = {
        "objective": "regression",
        "verbosity": -1,
        "min_data_in_leaf": 5,
        "num_threads": 1,
        "num_leaves": leaves,
        "learning_rate": rate,
    }
    members = k if method == "ensemble" else 1
    cost = members * leaves
    if method not in ("single", "ensemble"):
        params.update(
            boosting="mixture",
            mixture_init=method.removesuffix("+mse"),
            mixture_gate_mse_weight=float(method.endswith("+mse")),
            mixture_num_experts=k,
            mixture_gate_num_leaves=gate_leaves,
            mixture_gate_learning_rate=rate,
        )
        cost = k * (leaves + gate_leaves)
        if frozen:
            params["mixture_warmup_iters"] = BUDGET
    elif members > 1:
        params["feature_fraction"] = 0.85
    return [
        lgb.train(
            {**params, "seed": seed + 1009 * j}, lgb.Dataset(x, label=y), num_boost_round=rounds or BUDGET // cost
        )
        for j in range(members)
    ]


def rmse(y, pred):
    return float(np.sqrt(np.mean((y - pred) ** 2)))


def evaluate(models, train_x, x, y, *, train_g, g):
    pred = np.mean([m.predict(x) for m in models], axis=0)
    out = {"rmse": rmse(y, pred)}
    model = models[0]
    if not model.is_mixture():
        out["leaves"] = sum(t["num_leaves"] for m in models for t in m.dump_model()["tree_info"])
        return out
    out["leaves"] = model._mixture_num_leaves()
    prob = model.predict_regime_proba(x)
    f = model.predict_expert_pred(x)
    np.testing.assert_allclose(pred, (prob * f).sum(axis=1), atol=1e-10)
    out.update(
        uniform_rmse=rmse(y, f.mean(axis=1)),
        hard_rmse=rmse(y, f[np.arange(len(y)), prob.argmax(axis=1)]),
        confidence=prob.max(axis=1).mean(),
    )
    if g is not None and model.num_experts() == 2:
        # Map interchangeable expert IDs using training rows only. Never used in fitting or selection.
        routing = model.predict_regime(train_x)
        flip = np.mean(routing == train_g) < 0.5
        aligned = g ^ int(flip)
        out.update(
            accuracy=np.mean(prob.argmax(axis=1) == aligned), true_gate_rmse=rmse(y, f[np.arange(len(y)), aligned])
        )
    return out


def grid(method):
    if method in ("single", "ensemble"):
        return itertools.product([4, 8, 12, 20], [0.1, 0.2, 0.3], [2])
    return itertools.product([4, 6], [0.1, 0.2, 0.3], [2, 4])


def study(task, seed, methods=METHODS):
    x, y, g = generate(task, seed)
    valid, test = int(len(x) * 0.6), int(len(x) * 0.8)
    gap = int(task in ("vix", "gdp"))
    reference = None
    for method in methods:
        scores = []
        for leaves, rate, gate_leaves in grid(method):
            models = fit(x[: valid - gap], y[: valid - gap], seed, method, leaves, rate=rate, gate_leaves=gate_leaves)
            pred = np.mean([m.predict(x[valid : test - gap]) for m in models], axis=0)
            scores.append((rmse(y[valid : test - gap], pred), leaves, rate, gate_leaves))
        score, leaves, rate, gate_leaves = min(scores)
        start = perf_counter()
        models = fit(x[: test - gap], y[: test - gap], seed, method, leaves, rate=rate, gate_leaves=gate_leaves)
        elapsed = perf_counter() - start
        result = evaluate(
            models,
            x[: test - gap],
            x[test:],
            y[test:],
            train_g=None if g is None else g[: test - gap],
            g=None if g is None else g[test:],
        )
        assert result["leaves"] <= BUDGET
        row = {
            "task": task,
            "seed": seed,
            "method": method,
            "valid_rmse": score,
            "num_leaves": leaves,
            "learning_rate": rate,
            "gate_leaves": gate_leaves if models[0].is_mixture() else "",
            "train_ms": 1000 * elapsed,
            **result,
        }
        if method == "interaction":
            reference = row
        if "interaction+mse" in methods and models[0].is_mixture():
            fixed_control(row, reference, x, y, test, gap=gap)
        controls(row, x, y, test, gap)
        yield row


def fixed_control(row, reference, x, y, test, *, gap):
    """Change only the gate loss and boundary search at the baseline validation choice."""
    params = ("num_leaves", "learning_rate", "gate_leaves")
    if all(row[key] == reference[key] for key in params):
        row["fixed_config_rmse"] = row["rmse"]
        return
    model = fit(
        x[: test - gap],
        y[: test - gap],
        int(row["seed"]),
        row["method"],
        int(reference["num_leaves"]),
        rate=float(reference["learning_rate"]),
        gate_leaves=int(reference["gate_leaves"]),
    )[0]
    row["fixed_config_rmse"] = rmse(y[test:], model.predict(x[test:]))


def controls(row, x, y, test, gap):
    """Reuse validation choices. Neither counterfactual selects on test scores."""
    method = row["method"]
    if method not in ("single", "interaction", "projected_interaction"):
        return
    leaves = int(row["num_leaves"])
    rate = float(row["learning_rate"])
    seed = int(row["seed"])
    if method != "single":
        options = {"gate_leaves": int(row["gate_leaves"]), "frozen": True}
        key = "frozen_rmse"
    else:
        options = {"rounds": 2 * BUDGET // leaves}
        key = "double_budget_rmse"
    other = fit(x[: test - gap], y[: test - gap], seed, method, leaves, rate=rate, **options)
    row[key] = rmse(y[test:], other[0].predict(x[test:]))


def diagnostic():
    for seed in (17, 42, 73):
        x, y, g = generate("switch", seed)
        for method, k, rounds, ordered in [
            ("single", 1, 90, False),
            ("uniform", 3, 30, False),
            ("uniform", 3, 90, False),
            ("uniform", 2, 45, False),
            ("uniform", 2, 45, True),
            ("kmeans_features", 2, 45, False),
            ("interaction", 3, 30, False),
            ("interaction", 2, 45, False),
            ("interaction", 2, 45, True),
        ]:
            rows = np.arange(3200)
            if ordered:
                rows = rows[g[rows].astype(bool).argsort()]
            models = fit(x[rows], y[rows], seed, method, 8 if k == 1 else 6, rate=0.1, k=k, rounds=rounds)
            yield {
                "task": "diagnostic",
                "seed": seed,
                "method": method,
                "k": k,
                "rounds": rounds,
                "ordered": ordered,
                **evaluate(models, x[rows], x[3200:], y[3200:], train_g=g[rows], g=g[3200:]),
            }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--extended", action="store_true", help="Include the repository generator and cached time series"
    )
    parser.add_argument("--predictive", action="store_true", help="Run paired boundary and gate ablations")
    args = parser.parse_args()
    tasks = ["switch", "shifted", "oblique", "control"]
    methods = METHODS
    seeds = SEEDS
    if args.predictive:
        tasks.extend(["tilted", "soft"])
        methods = (
            "single",
            "ensemble",
            "interaction",
            "interaction+mse",
            "projected_interaction",
            "projected_interaction+mse",
        )
        seeds = range(301, 311)
    if args.extended:
        tasks.extend(["synthetic", "vix", "gdp"])
    writer = csv.DictWriter(
        sys.stdout,
        lineterminator="\n",
        fieldnames=(
            "task seed method k rounds ordered num_leaves learning_rate gate_leaves valid_rmse rmse "
            "leaves uniform_rmse hard_rmse confidence accuracy true_gate_rmse train_ms double_budget_rmse frozen_rmse"
        ).split()
        + (["fixed_config_rmse"] if args.predictive else []),
    )
    writer.writeheader()
    if not args.predictive:
        writer.writerows(diagnostic())
    for name in tasks:
        for seed in [101] if name in ("vix", "gdp") else seeds:
            writer.writerows(study(name, seed, methods))
            sys.stdout.flush()
