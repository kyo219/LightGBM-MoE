"""Paired, one-setting-at-a-time audit of the native MoE parameter surface."""

import argparse
import csv
import json
import sys

import numpy as np
from moe_routing_study import generate, rmse

import lightgbm_moe as lgb

ROUNDS = 32
BASE = {"num_experts": 2, "init": "interaction", "gate_num_leaves": 4, "gate_learning_rate": 0.2}
CHOICE = {"routing_mode": "expert_choice"}
CASES = {
    "num_experts": ({}, 3),
    "balance_factor": ({}, 2),
    "gate_iters_per_round": ({}, 2),
    "init": ({}, "projected_interaction"),
    "e_step_alpha": ({"estimate_variance": False}, 0.1),
    "estimate_variance": ({}, False),
    "e_step_loss": ({}, "l1"),
    "e_step_mode": ({}, "loss_only"),
    "load_balance_alpha": ({}, 0.5),
    "r_smoothing": ({"smoothing_lambda": 0.3}, "ema"),
    "smoothing_lambda": ({"r_smoothing": "ema"}, 0.3),
    "warmup_iters": ({}, 12),
    "refit_every_n": ({}, 10),
    "gate_max_depth": ({}, 1),
    "gate_num_leaves": ({}, 8),
    "gate_learning_rate": ({}, 0.1),
    "gate_lambda_l2": ({}, 5.0),
    "expert_max_depths": ({}, [1, 3]),
    "expert_num_leaves": ({}, [4, 8]),
    "expert_min_data_in_leaf": ({}, [50, 10]),
    "expert_min_gain_to_split": ({}, [10.0, 0.0]),
    "expert_extra_trees": ({}, [1, 0]),
    "hard_m_step": ({}, False),
    "gate_type": ({}, "none"),
    "gate_mse_weight": ({}, 1.0),
    "routing_mode": ({}, "expert_choice"),
    "expert_capacity_factor": (CHOICE, 1.5),
    "expert_choice_score": (CHOICE, "gate"),
    "expert_choice_hard": (CHOICE, True),
    "gate_temperature_init": ({}, 2.0),
    "gate_temperature_final": ({}, 0.5),
}
EXTRA = [
    ("init", {}, mode)
    for mode in (
        "uniform",
        "quantile",
        "random",
        "balanced_kmeans",
        "kmeans_features",
        "gmm",
        "gmm_features",
    )
] + [
    ("r_smoothing", {"smoothing_lambda": 0.3}, "markov"),
    ("e_step_mode", {}, "gate_only"),
    ("expert_choice_score", CHOICE, "loss"),
    ("warmup_iters", {}, ROUNDS),
    ("gate_mse_weight", {"init": "projected_interaction"}, 1.0),
]


def data(task, seed):
    if task not in ("persistent", "rare"):
        return generate(task, seed)[:2]
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(4000, 6))
    if task == "rare":
        group = x[:, 0] > 1.4
    else:
        group = np.cumsum(rng.random(len(x)) < 0.04) % 2
        x[:, 0] += np.where(group, 1, -1)
    return x, 3 * np.where(group, 1, -1) * x[:, 1] + x[:, 2] + rng.normal(scale=0.5, size=len(x))


def fit(x, y, seed, options, *, rounds=ROUNDS, weights=None, reset=None):
    params = {
        "boosting": "mixture",
        "objective": "regression",
        "num_iterations": rounds,
        "num_threads": 1,
        "num_leaves": 6,
        "learning_rate": 0.2,
        "min_data_in_leaf": 10,
        "verbosity": -1,
        "seed": seed,
        **{"mixture_" + key: value for key, value in options.items()},
    }
    model = lgb.Booster(params, lgb.Dataset(x, label=y, weight=weights))
    if reset:
        model.reset_parameter({"mixture_" + k: v for k, v in reset.items()})
    for _ in range(rounds):
        model.update()
    return model


def train(x, y, seed, options, *, gap, rounds=ROUNDS):
    cut = int(len(x) * 0.8)
    model = fit(x[: cut - gap], y[: cut - gap], seed, options, rounds=rounds)
    pred = model.predict_markov(x[cut:]) if options.get("r_smoothing") == "markov" else model.predict(x[cut:])
    r = model.get_responsibilities()
    assert np.isfinite(pred).all()
    assert np.isfinite(r).all()
    return pred, rmse(y[cut:], pred), model._mixture_num_leaves(), float(abs(r.sum(axis=1) - 1).max())


def study(task, seed):
    x, y = data(task, seed)
    cache = {}

    def fit(options):
        key = json.dumps(options, sort_keys=True)
        if key not in cache:
            cache[key] = train(x, y, seed, options, gap=int(task in ("vix", "gdp")))
        return cache[key]

    for context in ("main", "extra", "defaults"):
        if context == "defaults" and task != "oblique":
            continue
        cases = EXTRA if context == "extra" else [(k, *v) for k, v in CASES.items()]
        for name, parents, value in cases:
            if context == "defaults":
                parents = {}
                if name == "init":
                    value = "interaction"
            base = {} if context == "defaults" else {**BASE, **parents}
            a, before, leaves_a, _ = fit(base)
            b, after, leaves_b, error = fit({**base, name: value})
            yield (
                context,
                task,
                seed,
                name,
                json.dumps(value),
                before,
                after,
                leaves_a,
                leaves_b,
                float(abs(b - a).max()),
                error,
            )


def budget(task, seed):
    """Re-check settings that change the number of trees or leaf budget."""
    x, y = data(task, seed)
    gap = int(task in ("vix", "gdp"))
    a, before, leaves_a, _ = train(x, y, seed, BASE, gap=gap)
    for name, value in [
        ("num_experts", 3),
        ("gate_iters_per_round", 2),
        ("gate_num_leaves", 8),
        ("gate_num_leaves", 2),
        ("gate_num_leaves", 6),
    ]:
        options = {**BASE, name: value}
        cost = options["num_experts"] * (6 + options["gate_num_leaves"] * options.get("gate_iters_per_round", 1))
        b, after, leaves_b, error = train(x, y, seed, options, gap=gap, rounds=640 // cost)
        assert max(leaves_a, leaves_b) <= 640
        yield ("budget", task, seed, name, value, before, after, leaves_a, leaves_b, float(abs(b - a).max()), error)


def checks():
    """Small counterexamples. Print observed behavior so a fix can be checked later."""
    seed = 407
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(2000, 6))
    y = 3 * np.sign(x[:, 0] + x[:, 3]) * x[:, 1] + x[:, 2] + rng.normal(scale=0.5, size=len(x))

    for parents, change in [({}, {"e_step_loss": "l1"}), (CHOICE, {"expert_capacity_factor": 0.5})]:
        try:
            fit(x, y, seed, {**BASE, **parents}, rounds=12, reset=change)
        except lgb.basic.LightGBMError as exc:
            if "Cannot change" not in str(exc):
                raise
        else:
            raise AssertionError(f"Unexpected reset accepted for {change}")

    w = np.ones(len(y))
    w[::5] = 0
    other = y.copy()
    other[::5] *= 1000
    for rounds in (5, 6, 12):
        a, b = [fit(x, labels, seed, BASE, rounds=rounds, weights=w) for labels in (y, other)]
        print("zero weights", rounds, "max delta", abs(a.predict(x[w > 0]) - b.predict(x[w > 0])).max())

    for scale, hard in [(1, True), (1, False), (100, True), (100, False)]:
        options = {
            **BASE,
            **CHOICE,
            "expert_choice_hard": hard,
            "expert_capacity_factor": 2,
            "estimate_variance": False,
        }
        r = fit(x, scale * y, seed, options, rounds=6).get_responsibilities()
        print("scale", scale, "hard", hard, "invalid sums", (abs(r.sum(axis=1) - 1) > 1e-6).sum())

    for k in (2, 3, 4):
        options = {**BASE, "init": "projected_interaction", "num_experts": k}
        m = fit(x, y, seed, options, rounds=1)
        print("K", k, "mean maximum initial responsibility", m.get_responsibilities().max(axis=1).mean())
    opts = {**BASE, "gate_temperature_init": 2, "gate_temperature_final": 0.5}
    lines = fit(x, y, seed, opts, rounds=4).model_to_string().splitlines()
    print(next(line for line in lines if line.startswith("mixture_gate_temperature=")))

    x, y = data("oblique", 401)
    for settings in ({}, {"estimate_variance": False}, {"routing_mode": "expert_choice"}):
        preds = [train(x, y * scale, 401, {**BASE, **settings}, gap=0)[0] / scale for scale in (1, 100)]
        print("target scaled x100", settings, "max delta after undoing scale", abs(preds[0] - preds[1]).max())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--extended", action="store_true", help="Add existing synthetic benchmark and local time series"
    )
    parser.add_argument("--checks", action="store_true", help="Print counterexamples")
    parser.add_argument("--budget", action="store_true", help="Only run leaf-matched controls")
    args = parser.parse_args()
    if args.checks:
        checks()
        sys.exit(0)
    native = {s[8:] for s in lgb.basic._ConfigAliases._get_all_param_aliases() if s.startswith("mixture_")}
    assert native == CASES.keys(), native ^ CASES.keys()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow("context task seed name value before after leaves_a leaves_b max_pred_diff max_r_sum_error".split())
    tasks = ["oblique", "soft", "rare", "persistent", "control"]
    if args.extended:
        tasks.extend(["synthetic", "vix", "gdp"])
    for task_name in tasks:
        for random_seed in [401] if task_name in ("vix", "gdp") else range(401, 406):
            writer.writerows((budget if args.budget else study)(task_name, random_seed))
            sys.stdout.flush()
