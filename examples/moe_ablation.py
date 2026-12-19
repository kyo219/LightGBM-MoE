"""Small reproducible holdout comparison at a common leaf budget, including gate trees."""

from statistics import mean, stdev

import numpy as np

import lightgbm_moe as lgb

BUDGET = 720
SEEDS = (17, 42, 73)
VARIANTS = {
    "single": {},
    "ensemble": {},
    "moe": {},
    "previous_study": {"mixture_init": "uniform", "mixture_num_experts": 3, "mixture_gate_num_leaves": 2},
    "quantile": {"mixture_init": "quantile"},
    "gmm_features": {"mixture_init": "gmm_features"},
    "soft": {"mixture_hard_m_step": False},
    "balance": {"mixture_load_balance_alpha": 0.1},
    "expert_choice": {"mixture_routing_mode": "expert_choice"},
    "refit": {"mixture_refit_every_n": 10},
    "predictive": {"mixture_gate_mse_weight": 1.0},
}


def evaluate(seed, switching, variant, extra):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(4000, 6))
    signal = np.where(x[:, 0] > 0, x[:, 1], -x[:, 1]) if switching else x[:, 1]
    y = 3 * signal + x[:, 2] + rng.normal(scale=0.5, size=len(x))
    cut = 3200
    params = {"objective": "regression", "num_threads": 1, "verbosity": -1, "learning_rate": 0.1, "min_data_in_leaf": 5}
    members = 3 if variant == "ensemble" else 1
    moe = variant not in ("single", "ensemble")
    if moe:
        params.update(boosting="mixture", num_leaves=6, **extra)
    else:
        params.update(num_leaves=8, feature_fraction=0.85 if members > 1 else 1.0)
    predictions = []
    total = 0
    for member in range(members):
        model = lgb.Booster({**params, "seed": seed + 1009 * member}, lgb.Dataset(x[:cut], label=y[:cut]))
        # Only start another round if its maximum possible size fits.
        capacity = (
            model.num_experts() * (params["num_leaves"] + params.get("mixture_gate_num_leaves", 4))
            if moe
            else params["num_leaves"]
        )
        leaves = 0
        for _ in range(BUDGET):
            if leaves + capacity > BUDGET // members:
                break
            finished = model.update()
            if moe:
                leaves = model._mixture_num_leaves()
            else:
                leaves = sum(t["num_leaves"] for t in model.dump_model()["tree_info"])
            if finished:
                break
        total += leaves
        predictions.append(model.predict(x[cut:]))
    assert total <= BUDGET
    return float(np.sqrt(np.mean((np.mean(predictions, axis=0) - y[cut:]) ** 2))), total


if __name__ == "__main__":
    print("| Data | Model | RMSE (mean ± SD) | Actual leaves (min–max) |")
    print("|---|---|---:|---:|")
    for switching in (True, False):
        for name, options in VARIANTS.items():
            results = [evaluate(seed, switching, name, options) for seed in SEEDS]
            errors, counts = zip(*results, strict=True)
            dataset = "switch" if switching else "control"
            print(f"| {dataset} | {name} | {mean(errors):.4f} ± {stdev(errors):.4f} | {min(counts)}–{max(counts)} |")
