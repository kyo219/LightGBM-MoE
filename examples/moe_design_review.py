"""Compare routing decisions under a shared leaf cap. Run before and after the cleanup."""

import argparse
import csv
import sys

import numpy as np

import lightgbm_moe as lgb

BUDGET = 800
TASKS = ("switch", "rare", "hidden", "asymmetric", "shared", "smooth", "persistent", "control")
SEEDS = range(701, 707)


def sample(task, seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(5000, 6))
    signal = x[:, 0] - 0.5 * x[:, 3]
    if task == "persistent":
        group = np.cumsum(rng.random(len(x)) < 0.04) % 2 == 1
        x[:, 0] += np.where(group, 1, -1)
    elif task == "rare":
        group = x[:, 0] > 1.96
    elif task == "hidden":
        group = rng.random(len(x)) < 0.5
    else:
        group = signal > 0
    slope = np.where(group, 3.0, -3.0)
    if task == "smooth":
        slope = 3.0 * np.tanh(signal)
    if task == "control":
        slope = np.full(len(x), 3.0)
    y = slope * x[:, 1] + x[:, 2]
    if task == "asymmetric":
        y += group * (3 * np.sin(x[:, 4] * 2) + 2 * np.sign(x[:, 5]))
    if task == "shared":
        y += 10 * x[:, 4]
    y += rng.normal(scale=0.5, size=len(x))
    return x, y, group


def variants(task, legacy):
    yield "single", {}
    yield "base", {}
    yield "mse", {"gate_mse_weight": 1}
    yield "soft", {"hard_m_step": False}
    yield "refit", {"refit_every_n": 10}
    yield "fixed", {}
    yield "three", {"num_experts": 3}
    yield "sharpen", {"gate_temperature_final": 0.5}
    if task == "persistent":
        yield "lag", {}
        if legacy:
            yield "ema", {"r_smoothing": "ema", "smoothing_lambda": 0.3}
            yield "markov", {"r_smoothing": "markov", "smoothing_lambda": 0.3}
        else:
            yield "markov", {"smoothing_lambda": 0.3}
    if not legacy:
        return
    # Reproduce the pre-cleanup rows only with the 98067972 library.
    yield "gate_only", {"e_step_mode": "gate_only"}
    yield "loss_only", {"e_step_mode": "loss_only"}
    yield "no_gate", {"gate_type": "none"}
    yield "balance", {"load_balance_alpha": 0.5}
    yield "quota", {"routing_mode": "expert_choice"}
    yield "hard_quota", {"routing_mode": "expert_choice", "expert_choice_hard": True}
    yield "wide_quota", {"routing_mode": "expert_choice", "expert_capacity_factor": 1.5}
    yield "uniform_init", {"init": "uniform"}
    for key, values in [
        ("num_leaves", [3, 9]),
        ("max_depths", [2, 5]),
        ("min_data_in_leaf", [10, 50]),
        ("min_gain_to_split", [0, 10]),
        ("extra_trees", [0, 1]),
    ]:
        for sign in (1, -1):
            yield key + str(sign), {"expert_" + key: values[::sign]}


def common_params(seed):
    return dict(
        objective="regression",
        learning_rate=0.15,
        num_leaves=6,
        min_data_in_leaf=10,
        seed=seed,
        num_threads=1,
        verbosity=-1,
    )


def selection(task, seed):
    """Check model selection on a fresh tail, with one common leaf cap for every K."""
    x, y, _ = sample(task, seed)
    train = lgb.Dataset(x[:4000], label=y[:4000], free_raw_data=False)
    k, result = lgb.select_num_experts(
        dict(boosting="mixture", **common_params(seed)),
        train,
        num_boost_round=BUDGET // common_params(seed)["num_leaves"],
        nfold=3,
        verbose=False,
    )
    for candidate, detail in zip(result["k_values"], result["details"], strict=True):
        model = lgb.train(detail["params"], train, num_boost_round=detail["best_iteration"])
        pred = model.predict(x[4000:])
        yield dict(
            task=task,
            seed=seed,
            k=candidate,
            selected=int(candidate == k),
            rounds=detail["best_iteration"],
            cv_rmse=detail["cv_rmse"],
            rmse=np.sqrt(np.mean((y[4000:] - pred) ** 2)),
        )


def run(task, seed, legacy):
    features, y, group = sample(task, seed)
    cut = 4000
    for method, opts in variants(task, legacy):
        x = features
        if method == "lag":
            x = np.column_stack((features, np.r_[0, features[:-1, 0]]))
        params = common_params(seed)
        if method == "single":
            params["num_leaves"] = 8
            cost = 8
        else:
            params["boosting"] = "mixture"
            params.update({"mixture_" + k: v for k, v in opts.items()})
            k = opts.get("num_experts", 2)
            gates = k if legacy or k > 2 else 1
            cost = k * 6 + (0 if method == "no_gate" else gates * 4)
            if method == "fixed":
                params["mixture_warmup_iters"] = BUDGET // cost
        model = lgb.train(params, lgb.Dataset(x[:cut], label=y[:cut]), num_boost_round=BUDGET // cost)
        test = x[cut:]
        pred = model.predict_markov(test) if method == "markov" else model.predict(test)
        err = (y[cut:] - pred) ** 2
        row = dict(task=task, seed=seed, method=method, rmse=np.sqrt(err.mean()))
        if task == "rare":
            row["tail_rmse"] = np.sqrt(err[group[cut:]].mean())
        if method != "single":
            f = model.predict_expert_pred(test)
            p = model.predict_regime_proba_markov(test) if method == "markov" else model.predict_regime_proba(test)
            np.testing.assert_allclose((f * p).sum(1), pred, atol=1e-10)
            row["mean_rmse"] = np.sqrt(np.mean((y[cut:] - f.mean(1)) ** 2))
            row["min_mass"] = p.mean(0).min()
            row["min_share"] = np.bincount(p.argmax(1), minlength=p.shape[1]).min() / len(test)
            row["leaves"] = model._mixture_num_leaves()
        else:
            row["leaves"] = sum(t["num_leaves"] for t in model.dump_model()["tree_info"])
        assert row["leaves"] <= BUDGET
        yield row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", action="store_true", help="Compare Auto-K choices with single GBDT")
    args = parser.parse_args()
    native = lgb.basic._ConfigAliases._get_all_param_aliases()
    columns = "task seed method rmse tail_rmse mean_rmse min_mass min_share leaves"
    if args.selection:
        columns = "task seed k selected rounds cv_rmse rmse"
    writer = csv.DictWriter(sys.stdout, columns.split(), lineterminator="\n")
    writer.writeheader()
    for task_name in TASKS:
        for random_seed in SEEDS:
            if args.selection:
                writer.writerows(selection(task_name, random_seed))
            else:
                writer.writerows(run(task_name, random_seed, "mixture_routing_mode" in native))
            sys.stdout.flush()
