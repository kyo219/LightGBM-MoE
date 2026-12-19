"""Held-out comparison at fixed K, tree sizes and rounds. See docs/moe/release-review.ja.md."""

import argparse
import csv
import sys

import numpy as np
from moe_design_review import common_params, sample

import lightgbm_moe as lgb

TASKS = ("switch", "rare", "tiny", "shared", "smooth", "persistent", "noisy", "control")
SEEDS = range(801, 807)


def data(task, seed):
    if task not in ("tiny", "noisy", "hetero"):
        return sample(task, seed)
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(5000, 6))
    if task in ("noisy", "hetero"):
        group = x[:, 0] > 0
        slope = np.where(group, 3.0, -3.0) if task == "hetero" else 3.0
        y = slope * x[:, 1] + x[:, 2] + rng.normal(size=len(x)) * np.where(group, 2.0, 0.2)
    else:
        group = x[:, 0] > 2.36
        y = 3 * np.where(group, x[:, 1], -x[:, 1]) + x[:, 2] + rng.normal(scale=0.5, size=len(x))
    return x, y, group


def variants(build, task):
    if build != "baseline":
        yield build, {"gate_mse_weight": 1} if build == "direct" else {}
        return
    yield "base", {}
    if task == "hetero":
        return
    yield "soft", {"hard_m_step": False}
    yield "sharp", {"gate_temperature_final": 0.5}
    yield "anneal", {"gate_temperature_init": 2, "gate_temperature_final": 0.5}
    yield "gmm", {"init": "gmm"}
    yield "gmm_features", {"init": "gmm_features"}
    for n in (1, 10, 40):
        yield f"warm{n}", {"warmup_iters": n}
    yield "mixed", {"gate_mse_weight": 1}
    yield "heavy", {"gate_mse_weight": 10}
    if task == "persistent":
        yield "markov", {"smoothing_lambda": 0.3}
        yield "lag", {}
        yield "both", {"smoothing_lambda": 0.3}


def rows(build):
    tasks = (*TASKS, "hetero") if build in ("baseline", "pooled") else TASKS
    for task in tasks:
        for seed in SEEDS:
            x, y, group = data(task, seed)
            for method, opts in variants(build, task):
                features = x
                if method in ("lag", "both"):
                    features = np.column_stack([x, np.r_[0, x[:-1, 0]]])
                params = common_params(seed)
                params.update(boosting="mixture", min_data_in_leaf=20, num_iterations=40)
                params.update({"mixture_" + key: value for key, value in opts.items()})
                b = lgb.Booster(params, lgb.Dataset(features[:4000], label=y[:4000]))
                initial = b.get_responsibilities().mean(axis=0).min()
                for _ in range(40):
                    b.update()
                test = features[4000:]
                prob = b.predict_regime_proba_markov(test)
                err = np.square(b.predict_markov(test) - y[4000:])
                fixed = b.predict_expert_pred(test) @ prob.mean(axis=0)
                mask = group[4000:]
                leaves = b._mixture_num_leaves()
                assert np.all(np.isfinite(err)) and leaves <= 800
                yield [
                    task,
                    seed,
                    method,
                    np.sqrt(err.mean()),
                    np.sqrt(err[mask].mean()) if mask.any() and task != "control" else "",
                    np.sqrt(np.mean((fixed - y[4000:]) ** 2)),
                    initial,
                    prob.mean(axis=0).min(),
                    leaves,
                ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", choices=["baseline", "pooled", "direct", "revised"])
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow("task seed method rmse group_rmse fixed_rmse initial_mass final_mass leaves".split())
    for row in rows(args.build):
        writer.writerow(row)
        sys.stdout.flush()
