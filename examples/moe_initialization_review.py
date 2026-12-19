"""Compare initial assignment and holdout errors before and after removing quotas."""

import csv
import sys

import numpy as np

import lightgbm_moe as lgb


def sample(task, seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(5000, 40))
    rare = x[:, 0] > 1.96
    if task == "separated":
        x = rare.astype(float)[:, None]
    elif task == "switch":
        rare = x[:, 0] > 0
    elif task == "control":
        rare = np.zeros(len(x), dtype=bool)
    effect = rng.normal(size=len(x)) if task == "separated" else x[:, 1]
    signal = 6 * rare if task == "separated" else 3 * np.where(rare, effect, -effect) + x[:, 2]
    return x, signal + rng.normal(scale=0.5, size=len(x)), rare


def evaluate(task, seed, init):
    x, y, group = sample(task, seed)
    cut = 4000
    model = lgb.Booster(
        dict(
            boosting="mixture",
            mixture_init=init,
            num_leaves=6,
            min_data_in_leaf=10,
            learning_rate=0.15,
            num_iterations=40,
            num_threads=1,
            verbosity=-1,
            seed=seed,
        ),
        lgb.Dataset(x[:cut], label=y[:cut]),
    )
    r = model.get_responsibilities()
    np.testing.assert_allclose(r.sum(axis=1), 1)
    for _ in range(40):
        model.update()
    errors = (model.predict(x[cut:]) - y[cut:]) ** 2
    return (
        task,
        seed,
        init,
        group[:cut].mean(),
        r.mean(axis=0).min(),
        np.bincount(r.argmax(axis=1), minlength=2).min() / cut,
        np.sqrt(errors.mean()),
        np.sqrt(errors[group[cut:]].mean()) if group[cut:].any() else "",
    )


if __name__ == "__main__":
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow("task seed init group_share min_mass min_share rmse group_rmse".split())
    for task in ("separated", "rare", "switch", "control"):
        for seed in range(701, 707):
            for init in ("auto", "kmeans_features", "projected_interaction"):
                if task != "separated" or init != "projected_interaction":
                    out.writerow(evaluate(task, seed, init))
                    sys.stdout.flush()
