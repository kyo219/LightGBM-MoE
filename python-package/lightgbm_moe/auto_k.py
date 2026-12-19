# coding: utf-8
"""Select the number of experts using chronological validation windows."""

import numpy as np

from . import engine
from .basic import Dataset, _choose_param_value, _ConfigAliases
from .callback import record_evaluation


def _windows(n, nfold, gap):
    if nfold < 2 or gap < 0:
        raise ValueError("nfold must be at least 2 and gap must be nonnegative")
    size = n // (nfold + 1)
    first = n - size * nfold
    if not size or first <= gap:
        raise ValueError("Too few rows for the requested nfold and gap")
    for start in range(first, n, size):
        yield slice(0, start - gap), slice(start, start + size)


def _window_dataset(source, rows, reference=None):
    def take(values):
        if values is None:
            return None
        return values.iloc[rows] if hasattr(values, "iloc") else values[rows]

    # Fit bins and categorical metadata separately on each training prefix.
    return Dataset(
        take(source.data),
        label=take(source.label),
        weight=take(source.weight),
        reference=reference,
        feature_name=source.feature_name,
        categorical_feature=source.categorical_feature,
        params=source.params,
    )


def _round_limits(base, candidates, rounds):
    """Use the leaf capacity of a single GBDT as the common budget."""
    leaves = int(_choose_param_value("num_leaves", base, 31)["num_leaves"])
    depth = int(_choose_param_value("max_depth", base, -1)["max_depth"])
    if 0 < depth < leaves.bit_length():
        leaves = min(leaves, 1 << depth)
    gate = int(base.get("mixture_gate_num_leaves", 4))
    if leaves < 2 or gate < 2:
        raise ValueError("Tree leaf limits must be at least 2")
    budget = leaves * rounds

    def round_cost(k):
        if k == 1:
            return leaves
        return 2 * leaves + gate if k == 2 else int(k) * (leaves + gate)

    costs = [round_cost(k) for k in candidates]
    if budget < max(costs):
        minimum = (max(costs) + leaves - 1) // leaves
        raise ValueError(f"Increase num_boost_round to at least {minimum} to fit one round for every K")
    return budget, costs


def _refit_params(config, best, limit):
    """Preserve the temperature trajectory of the selected CV prefix."""
    params = config.copy()
    for alias in _ConfigAliases.get("early_stopping_round"):
        params.pop(alias, None)
    start = float(params.get("mixture_gate_temperature_init", 1.0))
    end = float(params.get("mixture_gate_temperature_final", 1.0))
    if start != end and best < limit:
        params["mixture_gate_temperature_final"] = start * (end / start) ** ((best - 1) / (limit - 1))
    return params


def select_num_experts(
    params,
    train_set,
    k_range=(1, 2, 3, 4),
    *,
    num_boost_round=100,
    callbacks=None,
    nfold=5,
    seed=0,
    verbose=True,
    gap=1,
):
    """Select K by expanding-window RMSE on rows ordered from oldest to newest.

    Use a fresh Dataset with sliceable features, labels and optional weights.
    Leave a final holdout outside this search. Each fold skips gap rows
    between training and validation. Choose a gap appropriate for the forecast
    horizon. The model seed defaults to seed unless supplied in params.
    Callbacks run independently per fold. Compare rounds reached in every fold.

    Returns the winning K and a dictionary of search scores and best iterations.
    K=1 selects ordinary GBDT. Pass k_range=(2, 3, 4) for a mixture-only search.
    Refit with results["details"][i]["params"] and num_boost_round set to
    results["details"][i]["best_iteration"], where i indexes the winning K.
    num_boost_round is the single-GBDT budget. Each mixture receives as
    many complete rounds as fit under that leaf cap, counting all gate
    trees (one for K=2, K for K>=3). Runtime and actual tree size can vary.
    The returned params adjust the final temperature to reproduce the
    chosen prefix. Use them together with best_iteration.
    """
    if params.get("boosting") != "mixture":
        raise ValueError("select_num_experts requires boosting='mixture'")
    if train_set.data is None or train_set.label is None or isinstance(train_set.data, str):
        raise ValueError("Auto-K requires retained, sliceable raw features and labels")
    if train_set.init_score is not None or train_set.group is not None or train_set.used_indices is not None:
        raise ValueError("Auto-K requires a regression Dataset without init_score, group or subset indices")
    candidates = list(k_range)
    if not candidates or any(isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 1 for k in candidates):
        raise ValueError("k_range must contain integers >= 1")
    base = engine._choose_num_iterations(num_boost_round_kwarg=num_boost_round, params=dict(params))
    num_boost_round = base.pop("num_iterations")
    # Return a config that can be retrained without stale iteration aliases.
    for alias in _ConfigAliases.get("boosting", "metric"):
        base.pop(alias, None)
    budget, costs = _round_limits(base, candidates, num_boost_round)
    windows = list(_windows(len(train_set.label), nfold, gap))
    details = []
    for k, cost in zip(candidates, costs, strict=True):
        limit = budget // cost
        config = {"seed": seed, **base, "metric": "rmse"}
        if k == 1:
            config = {key: value for key, value in config.items() if not key.startswith("mixture_")}
            config["boosting"] = "gbdt"
        else:
            config.update(boosting="mixture", mixture_num_experts=int(k))
        curves = []
        for fit_rows, score_rows in windows:
            train = _window_dataset(train_set, fit_rows)
            valid = _window_dataset(train_set, score_rows, reference=train)
            history = {}
            engine.train(
                config,
                train,
                num_boost_round=limit,
                valid_sets=[valid],
                valid_names=["valid"],
                callbacks=[*(callbacks or []), record_evaluation(history)],
            )
            curves.append(history["valid"]["rmse"])
        rounds = min(map(len, curves))
        scores = np.mean([curve[:rounds] for curve in curves], axis=0)
        if not np.isfinite(scores).all():
            raise ValueError(f"Non-finite validation RMSE for K={k}")
        best = int(np.argmin(scores))
        details.append(
            {
                "cv_rmse": float(scores[best]),
                "best_iteration": best + 1,
                "round_limit": limit,
                "leaves_per_round": cost,
                "params": _refit_params(config, best + 1, limit),
            }
        )
        if verbose:
            print(f"K={k}  CV RMSE={scores[best]:.6f}  iteration={best + 1}")
    values = [row["cv_rmse"] for row in details]
    winner = min(range(len(values)), key=lambda i: (values[i], candidates[i]))
    return candidates[winner], {
        "leaf_budget": budget,
        "k_values": candidates,
        "criterion_values": values,
        "details": details,
    }
