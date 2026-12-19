# coding: utf-8
"""Select the number of experts using chronological validation windows."""

import numpy as np

from . import engine
from .basic import Dataset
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


def select_num_experts(
    params,
    train_set,
    k_range=(2, 3, 4, 5, 6, 7),
    criterion="cv_rmse",
    num_boost_round=100,
    valid_sets=None,
    callbacks=None,
    nfold=5,
    seed=0,
    verbose=True,
    *,
    gap=1,
):
    """Select K by expanding-window RMSE on rows ordered from oldest to newest.

    Use a fresh Dataset with sliceable features, labels and optional weights.
    Leave a final holdout outside this search. Each fold skips gap rows
    between training and validation. Choose a gap appropriate for the forecast
    horizon. The model seed defaults to seed unless supplied in params.
    Callbacks run independently per fold. Compare rounds reached in every fold.

    Returns the winning K and a dictionary of search scores and best iterations.
    No final model is trained. Refit separately using the selected K and round.
    """
    if criterion.lower() != "cv_rmse" or valid_sets is not None:
        raise ValueError("Auto-K supports only criterion='cv_rmse' with internal chronological folds")
    if params.get("boosting") != "mixture":
        raise ValueError("select_num_experts requires boosting='mixture'")
    if train_set.data is None or train_set.label is None or isinstance(train_set.data, str):
        raise ValueError("Auto-K requires retained, sliceable raw features and labels")
    if train_set.init_score is not None or train_set.group is not None or train_set.used_indices is not None:
        raise ValueError("Auto-K requires a regression Dataset without init_score, group or subset indices")
    candidates = list(k_range)
    if not candidates or any(not isinstance(k, (int, np.integer)) or k < 2 for k in candidates):
        raise ValueError("k_range must contain integers >= 2")
    windows = list(_windows(len(train_set.label), nfold, gap))
    details = []
    for k in candidates:
        config = {"seed": seed, **params, "metric": "rmse", "mixture_num_experts": int(k)}
        curves = []
        for fit_rows, score_rows in windows:
            train = _window_dataset(train_set, fit_rows)
            valid = _window_dataset(train_set, score_rows, reference=train)
            history = {}
            engine.train(
                config,
                train,
                num_boost_round=num_boost_round,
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
        details.append({"cv_rmse": float(scores[best]), "best_iteration": best + 1})
        if verbose:
            print(f"K={k}  CV RMSE={scores[best]:.6f}  iteration={best + 1}")
    values = [row["cv_rmse"] for row in details]
    return candidates[int(np.argmin(values))], {
        "k_values": candidates,
        "criterion_values": values,
        "models": [None] * len(candidates),
        "details": details,
    }
