# coding: utf-8
"""Evaluate the contribution of input-dependent routing on held-out data."""

import numpy as np


def diagnose_moe(model, X, y, print_report=True):
    """Diagnose whether a trained MoE model is functioning as an effective switching model.

    Use rows outside training and model selection. Keep sequence models in
    chronological order. The fixed baseline applies the mean gate probabilities
    on X to every row with the same experts. This isolates row-dependent
    routing. Compare an independently trained single model separately.

    Parameters
    ----------
    model : lightgbm_moe.Booster
        A trained MoE (boosting="mixture") model.
    X : array-like
        Feature matrix used for diagnosis.
    y : array-like
        Target values used for computing prediction errors.
    print_report : bool, default True
        If True, print a human-readable diagnostic report.

    Returns
    -------
    dict
        Diagnostic metrics including gate entropy, expert specialization,
        routing gain, expert correlation, utilization, and an overall verdict.
    """
    y = np.asarray(y, dtype=np.float64)

    # Sequence prediction also handles unsmoothed models.
    regime_proba = np.asarray(model.predict_regime_proba_markov(X), dtype=np.float64)
    expert_preds = np.asarray(model.predict_expert_pred(X), dtype=np.float64)
    if y.ndim != 1 or not y.size or len(y) != len(expert_preds):
        raise ValueError("Expected one target per row and at least one row")
    if not (np.isfinite(y).all() and np.isfinite(expert_preds).all() and np.isfinite(regime_proba).all()):
        raise ValueError("Targets, expert predictions and gate probabilities must be finite")
    moe_preds = np.einsum("ij,ij->i", regime_proba, expert_preds)
    # Use the same gate as the evaluated prediction, including sequence smoothing.
    regime_pred = np.argmax(regime_proba, axis=1)
    K = regime_proba.shape[1]

    # =========================================================================
    # [1] Gate Entropy
    # =========================================================================
    eps = 1e-12
    log_proba = np.empty_like(regime_proba)
    np.add(regime_proba, eps, out=log_proba)
    np.log(log_proba, out=log_proba)
    entropy_per_sample = -np.einsum("ij,ij->i", regime_proba, log_proba)
    del log_proba
    max_entropy = np.log(K)
    mean_entropy = float(np.mean(entropy_per_sample))
    median_entropy = float(np.median(entropy_per_sample))
    confidence_ratio = float(np.mean(entropy_per_sample < 0.3 * max_entropy))

    # =========================================================================
    # [2] Expert Specialization
    # =========================================================================
    se_all = np.empty_like(expert_preds)
    np.subtract(expert_preds, y[:, None], out=se_all)
    np.square(se_all, out=se_all)  # (N, K)
    assigned_se = se_all[np.arange(len(y)), regime_pred]

    # Mean SE of non-assigned experts
    other_se_mean = (se_all.sum(axis=1) - assigned_se) / max(K - 1, 1)

    wins = assigned_se < other_se_mean
    specialization_rate = float(np.mean(wins))

    improvement_where_wins = np.zeros_like(assigned_se)
    improvement_mask = wins & (other_se_mean > 0)
    np.divide(
        other_se_mean - assigned_se,
        other_se_mean + eps,
        out=improvement_where_wins,
        where=improvement_mask,
    )
    mean_loss_improvement = float(np.sum(improvement_where_wins) / max(np.sum(wins), 1))

    # =========================================================================
    # [3] Routing Gain
    # =========================================================================
    moe_rmse = float(np.sqrt(np.mean((moe_preds - y) ** 2)))
    expert_rmses = np.sqrt(np.mean(se_all, axis=0)).tolist()
    best_single_rmse = min(expert_rmses)
    weights = regime_proba.mean(axis=0)
    fixed_rmse = float(np.sqrt(np.mean((expert_preds @ weights - y) ** 2)))
    uniform_rmse = float(np.sqrt(np.mean((expert_preds.mean(axis=1) - y) ** 2)))
    routing_delta = fixed_rmse - moe_rmse
    if np.isclose(moe_rmse, fixed_rmse, rtol=1e-12, atol=0):
        routing_delta = 0.0
    routing_gain = 100 * routing_delta / fixed_rmse if fixed_rmse else None

    # Constant columns have undefined correlation. Correlation and hard
    # utilization describe the fit but cannot establish the value of routing.
    varying = np.ptp(expert_preds, axis=0) > 0
    if varying.sum() >= 2:
        corr_matrix = np.corrcoef(expert_preds[:, varying], rowvar=False)
        corrs = corr_matrix[np.triu_indices(len(corr_matrix), k=1)]
        expert_corr_max = float(np.max(corrs))
        expert_corr_min = float(np.min(corrs))
    else:
        expert_corr_max = expert_corr_min = None
    expert_collapsed = bool(np.all(expert_preds == expert_preds[:, :1]))
    utilization = (np.bincount(regime_pred, minlength=K) / len(y)).tolist()
    utilization_min = min(utilization)
    if expert_collapsed or np.all(regime_proba == regime_proba[:1]):
        routing_delta = 0.0
        routing_gain = 0.0 if fixed_rmse else None
        verdict = "Identical expert predictions" if expert_collapsed else "Constant gate"
    elif routing_delta > 0:
        verdict = "Routing lowered RMSE"
    elif routing_delta < 0:
        verdict = "Routing raised RMSE"
    else:
        verdict = "No RMSE change"

    result = {
        "K": K,
        "mean_entropy": mean_entropy,
        "median_entropy": median_entropy,
        "max_entropy": float(max_entropy),
        "confidence_ratio": confidence_ratio,
        "entropy_per_sample": entropy_per_sample,
        "specialization_rate": specialization_rate,
        "mean_loss_improvement": mean_loss_improvement,
        "moe_rmse": moe_rmse,
        "expert_rmses": expert_rmses,
        "best_single_rmse": best_single_rmse,
        "fixed_rmse": fixed_rmse,
        "uniform_rmse": uniform_rmse,
        "routing_delta": routing_delta,
        "routing_gain": routing_gain,
        "mean_gate_weights": weights.tolist(),
        "expert_corr_max": expert_corr_max,
        "expert_corr_min": expert_corr_min,
        "expert_collapsed": expert_collapsed,
        "utilization": utilization,
        "utilization_min": utilization_min,
        "verdict": verdict,
    }

    if print_report:
        _print_report(result)

    return result


def _print_report(r):
    """Print a human-readable diagnostic report."""
    K = r["K"]
    print()
    print("MoE Regime Diagnostics")
    print("======================")
    print(f"Model: K={K} experts")

    print()
    print("[1] Gate Entropy")
    print(f"    Mean entropy       : {r['mean_entropy']:.3f} / {r['max_entropy']:.3f} (max)")
    print(f"    Confidence ratio   : {r['confidence_ratio']:.1%}")

    print()
    print("[2] Expert Specialization")
    print(f"    Specialization rate: {r['specialization_rate']:.1%}")
    print(f"    Mean loss improvement: {r['mean_loss_improvement']:.1%}")

    print()
    print("[3] Routing Gain")
    print(f"    MoE RMSE           : {r['moe_rmse']:.4f}")
    expert_strs = "  ".join(f"E{k}={r['expert_rmses'][k]:.4f}" for k in range(K))
    print(f"    Expert RMSEs       : {expert_strs}")
    print(f"    Fixed weights RMSE : {r['fixed_rmse']:.4f}")
    print(f"    Equal weights RMSE : {r['uniform_rmse']:.4f}")
    print(f"    RMSE reduction     : {r['routing_delta']:+.4f}")
    if r["routing_gain"] is not None:
        print(f"    Routing gain       : {r['routing_gain']:+.1f}%")

    print()
    print("[4] Expert Correlation")
    if r["expert_corr_max"] is not None:
        print(f"    Pairwise corr      : {r['expert_corr_max']:.2f} (max)  {r['expert_corr_min']:.2f} (min)")
    else:
        print("    Pairwise correlation undefined")
    print(f"    Collapsed          : {'Yes' if r['expert_collapsed'] else 'No'}")

    print()
    print("[5] Expert Utilization")
    util_strs = "   ".join(f"E{k}: {r['utilization'][k]:.1%}" for k in range(K))
    print(f"    {util_strs}")

    print()
    print(f"Verdict: {r['verdict']}")
