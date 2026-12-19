#!/usr/bin/env python
# coding: utf-8
"""
Historical study. Use examples/benchmark.py for current comparisons.

2つのデータセットで Standard GBDT と MoE GBDT を比較。
- RMSE比較
- Regime分離の確認（Gate機能）
- Expert予測差の確認
- 可視化

Usage:
    python examples/benchmark_legacy.py                    # Full benchmark (100 trials)
    python examples/benchmark_legacy.py --trials 10        # Quick test
"""

import argparse

import comparative_study as study
import matplotlib.pyplot as plt
import numpy as np
import optuna
from benchmark_data import DATASETS, BenchmarkConfig
from sklearn.metrics import mean_squared_error

import lightgbm_moe as lgb


def run_benchmark(name, X, y, regime_true, config):
    """Select each model on the past, then evaluate once on the chronological tail."""
    split = int(0.8 * len(y))
    end = split - study.CV_GAP
    X_train, y_train = X[:end], y[:end]
    X_test, y_test = X[split:], y[split:]
    results = {}
    for label, factory in (("Standard", study.make_naive_lightgbm_objective), ("MoE", study.make_moe_objective)):
        trials = []
        search = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=config.seed))
        search.optimize(factory(X_train, y_train, config, trials), n_trials=config.n_trials)
        best = study.best_finite_trial(trials)
        if best is None:
            raise RuntimeError(f"{name} {label} had no successful CV trial")
        params = best["lgbm_params"]
        model = study._train_with_es(params, X_train, y_train, config.num_boost_round)
        results[label] = {
            "rmse": float(np.sqrt(mean_squared_error(y_test, model.predict(X_test)))),
            "cv_rmse": best["rmse"],
            "params": params,
        }
        if label == "MoE":
            analysis = lgb.diagnose_moe(model, X_test, y_test, print_report=False)
            analysis.update(
                regime_true=regime_true[split:],
                regime_pred=model.predict_regime(X_test),
                expert_preds=model.predict_expert_pred(X_test),
            )
            results["analysis_moe"] = analysis
    return results


def create_visualization(all_results: dict, output_path: str):
    """Create visualization of regime separation and expert differentiation."""
    n_datasets = len(all_results)
    fig, axes = plt.subplots(n_datasets, 3, figsize=(15, 4 * n_datasets))

    if n_datasets == 1:
        axes = axes.reshape(1, -1)

    for i, (name, results) in enumerate(all_results.items()):
        analysis = results["analysis_moe"]
        regime_true = analysis["regime_true"]
        regime_pred = analysis["regime_pred"]
        expert_preds = analysis["expert_preds"]
        ax1 = axes[i, 0]
        states = np.unique(regime_true)
        left = np.zeros(len(states))
        for k in range(analysis["K"]):
            pct = np.array([100 * np.mean(regime_pred[regime_true == r] == k) for r in states])
            ax1.barh([f"State {r}" for r in states], pct, left=left, label=f"E{k}")
            left += pct
        ax1.legend()
        ax1.set_xlim(0, 100)
        ax1.set_xlabel("Share assigned to each expert (%)")
        ax1.set_title(f"{name}: Holdout assignments")

        # Plot 2: Expert Predictions Scatter
        ax2 = axes[i, 1]
        colors = ["C0" if r == 0 else "C1" for r in regime_true]
        ax2.scatter(expert_preds[:, 0], expert_preds[:, 1], c=colors, alpha=0.3, s=10)
        lims = [expert_preds.min() - 1, expert_preds.max() + 1]
        ax2.plot(lims, lims, "k--", alpha=0.5)
        ax2.set_xlabel("Expert 0 Prediction")
        ax2.set_ylabel("Expert 1 Prediction")
        ax2.set_title(f"{name}: Expert predictions")
        ax3 = axes[i, 2]
        methods = ["Standard", "Fixed blend", "MoE"]
        rmses = [results["Standard"]["rmse"], analysis["fixed_rmse"], results["MoE"]["rmse"]]
        bars = ax3.bar(methods, rmses, color=["gray", "C2", "C0"], alpha=0.7)
        ax3.set_ylabel("RMSE")
        ax3.set_title(f"{name}: RMSE Comparison")
        for bar, rmse in zip(bars, rmses, strict=True):
            ax3.text(
                bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{rmse:.3f}", ha="center", va="bottom", fontsize=8
            )

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"\nVisualization saved: {output_path}")
    plt.close()


def create_regime_demo(X, y, regime_true, config: BenchmarkConfig, output_path: str):
    """
    Create regime-switching demo visualization on Synthetic dataset.
    Shows MoE's ability to detect and separate regimes.
    """
    print("\n[Regime Demo] Creating demo visualization on Synthetic data...")

    # Train/Test split (time-based)
    train_size = int(len(y) * 0.7)
    X_train, X_test = X[:train_size], X[train_size:]
    y_train, y_test = y[:train_size], y[train_size:]
    regime_test = regime_true[train_size:]
    t_test = np.arange(len(y_test))

    # Train Standard GBDT
    params_std = {
        "objective": "regression",
        "boosting": "gbdt",
        "verbose": -1,
        "num_leaves": 31,
        "learning_rate": 0.05,
        "seed": config.seed,
    }
    train_data = lgb.Dataset(X_train, label=y_train)
    model_std = lgb.train(params_std, train_data, num_boost_round=100)
    pred_std = model_std.predict(X_test)

    # Train MoE GBDT
    params_moe = {
        "objective": "regression",
        "boosting": "mixture",
        "verbose": -1,
        "mixture_num_experts": 2,
        "mixture_warmup_iters": 30,
        "num_leaves": 31,
        "learning_rate": 0.05,
        "seed": config.seed,
    }
    model_moe = lgb.train(params_moe, train_data, num_boost_round=100)
    pred_moe = model_moe.predict(X_test)
    regime_pred = model_moe.predict_regime(X_test)
    regime_proba = model_moe.predict_regime_proba(X_test)

    # Identify arbitrary expert labels using the training partition only.
    if np.mean(model_moe.predict_regime(X_train) == regime_true[:train_size]) < 0.5:
        regime_pred = 1 - regime_pred
        regime_proba = regime_proba[:, ::-1]
    regime_acc = np.mean(regime_pred == regime_test)

    # Calculate metrics
    rmse_std = np.sqrt(mean_squared_error(y_test, pred_std))
    rmse_moe = np.sqrt(mean_squared_error(y_test, pred_moe))

    # Create visualization (6 subplots)
    fig = plt.figure(figsize=(16, 12))
    regime_colors = ["#2ecc71", "#e74c3c"]
    regime_names = ["Regime 0 (Bull)", "Regime 1 (Bear)"]

    # 1. Actual vs Predicted Scatter
    ax1 = fig.add_subplot(2, 3, 1)
    ax1.scatter(y_test, pred_std, alpha=0.5, s=20, label=f"Std (RMSE={rmse_std:.3f})")
    ax1.scatter(y_test, pred_moe, alpha=0.5, s=20, label=f"MoE (RMSE={rmse_moe:.3f})")
    lims = [min(y_test.min(), pred_std.min(), pred_moe.min()), max(y_test.max(), pred_std.max(), pred_moe.max())]
    ax1.plot(lims, lims, "k--", alpha=0.5)
    ax1.set_xlabel("Actual")
    ax1.set_ylabel("Predicted")
    ax1.set_title("1. Actual vs Predicted")
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3)

    # 2. Time Series: Standard GBDT
    ax2 = fig.add_subplot(2, 3, 2)
    ax2.plot(t_test, y_test, "k-", alpha=0.7, label="Actual", linewidth=1)
    ax2.plot(t_test, pred_std, "b-", alpha=0.7, label="Predicted", linewidth=1)
    ax2.fill_between(t_test, y_test, pred_std, alpha=0.2, color="red")
    ax2.set_xlabel("Time")
    ax2.set_ylabel("Value")
    ax2.set_title(f"2. Standard GBDT (RMSE={rmse_std:.3f})")
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)

    # 3. Time Series: MoE GBDT
    ax3 = fig.add_subplot(2, 3, 3)
    ax3.plot(t_test, y_test, "k-", alpha=0.7, label="Actual", linewidth=1)
    ax3.plot(t_test, pred_moe, "g-", alpha=0.7, label="Predicted", linewidth=1)
    ax3.fill_between(t_test, y_test, pred_moe, alpha=0.2, color="red")
    ax3.set_xlabel("Time")
    ax3.set_ylabel("Value")
    ax3.set_title(f"3. MoE GBDT (RMSE={rmse_moe:.3f})")
    ax3.legend(fontsize=8)
    ax3.grid(True, alpha=0.3)

    # 4. Regime Estimation
    ax4 = fig.add_subplot(2, 3, 4)
    for r in range(2):
        mask = regime_test == r
        ax4.scatter(t_test[mask], y_test[mask], c=regime_colors[r], alpha=0.6, s=15, label=f"Actual {regime_names[r]}")
    ax4.set_xlabel("Time")
    ax4.set_ylabel("Value")
    ax4.set_title(f"4. Regime Estimation (Acc: {regime_acc:.1%})")
    ax4.legend(fontsize=7, loc="upper right")
    ax4.grid(True, alpha=0.3)

    # 5. Regime Probability Over Time
    ax5 = fig.add_subplot(2, 3, 5)
    for r in range(2):
        ax5.fill_between(t_test, 0, regime_proba[:, r], alpha=0.5, color=regime_colors[r], label=regime_names[r])
    regime_changes = np.where(np.diff(regime_test) != 0)[0]
    for rc in regime_changes:
        ax5.axvline(x=t_test[rc], color="black", linestyle="--", alpha=0.5)
    ax5.set_xlabel("Time")
    ax5.set_ylabel("Probability")
    ax5.set_title("5. Gate Probabilities Over Time")
    ax5.legend(fontsize=8, loc="upper right")
    ax5.set_ylim(0, 1)
    ax5.grid(True, alpha=0.3)

    # 6. MAE by Regime
    ax6 = fig.add_subplot(2, 3, 6)
    errors_std = [np.abs(y_test[regime_test == r] - pred_std[regime_test == r]).mean() for r in range(2)]
    errors_moe = [np.abs(y_test[regime_test == r] - pred_moe[regime_test == r]).mean() for r in range(2)]
    x_pos = np.arange(2)
    width = 0.35
    ax6.bar(x_pos - width / 2, errors_std, width, label="Standard", color="steelblue", alpha=0.7)
    ax6.bar(x_pos + width / 2, errors_moe, width, label="MoE", color="forestgreen", alpha=0.7)
    ax6.set_xlabel("True Regime")
    ax6.set_ylabel("MAE")
    ax6.set_title("6. MAE by Regime")
    ax6.set_xticks(x_pos)
    ax6.set_xticklabels(["Regime 0", "Regime 1"])
    ax6.legend(fontsize=8)
    ax6.grid(True, alpha=0.3, axis="y")

    plt.suptitle("Regime-Switching Demo: Standard GBDT vs MoE GBDT", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"[Regime Demo] Saved: {output_path}")
    plt.close()

    improvement = (rmse_std - rmse_moe) / rmse_std * 100
    print(f"[Regime Demo] Standard RMSE: {rmse_std:.4f}, MoE RMSE: {rmse_moe:.4f} ({improvement:+.1f}%)")
    print(f"[Regime Demo] Regime Accuracy: {regime_acc:.1%}")


def _booster_to_shap_compatible(booster):
    """Convert lightgbm_moe Booster to SHAP-compatible format.

    SHAP's TreeExplainer checks for specific class names like 'lightgbm.basic.Booster'.
    This function converts our Booster to a format SHAP can understand by saving
    to a temporary file and loading with standard lightgbm (if available) or
    creating a compatible wrapper.

    Parameters
    ----------
    booster : lightgbm_moe.Booster
        The booster to convert.

    Returns
    -------
    model : object
        A SHAP-compatible model object.
    """
    import tempfile

    # Try to use standard lightgbm if available
    try:
        import lightgbm as standard_lgb

        # Save to temp file and reload with standard lightgbm
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            model_str = booster.model_to_string(num_iteration=-1)
            f.write(model_str)
            temp_path = f.name

        try:
            return standard_lgb.Booster(model_file=temp_path)
        finally:
            import os

            os.unlink(temp_path)
    except ImportError:
        # Standard lightgbm not available, try direct approach
        # SHAP can sometimes work with the model dump directly
        pass

    # Fallback: return the booster and hope SHAP's internals handle it
    # This may not work, but we'll let the error propagate
    return booster


def create_shap_visualization(X, y, config: BenchmarkConfig, best_moe_params: dict, output_dir: str = "examples"):
    """
    Create SHAP beeswarm plots for MoE components (Gate and Experts).

    This function trains a MoE model with the optimized parameters from the benchmark
    and generates SHAP beeswarm plots for each component (gate and experts).

    Parameters
    ----------
    X : numpy array
        Feature matrix.
    y : numpy array
        Target values.
    config : BenchmarkConfig
        Configuration for training.
    best_moe_params : dict
        Best hyperparameters from Optuna optimization for MoE model.
    output_dir : str
        Directory to save output PNG files.
    """
    print("\n[SHAP] Creating SHAP beeswarm plots for MoE components...")
    print(f"[SHAP] Using optimized MoE params: num_experts={best_moe_params.get('mixture_num_experts', 2)}")

    # Build full params from optimized hyperparameters
    params_moe = {
        "objective": "regression",
        "boosting": "mixture",
        "verbose": -1,
        "num_threads": 4,
        "seed": config.seed,
    }
    params_moe.update(best_moe_params)

    train_data = lgb.Dataset(X, label=y)
    model = lgb.train(params_moe, train_data, num_boost_round=config.num_boost_round)

    # Get component boosters
    boosters = model.get_all_boosters()
    num_experts = model.num_experts()

    # Create feature names
    feature_names = [f"X{i}" for i in range(X.shape[1])]

    import shap

    # Generate individual SHAP plots
    shap_values_dict = {}

    for name, booster in boosters.items():
        print(f"[SHAP] Computing SHAP values for {name}...")

        # Convert to SHAP-compatible format
        shap_model = _booster_to_shap_compatible(booster)
        explainer = shap.TreeExplainer(shap_model)
        shap_values = explainer.shap_values(X)

        # Handle multi-output models (like gate which outputs probabilities for each expert)
        # shap_values can be:
        # - 2D array (n_samples, n_features) for single output
        # - 3D array (n_samples, n_features, n_classes) for multi-class
        # - list of 2D arrays for multi-class (older SHAP versions)
        if isinstance(shap_values, list):
            # For multi-class, use the first class for simplicity
            shap_values_for_plot = shap_values[0]
            print(f"[SHAP] {name} is multi-output ({len(shap_values)} classes), using class 0")
        elif shap_values.ndim == 3:
            # 3D array: (n_samples, n_features, n_classes)
            # Use the first class for plotting
            shap_values_for_plot = shap_values[:, :, 0]
            print(f"[SHAP] {name} is multi-output ({shap_values.shape[2]} classes), using class 0")
        else:
            shap_values_for_plot = shap_values

        shap_values_dict[name] = shap_values_for_plot

        # Create individual beeswarm plot
        # shap.summary_plot handles figure creation internally, so we close all first
        plt.close("all")
        shap.summary_plot(
            shap_values_for_plot,
            X,
            feature_names=feature_names,
            plot_type="dot",  # "dot" is the beeswarm-style plot
            show=False,
        )
        plt.gcf().set_size_inches(10, 6)
        plt.title(f"SHAP Beeswarm: {name}")
        plt.tight_layout()
        output_path = f"{output_dir}/shap_{name}.png"
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close("all")
        print(f"[SHAP] Saved: {output_path}")

    # Create combined figure showing SHAP beeswarm (dot) plots for each component
    n_components = 1 + num_experts  # gate + experts
    fig, axes = plt.subplots(1, n_components, figsize=(6 * n_components, 6))

    component_names = ["gate"] + [f"expert_{k}" for k in range(num_experts)]

    for idx, name in enumerate(component_names):
        shap_vals = shap_values_dict[name]
        mean_abs_shap = np.abs(shap_vals).mean(axis=0)

        # Sort features by importance
        sorted_idx = np.argsort(mean_abs_shap)[::-1]
        sorted_names = [feature_names[i] for i in sorted_idx]

        ax = axes[idx]

        # Create beeswarm-style dot plot
        n_features = len(feature_names)
        for feat_rank, feat_idx in enumerate(sorted_idx):
            shap_feature = shap_vals[:, feat_idx]
            feature_values = X[:, feat_idx]

            # Normalize feature values for coloring (0 to 1)
            fv_min, fv_max = feature_values.min(), feature_values.max()
            if fv_max - fv_min > 1e-10:
                fv_norm = (feature_values - fv_min) / (fv_max - fv_min)
            else:
                fv_norm = np.zeros_like(feature_values)

            # Add jitter to y-axis to create beeswarm effect
            y_jitter = np.random.normal(0, 0.15, size=len(shap_feature))
            y_pos = feat_rank + y_jitter

            # Scatter plot with color representing feature value
            scatter = ax.scatter(
                shap_feature,
                y_pos,
                c=fv_norm,
                cmap="coolwarm",
                s=8,
                alpha=0.6,
                vmin=0,
                vmax=1,
            )

        ax.set_yticks(range(n_features))
        ax.set_yticklabels(sorted_names)
        ax.invert_yaxis()
        ax.set_xlabel("SHAP value")
        ax.set_title(f"{name}")
        ax.axvline(x=0, color="gray", linestyle="-", linewidth=0.5)

    # Add colorbar to the last subplot
    cbar = plt.colorbar(scatter, ax=axes[-1], shrink=0.6)
    cbar.set_label("Feature value\n(low → high)")

    plt.suptitle("MoE Component SHAP Beeswarm", fontsize=14, fontweight="bold")
    plt.tight_layout()
    combined_path = f"{output_dir}/moe_shap_beeswarm.png"
    plt.savefig(combined_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[SHAP] Saved combined plot: {combined_path}")

    print("[SHAP] SHAP visualization complete.")


def generate_markdown_report(all_results: dict, config: BenchmarkConfig) -> str:
    lines = [
        "# Holdout RMSE",
        "",
        f"Final 20% after {config.n_trials} trials per method and {config.n_splits} chronological folds.",
        "Fixed blend uses each expert's mean gate probability over holdout features.",
        "",
        "| Dataset | Standard | Fixed blend | MoE | Fixed minus MoE |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, result in all_results.items():
        d = result["analysis_moe"]
        lines.append(
            f"| {name} | {result['Standard']['rmse']:.5f} | {d['fixed_rmse']:.5f} | "
            f"{result['MoE']['rmse']:.5f} | {d['routing_delta']:+.5f} |"
        )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description="Historical study. Use examples/benchmark.py for current comparisons.")
    parser.add_argument("--trials", type=int, default=100, help="Number of Optuna trials (default: 100)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--splits", type=int, default=5, help="CV splits")
    parser.add_argument("--rounds", type=int, default=100, help="Boosting rounds")
    parser.add_argument("--no-viz", action="store_true", help="Skip visualization")
    parser.add_argument("--no-demo", action="store_true", help="Skip regime demo visualization")
    parser.add_argument("--no-shap", action="store_true", help="Skip SHAP beeswarm visualization")
    parser.add_argument("--output-md", type=str, help="Output markdown file path (e.g., BENCHMARK.md)")
    args = parser.parse_args()

    config = BenchmarkConfig(
        n_trials=args.trials,
        n_splits=args.splits,
        num_boost_round=args.rounds,
        seed=args.seed,
    )

    print("=" * 70)
    print("Benchmark: Standard vs MoE")
    print("=" * 70)
    print(f"Trials: {config.n_trials}, CV Splits: {config.n_splits}, Boost Rounds: {config.num_boost_round}")

    all_results = {}
    synthetic_data = None  # Store for regime demo

    for name, dataset_info in DATASETS.items():
        X, y, regime = dataset_info["generator"](**dataset_info["params"], seed=config.seed)
        all_results[name] = run_benchmark(name, X, y, regime, config)

        # Store Synthetic data for regime demo
        if name == "Synthetic":
            synthetic_data = (X, y, regime)

    print(generate_markdown_report(all_results, config))

    if not args.no_viz:
        create_visualization(all_results, "examples/benchmark_results.png")

    # Regime demo on Synthetic data
    if not args.no_demo and synthetic_data is not None:
        X, y, regime = synthetic_data
        create_regime_demo(X, y, regime, config, "examples/regime_demo.png")

    # SHAP visualization on Synthetic data using optimized MoE params
    if not args.no_shap and synthetic_data is not None and "Synthetic" in all_results:
        X, y, regime = synthetic_data
        best_moe_params = all_results["Synthetic"]["MoE"]["params"]
        create_shap_visualization(X, y, config, best_moe_params, output_dir="examples")

    if args.output_md:
        md_content = generate_markdown_report(all_results, config)
        with open(args.output_md, "w") as f:
            f.write(md_content)
        print(f"\nMarkdown report saved: {args.output_md}")

    print("\nDone!")


if __name__ == "__main__":
    main()
