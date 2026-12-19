<img src="docs/logo.png" width=300 />

LightGBM-MoE
============

**A regime-switching / Mixture-of-Experts extension of LightGBM.**

[English](README.md) | [日本語](README.ja.md)

---

## Overview

LightGBM-MoE is a fork of [Microsoft LightGBM](https://github.com/microsoft/LightGBM) that implements **Mixture-of-Experts (MoE) / Regime-Switching GBDT** natively in C++:

```
ŷ(x) = Σₖ gₖ(x) · fₖ(x)
```

- `fₖ(x)`: Expert k's prediction (K regression GBDTs)
- `gₖ(x)`: Gate's routing probability for expert k (softmax)
- `K`: Number of experts (hyperparameter)

## Requirements

- **Python**: 3.10+
- **OS**: Linux (x86_64, aarch64), macOS (Intel, Apple Silicon)
- **Build**: CMake 3.16+ and a C++ compiler (GCC, Clang, or Apple Clang) when installing from source

## Installation

```bash
# From GitHub (builds from source)
pip install "git+https://github.com/kyo219/LightGBM-MoE.git#subdirectory=python-package"

# Editable install for development
git clone https://github.com/kyo219/LightGBM-MoE.git
cd LightGBM-MoE/python-package
pip install -e .
```

## Quick Start

```python
import lightgbm_moe as lgb

params = {
    'boosting': 'mixture',           # Enable MoE mode
    'mixture_num_experts': 2,        # Number of experts (search 2-4 for your data)
    'objective': 'regression',
    'metric': 'rmse',
    'verbose': -1,
}

train_data = lgb.Dataset(X_train, label=y_train)
valid_data = lgb.Dataset(X_valid, label=y_valid, reference=train_data)

model = lgb.train(
    params, train_data,
    num_boost_round=500,
    valid_sets=[valid_data],
    callbacks=[lgb.early_stopping(stopping_rounds=50)],
)

# Predictions
y_pred = model.predict(X_test)                      # Weighted mixture
regime = model.predict_regime(X_test)               # Regime index (argmax)
regime_proba = model.predict_regime_proba(X_test)   # Gate probabilities (N, K)
expert_preds = model.predict_expert_pred(X_test)    # Expert predictions (N, K)
```

## Choosing a model

The standard search varies four of the [12 MoE settings](docs/moe/parameters.md). Defaults are `mixture_num_experts=2`, `mixture_init="auto"`, `mixture_gate_num_leaves=4` and `mixture_gate_mse_weight=0`. The gate inherits the global learning rate by default.

`auto` uses projected slope splits for at least two numeric features without missing bins. Above 32 eligible features it screens the slope candidates to 32 and keeps every eligible split axis. Otherwise, with fewer than two eligible features, it uses nearest-centroid clustering. [Initialization](docs/moe/parameters.md#initialization-methods) imposes no expert quotas.

Gate probabilities are weights inferred from the input. Training responsibilities also depend on observed labels. Regime IDs can change between fits.

- For time series, order rows chronologically and reserve a final holdout. `select_num_experts` compares single GBDT (K=1) with mixtures (K=2–4) on expanding windows under a common leaf cap, including gate trees. `num_boost_round` sets the single-GBDT budget. [Refit](docs/moe/migration.md#python) using the returned `params`. Set `gap` for your forecast horizon.
- For persistent regimes, compare lagged features with a positive `mixture_smoothing_lambda` and chronological `predict_markov`.
- Inspect `predict_regime_proba` and expert outputs on held-out rows. Compare with a single LightGBM and an average of independently seeded models.

When the effect of one feature changes with another feature, try `mixture_num_experts=2` with `mixture_init="interaction"`. This searches the training data for splits where regression slopes change. Search cost grows quadratically with the number of features.

For boundaries involving two inputs, try `mixture_init="projected_interaction"`. Compare `mixture_gate_mse_weight` values of 0 and 1 on validation data. The latter adds squared prediction error to the gate loss. The [boundary and gate study (Japanese)](docs/moe/predictive-routing.ja.md) found gains and regressions depending on the data.

## Evaluation and limitations

In a [comparison under a common leaf cap (Japanese)](docs/moe/release-review.ja.md), Auto-K beat single LightGBM in 25 of 48 synthetic cases, tied in 14 and lost in 9. Median RMSE improvement was 1.67%. Across nine holdouts on three real series, the default K=2 mixture beat single LightGBM six times. It beat a fixed blend of the same experts four times. Check both comparisons to measure the contribution of input-dependent routing.

The [early ablation](docs/moe/ablation.md), [initialization study (Japanese)](docs/moe/routing-study.ja.md) and [historical wide study](bench_results/wide_v081/) used different configurations or budgets.

Training supports single-output regression. Classification and custom objectives are unsupported. Periodic refit is experimental. See the [migration guide](docs/moe/migration.md) for configuration, Auto-K and pruning changes.

## Documentation

| Topic | Doc |
|---|---|
| Key parameters (MoE core, Gate, Smoothing, Prediction APIs) | [docs/moe/parameters.md](docs/moe/parameters.md) |
| Optuna search templates | [docs/moe/optuna-recipes.md](docs/moe/optuna-recipes.md) |
| Leaf budgets, routing and rolling holdouts (Japanese) | [docs/moe/release-review.ja.md](docs/moe/release-review.ja.md) |
| Design review of all 24 previous settings (Japanese) | [docs/moe/design-review.ja.md](docs/moe/design-review.ja.md) |
| Fixed-blend comparison with `diagnose_moe` | [docs/moe/advanced-collapse.md](docs/moe/advanced-collapse.md) |
| SHAP analysis for MoE components | [docs/moe/shap.md](docs/moe/shap.md) |
| `int8` & `use_quantized_grad` compatibility (8-axis matrix) | [docs/moe/int8-compat.md](docs/moe/int8-compat.md) |
| Architecture & EM-loop deep dive | [docs/moe/architecture.md](docs/moe/architecture.md) |
| v0.8 partition re-grow design (math + impl plan) | [docs/v0.8/partition_regrow_design.md](docs/v0.8/partition_regrow_design.md) |
| v0.7 leaf-refit acceptance bench | [bench_results/v0_7_acceptance_FINAL.md](bench_results/v0_7_acceptance_FINAL.md) |
| v0.8 acceptance bench (per-config + bad-init recovery) | [bench_results/v0_8_acceptance_FINAL.md](bench_results/v0_8_acceptance_FINAL.md) |
| v0.8 500-trial search (Optuna picks refit/regrow OFF for tuned configs) | [bench_results/v0_8_search_FINAL.md](bench_results/v0_8_search_FINAL.md) |

## License

MIT license. Based on [Microsoft LightGBM](https://github.com/microsoft/LightGBM).
