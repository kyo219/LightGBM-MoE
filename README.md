<img src="docs/logo.png" width=300 />

LightGBM-MoE
============

**A regime-switching / Mixture-of-Experts extension of LightGBM.**

[English](README.md) | [日本語](README.ja.md)

---

## Overview

LightGBM-MoE is a fork of [Microsoft LightGBM](https://github.com/microsoft/LightGBM) that learns how to weight several regression models for each input. The experts and the gate are gradient-boosted trees implemented in C++. One possible use is estimating emissions when the effect of a sensor reading depends on operating conditions.

**Start with a single LightGBM baseline.** The mixture improved RMSE on two of [six public datasets](#evaluation-and-limitations). Try it when information available at prediction time can identify a change in the relationship between inputs and the target.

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
# Set aside validation and final test rows before training.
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

**Single GBDT had lower RMSE on four datasets and the mixture on two.** The mixture reduced RMSE by about 1% on gas turbine NOx and airfoil noise. Both resampling intervals include zero. Electricity demand and concrete strength favored the single model by larger margins.

| UCI task and test setting | Single | Pair | MoE (K=2) | vs single |
|---|---:|---:|---:|---:|
| Bike rentals, 24 hours ahead | 87.18 | 88.35 | 87.34 | +0.18% |
| Electricity demand, 1 hour ahead | 1,121.16 | 1,086.94 | 1,187.02 | +5.87% |
| Gas turbine NOx, later years | 9.991 | 9.964 | **9.855** | −1.36% |
| Concrete strength, unseen recipes | 5.448 | 5.729 | 6.065 | +11.33% |
| Airfoil noise, unseen tunnel conditions | 2.454 | 2.484 | **2.422** | −1.28% |
| Power plant output, full load | 3.180 | 3.300 | 3.308 | +4.03% |

Each row reports RMSE pooled over outer test folds. Lower is better. Negative changes indicate improvement. Time-based tasks use later periods for testing. Repeated measurements with the same conditions stay together. Each method searches eight settings at six capacity limits up to 4,096 total leaves, including the gate. Runtime varies.

Input-dependent weights beat a constant blend of the same experts using mean training weights on all six tasks. Across datasets, **median RMSE was 2.11% higher than single GBDT**. In separate synthetic controls, MoE reduced RMSE by 35.62% when inputs revealed a slope reversal and increased it by 1.15% when the switch was hidden.

![RMSE changes against single GBDT and fixed blending, with paired resampling intervals](bench_results/regression_v3/comparison.svg)

K=2 now uses one gate tree per round. At 64 rounds, RMSE matched the previous implementation on all 26 test folds and median model size fell by 17.8% across paired comparisons. Alternating expert updates and fitting a shared baseline had mixed results across tasks and budgets. [Experiments (Japanese)](docs/moe/benchmark-results.ja.md) · [Model format and migration](docs/moe/migration.md#two-expert-gates)

[Prespecified protocol (Japanese)](docs/moe/benchmark-protocol.ja.md) · [Analysis and limitations (Japanese)](docs/moe/benchmark-results.ja.md) · [Results CSV](bench_results/regression_v3/raw/summary.csv)

### Reproduce the comparison

Run from the root of this checkout. After installation, only the data download needs network access.

```bash
python -m pip install ./python-package xlrd==2.0.2 openpyxl==3.1.5
python examples/benchmark.py --download
python examples/benchmark.py --jobs 4
```

Add `--tasks turbine` for one task. Results go to `benchmark-output/raw/`. See [migration notes](docs/moe/migration.md#python) for the legacy CLI.

### Supported tasks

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
