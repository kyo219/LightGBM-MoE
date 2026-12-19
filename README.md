<img src="docs/logo.png" width=300 />

LightGBM-MoE
============

**A regime-switching / Mixture-of-Experts extension of LightGBM.**

[English](README.md) | [日本語](README.ja.md)

---

## Overview

LightGBM-MoE is a fork of [Microsoft LightGBM](https://github.com/microsoft/LightGBM) that learns how to weight several regression models for each input. The experts and the gate are gradient-boosted trees implemented in C++. One possible use is estimating emissions when the effect of a sensor reading depends on operating conditions.

**Start with a single LightGBM baseline.** The mixture reduced RMSE by more than 1% on one of [six public datasets](#evaluation-and-limitations). Try it when information available at prediction time can identify a change in the relationship between inputs and the target.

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

## Forecasting across regime changes

On a train compressor, average pressure changes switch from negative to positive under load. We withheld the valve signal and predicted the pressure change over the next reading (about 10 seconds). The table shows pooled one-step test RMSE. Lower is better. Units differ across tasks.

| Task | Markov switching regression | LightGBM | LightGBM pair | LightGBM-MoE |
|---|---:|---:|---:|---:|
| Compressor, pressure history | 0.03796 | 0.03435 | 0.03363 | **0.03275** |
| Same compressor with motor current | 0.03608 | 0.03470 | 0.03314 | **0.03312** |
| Office CO₂ change | 40.36 | 40.88 | 39.65 | **36.58** |
| Real GNP growth | **1.140** | 1.156 | 1.158 | 1.161 |
| Synthetic, observable switch | 1.487 | 1.394 | 1.346 | **0.772** |
| Synthetic, same switches with cue hidden | **1.486** | 2.251 | 2.296 | 2.311 |
| Synthetic, no switches | **0.496** | 0.522 | 0.520 | 0.527 |

Hiding the regime cue changed which model won on identical synthetic outcomes. Adding motor current reduced MoE RMSE by 29% on the 146 load transitions, while overall RMSE nearly tied the pair. The office gate matched occupancy at chance level.

[Protocol and transition results (Japanese)](docs/moe/switching-results.ja.md) · [Compressor forecasts](bench_results/switching_v1/cycle.png) · [Summary CSV](bench_results/switching_v1/summary.csv)

## Evaluation and limitations

**Using a ±1% practical tie range, MoE won once, tied twice and lost three times.** Airfoil noise improved by 2.48%, with a resampling interval that includes zero. RMSE rose by 7.49% on concrete strength for unseen recipes.

| UCI task and test setting | Single | Pair | MoE (K=2) | vs single |
|---|---:|---:|---:|---:|
| Bike rentals, 24 hours ahead | 87.18 | 88.35 | 87.17 | −0.01% |
| Electricity demand, 1 hour ahead | 1,121.16 | 1,086.94 | 1,153.93 | +2.92% |
| Gas turbine NOx, later years | 9.991 | 9.964 | 9.972 | −0.19% |
| Concrete strength, unseen recipes | 5.448 | 5.729 | 5.856 | +7.49% |
| Airfoil noise, unseen tunnel conditions | 2.454 | 2.484 | **2.393** | −2.48% |
| Power plant output, full load | 3.180 | 3.300 | 3.267 | +2.72% |

Each row reports RMSE pooled over outer test folds. Lower is better. Negative changes indicate improvement. Time-based tasks use later periods for testing. Repeated measurements with the same conditions stay together. Each method searches eight settings at six capacity limits up to 4,096 total leaves, including the gate. Runtime varies.

Input-dependent weights beat a constant blend of the same experts using mean training weights on all six tasks. Across datasets, **median RMSE was 1.35% higher than single GBDT**. In separate synthetic controls, MoE reduced RMSE by 36.07% when inputs revealed a slope reversal and increased it by 0.71% when the switch was hidden.

![RMSE changes against single GBDT and fixed blending, with paired resampling intervals](bench_results/regression_v4/comparison.svg)

For K=2 squared-error regression the gate now learns faster during warmup. RMSE fell on five of these six tasks versus the previous release branch build. On three additional datasets held out during design, the median change was 0.00%. [Gate experiments (Japanese)](docs/moe/benchmark-results.ja.md) · [Reproduce the old schedule](docs/moe/migration.md#gate-warmup)

[Prespecified protocol (Japanese)](docs/moe/benchmark-protocol.ja.md) · [Analysis and limitations (Japanese)](docs/moe/benchmark-results.ja.md) · [Results CSV](bench_results/regression_v4/raw/summary.csv)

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
