# MoE migration guide

## Python regression

Use [`fit_moe`](residual.md) with disjoint training, validation and calibration data. Keep a separate test set. The automatic estimator now covers independent rows and sequences with a single fit.

| Earlier API | Current API |
| --- | --- |
| `fit_adaptive_regimes(X, y, validation=..., calibration=...)` | `fit_moe(X, y, validation=..., calibration=...)` |
| `AdaptiveRegimeRegressor` | `MoERegressor` returned by `fit_moe` |
| `AdaptiveRegimeFilter` | `MoEFilter` returned by `model.filter()` |
| `PredictiveDistribution` | Unchanged. Use `.mean` for point predictions from `predict_then_observe`. |

The new names replace the old ones without aliases. Load trusted `adaptive-regimes-v1` through `v3` JSON with `MoERegressor.load_model(path)` and `adaptive-regime-filter-v1` through `v7` with `MoEFilter.load_model(path)`. A filter checkpoint can include observed features and labels.

The standalone additive, two-state and local-growth estimators, `ExpertMonitor` and `AdaptiveStream` have been retired. For new fits, replace `fit_experts`, `fit_regimes` or the local-growth prototype with `fit_moe`. Selection and predictions can change. Inspect `model.selection` and `model.history` for training decisions and `stream.experts` and `stream.states` for additions after deployment. These describe the selected model and do not reproduce the former standalone diagnostics.

To serve a standalone checkpoint, keep the [original package](https://github.com/kyo219/LightGBM-MoE/tree/0f075d4d6e9a637250b4ee9ab8c2a25e8c8a39ff) that produced it or retrain from data. Private Python pickle caches are version-specific.

## Native mixture

Existing `boosting="mixture"` models continue to use `Booster`. The remaining notes apply to the [native API](native.md).

Rebuild the Python extension and native library together. The early-stopping callback uses a new native checkpoint API. Saved prediction models still use the mixture text format. Older headers may lack the gate type, which is inferred from the presence of gate trees.

## Gate warmup

For K=2 squared-error regression with `mixture_gate_learning_rate=0`, the gate uses the square root of the current `learning_rate` during `mixture_warmup_iters` when that rate is below 1. After warmup it follows the expert rate. Other objectives and K≥3 retain their previous behavior. An explicit positive gate rate always wins.

To reproduce the previous constant-rate schedule, set `mixture_gate_learning_rate` to the same positive value as `learning_rate`. If a callback changes the expert rate, pass the same schedule for both parameters to reproduce the previous behavior. Existing saved predictions and the model format are unchanged.

## Two-expert gates

New K=2 models store a single gate tree per round in `[binary_gate_model]`. Use the updated native library and Python package to read them. The new reader preserves both outputs of old `[gate_model]` files, including when resaving. K≥3 keeps its existing format.

`predict_regime_proba(X)` still returns two columns for K=2. The extracted gate's `predict(X, raw_score=True)` now returns a vector `z` of shape `(N,)` for new K=2 models. The two logits are `(z, -z)`. Read the full model's probabilities for routing. Check the extracted score shape when processing mixed archives. Retraining with feature subsampling or quantized gradients can produce different predictions from a two-tree gate.

## Moving from 50 to 12 MoE settings

Old model files remain usable for prediction, including models trained with `leaf_reuse`. Remove retired keys from training configurations and saved search spaces even when set to zero or false. They now fail validation. All names in this section have the `mixture_` prefix.

| Removed inputs | Migration |
|---|---|
| `estimate_variance`, `e_step_alpha`, `e_step_loss` | Noise scales are estimated per expert. Routing uses L1 for absolute error, pinball for quantile and L2 for the remaining supported objectives. Fixed-scale scoring and explicit loss overrides have no direct replacement. |
| `balance_factor`, `load_balance_alpha` | Remove both. Training leaves the prevalence of each regime unconstrained. |
| `gate_max_depth`, `gate_iters_per_round` | The gate trains once per round with depth `max(3, ceil(log2(gate_num_leaves)))`. Legacy multi-step models keep their tree offsets when saved again. |
| `expert_choice_score`, `e_step_mode` | Responsibilities combine the learned gate and residual scores. |
| `routing_mode`, `expert_choice_hard`, `expert_capacity_factor`, `expert_choice_boost` | Remove allocation quotas. Compare validation error within rare groups. |
| `gate_type` | All new models train a GBDT gate. For a fixed blend use [diagnostics](advanced-collapse.md). |
| `expert_max_depths`, `expert_num_leaves`, `expert_min_data_in_leaf`, `expert_min_gain_to_split`, `expert_extra_trees` | Use the shared LightGBM options `max_depth`, `num_leaves`, `min_data_in_leaf`, `min_gain_to_split` and `extra_trees`. Retune scalar values on validation data. |
| `r_smoothing` | For Markov smoothing keep just the positive `smoothing_lambda`. For independent predictions omit both. Training-only EMA has no exact replacement. |
| `expert_dropout_rate`, `dropout_schedule`, `dropout_rate_min`, `dropout_rate_max` | Train every expert each round. |
| `diversity_lambda`, `gate_entropy_lambda` | Compare held-out prediction error across K and initializations. |
| `refit_leaves`, `refit_trigger`, `refit_decay_rate`, `refit_l2_reg` | Set `refit_every_n` to 0 (off), 1 (every eligible round) or a positive interval. Leaf updates use full replacement and 0.001 additional L2. |
| `elbo_drop_threshold`, `elbo_plateau_threshold`, `elbo_window`, `elbo_min_iter_for_plateau` | Likelihood is diagnostic only. |
| `regrow_oldest_trees`, `regrow_per_fire`, `regrow_min_remaining`, `regrow_mode` | Remove these settings. Existing splits stay fixed. |

Replace `init="uniform"`, `"tree_hierarchical"`, `"balanced_kmeans"`, `"quantile"` or `"random"` with `auto`. The regression objective `objective="quantile"` remains available.

`kmeans_features` now assigns rows to the nearest center without a capacity limit. GMM initialization uses these clusters to estimate initial mixing weights. On wide inputs, `auto` screens slope candidates instead of switching to clustering. See the [initialization comparison (Japanese)](initialization.ja.md).

All initializers require `warmup_iters >= 1`. Quantile routing now includes the scale normalization of the asymmetric Laplace density. Retraining can change predictions.

Previously, `refit_every_n` alone did not enable refitting. Remove any stale interval when migrating a disabled configuration. Positive intervals are incompatible with positive `gate_mse_weight`.

| Setting | Previous default | New default |
|---|---|---|
| `num_experts` | 4 | 2 |
| `init` | `uniform` | `auto` |
| `gate_num_leaves` | 8 | 4 |
| `gate_learning_rate` | 0.1 | 0 (inherit `learning_rate`) |

See [initialization methods](parameters.md#initialization-methods) and the [four-parameter search](optuna-recipes.md).

## Training

- `boost_from_average=true` now starts every expert at the shared training objective's initial score. To reproduce the previous zero start, set `boost_from_average=false` before training. The gate still starts with zero logits. Retraining can change predictions. Previously saved models require no conversion.
- The default hard M-step counts tied winners together, ignores zero-weight rows when counting support, and [tapers other rows’ contributions](architecture.md#expert-updates) for small groups. Leaf refit uses the same weighting. Retraining can change predictions for rare groups.
- Use `boosting="mixture"`. Remove `mixture_enable`. This legacy flag is rejected even if false or redundant.
- Use `regression`, `regression_l1`, `huber`, `fair`, `quantile` or `mape`. Custom gradients, classification, ranking, linked output objectives, `reg_sqrt` and `init_score` are unsupported.
- Omit `mixture_progressive_mode`, `mixture_seed_iterations`, `mixture_spawn_perturbation`, `mixture_adaptive_lr` and its window and maximum options. All experts now start together and use the configured learning rate.
- Drop `mixture_gate_retrain_interval`. All reported predictions use the fitted gate.
- For Markov smoothing evaluate sequences in order with `predict_markov`. Ordinary `predict` scores rows independently.
- Built-in early stopping restores the selected round. Periodic refit retains one forest copy per monitored validation metric. Without refit, checkpoints retain only the round and gate state. A manually truncated final model cannot reconstruct earlier leaf values or temperatures. Checkpoints target prediction and evaluation, not deterministic training resumption.

## Python

`diagnose_moe` now reports `routing_gain` relative to a constant blend of the same experts. It returns `None` when that baseline has zero error. Expert correlations can also be `None`. See [the diagnostic definitions](advanced-collapse.md).

`examples/benchmark.py` runs the [regression benchmark](benchmark-results.ja.md). Run `--download` once, then use `--jobs 4` or select tasks with `--tasks bike turbine`. The former Optuna comparison, its `--trials` and plotting options, and the financial series remain available via `examples/benchmark_legacy.py`. Its generators live in `examples/benchmark_data.py`.

`select_num_experts` now compares ordinary GBDT (K=1) with K=2, 3 and 4 by default. To restrict the search to mixtures, pass `k_range=[2, 3, 4]`. K=1 is only a search result and is invalid as a native `mixture_num_experts` value. Use the returned training parameters. The placeholder `models` list is gone. Model selection uses expanding-window RMSE with a one-row gap by default. Remove `criterion` and `valid_sets`. Pass arguments after `k_range` by keyword. Keep the final evaluation period outside the search. Provide a fresh Dataset or retain its raw rows with `free_raw_data=False`.

`num_boost_round` now sets a single-GBDT leaf budget. With expert leaf limit L (capped by `2**max_depth` for positive depth), gate leaf limit G and R rounds, `leaf_budget = R * L`. K=1 costs L per round. K=2 costs `2 * L + G`. K≥3 costs `K * (L + G)` including K gate trees. Each candidate gets `round_limit = floor(leaf_budget / leaves_per_round)`. Increase R if any candidate cannot fit a complete round. With L=6, G=4 and R=133 the limits are 133, 49, 26 and 19. Actual leaf counts, runtime and memory can differ. Exact ties favor smaller K.

Use `params` and `best_iteration` from the same result. The returned parameters omit early stopping and adjust the temperature endpoint so a shorter fit follows the selected prefix of the original schedule.

```python
import lightgbm_moe as lgb

best_k, search = lgb.select_num_experts(params, train_data, gap=1)
best = search["details"][search["k_values"].index(best_k)]
model = lgb.train(best["params"], train_data, num_boost_round=best["best_iteration"])
```

The `lightgbm_moe.pruning` module has been removed. Its wrappers still evaluated every original tree and could discard useful rare patterns. For a smaller model, compare smaller K values before fitting the final model. Re-evaluate tuned settings on a separate holdout.
