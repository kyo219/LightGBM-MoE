# MoE migration guide

Rebuild the Python extension and native library together. The early-stopping callback uses a new native checkpoint API. Saved prediction models still use the mixture text format. Older headers may lack the gate type, which is inferred from the presence of gate trees.

## Moving from 50 to 24 MoE settings

Old model files remain usable for prediction, including models trained with `leaf_reuse`. Remove retired keys from training configurations and saved search spaces even when set to zero or false. They now fail validation. All names in this section have the `mixture_` prefix.

| Removed inputs | Migration |
|---|---|
| `estimate_variance`, `e_step_alpha`, `e_step_loss` | Noise scales are estimated per expert. Routing uses L1 for absolute error, pinball for quantile and L2 for the remaining supported objectives. Fixed-scale scoring and explicit loss overrides have no direct replacement. |
| `balance_factor` | Bias correction begins below 0.1/K of total weighted responsibility. |
| `gate_max_depth`, `gate_iters_per_round` | The gate trains once per round with depth `max(3, ceil(log2(gate_num_leaves)))`. Legacy multi-step models keep their tree offsets when saved again. |
| `expert_choice_score` | Both routing methods use `e_step_mode`. Map `combined` to `em`, `gate` to `gate_only` and `loss` to `loss_only`. |
| `expert_dropout_rate`, `dropout_schedule`, `dropout_rate_min`, `dropout_rate_max` | Train every expert each round. |
| `diversity_lambda`, `gate_entropy_lambda` | Compare held-out prediction error across K and initializations. |
| `expert_choice_boost` | Soft Expert Choice multiplies selected odds by K. |
| `refit_leaves`, `refit_trigger`, `refit_decay_rate`, `refit_l2_reg` | Set `refit_every_n` to 0 (off), 1 (every eligible round) or a positive interval. Leaf updates use full replacement and 0.001 additional L2. |
| `elbo_drop_threshold`, `elbo_plateau_threshold`, `elbo_window`, `elbo_min_iter_for_plateau` | Likelihood is diagnostic only. |
| `regrow_oldest_trees`, `regrow_per_fire`, `regrow_min_remaining`, `regrow_mode` | Remove these settings. Existing splits stay fixed. |

Use positive `smoothing_lambda` with `ema` or `markov` and zero with `none`. Only Expert Choice accepts custom capacity and hard selection. Only Token Choice accepts a nonzero load penalty. Omit gate-tree overrides, Markov smoothing and gate-only scoring with `gate_type="none"`. Incompatible settings now raise errors during training and parameter updates.

Previously, `refit_every_n` alone did not enable refitting. Remove any stale interval when migrating a disabled configuration. Positive intervals are incompatible with positive `gate_mse_weight`.

Replace `gate_type="leaf_reuse"` with `"gbdt"`, `init="tree_hierarchical"` with `"auto"` and `r_smoothing="momentum"` with `"ema"` or `"none"`. These alternatives can change predictions.

| Setting | Previous default | New default |
|---|---|---|
| `num_experts` | 4 | 2 |
| `init` | `uniform` | `auto` |
| `gate_num_leaves` | 8 | 4 |
| `gate_learning_rate` | 0.1 | 0 (inherit `learning_rate`) |

Check that any expert-specific arrays have K entries. For consistent behavior across feature sets keep at least one warmup round with `auto`. See [initialization methods](parameters.md#initialization-methods) and the [four-parameter search](optuna-recipes.md).

## Training

- Use `boosting="mixture"`. Remove `mixture_enable`. This legacy flag is rejected even if false or redundant.
- Use `regression`, `regression_l1`, `huber`, `fair`, `quantile` or `mape`. Custom gradients, classification, ranking, linked output objectives, `reg_sqrt` and `init_score` are unsupported.
- Omit `mixture_progressive_mode`, `mixture_seed_iterations`, `mixture_spawn_perturbation`, `mixture_adaptive_lr` and its window and maximum options. All experts now start together and use the configured learning rate.
- Drop `mixture_gate_retrain_interval`. All reported predictions use the fitted gate. `none` is an input-independent baseline for experiments.
- For Markov smoothing evaluate sequences in order with `predict_markov`. Ordinary `predict` scores rows independently.
- Built-in early stopping restores the selected round. Periodic refit retains one forest copy per monitored validation metric. Without refit, checkpoints retain only the round and gate state. A manually truncated final model cannot reconstruct earlier leaf values or temperatures. Checkpoints target prediction and evaluation, not deterministic training resumption.

## Python

`select_num_experts` uses expanding-window RMSE with a one-row gap by default. AIC, BIC, ICL and external validation sets are no longer accepted. Keep the final evaluation period outside the search. Provide a fresh Dataset or retain its raw rows with `free_raw_data=False`.

```python
from lightgbm_moe.pruning import PrunedMoEModel, merge_experts, prune_experts

best_k, search = lgb.select_num_experts(params, train_data, k_range=[2, 3, 4], gap=1)
index = search["k_values"].index(best_k)
rounds = search["details"][index]["best_iteration"]
model = lgb.train({**params, "mixture_num_experts": best_k}, train_data, num_boost_round=rounds)
```

Pruning and merging are optional Python utilities, imported from their submodule. Training results can change with weights, Expert Choice, partial initial splits, temperature schedules and early stopping. Re-evaluate any tuned settings on a separate holdout.
