# MoE migration guide

Rebuild the Python extension and native library together. The early-stopping callback uses a new native checkpoint API. Saved prediction models still use the mixture text format. Older headers may lack the gate type, which is inferred from the presence of gate trees.

## Training

- Use `boosting="mixture"`. Remove `mixture_enable`. A redundant legacy flag is accepted. Using it alone to enable MoE raises an error.
- Use `regression`, `regression_l1`, `huber`, `fair`, `quantile` or `mape`. Custom gradients, classification, ranking, linked output objectives, `reg_sqrt` and `init_score` are unsupported.
- Omit `mixture_progressive_mode`, `mixture_seed_iterations`, `mixture_spawn_perturbation`, `mixture_adaptive_lr` and its window and maximum options. All experts now start together and use the configured learning rate.
- Drop `mixture_gate_retrain_interval`. The experimental `leaf_reuse` gate trains on leaf-aggregated targets every round. All reported predictions use the fitted gate. `none` is an input-independent baseline for experiments.
- For Markov smoothing evaluate sequences in order with `predict_markov`. Ordinary `predict` scores rows independently.
- Built-in early stopping restores the selected round. Refit and regrow retain one forest copy per monitored validation metric. Without refit, checkpoints retain only the round and gate state. A manually truncated final model cannot reconstruct earlier leaf values or temperatures. Checkpoints target prediction and evaluation, not deterministic training resumption.

## Python

`select_num_experts` uses expanding-window RMSE with a one-row gap by default. AIC, BIC, ICL and external validation sets are no longer accepted. Keep the final evaluation period outside the search. Provide a fresh Dataset or retain its raw rows with `free_raw_data=False`.

```python
from lightgbm_moe.pruning import PrunedMoEModel, merge_experts, prune_experts

best_k, search = lgb.select_num_experts(params, train_data, k_range=[2, 3, 4], gap=1)
index = search["k_values"].index(best_k)
rounds = search["details"][index]["best_iteration"]
model = lgb.train({**params, "mixture_num_experts": best_k}, train_data, num_boost_round=rounds)
```

Pruning and merging are optional Python utilities, imported from their submodule. Training results may change for leaf reuse, no-gate routing, unsplittable rounds and early stopping. Re-evaluate any tuned settings on a separate holdout.
