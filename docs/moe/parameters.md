# MoE Parameter Reference

All 12 MoE settings for `boosting='mixture'`. For a curated quick-start config, see [the README](../../README.md). For Optuna search templates, see [optuna-recipes.md](optuna-recipes.md).

## Core settings

Enable MoE with `boosting="mixture"`. Start with K and keep the remaining defaults until validation suggests a change. The [generated reference](../Parameters.rst) lists the full training configuration. See also the [migration guide](migration.md).

| Parameter | Default | Role |
|---|---|---|
| `mixture_num_experts` | 2 | Number of regression experts, at least two |
| `mixture_init` | `auto` | Choose an initialization by eligible feature count |
| `mixture_warmup_iters` | 5 | Rounds using the initial responsibilities, at least one |
| `mixture_hard_m_step` | true | Restrict tree fitting to assigned samples when feasible. Gradient weighting still uses responsibilities |
| `mixture_gate_num_leaves` | 4 | Maximum leaves per gate tree, up to 131072. Depth is `max(3, ceil(log2(leaves)))` |
| `mixture_gate_learning_rate` | 0.0 | Inherit `learning_rate` at zero, override with a positive rate |
| `mixture_gate_mse_weight` | 0.0 | Add squared mixture error to gate cross-entropy after warmup. Compare 0 and 1 on validation data. Requires regression, GBDT gate, no Markov smoothing or leaf refit. |
| `mixture_gate_lambda_l2` | 1.0 | L2 regularization for gate leaves |
| `mixture_refit_every_n` | 0 | Refit leaves on positive zero-based rounds divisible by n after warmup. Zero disables refitting |
| `mixture_gate_temperature_init` | 1.0 | Positive starting temperature of the gate softmax |
| `mixture_gate_temperature_final` | 1.0 | Positive endpoint of the [temperature schedule](advanced-progressive.md) |
| `mixture_smoothing_lambda` | 0.0 | Fraction of the previous raw gate probability to mix in, from 0 to 1 |

For chronological inputs, a positive λ gives `p[t] = (1−λ) g[t] + λ g[t−1]`. The first row uses its own gate. Use `predict_markov` on one ordered sequence at a time. Ordinary `predict` always scores rows independently. Compare with an explicit lagged feature on a future window.

## Initialization Methods

| Mode | Description |
|------|-------------|
| `auto` (default) | Use `projected_interaction` with 2–32 numeric features without missing bins, otherwise `kmeans_features`. Keep at least one warmup round for interaction search. |
| `interaction` | Split on changes in the weighted regression slope of another binned numeric feature. Skips categorical features and features with missing bins. Requires `mixture_warmup_iters >= 1`. Search cost is quadratic in feature count. |
| `projected_interaction` | Refine an interaction split with a second axis. Requires consistent slope changes across two training folds and a gain above a search penalty. Same feature and warmup requirements as `interaction`. |
| `random` | Random assignment of each sample to one expert |
| `quantile` | Assign by training label quantiles. Check whether the gate can recover this partition from inputs |
| `balanced_kmeans` | Balanced clustering on features and labels |
| `gmm` | Gaussian mixture clustering on features and labels |

Both interaction methods keep partial splits. If fewer than K groups are found, experts assigned to the same group share its responsibility equally. With no split, every row starts at 1/K without perturbation.

The `kmeans_features` and `gmm_features` variants exclude labels when initializing clusters.

## Prediction APIs

| Method | Output Shape | Description |
|--------|--------------|-------------|
| `predict(X)` | `(N,)` | Final prediction: weighted mixture of expert predictions |
| `predict_regime(X)` | `(N,)` int | Most likely regime index: `argmax_k(gate_proba)` |
| `predict_regime_proba(X)` | `(N, K)` | Gate probabilities for each expert (sums to 1) |
| `predict_expert_pred(X)` | `(N, K)` | Individual prediction from each expert |
| `predict_markov(X)` | `(N,)` | Prediction with Markov-smoothed regime switching |
| `predict_regime_proba_markov(X)` | `(N, K)` | Gate probabilities with Markov smoothing |
| `is_mixture()` | `bool` | Check if model is MoE |
| `num_experts()` | `int` | K |

## Auto-applied Settings

The library forces some settings to avoid known footguns:

| When | Forced setting | Why |
|------|----------------|-----|
| All MoE models | per-expert `bagging_fraction=1.0`, `bagging_freq=0` | Sparse activation already restricts each expert; double-bagging produces degenerate histograms (#16). Gate-side bagging values are still respected. |
| `use_quantized_grad=true` (under MoE) | `quant_train_renew_leaf=true` on every expert + gate | Without renewal the quantized leaf-output path is biased by sparse-activation `hess≈1e-12` rows, causing 3-20× RMSE blow-up. |
