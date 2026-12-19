# MoE Parameter Reference

Selected parameters for `boosting='mixture'`. For a curated quick-start config, see [the README](../../README.md). For Optuna search templates, see [optuna-recipes.md](optuna-recipes.md).

## Core settings

Enable MoE with `boosting="mixture"`. Start with K and keep the remaining defaults until validation suggests a change. The [generated reference](../Parameters.rst) lists the full training configuration. See also the [migration guide](migration.md).

| Parameter | Default | Role |
|---|---|---|
| `mixture_num_experts` | 2 | Number of regression experts, at least two |
| `mixture_init` | `auto` | Choose an initialization by eligible feature count |
| `mixture_warmup_iters` | 5 | Rounds using the initial responsibilities |
| `mixture_hard_m_step` | true | Restrict tree fitting to assigned samples when feasible. Gradient weighting still uses responsibilities |
| `mixture_gate_num_leaves` | 4 | Maximum leaves per gate tree, up to 131072. Depth is `max(3, ceil(log2(leaves)))` |
| `mixture_gate_learning_rate` | 0.0 | Inherit `learning_rate` at zero, override with a positive rate |
| `mixture_gate_mse_weight` | 0.0 | Add squared mixture error to gate cross-entropy after warmup. Compare 0 and 1 on validation data. Requires regression, GBDT gate, no Markov smoothing or leaf refit. |
| `mixture_gate_lambda_l2` | 1.0 | L2 regularization for gate leaves |
| `mixture_r_smoothing` | `none` | For chronological data, try `ema` |
| `mixture_smoothing_lambda` | 0.0 | Positive with EMA or Markov, zero with no smoothing |

## Experimental settings

Routing estimates each expert’s noise scale from weighted residuals. It uses the absolute loss for L1 regression, pinball loss for quantile regression and squared error otherwise. `mixture_e_step_mode` controls scoring for both routing methods.

The default gate is a multiclass GBDT. `mixture_gate_type="none"` is an input-independent baseline. See [Expert Choice](advanced-routing.md) and [temperature annealing](advanced-progressive.md). `mixture_refit_every_n=0` disables leaf refitting. A positive interval refits at positive multiples of that interval after warmup, counting rounds from zero.

## Smoothing Methods

| Method | Formula | Use Case |
|--------|---------|----------|
| `none` | `r_t = r_t` (no change) | i.i.d. data, regime determinable from X |
| `ema` | `r_t = λ·r_{t-1} + (1-λ)·r_t` | Time-series with persistent regimes |
| `markov` | `p_t = (1-λ) g_t + λ g_{t-1}` | Regime transitions follow Markov chain |

## Initialization Methods

| Mode | Description |
|------|-------------|
| `auto` (default) | Use `projected_interaction` with 2–32 numeric features without missing bins, otherwise `kmeans_features`. Keep at least one warmup round for interaction search. |
| `uniform` | Equal `1/K` responsibility, symmetry broken by a deterministic perturbation |
| `interaction` | Split on changes in the weighted regression slope of another binned numeric feature. Skips categorical features and features with missing bins. Requires `mixture_warmup_iters >= 1`. Search cost is quadratic in feature count. |
| `projected_interaction` | Refine an interaction split with a second axis. Requires consistent slope changes across two training folds and a gain above a search penalty. Same feature and warmup requirements as `interaction`. |
| `random` | Random assignment of each sample to one expert |
| `quantile` | Assign by label quantiles (y-dependent — caution: target leakage) |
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
| `mixture_gate_type="none"` | E-step uses `loss_only`. Explicit `gate_only` is rejected | No gate probabilities to weight by. |
