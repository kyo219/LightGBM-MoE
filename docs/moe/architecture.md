# Technical Deep Dive

The [code map](#6-code-map) links the individual phases of the native training loop.

## 1. Architecture

The MoE model is **K Expert GBDTs** (regression, same objective as the mixture) plus **1 Gate GBDT** (multiclass with `num_class = K`):

```
                    ┌─────────────┐
                    │   Input X   │
                    └──────┬──────┘
           ┌───────────────┼───────────────┐
           ▼               ▼               ▼
    ┌────────────┐  ┌────────────┐  ┌────────────┐
    │  Expert 0  │  │  Expert 1  │  │    Gate    │
    │   (GBDT)   │  │   (GBDT)   │  │   (GBDT)   │
    │ Regression │  │ Regression │  │ Multiclass │
    └─────┬──────┘  └─────┬──────┘  └─────┬──────┘
          │  f₀(x)        │  f₁(x)        │ logits z
          ▼               ▼               ▼
    ┌─────────────────────────────────────────────┐
    │           Weighted Combination              │
    │  ŷ = Σₖ softmax((z + b)/T)ₖ · fₖ(x)         │
    └─────────────────────────────────────────────┘
```

Key state held on `MixtureGBDT`:

| Component | Implementation | Field |
|---|---|---|
| Expert GBDTs | K independent regression GBDTs | `experts_` (`vector<unique_ptr<GBDT>>`) |
| Gate GBDT | one multiclass GBDT (K classes) | `gate_` |
| Responsibilities r_ik | N × K soft assignments (sample-major) | `responsibilities_` |
| Per-expert noise scale σ_k² (or b_k) | size K, M-step updated each round | `expert_variance_` |
| Load-balancing bias b_k | size K, DeepSeek-style routing nudge | `expert_bias_` |
| Bias-free prior π_k(x) = softmax(z/T) | used by E-step / ELBO | `gate_proba_no_bias_` |
| Routing distribution softmax((z+b)/T) | used for ŷ and inference | `gate_proba_` |

The default gate has depth 3, four leaves per tree and L2 regularization 1. It inherits the model learning rate unless `mixture_gate_learning_rate` is positive.

## 2. The EM training loop

1. Update the gate temperature and compute expert predictions and gate probabilities.
2. During warmup, retain the initial responsibilities. Afterwards, recompute responsibilities, apply optional smoothing, update load, balancing bias and expert noise scales, and run any scheduled refit.
3. Fit the experts and the GBDT gate, including during warmup.
4. Refresh predictions for evaluation. Marginal likelihood is diagnostic only.

### 2.1 Forward — and why two views of the gate distribution

`Forward()` computes:

- expert predictions `f_k(x_i)` from each expert GBDT (sample-major mirror in `expert_pred_sm_`);
- the gate's **routing distribution** `gate_proba_` = `softmax((z + b)/T)` — used for ŷ during training and for inference;
- the gate's **prior distribution** `gate_proba_no_bias_` = `softmax(z/T)` — used as π_k(x) in the E-step and ELBO.

The split exists because `expert_bias_` is a routing-decision nudge from DeepSeek's "Auxiliary-Loss-Free Load Balancing" (2024) — it is *not* part of the probabilistic model. If b enters the prior π_k that defines responsibilities, the gate is forced to spend each EM iter "undoing" the bias the load balancer just added. PR [#25](https://github.com/kyo219/LightGBM-MoE/pull/25) fixed this on the gradient side; the prior side stayed bias-tainted until this fix landed in the same line of work. See `gate_proba_no_bias_` doc-comment in `mixture_gbdt.h` for the full rationale.

All gate types share the same forward and inference routing rule. With no trained gate, weights are input-independent.

### 2.2 E-step — `r_ik` as a Bayesian posterior

`EStep()` computes per sample, per expert:

```
score_ik = log π_k(x_i)                       // (a) prior — bias-free
         + log_norm_k                          // (b) per-expert log-density normalizer
         − inv_scale_k · loss(y_i, f_k(x_i))   // (c) y_i log-likelihood exponent
         − load_penalty_k                      // (d) auxiliary load-balance, optional
r_ik = softmax_k(score_ik)
```

Three modes via `mixture_e_step_mode`:

| Mode | Score | When to use |
|---|---|---|
| `em` (default) | full prior + log-density | Standard EM; gate prior plus expert-fit posterior |
| `loss_only` | `−α · loss` only | Gate is locked into wrong initial beliefs; let expert error dominate routing |
| `gate_only` | `log π_k(x_i)` only | Diagnostics — pure gate routing, expert error ignored |

When `mixture_gate_type="none"`, the mode is forced to `loss_only` (no gate probabilities exist).

**Loss → log-density mapping** (selected by `e_step_loss_type_`, derived from the objective):

| `e_step_loss_type_` | `log_norm_k` | `inv_scale_k` | Density model |
|---|---|---|---|
| `l2` | `−½ log σ_k²` | `1 / (2 σ_k²)` | Gaussian likelihood |
| `l1` | `−log(2 b_k)` | `1 / b_k` | Laplace likelihood |
| `quantile` | `0` | `1 / scale_k` | Pinball as pseudo-energy (no proper density) |

The `0.5·log(2π)` constant in the Gaussian normalizer is dropped because it is k-independent and cancels under softmax.

**Auxiliary load-balance penalty** (`mixture_load_balance_alpha > 0`, default off):
```
load_penalty_k = α · log(load_k · K)
```
where `load_k = Σ_i w_i r_ik / Σ_i w_i` is the previous round's expert load. Overloaded experts (load > 1/K) get a positive penalty subtracted from their score; underloaded experts get a negative penalty (i.e. a bonus). This is the classic Switch-Transformer-style auxiliary loss; the DeepSeek loss-free bias path (`UpdateExpertBias`) is the recommended alternative for regime-switching workloads where genuine imbalance (e.g. 70/30) is correct.

**Variance estimation M-step** (`UpdateExpertVariances`)

In the following formulas use `w_i r_ik` in place of `r_ik` for weighted data.

```
σ_k² = Σ_i r_ik (y_i − f_k(x_i))² / Σ_i r_ik       // l2: Gaussian
b_k  = Σ_i r_ik |y_i − f_k(x_i)| / Σ_i r_ik       // l1: Laplace
scale_k = Σ_i r_ik · pinball(y_i, f_k) / Σ_i r_ik // quantile: pseudo-scale
```

This is the standard Jordan-Jacobs M-step on the noise scale. With `mixture_estimate_variance=true` (default since [#24](https://github.com/kyo219/LightGBM-MoE/pull/24)), the responsibility softmax is the actual Bayesian posterior — y-scale invariant, free of the temperature hyperparameter `mixture_e_step_alpha` that legacy code held fixed. Setting `false` re-enables the legacy fixed-alpha behavior and emits a warning at Init.

The `expert_variance_[k]` floor at `kMixtureEpsilon` prevents collapse on fully de-routed experts (`Σ_i r_ik → 0`). The dimension trap fixed in this codebase: quantile users previously got `pinball / E[diff²]` because the residual term was hardcoded to `(diff·diff)` — dimensionally `O(1/diff)` and silently temperature-coupled to y-scale. Now each loss type accumulates its own residual term, matching the E-step's exponent.

### 2.3 M-step on experts

`MStepExperts()` computes responsibility-weighted gradients per expert and adds one tree:

```
grad_k[i] = r_ik · ∂L(y_i, f_k(x_i)) / ∂f_k(x_i)
hess_k[i] = max(r_ik · ∂²L / ∂f_k², kMixtureEpsilon)
experts_[k]->TrainOneIter(grad_k, hess_k)
```

**Hard M-step** (`mixture_hard_m_step=true`, default): builds a per-expert sample subset from `argmax_k r_ik` and passes it to `SetBaggingData`, so each expert's tree learner only constructs histograms over its assigned samples. **The gradients themselves stay soft (r-weighted)**; the hard part is which rows are visible to each expert. This is the sparse-activation optimization from #10 / #16, ~3-5× speedup at large K. Falls back to dense activation if a partition has fewer than `max(2 · min_data_in_leaf, 16)` samples — otherwise SerialTreeLearner can pick a split with one side empty and CHECK-fail.

The earlier behavior zeroed gradients for non-winners outright; that produced expert collapse whenever bagging fell back to the full dataset (losers got *no* gradient signal at all for those samples, so the gate could not learn to route to them). Soft-gradient + hard-bagging is the post-#16 design.

### 2.4 M-step on gate

`MStepGate()` trains the gate GBDT with **soft cross-entropy against the full responsibility distribution** (Jordan-Jacobs), not against argmax pseudo-labels. With logit `u = z/T` and `p = softmax(u)`:

```
∇L/∇z_ik = (1/T) (p_k − r_k)              // base CE gradient
∇²L/∇z_ik² = (K/(K−1)) · p(1−p) / T²       // Friedman factor on the K-redundant softmax
```

Three subtleties that all matter:

1. **Bias-free target** — gradient is computed against `softmax(z/T)`, not `softmax((z+b)/T)`. Same DeepSeek-LB rationale as the prior split in §2.1.
2. **Temperature chain rule** — `(p − r)/T` and `p(1−p)/T²`. Earlier code used `(p−r)` and `p(1−p)` directly, mis-scaling the Newton step by T at non-unit temperatures (introduced when temperature annealing landed without updating the gradient).
3. **Friedman K/(K−1) factor** — matches standard LightGBM `MulticlassSoftmax::GetGradients` in `multiclass_objective.hpp`. Without it, Newton leaf values are systematically `(K−1)/K` of standard (e.g. 2/3 at K=3, 9/10 at K=10).

**Optional prediction term.** When `mixture_gate_mse_weight = a > 0`, after warmup the GBDT gate also minimizes a local squared prediction loss. The routing probabilities q include the current balancing bias. The expert predictions f include the latest expert updates. For a row with target y, use

```
m = sum_k q_k f_k
J_k = q_k (f_k - m) / T
extra gradient = c (m - y) J_k
extra curvature = c K/(K-1) J_k²
```

The positive diagonal Gauss–Newton approximation avoids negative curvature. Set c to a divided by the weighted training MSE of the pre-update predictions, or zero for a perfect fit. The scale stays fixed within the round. Row weights always apply to gate cross-entropy, including during warmup, and to the optional prediction term. The auxiliary term changes the optimization criterion, so EM likelihood monotonicity and calibrated regime probabilities are not guaranteed.

**Inner gate loop**: when `mixture_gate_iters_per_round > 1`, the gradient/Hessian are recomputed inside the inner loop because each `gate_->TrainOneIter` adds K trees and changes `z` (and hence p). Reusing iter-1 grad/hess on iter 2+ would degrade Newton's method to constant-gradient subgradient descent.

### 2.5 Periodic leaf refit

`mixture_refit_every_n=0` disables refit. For an interval n greater than zero, positive zero-based rounds divisible by n and past warmup replay the existing trees using the current responsibilities. Splits stay fixed. Each tree receives a new Newton leaf estimate from the scores accumulated before that tree, with an extra L2 term of 0.001. The gate uses weighted cross-entropy. Positive `mixture_gate_mse_weight` is incompatible with refit.

Early stopping saves a forest copy for each monitored metric when refit is active, because truncation alone cannot restore earlier leaf values.

## 3. Initializing responsibilities

See [initialization methods](parameters.md#initialization-methods). With G groups and K experts, interaction search assigns experts j, j+G, … to group j and splits its responsibility equally across them. A failed split leaves equal weights. Explicit `uniform` uses a small deterministic row-dependent perturbation to break symmetry.

## 4. Routing variants

See [Expert Choice](advanced-routing.md) for capacity-based selection. For ordered training rows, `ema` smooths responsibilities. With `markov`, use `predict_markov` to evaluate ordered sequences. Regular `predict` evaluates each row independently.

## 5. Per-expert hyperparameters

Each Expert can have different tree **structural** configurations:

```cpp
std::vector<std::unique_ptr<Config>> expert_configs_;  // one per expert

// Per-expert structural parameters (comma-separated in config)
std::vector<int>    mixture_expert_extra_trees;       // e.g. "0,1,0"
std::vector<int>    mixture_expert_max_depths;        // e.g. "3,5,7"
std::vector<int>    mixture_expert_num_leaves;        // e.g. "8,16,32"
std::vector<int>    mixture_expert_min_data_in_leaf;  // e.g. "50,20,5"
std::vector<double> mixture_expert_min_gain_to_split; // e.g. "0.1,0.01,0.001"
```

| Specification | Behavior |
|---|---|
| Not specified | All experts use base structural hyperparameters |
| Comma-separated list (length K) | Each expert uses its corresponding value |

See [per-expert-hp.md](per-expert-hp.md) for usage and the role-based Optuna recipe.

**Symmetry breaking via per-expert seeds** — even with shared hyperparameters, experts differentiate via:

```cpp
expert_configs_[k]->seed = config_->seed + k + 1;
```

No label-based initialization is needed for expert differentiation (and `mixture_init=quantile` can leak target information — use with care).

## 6. Code map

[MixtureGBDT](../../src/boosting/mixture_gbdt.cpp) owns training orchestration, metric evaluation and best-model checkpoints. The implementation is split by responsibility.

- [initialization](../../src/boosting/mixture/initialization.cpp)
- [responsibility](../../src/boosting/mixture/responsibility.cpp)
- [expert](../../src/boosting/mixture/expert.cpp)
- [gate](../../src/boosting/mixture/gate.cpp)
- [prediction](../../src/boosting/mixture/prediction.cpp)
- [refit](../../src/boosting/mixture/refit.cpp)
- [serialization](../../src/boosting/mixture/serialization.cpp)
