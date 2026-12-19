# How the regression mixture learns

Each expert is a separate regression GBDT. They share tree settings and learn different functions through their training weights and subsets. A GBDT gate computes `g = softmax(z / T)` from the inputs. The final prediction is the sum of the expert predictions weighted by their gate probabilities.

## Training assignments

[Initialization](parameters.md#initialization-methods) sets responsibilities for at least one warmup round. With G supported interaction groups and K experts, group j splits its mass equally across experts j, j+G, … . If no split qualifies, all experts start with equal weight.

After warmup, compute the log of the gate probability plus the residual score below and apply softmax across experts. Use the observed label only during training. For sequence models the gate prior mixes the current and previous raw gate probabilities. The first row of each sequence uses its own gate.

| Routing loss | Residual score up to shared constants | Expert scale s |
|---|---|---|
| Squared, including the routing proxy for Huber, fair and MAPE | `−0.5 log(s) − (y−f)²/(2s)` | Mean squared residual |
| Absolute | `−log(s) − abs(y−f)/s` | Mean absolute residual |
| Quantile at α | `−log(s) − pinball(α, y−f)/s` | Mean pinball loss |

The first scale uses losses about the weighted label mean. Each subsequent update uses the product of row weight and responsibility, retaining the old scale if the expert has negligible mass. The quantile score corresponds to an asymmetric Laplace density. Mixing the experts' quantiles does not generally give the quantile of a mixture distribution.

## Expert updates

With `boost_from_average=true` the mixture asks the regression objective for its starting score once, before the first forward pass. All experts receive that training-only value. Squared error uses the weighted target mean. Absolute error and quantile regression use their own objective-specific starting values. The gate logits start at zero. Setting `boost_from_average=false` gives every expert a zero start.

The first tree stores the full starting score plus its shrunken residual update. A tree without a split stores the starting score alone. This keeps the tree count, standalone expert predictions and model format unchanged. Refit evaluates the first gradient at the starting score and uses the original learning rate for the residual. Replaying the full first tree then restores the bias exactly once.
Each expert fits one tree to the gradients and Hessians of its own objective, weighted by responsibility. With `mixture_hard_m_step=true` a row counts toward every expert tied for maximum responsibility if its sample weight is positive. For each expert let `n` be that count and `m = max(2 * min_data_in_leaf, 16)`. Assigned rows retain their responsibility weights. Multiply the remaining rows’ weights by `max(0, 1 − n/m)`. At or above `m` only assigned rows enter histogram construction. Below `m` all rows enter. This taper applies to both new trees and periodic leaf refits. The splits can still change abruptly at the threshold. With `false` all rows keep their full responsibility weights.

## Gate updates

For K=2, a single tree per round produces the first logit u. The pair `(u, −u)` gives `g₀ = sigmoid(2u/T)` and `g₁ = 1 − g₀`. Two independent logits a and b give the same distribution when u = (a − b)/2. The two softmax gradients have opposite signs and the diagonal curvatures agree. Training uses the original first coordinate's gradient and curvature, preserving its learning rate and L2 scale. Independent random tree construction in older versions could break this symmetry. Older files therefore keep both scores. K≥3 fits one tree per output.

The first E-step uses the gate fitted to the initial assignments. With two experts and squared-error regression, automatic gate shrinkage is `sqrt(η)` during warmup for `0 < η < 1`, then `η`. Here η is the current expert learning rate. This empirical schedule moves the gate closer to the initial assignments before it receives changing posteriors. It adds no trees. The rate is applied to the gate tree alone, leaving gradient, Hessian, regularization and expert shrinkage unchanged. [Evaluation](benchmark-results.ja.md) · [Overrides](migration.md#gate-warmup)

The gate fits the entire responsibility distribution with soft cross-entropy. For `p = softmax(z/T)` the gradient and diagonal curvature approximation per unit row weight are

```
∇L/∇z_ik = (1/T) (p_k − r_k)              // base CE gradient
∇²L/∇z_ik² = (K/(K−1)) · p(1−p) / T²       // Friedman factor on the K-redundant softmax
```

**Optional prediction term.** When `mixture_gate_mse_weight = a > 0`, after warmup the GBDT gate also minimizes a local squared prediction loss. Here q equals p. Sequence smoothing and this term cannot be enabled together. The expert predictions f include the latest expert updates. For a row with target y, use

```
m = sum_k q_k f_k
J_k = q_k (f_k - m) / T
extra gradient = c (m - y) J_k
extra curvature = c K/(K-1) J_k²
```

The positive diagonal Gauss–Newton approximation avoids negative curvature. Set c to a divided by the weighted training MSE of the pre-update predictions, or zero for a perfect fit. The scale stays fixed within the round. Row weights always apply to gate cross-entropy, including during warmup, and to the optional prediction term. The auxiliary term changes the optimization criterion, so EM likelihood monotonicity and calibrated regime probabilities are not guaranteed.

## Periodic leaf refit

`mixture_refit_every_n=0` disables refit. For an interval n greater than zero, positive zero-based rounds divisible by n and past warmup replay the existing trees using the current responsibilities. Splits stay fixed. Each tree receives a new Newton leaf estimate from the scores accumulated before that tree, with an extra L2 term of 0.001. The gate uses weighted cross-entropy. Positive `mixture_gate_mse_weight` is incompatible with refit.

Early stopping saves a forest copy for each monitored metric when refit is active, because truncation alone cannot restore earlier leaf values.

## Code map

[MixtureGBDT](../../src/boosting/mixture_gbdt.cpp) owns training orchestration, metric evaluation and best-model checkpoints. The implementation is split by responsibility.

- [initialization](../../src/boosting/mixture/initialization.cpp)
- [responsibility](../../src/boosting/mixture/responsibility.cpp)
- [expert](../../src/boosting/mixture/expert.cpp)
- [gate](../../src/boosting/mixture/gate.cpp)
- [prediction](../../src/boosting/mixture/prediction.cpp)
- [refit](../../src/boosting/mixture/refit.cpp)
- [serialization](../../src/boosting/mixture/serialization.cpp)
