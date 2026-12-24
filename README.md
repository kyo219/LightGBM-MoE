<img align="right" src="docs/logo.png" width="108" alt="LightGBM-MoE" />

# LightGBM-MoE

**English** · [日本語](README.ja.md)  |  [Quick start](#quick-start) · [Regression API](docs/moe/residual.md) · [Benchmark](docs/moe/regime-opening.ja.md) · [Native mixture comparison](#four-way-comparison)

**LightGBM-MoE learns local corrections where shared trees miss a change in slope.** Pass training, validation and calibration data to `fit_experts`. It chooses the number of experts, search depth, transition widths and blend weights automatically. The training API has no tuning parameters.

Several experts can contribute to a row. Their signed corrections add to a shared prediction. The model can keep zero experts when no correction helps.

When groups follow different regressions with different noise levels, [`fit_adaptive_regimes`](#when-the-number-of-states-is-unknown) takes the same arguments and learns how many experts to use.

## Quick start

Use Python 3.10+ on Linux (x86_64, aarch64) or macOS (Intel, Apple Silicon). Source builds use CMake 3.28+ and a C++17 compiler. On macOS, install OpenMP with `brew install libomp`.

Run these commands from the root of the checkout containing this README.

```bash
git submodule update --init --recursive
python -m pip install ./python-package
```

For an editable install, run `python -m pip install -e ./python-package` from the repository root.

This example reverses a slope based on two features. Split the rows into training, validation, calibration and final testing. Both middle sets help fit the blend and can be used to refit local corrections. Keep the last set untouched until evaluation.

```python
import numpy as np
import lightgbm_moe as lgb

rng = np.random.default_rng(42)
X = rng.normal(size=(5000, 4))
slope = np.where(X[:, 0] > 0.5 * X[:, 3], 3.0, -3.0)
y = slope * X[:, 1] + X[:, 2] + rng.normal(scale=0.5, size=len(X))

model = lgb.fit_experts(
    X[:3000], y[:3000],
    validation=(X[3000:3500], y[3000:3500]),
    calibration=(X[3500:4000], y[3500:4000]),
)
test = X[4000:]
pred = model.predict(test)
parts = model.contributions(test)
np.testing.assert_allclose(parts.sum(axis=1), pred)
print(model.selection)
print([step["action"] for step in model.evolution])
print("RMSE", np.sqrt(np.mean((pred - y[4000:]) ** 2)))
```

Inspect moves and the stopping reason with `model.evolution`. See `model.history` for the fate of each expert. Use `model.gate_weights(test)` for local activation, which can overlap. The first column of `parts` contains the shared prediction. The remaining columns contain the contributions of the retained experts. Use `model.predict(test, calibrated=False)` to disable gate adjustments while keeping the fitted coefficients.

This API supports finite numeric features and unweighted, single-output regression. [API and migration](docs/moe/residual.md) · [Evaluation and limitations (Japanese)](docs/moe/joint-routing.ja.md) · [Frozen-gate comparison (Japanese)](docs/moe/rediscovery.ja.md)

## When does the model add an expert?

1. **Start with shared LightGBMs and zero experts.** Search their errors for a boundary where the slope of another feature changes. Add one slope at a time and combine redundant steps.
2. Re-estimate the discovered local effects on the original training target. Subtract their contributions and train fresh shared trees on the remainder.
3. Also try joint regression. It can learn more complex boundaries, blend with the shared trees and add, refit, replace or drop experts after blending.
4. Keep the tree-first model only when it finds local structure and improves both validation and calibration losses. Inspect `model.selection` for the decision. Only one base model is used at prediction time.
5. Try one nonlinear expert on the remaining errors. Learn a correction on each selection set and test it on the other. When both pass, a row gets the smaller correction in magnitude if their signs agree, otherwise zero. Inspect `model.selection.get("agreement")` for the decision. Models with this expert require the v3 reader.

`model.history` records path comparisons under `lookahead`, inferred transitions under `boundary_noise` and newly discovered linear corrections under `residual_fit` when applicable. If you used an earlier build of this PR, remove `local`, `lookahead` and `boundary_noise` from training calls. Existing saved models still load.

On 108 new measured-data splits the additional expert improved test RMSE on 10, tied on 94 and worsened it on four. Beijing PM2.5 estimates improved by 1.29% for same-site training and 0.52% for transfer between sites. Steel energy forecasts were unchanged. **The worst split regressed by 17.72%.** If the error pattern reverses after calibration, the correction can hurt.

[Nonlinear corrections and failure cases (Japanese)](docs/moe/agreement.ja.md) · [Results by setting](bench_results/agreement/summary.csv) · [Earlier tree-first study](docs/moe/tree-first.ja.md)

## When the number of states is unknown

Use `model = lgb.fit_adaptive_regimes(X, y, validation=(Xv, yv), calibration=(Xc, yc))`. The search starts with one regression and uses patterns in the errors to propose splits, merges and removals. EM alternates between assigning rows probabilistically and fitting each expert’s regression and noise variance. On ordered data, the effect of the previous observation can also differ by state.

Call `model.predict(X_test)` for independent rows. When each outcome arrives before the next prediction, start a sequence with `stream = model.filter()`. Call `stream.predict_then_observe(X_test, y_test)` to forecast each row before observing its target. If several methods survive selection, their weights adapt to past errors. Inspect `model.selection["ordered_members"]` and `stream.weights` for the methods and their weights for the next forecast.

The filter can start with a regression that selects which coefficients to share across states. Even states with the same mean can have different variances. When errors indicate a sustained change or the filter admits a new expert, the next forecast uses the full model that has been learning in parallel.

After at least 192 observed targets, a filter can learn up to four local corrections and up to three additional states with their own means or noise scales. Each new mean can use a linear regression or an independent LightGBM. **Once all three slots are full, the filter can still refit, split, merge or replace states.** There are no extra settings.

Inspect `stream.states` for active states and posterior probabilities, and `stream.state_updates` for cumulative counts of accepted changes. Local corrections and their cumulative admissions remain available through `stream.experts` and `stream.discoveries`. **Filter checkpoints contain up to 191 recent inputs and targets.** Use `model.save_model(path)` to share a fitted model without this stream history.

On new data, the filter beat the online additive model on RMSE in 91 of 96 synthetic splits and 10 of 12 periods from one compressor. Relative to the preceding filter, pooled RMSE fell by 0.067% on synthetic data and 0.281% on the compressor. Several weak effects together led to worse predictions, and only 5 of the 12 measured periods improved over the preceding filter.

[Opening forecasts (Japanese)](docs/moe/regime-opening.ja.md) · [Revising states at capacity (Japanese)](docs/moe/regime-revision.ja.md) · [Tree states and evaluation (Japanese)](docs/moe/nonlinear-states.ja.md) · [Online states and limitations (Japanese)](docs/moe/state-birth.ja.md) · [Discovery after deployment (Japanese)](docs/moe/online-regimes.ja.md) · [Earlier additive comparison](docs/moe/without-em.ja.md) · [Original EM comparison](docs/moe/native-challenge.ja.md) · [Training and checkpoints](docs/moe/residual.md#growing-the-number-of-regressions)

## When you want to test two regressions

Use `regimes = lgb.fit_regimes(X, y, validation=(Xv, yv), calibration=(Xc, yc))` to learn two regression functions and their noise scales. The experts reassign rows as they train. If separate regressions do not improve held-out predictions enough, the model retains a shared mean.

Inspect each expert's prediction and state probability with `regimes.predict_distribution(X_test)`. Use `regimes.filter()` to condition on past outcomes in a sequence. In a synthetic series switching between a sine wave and a step, immediate feedback reduced RMSE by 43.54% versus a shared mean. Error increased on the first row after a switch. [API](docs/moe/residual.md#state-specific-regressions) · [Recovery plot and measured results (Japanese)](docs/moe/regimes.ja.md)

## When prediction errors vary in size

Reserve labeled rows outside training, validation, calibration and testing. Call `sw = model.fit_switching(X_scale, y_scale)` to learn one or two residual scales while keeping the original mean predictions. Get a 90% prediction interval for each row with `sw.predict_distribution(X_test).interval(0.90)`. For ordered data, `sw.filter()` can update state probabilities as outcomes arrive.

In a synthetic test with a common mean of 100 and standard deviations of 1 and 50, coverage of the 90% interval changed from 100% and 75.52% under constant variance to 90.31% and 89.76%. Intervals can be too narrow when errors exceed both fitted scales. [API](docs/moe/residual.md#switching-residual-scales) · [Study and failure analysis (Japanese)](docs/moe/switching-scale.ja.md)

## When outcomes arrive later

Create `stream = model.monitor()` to attenuate individual experts when their corrections stop helping and restore them when they recover. Call `stream.predict(X)` to predict, then `stream.observe(X, y)` once for each labeled batch as outcomes arrive. The original `model.predict` stays fixed.

With feedback before the next row, RMSE fell 39.58% relative to the fixed model when one of six synthetic effects temporarily disappeared. With all six effects stable, RMSE rose 0.11%. On Beijing data a moving average of recent errors could do better. The results depend on label delay. [Feedback API](docs/moe/residual.md#feedback-after-deployment) · [Recovery and delay study (Japanese)](docs/moe/monitor.ja.md)

To learn **new local effects after training**, use `stream = model.adaptive_stream()` with the same `predict` and `observe` calls. It checks candidates on later labels and keeps at most four extra experts. The stream and its checkpoint retain up to 383 recent feature rows with residuals and applied corrections.

With immediate feedback, this reduced RMSE by 47.67% versus monitoring alone when a local slope and a nonlinear effect appeared in sequence. On three Beijing targets, a moving average of recent errors did better. [Online discovery API](docs/moe/residual.md#discovering-new-experts-from-feedback) · [Results and limitations (Japanese)](docs/moe/adaptive-stream.ja.md)

<details>
<summary>Earlier studies</summary>

Across 60 synthetic runs with six local effects, the tree-first selector improved test RMSE on every run compared with the [single-slope fit](docs/moe/sparse.ja.md). Pooled RMSE fell by 41.13% for strong effects, 14.56% for weak effects with steps and 38.70% for rare effects. On all 86 measured-data splits the selector kept the previous model. Total training CPU time rose by 20% over 266 splits.

[Tree-first study and limitations (Japanese)](docs/moe/tree-first.ja.md) · [Results by setting](bench_results/tree_first/summary.csv) · [Signal recovery](bench_results/tree_first/signal.png)

In the [transition width study (Japanese)](docs/moe/boundary-noise.ja.md), test RMSE fell by 10.58% on 50 synthetic fits with input noise at 2% of the feature standard deviation. Combining it with [path selection after blending](docs/moe/blend-selection.ja.md) led to reproducible losses in other settings. The joint fit selects its opening during growth.

In the preceding [761-split study (Japanese)](docs/moe/continuation.ja.md), the default reduced test RMSE by 1.75% on synthetic data with opposing effects compared with choosing at step two. All five real-data settings were unchanged. Total training CPU time rose by 7.3%.

In the earlier [two-step study (Japanese)](docs/moe/lookahead.ja.md), test RMSE improved by 22.4% with two equally strong synthetic effects and 20.2% with opposing effects. It worsened by 1.17% with correlated switching variables. All five measured-data settings stayed within 1% of greedy search. Total training CPU time rose by 26.1% over 563 splits.

The earlier [expert and search order study (Japanese)](docs/moe/expert-value.ja.md) kept the shared forests and both global regressions in the control. Under the same CPU time limit, adding expert search improved test RMSE by over 1% in 28 of 50 settings, stayed within 1% in 19 and worsened it by over 1% in three. Sixteen improvements came from synthetic data. Both new compressor settings got worse. A greedy first choice can also hide a better combination of experts.

On 40 new synthetic series with two overlapping effects, the first candidates all missed the weaker region. Searching the updated residuals recovered it in all 40. Test RMSE fell from 2.003 to 0.747 compared with keeping the original candidates and refitting every coefficient.

![Paired region overlap and test error on 40 synthetic series](bench_results/refinement/gates.png)

In the [earlier 21-condition evaluation before calibration](docs/moe/refinement.ja.md), test RMSE improved by more than 1% over the previous version in 12 conditions. The other nine stayed within 1%. Most gains came from synthetic series. Of the five conditions drawn from new datasets and compressor windows, only heating load improved by more than 1%. The new method beat both native mixture configurations and a tuned single LightGBM in 20 conditions, losing to both on real estate valuation. [Scores](bench_results/refinement/summary.csv) · [Previous evaluation](docs/moe/replacement.ja.md)

</details>

## Using the native mixture

For probabilities over experts with different means and for existing native model files, use the native C++ `boosting="mixture"` path. The compressor example and four-way comparison below use that model. [Initialization study (Japanese)](docs/moe/em-audit.ja.md)

<details>
<summary>Train the native mixture and inspect regime probabilities</summary>

This standalone example generates a slope reversal, reserves separate rows for early stopping and testing, and checks that **the gate-weighted sum of the experts equals the model prediction**.

```python
import numpy as np
import lightgbm_moe as lgb

rng = np.random.default_rng(42)
X = rng.normal(size=(5000, 4))
slope = np.where(X[:, 0] > 0.5 * X[:, 3], 3.0, -3.0)
y = slope * X[:, 1] + X[:, 2] + rng.normal(scale=0.5, size=len(X))

train = lgb.Dataset(X[:3000], label=y[:3000])
valid = lgb.Dataset(X[3000:4000], label=y[3000:4000], reference=train)
model = lgb.train(
    {
        "boosting": "mixture",
        "mixture_num_experts": 2,
        "objective": "regression",
        "metric": "rmse",
        "verbosity": -1,
    },
    train,
    num_boost_round=300,
    valid_sets=[valid],
    callbacks=[lgb.early_stopping(30, verbose=False)],
)

test = X[4000:]
pred = model.predict(test)
weights = model.predict_regime_proba(test)  # (1000, 2)
experts = model.predict_expert_pred(test)   # (1000, 2)
np.testing.assert_allclose(pred, (weights * experts).sum(axis=1), atol=1e-8)
print("RMSE", np.sqrt(np.mean((pred - y[4000:]) ** 2)))
```

`model.predict_regime(test)` returns the index of the highest-weight expert per row. There are no quotas on expert usage. To check the value of routing, compare against a fixed blend of the same experts with [`diagnose_moe`](docs/moe/advanced-collapse.md).

### On your own data

1. For time series, reserve a final holdout. On earlier rows, [`select_num_experts`](docs/moe/migration.md#python) compares a single model with two to four experts under a common leaf cap. Set `gap` for the forecast horizon and refit using the selected `params` and `best_iteration`.
2. Start with `mixture_num_experts=2` and `mixture_init="auto"`. Use validation results to decide whether to tune gate size and loss. [All 12 settings](docs/moe/parameters.md) · [Initialization study (Japanese)](docs/moe/initialization.ja.md) · [Gate study (Japanese)](docs/moe/predictive-routing.ja.md)
3. For persistent states, try lagged inputs. With positive `mixture_smoothing_lambda`, `predict_markov` blends gate weights from adjacent rows. Only the statistical baseline in the table updates state probabilities after observing each outcome.

</details>

## A compressor comes under load

We forecast the pressure change over the next 9–10 seconds on a train's air compressor. In the [MetroPT-3 test windows](docs/moe/switching-protocol.ja.md), pressure **fell by 0.020 bar** per reading on average when unloaded and **rose by 0.115 bar** under load. We reserved the valve signal that records load for evaluation.

![The first June load cycle. Observed and predicted pressure changes above, gate weight for the load-associated expert below. Inputs include pressure and motor current.](bench_results/switching_v1/routing.png)

This is the first load cycle in the June test window, using pressure history and motor current. The shaded band marks the recorded load. The weight on the expert associated with load rose from 49% at onset to 92% one reading later. It was still 73% at the first unloaded reading. [See all four forecasts for this cycle](bench_results/switching_v1/cycle.png)

## Four-way comparison

All four methods saw the same explicit features. We selected settings on two earlier validation windows, refit each method and scored one-step forecasts on later observations. State labels were withheld from training and selection. **RMSE** pools all test observations within each row. Bold marks the lowest value. Compare across columns within a row because units vary.

| Task | Markov switching | LightGBM | Two-model mean | LightGBM-MoE |
|---|---:|---:|---:|---:|
| Compressor pressure history (bar) | 0.03796 | 0.03435 | 0.03363 | **0.03275** |
| Same readings + motor current | 0.03608 | 0.03470 | 0.03314 | **0.03312** |
| Office CO₂ change (ppm) | 40.36 | 40.88 | 39.65 | **36.58** |
| US real GNP growth | **1.140** | 1.156 | 1.158 | 1.161 |
| Synthetic, cue visible | 1.487 | 1.394 | 1.346 | **0.772** |
| Synthetic, cue hidden | **1.486** | 2.251 | 2.296 | 2.311 |
| Synthetic, no switches | **0.496** | 0.522 | 0.520 | 0.527 |

![MoE RMSE relative to each baseline. MoE beats all three on pressure history. Hiding the synthetic cue puts MoE 55.51% above Markov switching.](bench_results/switching_v1/comparison.png)

**Left of zero favors MoE.** Each dot shows `100 × (MoE RMSE / baseline RMSE − 1)`. Lines cover the middle 95% of 2,000 paired resamples of time blocks for real data and seeds for synthetic data. Blue-gray intervals cross zero. The two rows of panels use different scales. The intervals exclude variation from refitting.

### Overall error and error right after a switch

With pressure history alone, MoE reduced RMSE by **4.64%** against one LightGBM and **2.62%** against the two-model mean. The mean did best on the first reading after load changed. Here we forecast the next pressure change once the switch has occurred. Predicting the switch in advance is a separate task.

| First reading after a switch (146 events) | Markov switching | LightGBM | Two-model mean | LightGBM-MoE |
|---|---:|---:|---:|---:|
| Pressure history (bar) | 0.09962 | 0.07330 | **0.07163** | 0.07322 |
| Same readings + motor current | 0.08366 | 0.05346 | 0.05281 | **0.05190** |

Adding motor current cut MoE's error by **29.1% on these 146 readings**. Its overall RMSE across 8,970 readings rose slightly. With current, the overall difference from the two-model mean was just −0.06% (−0.79% to +0.81%). If mistakes during transitions are costly, score that subset separately.

### When to try the native mixture

- **The inputs reveal the regime.** In the synthetic experiment, a regression slope flips between +3 and −3. When inputs reveal the boundary, MoE beats the two-model mean by 42.7% on RMSE. The default initializer specifically looks for this kind of slope change.
- **The regime persists but is hidden.** Replacing the cue with an independent sequence favored Markov switching regression, which updates state probabilities using past forecast errors. It also had the lowest RMSE on real GNP, though 60 test quarters and eight transitions leave the difference uncertain.
- **You need interpretable states.** MoE had the lowest error for office CO₂ changes, yet the gate's balanced accuracy against occupancy records was 50.0%. Expert IDs can change across fits. Check their meaning against independent records.

In a previous comparison on [six other public datasets](docs/moe/benchmark-results.ja.md), the native mixture won once, tied twice and lost three times using a ±1% practical tie range. Its median change in RMSE was +1.35% against a single model. [See all six comparisons](bench_results/regression_v4/comparison.svg)

<details>
<summary>Training budgets, model definitions and supporting data</summary>

- **Markov switching regression** mixes two Gaussian linear regressions using state probabilities before observing the target, then updates them after each observation. Eight settings vary slope sharing, variance sharing and regularization.
- **LightGBM** uses this fork's standard GBDT. The **two-model mean** averages predictions from two independently seeded LightGBMs, each sampling 80% of rows per round.
- **LightGBM-MoE** uses two experts and an input-dependent gate. Each tree method searches eight settings at six leaf budgets up to 4,096 total leaves, including the gate. Runtime varies by method.

[Protocol and data sources (Japanese)](docs/moe/switching-protocol.ja.md) · [Transition results and limitations (Japanese)](docs/moe/switching-results.ja.md) · [Summary CSV](bench_results/switching_v1/summary.csv) · [Per-fold CSV](bench_results/switching_v1/folds.csv)

</details>

## Reproduce the results

See the protocols for [opening forecasts](bench_results/regime_opening/plan.ja.md#再現手順), [revising states](bench_results/regime_revision/plan.ja.md#再現手順), [nonlinear states](bench_results/nonlinear_states/plan.ja.md#再現手順), [online states](bench_results/state_birth/plan.ja.md#再現手順), [discovering and merging rules](bench_results/online_revision/plan.ja.md#再現), [the original EM comparison](docs/moe/native-challenge.ja.md#再現), [switching autoregressions](docs/moe/regime-guard.ja.md#再現), [growing and pruning experts](docs/moe/regime-growth.ja.md#再現), [state-specific regressions](docs/moe/regimes.ja.md#再現), [switching residual scales](docs/moe/switching-scale.ja.md#再現), [online discovery](docs/moe/adaptive-stream.ja.md#再現), [feedback](docs/moe/monitor.ja.md#再現), [nonlinear corrections](docs/moe/agreement.ja.md#再現), [tree-first discovery](docs/moe/tree-first.ja.md#再現), [single-slope search](docs/moe/sparse.ja.md#再現), [repeated discovery](docs/moe/evolution.ja.md#再現), [automatic selection](docs/moe/automatic.ja.md#再現), [noisy boundaries](docs/moe/boundary-noise.ja.md#比較条件と再現), [selection after blending](docs/moe/blend-selection.ja.md#比較条件と再現), [adaptive continuation](docs/moe/continuation.ja.md#比較条件と再現), [two-step search](docs/moe/lookahead.ja.md#再現), [expert search and order](docs/moe/expert-value.ja.md#再現) and [boundary revision](docs/moe/joint-routing.ja.md#再現) to reproduce the regression studies. The commands below run the native mixture benchmark.

Run from the root of this checkout. The download step fetches the public datasets. The next commands write CSVs and three figures to `switching-output/`.

```bash
git submodule update --init --recursive
python -m pip install ./python-package pandas numba matplotlib
python examples/benchmark_switching.py --download
python examples/benchmark_switching.py --jobs 4
python examples/plot_switching.py switching-output
```

For synthetic controls alone, skip the download and run `python examples/benchmark_switching.py --tasks visible latent constant --jobs 3`.

<details>
<summary>General regression benchmark and previous evaluations</summary>

```bash
python -m pip install xlrd==2.0.2 openpyxl==3.1.5
python examples/benchmark.py --download
python examples/benchmark.py --jobs 4
```

[Protocol (Japanese)](docs/moe/benchmark-protocol.ja.md) · [Summary CSV](bench_results/regression_v4/raw/summary.csv) · [v0.7](bench_results/v0_7_acceptance_FINAL.md) · [v0.8](bench_results/v0_8_acceptance_FINAL.md) · [500-trial search](bench_results/v0_8_search_FINAL.md) · [Partition regrowth](docs/v0.8/partition_regrow_design.md)

</details>

## Documentation

- **Configuration** · [Parameters and prediction API](docs/moe/parameters.md) · [Optuna](docs/moe/optuna-recipes.md) · [Migration guide](docs/moe/migration.md)
- **Internals** · [Architecture and EM](docs/moe/architecture.md) · [SHAP](docs/moe/shap.md) · [Quantization](docs/moe/int8-compat.md)
- **Design reviews (Japanese)** · [Review of 24 former settings](docs/moe/design-review.ja.md) · [Leaf budgets and time-based evaluation](docs/moe/release-review.ja.md)

## License

[MIT](LICENSE) · Based on [Microsoft LightGBM](https://github.com/microsoft/LightGBM).
