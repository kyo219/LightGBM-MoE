# Residual experts for regression

[`lightgbm_moe.fit_experts`](../../python-package/lightgbm_moe/residual.py) predicts a real-valued target. It accepts dense, finite numeric data with one unweighted target per row. Provide at least 16 training rows and four rows in each selection set. Use the same feature order at inference. The existing C++ [mixture booster](parameters.md) remains available for models that need probabilities over experts with distinct means, row weights, missing data support or the native model format.

## Training and migration

The training signature is `fit_experts(x, y, *, validation, calibration)`. All four arguments supply data. The fit selects a discovery path, experts, search depth, boundary curves and blend. If you tried an earlier build of this PR, remove `local`, `lookahead` and `boundary_noise` from training calls. That changes the training procedure. Existing saved models keep their predictions. The historical studies use private controls to reproduce the older methods.

Install from [this checkout](../../README.md#quick-start). Keep four disjoint sets of rows. For a time series, split in timestamp order with any gap needed for the observation horizon. For repeated measurements, keep the same group out of the other sets. The API detects overlapping NumPy views but cannot recognize copies of the same rows.

```python
import lightgbm_moe as lgb

model = lgb.fit_experts(
    X_train, y_train,
    validation=(X_valid, y_valid),
    calibration=(X_cal, y_cal),
)
model.save_model("experts.json")
loaded = lgb.ExpertRegressor.load_model("experts.json")
prediction = loaded.predict(X_test)
print(loaded.selection)
```

| Purpose | Residual regression | Native mixture |
|---|---|---|
| Train | `fit_experts` on arrays | `train` with `boosting="mixture"` and a Dataset |
| Inspect a prediction | `contributions(X)` | `predict_expert_pred(X)` and `predict_regime_proba(X)` |
| Inspect routing | `gate_weights(X)`, overlapping local activation | `predict_regime_proba(X)`, probabilities summing to one |
| Reload | `ExpertRegressor.load_model(path)` | `Booster(model_file=path)` |

Use trusted model files. This version reads earlier `residual-experts-v1` files with their original predictions. Calibration curves or strengths require `residual-experts-v2`. Models with a nonlinear agreement expert use `residual-experts-v3`, which needs this reader or later. Other fits keep the earlier file formats. Files can contain exact feature values at curve knots. Treat them as training artifacts. An old mixture model can be served unchanged. Migrating its predictions to residual experts requires retraining with the original features and targets. Native callbacks, custom objectives, SHAP and incremental training do not carry over to the Python estimator.

## Two ways to find local structure

The estimator compares two complete predictors. Both reuse the same LightGBM fits on the original target within one call. Only the selected predictor is kept for inference. The extra work increases training time. The leaf budget applies to the retained model.

**Tree-first discovery** starts with a blend of LightGBMs, including a linear-leaf variant. There are no gates or separate global regression in this first prediction. The model looks for [one slope at a time](#one-slope-at-a-time) in its errors and combines redundant steps. This search uses axis-aligned cuts. A diagonal boundary or a union of regions can be hard to identify this way.

The trees may already approximate part of the local signal. Merely adding a correction to the frozen trees can leave an expert with too little of that signal. When discovery succeeds, the fit makes **one backfitting pass**.

1. Freeze the selected gates and their nonzero slope features. Let `Z` contain the standardized training features and intercept. Let `H` contain the selected features multiplied by their gates. Fit ridge regression with penalty 0.5 on `[Z, H]` against the centered original training target. The common terms help separate shared trends from local effects. Keep only the coefficients `b` of `H`.
2. Fit new shared trees on `y - H @ b`. Select prefixes and weights on the two selection sets with their own local contributions subtracted. The final prediction adds those local contributions back. The original trees are discarded for this path.

**Joint discovery** starts from a regression, searches for more general gates and then revisits the errors of the blend. The sections below describe this path. Both paths can use single-slope discovery. It requires at least twice `max(32, 3 * number_of_features)` validation rows and more calibration rows than features.

**Selection** keeps the joint fit unless tree-first discovery found a local slope and improved both selection sets separately. For each loss (squared and absolute), the total saving must remain positive after subtracting its largest single-row saving. The squared saving before that subtraction must also exceed the joint MSE times `log(n)` for that set of `n` rows. This heuristic reuses rows that influenced the candidates. Keep the test set separate. See the [paired evaluation](tree-first.ja.md).

## How an expert earns its place in joint discovery

Before blending, the joint regression starts with standardized features and an intercept. At each of up to four stages, it searches the training residuals for changes in slope. An expert adds a linear function of the input multiplied by a gate. Each candidate triggers a new ridge solve over the shared coefficients and **all** local effects. The initial boundaries stay fixed during this growth phase. After selecting a prefix the model can revise its thresholds. Several corrections can apply to the same row.

There are four ways to describe a region.

- A threshold assigns a correction to one side of a feature split.
- A small LightGBM predicts a continuous gate from the residual and an initial linear correction.
- A short rule estimates the change in squared error for each training row if an expert were active. It removes the prefix or suffix with the largest saving up to three times. It can also find a union by inverting the rule. The smaller side receives the correction. Each cut must keep and remove at least `max(32, 3 * number_of_features)` rows. The best candidate must reduce training squared error by more than 25%.
- A sigmoid projection can use either the features or their pairwise products.

For a sigmoid gate the search alternates changes in direction with an exact linear solve at each objective evaluation. Projections run only in the first two stages with fewer than 120,000 training feature values. Pairwise projections require at most 32 features. Up to 16 features, the search also tries separate initial directions for each changing slope, a sparse refit of sharp boundaries and a two-feature interaction. These alternatives must reduce training squared error by more than 10% and trail the dense interaction by less than 10% of the old training error. The short rule search uses the same size cap of 120,000 training feature values across all stages. Use care with wide data because the covariance search and dense ridge solves grow quickly with feature count.

- The validation set controls growth. An update must reduce its mean squared error by more than 0.5%.
- The search tries a second opening if another qualifying gate differs from both the first gate and its complement by a root mean square activation distance of at least 0.05 on training rows. Each path proposes a second gate using its own residuals. A path with no acceptable next gate stops, keeping its last fit.
- On each validation row, subtract the alternative path's squared error from the original leader's. Compare the mean difference to one estimated standard error (sample standard deviation divided by the square root of the row count). When the original leader wins by more than this margin at step two, only that path continues. Otherwise both paths can grow to four steps. The alternative provisionally leads only if it wins by more than the margin.
- When the other path gets a chance to continue, compare the final validation errors again. Returning to the original leader requires a gain of more than one recalculated standard error. Promoting the alternative after it failed the first comparison requires more than two. These are search heuristics. Validation rows are reused. The model blends just one path with the shared forests.
- The two selection sets together determine the best prefix. The joint path falls back to its ungated fit when the average paired gain on the calibration rows does not exceed one estimated standard error. This is a screening heuristic. Repeated searches and correlated rows prevent interpreting it as a significance test.
- Four ordinary tree configurations and a global ridge compete alongside the joint fit. Each tree path selects a prefix on the combined selection rows. A regularized nonnegative fit with weights summing to one combines their predictions. If the joint fit used gates, it pays twice the usual penalty on its blend weight because it searched gate shapes as well as path length. To reduce the influence of rare shared misses, observations with a large absolute error of the median prediction receive less weight when fitting this blend. Neither selection set is a final test set.
- If the deepest forest reaches its cap and takes more than half the weight, it can trade one, two or three lower-weight forests for longer prefixes. If it stops early and the joint fit has at most half the weight, the model can try one extra short forest. Both changes require a reduction in the combined selection MSE.
- The base fit allows at most 3,584 leaves for shared trees and 480 for its gates. The optional final expert can use the remaining budget up to 4,096 total leaves. Linear coefficients, the projection search and discarded candidates are additional costs. With fewer than 60 selection rows, the model averages six shallow forests and skips gate search and blend fitting. A constant training target yields a constant predictor.

## Revising early decisions

A threshold chosen early can become redundant on some rows after the model adds another term or expert. Before blending, the model reconsiders each threshold of the selected joint regression. For any one term it restricts the search to training rows where the rest of the rule holds. A candidate needs at least `max(32, 3 * number_of_features)` of these rows on each side. It must reduce two sums of squared errors.

1. The error of the current joint prediction with only this term changed.
2. The minimum error when the target gate is fixed on its assigned side and all other experts can be reassigned for each row. Hard gates can switch on or off. Continuous corrections can remain at their current level or be omitted. The search compares up to 16 subsets.

The algorithm chooses the cut with the largest smaller saving. The saving must exceed the estimated noise variance times the natural logarithm of the training count, with a numerical floor of 1e-9 times training squared error. It refits all linear coefficients after each change, for up to four changes. The final revision replaces the original fit only if combined selection MSE falls and the calibration screen against the ungated fit still passes. This initial revision keeps the gate types, features and orientations fixed. The next stage can try changing the gate type.

## Learning the width of a transition

The model checks for measurement uncertainty after prefix selection and ordinary threshold revision, before the joint regression enters the blend. Terms without sufficient evidence keep their earlier behavior.

A threshold can be uncertain even when many training points lie close to it. On each side, some observations may fit the other side's regression much better. The model uses those errors to estimate how gradually to turn the correction on. It takes no noise parameter or regime labels.

1. With at least 64 rows and fewer than 120,000 training feature values, try to describe each continuous gate's minority region (activation above or below 0.5) as a union of up to three feature tails. Each tail must correct at least 12 more classifications than it breaks. Mismatches may total at most 12% of the minority count. A continuous gate can change into a rule only when every term has an estimated curve. An existing step can retain its original cut for any unsupported term. This stage leaves the number of experts unchanged.
2. Refit the trial rules jointly. Starting from ridge, use three reweighted solves with Huber weights and a cutoff of 2.5 times the residual scale. Estimate this scale as median absolute residual divided by 0.67449, floored at 1e-9 in normalized target units.
3. For each condition where the other terms hold, take up to 48 training observations on each side. Let `q = 0.01 + 0.98 * sigmoid((left_error² - right_error²) / (2 * scale²))` describe the evidence for the right side, keeping the other experts fixed. Require at least 48 distinct observations with no ties and at least 10 effective assignments to each side.
4. Try midpoints of consecutive values. For each midpoint, try a step and normal CDFs with widths of 0.5, 1, 2, 4, 8 and 16 times the local span divided by the row count. For right-side probability `p`, sum `log(q*p + (1-q)*(1-p))`. Skip fits that favor the widest setting or fail to beat a constant 0.5 by at least 18 log units. Weight each candidate by its exponentiated score times the adjacent input gap. Approximate this mixture with a normal CDF matching its mean and variance, including uncertainty in the location. Store 33 knots covering four standard deviations on each side.
5. Sum the best log score gains over the best step within each rule. Keep a rule's inferred curves if the sum is at least one. Other gates revert to their original form. Require at least `log(1000)` total gain across qualifying rules and refit all coefficients with the smooth activations. On calibration rows, the result must still pass the original comparison with the ungated fit. On both selection sets together, any increase in mean absolute error over the chosen regression must be within one estimated standard error of the paired differences.

These screens are heuristics. The fitted width can reflect model error, sampling and genuine gradual change as well as measurement error. In particular, the algorithm cannot reliably estimate an instrument's noise from labels. Existing gap interpolation applies to terms without a learned curve. In a successful fit, each affected growth entry in `model.history` records `boundary_noise` with the revised `gate` type and a `log_gains` list in condition order. A missing estimate has value `None`. Check `retained` as the blend may still discard the joint model. See the [paired study and limitations](boundary-noise.ja.md).

## How much of the correction to use

For this adjustment, the model freezes the existing experts, coefficients and blend. It then compares adjustments in the presence of other retained gates. Both selection sets are reused. Keep a separate test set for measuring the benefit.

**Comparing alternative explanations.** For a proposed change from A to B, compute the squared error with all other corrections in place for each choice. Also compute each choice’s best error when any subset of the other corrections can be omitted. The evidence for B is `max(0, best_A - error_B) - max(0, best_B - error_A)`. This keeps the original sign or abstains. A correction that merely offsets another expert’s error earns no credit when dropping that expert would do as well. With one expert this reduces to the ordinary difference in squared error. The comparison uses labels only during fitting.

**Thresholds and short rules.** Consider each cut where the other terms hold. The nearest training values on either side define an interval of cuts that all agree on those training rows. Outside the interval the term stays unchanged. Inside it, the model averages over possible cuts. A row halfway across an interval with no selection evidence gets half the right-side weight.

Selection rows inside the interval can shift that weight. Using the joint regression before blending, the model compares the expert on and off. Moving a cut to the right loses the evidence for assigning each crossed row to the right. For each interval between successive distinct values it multiplies the width by `exp((score - best_score) / (2 * sigma**2))`, using the cumulative evidence as the score. The noise scale is the median absolute training residual of the joint regression divided by 0.67449, floored at 1e-9. The normalized cumulative mass gives the activation for a right-facing term. A left-facing term takes its complement. Conditions multiply, then an inverted rule takes the complement of the product. Each term is estimated separately, so this is an approximation at corners.

With no support on one side the original decision stays in place. A gap wider than eight times the mean of the 16 neighboring distinct spacings on each side also keeps the original decision unless the best interval has more than 100 times its exponential weight before accounting for interval widths. This heuristic requires 17 distinct observations per side. With fewer, the model uses the ordinary interval calculation.

**Continuous gates.** For an activation `p`, the calibrated value is `p + strength * p * (1-p) * (2*p-1)`. This can sharpen or soften a gate while preserving 0, 0.5 and 1. The largest possible change is less than 0.097. The model compares opposite unit steps against the blended residual. A quarter of the signed evidence replaces the usual product of the residual and the unit step in the least-squares calculation. It requires the two selection sets to agree on the sign, clips the step to ±1, then shrinks it by `energy / (energy + 4 * max(selection_mse, 1e-12))`. Energy is the sum of squared changes in the prediction under a unit step for that gate. Gate weights describe how much correction to apply. They have no probability coverage guarantee.

## Learning from the errors left by the blend

The shared forests can explain a pattern that the initial joint regression struggled with. They can also expose another change in slope. The [second search](../../python-package/lightgbm_moe/_evolution.py) starts from the actual blended, calibrated prediction, including cases where the blend discarded every local effect. It freezes the shared prediction and blend weights. Each accepted change supplies fresh residuals for the next round.

- **Add** a one-condition gate. On validation rows, find the two strongest changes in covariance between residuals and features and try each side. Each side needs at least `max(32, 3 * number_of_features)` validation rows. A new gate must meet this same minimum on training rows and have at least one calibration row per coefficient, including the intercept.
- **Refit** an initial expert by releasing its coefficients for joint estimation while keeping its gate. All released and newly added experts are refitted together for every subsequent proposal. The target subtracts the shared prediction and only the initial contributions still fixed.
- **Drop** any active expert, or **replace** it with a new gate in a single step. The latter can move a boundary without first accepting a worse model or accumulating a second expert near the old boundary.

For each move, estimate the free slopes by ridge regression on the validation rows and score them on calibration rows. Reverse the roles while keeping all gates fixed. Compare with the incumbent evaluated the same way, starting with the original blended residuals. In **each direction**, both squared and absolute error must fall even after subtracting the largest individual saving for that loss. This limits the influence of a single row. Fit the slopes on both sets together and require squared error to fall on the combined rows and separately on the training rows. Among eligible proposals choose the largest total reduction in the two exchanged squared errors. Training rows only have veto power at this step.

The initial four-expert cap bounds the subset enumeration used in calibration. Later moves add no trees and require no subset enumeration. Each joint solve after blending uses at most as many coefficients as rows in the smaller selection set. At this stage accepted new gates cannot repeat a binary assignment on the combined selection sets, even after retirement. The number of assignments is finite and each initial expert can be released only once. The loop stops when no eligible move improves the current fit. This is a local stopping rule. Dense solves grow more expensive as experts accumulate.

Both selection sets have already influenced the fit. The validation rows also propose boundaries. **Keep a separate test set** to measure generalization. For time series, all training and selection observations must precede evaluation. See the [paired study](evolution.ja.md).

## One slope at a time

A full local regression estimates a coefficient for every feature plus an intercept. A small region may only have enough evidence for a change in one slope. When the preceding loop stops, the [single-slope search](../../python-package/lightgbm_moe/_sparse.py) tries a less expensive correction in terms of fitted parameters.

1. For each training feature, compare a single slope with separate slopes on either side of every eligible cut. Use the reduction in ridge loss for the strongest changing slope of **another** standardized feature. Ties stay on the same side. The two sides need the same minimum training size as above.
2. Consider the two strongest axes. Each proposed correction is a coefficient times one standardized feature, active on the less common side of the split. A feature pair can enter only once in this stage. This limits the search when a feature has several distinct transitions.
3. Estimate all the new slopes together. Exchange validation and calibration as above. In each direction also require a total squared-error reduction greater than the current MSE times the natural logarithm of the number of rows being scored. This is a search penalty for one extra slope. It has no significance-level interpretation.
4. Estimate final coefficients on training, validation and calibration together. Tree residuals can be much smaller on training rows, so this step can temper the size of the correction. Require squared error to decrease on training rows and separately on the selection sets combined. Choose the eligible proposal with the largest total exchanged saving and repeat until no candidate qualifies or the slope count reaches the smaller selection size.

### Consolidation

After adding slopes, try removing an older expert and refitting the new slopes to cover its contribution. Repeat while the same exchanged and pooled checks pass. There is no extra slope penalty for a removal. The original tree blend stays fixed.

The last pass considers adjacent hard steps on the same feature. It skips learned curves, projections, multi-condition rules and tree gates. Equal thresholds permit an exact rewrite. With complementary sides and linear effects `L` and `R`, the prediction is `L + I(x > cut) * (R - L)`. The common affine term moves into the shared column. **This can change the breakdown of a prediction while preserving its total.** With distinct thresholds the algorithm tries using either endpoint. Only the rows between them can change predictions. Each of the three data sets must show reductions in both losses after removing the largest individual saving. See the [experiment and limitations](sparse.ja.md).

## When errors persist across both selection sets

The [last pass](../../python-package/lightgbm_moe/_agreement.py) freezes the selected predictor, including any earlier corrections. It uses a pair of small LightGBMs as one local expert. Each learns the remaining errors on just one selection set. Constant and shallow fallback models skip this step, as do fits with fewer than 64 rows in either set.

- Test each correction on the other set. Both squared and absolute loss must decrease even after subtracting the largest saving for that loss. The total squared saving must exceed the uncorrected MSE times `log(n)` for that set.
- In each direction, require a nonconstant correction that beats even the best constant offset on the evaluation set. Its MSE gain over the uncorrected prediction must exceed twice the sample standard deviation of the paired squared savings divided by the square root of the row count. This is a heuristic. The base fit already used both sets and adjacent rows can be correlated.
- Each forest uses at most 16 trees of 16 leaves. Reject the expert if the actual total including both forests would exceed 4,096 leaves.
- At prediction time the expert adds the median of zero and its two predicted residuals. Its gate is one where the residuals have the same nonzero sign and zero elsewhere. The expert's effect comes from its forests. Its linear coefficient row is zero to preserve alignment with the gates.

A persistent shift can be corrected even when the original training rows did not contain it. If the shift reverses after calibration, the correction can make the test error worse. See the [evaluation and stress test](agreement.ja.md).

## Inspecting the result

Inspect `model.selection["path"]` for `tree_first`, `joint` or `fallback`. The last covers constant targets and very small selection sets. The `reason` field explains the decision. When both paths ran, `joint_count` and `tree_first_count` give the numbers of retained experts in each candidate. When a local slope was found, the validation and calibration gains are the joint loss minus the tree-first loss on each set. Older JSON files load with an empty selection dictionary. The path and reason describe the base model before the final correction.

`model.selection.get("agreement")` is `accepted`, `rejected`, `leaf_budget` or `insufficient_data` for a new fit. When the check ran, `agreement_checks` records the result on each selection set. If accepted, the last local contribution is the nonlinear correction. The `agreement` event gives the preceding stop reason and the cross-set MSE gains before the pointwise sign check. The final stop reason becomes `agreement_complete`. Passing `calibrated=False` leaves this expert active. To inspect the base model on a new fit, sum all but the last contribution only when `agreement` is `accepted`.

When the search compared two openings, `model.history[0]["lookahead"]` contains `greedy` and `alternative`. Each records the first `gate` type and a list of one or two validation `rmse` values before blending. The boolean `switched` identifies the final choice of the alternative, even if calibration or blending later dropped the experts. If the provisional runner-up was allowed to continue, `continuation` records `initial_switch` at step two and the full `greedy` and `alternative` trajectories. A failed attempt adds no new RMSE value. The `lookahead` field is absent if there was no comparison. This is training metadata. Loading existing models preserves their predictions.

`model.evolution` logs the accepted moves and the final `stop`. Each `added`, `removed`, `kept` and `refitted` index refers to a zero-based position in `model.history`, even after a gate is discarded. The validation and calibration MSE gains use exchanged slope estimates. The pooled and training gains measure the combined fit against its predecessor. These numbers describe the entire move. A new gate's history record stores its original `rule` and `residual_fit` gains. The final columns of `contributions` follow history order, skipping entries with `retained=False`.

```python
for event in loaded.evolution:
    print(event["action"], event["count"], event.get("reason", ""))
active = [i for i, step in enumerate(loaded.history) if step["retained"]]
for column, history_id in enumerate(active, start=1):
    print(column, history_id, loaded.history[history_id]["gate"])
```

A `sparse` event adds a gate with its original slope feature in `history[added]["slope"]`. An `absorb` event removes an older expert after the new slopes have been refitted. A `merge` event records `kept`, `removed`, the resulting `rule` and whether the rewrite is `exact`. Merges do not record fitted coefficient gains. The surviving history entry keeps its original metadata and stores the resulting step in `merged_rule`.

A `backfit` event lists the active history entries whose coefficients were re-estimated before rebuilding the trees. Earlier `sparse` gains describe discovery on the original tree residuals. Consult `selection` for the comparison after refitting. The base stop reason is `constant`, `insufficient_rows`, `no_improving_move` or `backfit_complete`. Earlier saved files without this log load with an empty list. Learning happens inside one call to `fit_experts`. Prediction never updates the model.

`model.history` records which steps survived selection and the gate types. The initial growth steps include validation RMSE. An accepted revision records its original thresholds in `previous_cuts`. The growth RMSE describes the original discovery step. `model.weights` contains the final blend weights. Released and new coefficients are already on the final prediction scale. `model.gate_weights(X)` has one column per retained local correction, possibly zero columns. These values depend on the input. `model.contributions(X)` starts with the shared prediction, then the signed contribution of each gate, already weighted. Summing the columns reproduces `model.predict(X)`.

To isolate the adjustment without refitting, pass `calibrated=False` to any of the three prediction methods. This disables both the learned transition curves and the final activation adjustment. The selected rules, fitted coefficients, global blend and any post-blend expert stay fixed. With a learned curve disabled the gate uses the step from before the curve was estimated. Comparing against an earlier training method requires a separate fit.

```python
before = loaded.predict(X_test, calibrated=False)
after = loaded.predict(X_test)
change = loaded.gate_weights(X_test) - loaded.gate_weights(X_test, calibrated=False)
```

[Comparing final predictions](blend-selection.ja.md) · [Adaptive continuation study](continuation.ja.md) · [Two-step study](lookahead.ja.md) · [Joint routing study](joint-routing.ja.md) · [Gate calibration study](trust.ja.md) · [Discovery study](refinement.ja.md) · [Previous comparison](replacement.ja.md) · [Tests](../../tests/python_package_test/test_mixture_residual.py)

## Feedback after deployment

Create one monitor per ordered stream when true outcomes arrive after prediction. The fitted model stays fixed. A fresh monitor gives the same predictions, with one multiplier of 1 per expert. Each call to `predict` uses a single snapshot for the whole batch. Match arriving labels to the original feature rows and send each observation once, in arrival order. The caller keeps pending rows and serializes updates.

```python
stream = model.monitor()
first = stream.predict(X_test[:24])
# Once these 24 labels have arrived, they can affect later predictions.
stream.observe(X_test[:24], y_test[:24])
second = stream.predict(X_test[24:48])
print(stream.weights)  # in the order of model.contributions(X)[:, 1:]
stream.save_model("stream.json")
resumed = lgb.ExpertMonitor.load_model("stream.json")
```

`stream.contributions(X)` includes the unchanged shared term in column zero. Its row sums reproduce `stream.predict(X)`. The property `stream.weights` returns a copy of the current multipliers. These are separate from the global blend weights on the fitted model. The monitor checkpoint includes the frozen model and three running totals per expert in a separate `residual-expert-monitor-v1` format. It stores no pending requests or feedback rows. Use trusted files. Start again with `model.monitor()` to clear the history.

For a historical replay with each outcome available before the next prediction, use `model.monitor().predict_then_observe(X_test, y_test)`. Each prediction precedes its own update. The call advances the monitor through the last label. Using this shortcut for delayed labels would give the replay information too early. Keep a separate fixed-model score when comparing with offline results.

For each nonzero signed contribution d, compute e = target − original prediction with **all** original contributions in place, even when the monitor currently suppresses one. Update H, S and V by multiplying their previous values by 15/16, 15/16 and (15/16)², then adding d², de and (de)² respectively. With other experts held fixed, the discounted least-squares multiplier is 1 + S/H. We add √V/H to favor retaining the original correction when evidence is sparse, then clip to [0, 1]. H = 0 gives a multiplier of 1. Zero contributions leave the totals unchanged. This heuristic permits recovery while bounding the adjustment. It cannot invert a correction, separate perfectly correlated contributions, detect a shift without outcomes or learn a missing expert. Compare the [feedback study and delay sensitivity](monitor.ja.md).

## Discovering new experts from feedback

Use `model.adaptive_stream()` when new local relationships may emerge after training. It starts with the same predictions and feedback updates as `model.monitor()`. After enough labels arrive, it can add, replace or remove up to four extra experts. The original model stays fixed. Creating a new stream starts from scratch.

```python
online = model.adaptive_stream()
first = online.predict(X_test[:384])
# This example assumes the entire batch has now been labeled.
online.observe(X_test[:384], y_test[:384])
print(online.discoveries, online.experts)
later = online.predict(X_test[384:])
online.save_model("online.json")
restored = lgb.AdaptiveStream.load_model("online.json")
```

**Storage and ordering.** The stream and its checkpoint retain up to 383 recent feature rows, their residuals and the corrections used for online evaluation. Treat the checkpoint as sensitive training data. It uses a dedicated `adaptive-expert-stream-v1` format. Use trusted files only. The caller matches each new outcome to the corresponding features, sends it once in arrival order and serializes updates. No pending requests are stored. With delayed labels, the stream recomputes the residual at observation time using all earlier feedback. To evaluate an actual deployment, score the predictions recorded at issue time.

**Inspection.** `online.contributions(X)` returns the shared term, the original expert contributions and the current online expert contributions. The row sums equal `online.predict(X)`. `online.weights` excludes the shared term. `online.experts` describes the current extra columns in order. The list can shrink or change between observations. Use `created_at` (number of outcomes at admission) to track identity. Slope rules record the split and the standardized feature, coefficient and clipping bounds. `online.discoveries` counts all additions including replacements. Predictions alone never update the stream. For immediate historical replay, `online.predict_then_observe(X, y)` predicts each row before observing its label, including at a change of experts.

**Discovery.** Each check fits a gated single slope and a small residual LightGBM on 256 earlier rows when possible. The slope is clipped to the range of its input on the selected side. Both candidates face 128 later observations. Savings must survive the same checks used for the offline nonlinear correction, before and after centering. Centered squared savings must exceed three times the centered MSE times log(128) and remain positive within both separately centered halves. These are selection heuristics. The best qualifying operation wins, including a possible removal with the original uncentered checks. When all four slots are occupied, a challenger must improve predictions after displacing an incumbent. The added trees have a separate budget of at most 1,024 leaves across four online slots.

A roster change clears the search window. Otherwise the next check comes after 128 more observations. The first possible change is after 384 labels. Brief changes can end before discovery. New experts use the same attenuation rule as the original monitor, applied to residuals left by the monitored base. See the [online discovery study](adaptive-stream.ja.md) and [tests](../../tests/python_package_test/test_mixture_adaptive.py).

## Switching residual scales

A fixed mean can have very different error distributions across rows. To fit uncertainty, set aside **new labeled rows** after the training, validation and calibration partitions. Keep a separate final test set. The mean model has already used both selection sets. Reusing them can make errors look too small. The fitted model does not store row identities to detect reuse.

```python
switching = model.fit_switching(X_scale, y_scale)
print(switching.selection)
dist = switching.predict_distribution(X_test)
lo, hi = dist.interval(0.90)
print(dist.mean, dist.std, dist.scales, dist.probabilities)
print(-dist.logpdf(y_test).mean())

# Only use this replay if each outcome arrives before the next prediction.
stream = switching.filter()
ordered = stream.predict_then_observe(X_test, y_test)
stream.save_model("filter.json")
resumed = lgb.SwitchingFilter.load_model("filter.json")
```

- `switching.predict(X)` and `dist.mean` preserve the original point predictions. The scale models learn the distribution of errors around this fixed mean. Mean misspecification can contribute to these errors. These are predictive intervals for new observations, with no coverage guarantee.
- `dist.scales` gives the standard deviations of one or two Gaussian components, smaller first. All components share the row's predicted mean. `dist.probabilities` has shape (rows, components) and each row sums to one. These are probabilities of residual scales. They are independent of how many local corrections the mean model uses. `dist.variance` is the probability-weighted sum of squared scales. `dist.cdf(y)` and `dist.logpdf(y)` score one target per row. `interval(coverage)` returns equal-tail bounds by inverting the mixture CDF. Coverage only controls the requested output.
- `switching.predict_distribution(X)` treats rows independently. For sequences, provide the scale-fitting rows in chronological order. Start one fresh `switching.filter()` at each series boundary. The filter starts without a previous state, including after fitting. `stream.predict_distribution(X)` forecasts consecutive rows from the current snapshot, integrating out unobserved intermediate states. It does not advance the filter. `stream.observe(X, y)` updates it on consecutive labeled rows in order. For delayed feedback keep a contiguous observed prefix and include intervening unlabeled rows in each forecast. When labels arrive, advance only through the next complete prefix.
- Save with `switching.save_model(path)` and reload with `lgb.SwitchingRegressor.load_model(path)`. A filter checkpoint uses `stream.save_model(path)` and `lgb.SwitchingFilter.load_model(path)`. It contains the model and last posterior, without the scale-fitting rows. Only load trusted files. The scale model assumes a frozen mean. Changes from `monitor()` and `adaptive_stream()` do not propagate into it.

The scale fit requires at least four rows. Fewer than 192 rows use a single Gaussian. Otherwise the first two thirds fit candidates, and the last third evaluates log predictive density. Candidates include the single Gaussian, a constant mixture, a threshold partition and a LightGBM probability gate. For soft mixtures EM alternates posterior membership and weighted scale estimation. The last six of 28 iterations can fit a gate to soft memberships. The temporal candidates estimate a persistence probability by forward likelihood with fitted scales and gate held fixed. The forecast probability of high variance is the gate probability mixed with the previous posterior in proportion to persistence. With no observed outcomes the forecast propagates probabilities without a Bayes update. The selected candidates are refit on all scale rows.

See the [switching results and failure analysis](switching-scale.ja.md) and [numerical tests](../../tests/python_package_test/test_mixture_switching.py).

## State-specific regressions

Use `lightgbm_moe.fit_regimes` when the response function itself may change between states. The rows in each block must be in chronological order if you intend to use filtering. Keep the test rows separate.

```python
regimes = lgb.fit_regimes(
    X_train, y_train,
    validation=(X_valid, y_valid),
    calibration=(X_cal, y_cal),
)
print(regimes.selection)
independent = regimes.predict_distribution(X_test)
np.testing.assert_allclose(regimes.predict(X_test), independent.mean)

# Start a separate filter for each new sequence.
stream = regimes.filter()
first = stream.predict_distribution(X_test[:1])
print(first.component_means, first.scales, first.probabilities)
stream.observe(X_test[:1], y_test[:1])
following = stream.predict_distribution(X_test[1:2])
lo, hi = following.interval(0.90)
```

**What the model fits.** Each candidate pair learns two distinct regressions of the target. Both have their own intercept, slopes and residual variance. Either or both may also use their own weighted LightGBM to model nonlinear effects. Training alternates between estimating memberships from each expert's predictive density and fitting the experts to the weighted rows. A gate can learn from inputs. Another candidate learns how often a sequence carries the previous state forward. Training can smooth memberships using both directions within the training sequence. Filtering at prediction time uses earlier outcomes only. Feedback updates probabilities and leaves the fitted functions fixed.

**Data and selection.** Use at least 16 training, 8 validation and 4 calibration rows. The pooled candidate fits `fit_experts` with the two halves of validation as its selection sets. The two regressions train on the concatenated training and validation blocks. The first two thirds of calibration screen competing pairs and fit the reference distribution. The last third compares the winner to the reference and to two controls that each use one of the learned regression functions in both states. The gain in log predictive density must pass the checks in the [evaluation plan](../../bench_results/regimes/plan.ja.md). A significant increase under the same heuristic for normalized squared error vetoes the change. The fallback estimates residual scales from all calibration rows. It is used directly below 192 calibration rows or if the combined training and validation set has fewer than 192 rows or fewer than four rows per feature.

**Interpretation.** Independent and ordered predictions select their models separately. `selection["static"]` and `selection["ordered"]` describe their gates. If a pair is admitted, the corresponding `static_experts` or `ordered_experts` entry gives both regression types. Otherwise the model uses the pooled mean. The keys ending in `_start` name the selected initialization. The fraction of training and validation rows whose most likely membership changed between initialization and the final E-step appears under `_reassigned`. This measure uses training outcomes. It does not measure the accuracy of predicting future states.

Each column of `component_means` is a regression function evaluated on the supplied rows. Columns match `probabilities` and the standard deviations in `scales`, in ascending scale order. State IDs can change across fits and prediction modes. The mixture mean is the probability-weighted mean of the columns. The variance includes the weighted within-state variances and the weighted squared distances of the state means from the mixture mean. The two interval endpoints are computed separately. The distribution can be skewed or bimodal.

The existing `model.fit_switching` method keeps its shared mean. Both entry points return a `SwitchingRegressor` with the same filtering, saving and loading API. Models with separate regression functions use `switching-regimes-v2` and filters use `switching-filter-v2`. The loader still accepts v1 files. See the [recovery study](regimes.ja.md) and [tests](../../tests/python_package_test/test_mixture_regimes.py).

## Growing the number of regressions

Use `fit_adaptive_regimes` when different groups may have different regression functions and residual variances, and you do not know how many groups to expect. Supply the same four arguments as for `fit_regimes`. Keep the three data blocks disjoint and in time order, with separate test rows.

```python
model = lgb.fit_adaptive_regimes(
    X_train, y_train,
    validation=(X_valid, y_valid),
    calibration=(X_cal, y_cal),
)
print(model.selection)
independent = model.predict_distribution(X_test)
np.testing.assert_allclose(independent.mean, model.predict(X_test))

stream = model.filter()
first = stream.predict_then_observe(X_test[:100], y_test[:100])
print(model.selection["ordered_members"], stream.weights)
stream.save_model("growth-stream.json")
resumed = lgb.AdaptiveRegimeFilter.load_model("growth-stream.json")
next_row = resumed.predict_distribution(X_test[100:101])
print(next_row.component_means, next_row.scales, next_row.probabilities)
```

**Structure search.** The search begins with one regression. It proposes splitting a state when a feature changes the relationship between inputs and errors, or when similar errors persist over time. It also tries an input-independent mixture if neither path yields multiple regressions. Each proposal refits the regressions, variances and gates using posterior weights. A temporal proposal learns a full transition matrix, using forward and backward probabilities within training. The search tests merging the closest two experts and dropping the least supported expert. It can keep one regression. The internal limit is eight. This is a greedy search with approximate EM updates.

**Selection.** The minimum sizes are 16 training, eight validation and four calibration rows. When calibration has fewer than 240 rows, training plus validation has fewer than 240 rows or fewer than four rows per feature, or the combined response is constant, the model delegates to `fit_regimes`. Otherwise the structure search uses the latest training and validation rows, up to the larger of 6,144 rows and four times the feature count. Older rows remain available to the existing estimators. The first 60% of calibration scores structure changes and trains alternatives. The remaining 40% selects independent and ordered branches separately. It scores squared error and log predictive density, with a lower limit on the density used for selection. The reported distribution retains its original density. Calibration is part of fitting. Always evaluate on fresh rows.

**Conditional dynamics.** The ordered search can train a separate autoregression for each state. Here the current inputs, previous inputs and previous observed target explain the mean. Each regression has its own slopes, autoregressive coefficient and noise scale. The first row of a sequence uses the current inputs as the previous inputs and the training mean as the previous target. EM alternates smoothed state probabilities with weighted regression and transition updates. The lag coefficient is bounded in magnitude by 0.995. The final linear mixtures can pool transition probabilities when the evidence for a full transition matrix is weak.

**Conditional refitting.** When an input gate partitions one feature into intervals and at least one expert has residual trees, `smooth` proposes new boundaries using adjacent experts' conditional log likelihoods. It then fits linear experts with one feature per residual tree. The original gate and unrestricted trees remain available. Two further candidates train on the combined training and validation data plus roughly the first 30% of calibration. They use randomized splits (`recent`) or absolute-error loss (`robust`). The next 30% estimates their noise scales.

**Persistent series.** Two more candidates enter when the lag-one correlation estimate exceeds 0.5 and `randomized` beats a constant on the first 60% of calibration. Independent prediction can use the original two-expert C++ EM model (`native`). It contributes one scalar forecast with one estimated Gaussian noise scale, so its reported count is one. The ordered search can fit a randomized tree ensemble on the current and previous inputs and the previous target (`lag_tree`, kind `ar_tree`). It excludes `native`.

**Candidate selection.** During the final 40% of calibration, each candidate predicts before observing each target. The selector fits nonnegative weights summing to one for the independent and ordered use cases separately. It balances squared errors across contiguous blocks, includes a log density term and penalizes uncertain improvements. When `native` is available, the independent selector shrinks its weights towards an equal mixture of `native` and `randomized` if the gains over that pair vary across blocks. When a single candidate adequately explains the predictions it keeps that candidate. Otherwise up to five are retained. This cap is separate from the limit of eight states per search. These are internal heuristics. The public fit signature is unchanged.

**Final fit and updates.** Once the candidates and initial weights are fixed, retained `smooth`, `recent`, `robust` and `lag_tree` regressions refit on all three labeled blocks. The latter three pool the two pre-refit error variances measured on the middle and final calibration periods with equal weight. The ordered selector also uses the fourth moment of its standardized confirmation errors to set a lower bound on the denominator of online loss updates. A few large shocks can otherwise leave a long quiet stretch where tiny errors move the weights sharply.

- `model.selection["static_members"]` and `model.selection["ordered_members"]` list the retained methods, their mean regression counts and initial weights. The shorter `static_count`, `ordered_count`, gate and source fields describe the method with the highest initial weight. A shared mean can still have two noise scales. A portfolio combines all retained distributions, so its number of Gaussian components can exceed those counts. The columns of `component_means` and `probabilities` follow the same stable ordering by noise scale.
- `arx_markov` is the switching autoregression. `arx` uses a single regression on the same inputs. The `lag` field reports a shared scalar residual correction for a leading `autoregressive`, `additive_ar` or `linear_ar` method. A zero there is compatible with state-specific autoregression. Other sources include `previous` (the two-state procedure), `pooled`, `additive`, `single`, `input`, `markov`, `marginal`, `constant`, `intercept`, `direct` and `randomized`.
- `history` records proposals. For `split`, `merge` and `delete`, `count` is the number before the operation. `accepted` is local to a search path. For `select`, `accepted` marks the initial leader, and every row with positive `weight` describes a retained candidate. The recorded RMSE and negative log densities are confirmation scores. Small-data fallback has an empty history.
- `predict` and `predict_distribution` treat rows independently. Each `filter()` starts a new sequence. `stream.weights` gives the weights for the next forecast in the order of `ordered_members`. Once an outcome arrives, the filter can update the state probabilities, lags and weights of the retained forecasts. The original regression functions stay fixed. Each filter can learn up to four local corrections and up to three additional latent states from observed rows.
- `predict_then_observe(X, y)` issues each forecast before using its corresponding target. `observe(X, y)` advances through labeled rows. `predict_distribution(X)` on a filter leaves its state unchanged. For delayed labels, advance through contiguous observed rows only and include the intervening unlabeled rows when forecasting. For unobserved steps, lagged trees plug the previous predicted mean into the next tree. This approximates the multi-step mean. Autoregressive intervals use one-step innovation scales at every horizon and omit the accumulation of future innovation noise.
- Save a model with `model.save_model(path)` and load it with `lgb.AdaptiveRegimeRegressor.load_model(path)`. A model with an opening regression or online recalibration uses `adaptive-regimes-v3`. Other models use v2. The reader accepts v1 through v3. Use `stream.save_model(path)` and `lgb.AdaptiveRegimeFilter.load_model(path)` to resume a sequence. A v3 model always saves a v7 filter, including the opening posterior and alarm statistic or the calibration sufficient statistics and log odds. After handoff, the v7 opening state is null. For other models, the filter writes `adaptive-regime-filter-v6` after any accepted revision or when a full roster has a partial observation window. It saves the active states, their forests and feature transforms if present, transition matrix, posterior, pending windows and revision counts. Otherwise tree states use v5 and other filters use v4. The filter reader accepts v1 through v7. Loading an earlier model preserves its original forecast path. Refit to enable the new selection. A full v4 or v5 checkpoint has no pending state window and starts collecting one on resume. The reader retains any v3 corrections and starts the state search empty for v1 through v3. Older portfolios missing `loss_floor` retain the previous weight update rule.
- **Treat filter checkpoints as observation data.** They may contain up to 191 recent feature rows and observed targets, lagged inputs, component residuals, probabilities and forecast scores. Load only trusted files. To share a fitted model without this stream history, save the model itself.

### The first forecasts in a sequence

The ordered search can select one of two additional paths. Neither changes independent predictions or adds a training argument. The original filter always runs in the background, including its search for new corrections and latent states. Opening predictions and recalibration do not feed back into those searches.

- **Shared coefficients.** A `compact` event in `model.history` describes a linear opening model. Its `coefficients` entries refer to the intercept first, then the standardized inputs in column order. A 0 omits a term, 1 shares it across states and 2 gives it a separate value in each state. The intercept is always present. State variances remain free even when all coefficients are shared. `uniform` refers to initial probabilities, not the transition matrix.
- The search uses single, independent-mixture and Markov regression candidates without trees. It can also try a persistent transition matrix on an independent mixture. Weighted coefficient estimates and their precision give approximate Wald costs with a log sample size penalty per free parameter. After choosing restrictions, EM alternates posterior assignments with a joint weighted regression, separate scale estimates and, when applicable, transition estimates. The regression weights are posterior probabilities divided by state variances. Singular or poorly supported proposals can be skipped. The search skips this path above 64 features.
- The final 40% of calibration rows compare one-step forecasts with the selected ordered forecast before refitting. The search limits mean disagreement and losses in squared error and log density. It penalizes extra transition parameters, then refits the chosen structure on all three blocks. These are selection heuristics. Weak effects can be dropped.
- A compact opening has initial weight one. Its weight drops permanently to zero after a new local correction or state is admitted, or a sustained increase in noise is detected. The detector compares twice the predicted component scales to the fitted scales. It accumulates log density differences clipped to [−4, 4], floors the running sum at zero and switches at 12. The next row uses the original filter with all updates to date. A batch spanning the switch has zero probability in inactive columns. Start a new filter to reset the opening.
- **Recalibration.** If no compact model qualifies, a `calibrate` event indicates heavy-tailed confirmation errors and a mismatch in the second moment of the normal scores of the predictive CDF. With each observed label, a regularized linear regression learns an offset using the ordered mean and the gap to the independent prediction. It starts with zero coefficients. The original and shifted distributions start with equal weights. Past log predictive densities update their odds. The resulting mixture has two columns for each original component. `stream.weights` still describes the underlying ordered methods. This correction can increase squared error even when the predictive density improves.

See the [paired evaluation](regime-opening.ja.md), [coefficient selection](../../python-package/lightgbm_moe/_regime_compact.py) and [recalibration](../../python-package/lightgbm_moe/_regime_calibration.py).

### Discovering changes after deployment

`stream.experts` describes the currently active online corrections. `stream.discoveries` counts individual additions, including replacements at capacity. Two regions can enter in one step and share a creation time. Refitting, merging, reversing or removing existing rules leaves the count unchanged. These corrections belong to one filter. They leave independent predictions and other filters unchanged.

**Admission.** A search can first succeed after 192 observed rows. Large errors relative to the plausible fitted components trigger a search. The first 128 rows fit an offset, a gated affine effect, two-cut regions of either sign and a small LightGBM. The next 64 rows test the proposed changes. Savings must hold in both halves, remain substantial after dropping the biggest saving, and improve clipped mixture log scores. A local rule must also outperform a lag-one error correction with a separate bias per half. The check is a heuristic for selection. It uses overlapping windows and does not provide a false-positive guarantee.

**Conditional EM.** For row `i`, the forecast from component `k` has mean `mu[i,k] + d[i] @ beta` where `d` holds the active expert outputs. Keep the component priors issued at each step and their scales fixed. Update the responsibilities using the shifted Gaussian densities, then fit the coefficients by regularized least squares weighted by responsibility divided by variance. Iterate up to six times on the window. Reject an addition if the refit loses the required gains. A correction moves all component means for a row by the same amount. Prediction intervals omit uncertainty in the fitted correction. The filter passes the observed target minus the issued shift to the underlying transition, lag and forecast-weight updates.

**Later changes.** The next search window can replace a rule with a new region or slope, or consolidate two rules into one gated slope. A merged rule inherits the first slot’s creation time. These revisions have a separate squared-error check. Every 16 labeled rows it also checks for a stale effect that should be removed or reversed. A change restarts the window. Otherwise another search takes place after 64 more observations. Brief or small changes can go undetected. See the [paired evaluation](online-regimes.ja.md), [implementation](../../python-package/lightgbm_moe/_regime_discovery.py) and [stream tests](../../tests/python_package_test/test_mixture_regime_discovery.py).

### Online latent states

The existing ordered forecast, including its local corrections, keeps running as one option. An outer Markov chain switches between this forecast and up to three new emissions. Each version of an emission has its own standard deviation. It can keep the original forecast mean or fit an independent regression using a linear model with intercept or a LightGBM. A scale change can be restricted to one side of a feature threshold. Outside the gate its probability mass returns to the original distribution. An admission takes at least 192 observations. Even after all three slots fill, the filter can revise the states. Each observed target updates their probabilities.

**Training and selection.** The first 128 rows seed one or two candidate states. Forward and backward inference on these rows provides soft assignments and transition counts. EM updates new regressions, noise scales and the transition matrix. On wide data each regression solve screens for up to 16 inputs by weighted association. Forecasts on the next 64 rows use only earlier labels. The clipped log density gain must be positive on both halves and large in total. Candidates for separate regressions face additional tests against scale changes and squared errors. The winning candidate can be refit on all 192 rows before use. The search uses internal heuristics. There is no guarantee of calibration or immediate detection.

**Tree states.** If innovations are large, try a nonlinear alternative to the new high-variance state or to either of two proposed linear states. Each tree ensemble fits the original target with smoothed state probabilities as weights. An optional signed feature helps detect opposite slopes on either side of a learned split. Conditional on the current memberships, three interleaved folds estimate the predictive scale. The tree must beat an offset and a linear fit on this screen. The first and fourth updates of the eight-step search refresh the tree. Memberships and transitions continue to update in between. This is an approximate EM procedure.

On the later 64 rows, adding a tree must also improve clipped log scores and reduce squared error relative to the leading proposal after removing the largest saving. When a local correction changes on the same row, it can veto a redundant tree. The original forecast and its corrections keep running. Each state keeps its mean function and scale until a later revision retires that version.

**Revising existing states.** After the first admission, reviews use disjoint 192-row windows. With room available the filter first tries adding a state. If this fails it can revise an existing roster with a learned mean once two windows have passed since the latest admission. A full roster is eligible at the next review. Large standardized errors on both the first 128 rows and the last 64 trigger the search.

- Smoothed memberships on the first 128 rows identify a well-supported mean for refitting, two similar states to merge or contrasting time blocks to seed a split. A full roster must also retire a weak state to accommodate two children. A replacement can displace a broad noise state or a weakly supported state. Other emissions stay fixed. EM re-estimates transitions and proposed emissions, including linear and tree alternatives.
- A full roster can also increase the dominant regression's noise scale while holding its mean and transition probabilities fixed. To accept this change the final 64 forecasts must improve clipped log density on both halves without raising overall squared error. If it qualifies, a new mean must also earn density gains against that regression at the proposed scale.
- A change in mean must beat the issued forecasts and a transition-only refit on clipped log density. Each proposed state needs its own support and must improve on removing it. Squared errors must fall in both halves and the total saving after dropping the largest gain must exceed 25% of the original squared error. Only the selected change may use the last 64 labels for a final fit. It takes effect on the following row. Retiring a useful state can hurt if it returns later.

**Inspection.** `stream.state_updates` returns the cumulative number of accepted `refit`, `split`, `merge` and `replace` operations, including scale-only changes under `refit`. A split counts as one operation even when it retires an additional state. These counts exclude ordinary admissions and the separate local corrections in `stream.experts`. They describe model edits, without identifying the true hidden states.

`stream.states` returns only the currently active additions, ordered by the admission time of each version. Each record contains `created_at` (number of observed labels), `kind`, `scale` (standard deviation), `beta` (intercept followed by slopes, or `None`), `gate` and `posterior`. The possible kinds are `scale`, `regression` and `tree`. A gate is a tuple of column, threshold and a boolean indicating the greater-than side. Tree records also contain `n_trees` and `split`. When present, the split tuple gives a column, threshold, response feature and center. The extra input equals the centered feature above the threshold and its negative elsewhere. This transform leaves the state active on both sides. The posterior reflects the latest observed target. The remaining probability belongs to the original forecast. For the next row use `stream.predict_distribution(X)` to get pre-observation probabilities, including the base components.

**Batch layout.** Each distribution lists components in order of increasing standard deviation. A batch spanning revisions contains a column for each version with zero probability before admission and after retirement. At most three additional states are live at a time, but long batches can return many more columns and use more memory. Process long sequences in smaller batches to bound this cost. Inactive component means are placeholders. State counts and column positions can differ across batches. Compare predictive means, variances, intervals and log scores across chunkings. Treat the historical forecasts as predictions made before each corresponding label. The final column inventory itself is known only after processing the batch.

See the [revision study](regime-revision.ja.md), [revision code](../../python-package/lightgbm_moe/_regime_revision.py), [nonlinear state study](nonlinear-states.ja.md), [tree fitting](../../python-package/lightgbm_moe/_regime_tree.py), [linear state study](state-birth.ja.md), [implementation](../../python-package/lightgbm_moe/_regime_birth.py) and [tests](../../tests/python_package_test/test_mixture_state_birth.py).

See the [comparison with the original EM](native-challenge.ja.md), [switching autoregressions](regime-guard.ja.md), [previous growth study](regime-growth.ja.md), [search](../../python-package/lightgbm_moe/_regime_growth.py), [refitting](../../python-package/lightgbm_moe/_regime_refit.py), [selection](../../python-package/lightgbm_moe/_regime_selection.py), [forecast weights](../../python-package/lightgbm_moe/_regime_weights.py) and [end-to-end tests](../../tests/python_package_test/test_mixture_regime_refit.py).
