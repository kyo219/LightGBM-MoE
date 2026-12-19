# Residual experts for regression

[`lightgbm_moe.fit_experts`](../../python-package/lightgbm_moe/residual.py) predicts a real-valued target. It accepts dense, finite numeric data with one unweighted target per row. Provide at least 16 training rows and four rows in each selection set. Use the same feature order at inference. The existing C++ [mixture booster](parameters.md) remains available for models that need state probabilities, row weights, missing data support or the native model format.

## Training and migration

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
```

| Purpose | Residual regression | Native mixture |
|---|---|---|
| Train | `fit_experts` on arrays | `train` with `boosting="mixture"` and a Dataset |
| Inspect a prediction | `contributions(X)` | `predict_expert_pred(X)` and `predict_regime_proba(X)` |
| Inspect routing | `gate_weights(X)`, overlapping local activation | `predict_regime_proba(X)`, probabilities summing to one |
| Reload | `ExpertRegressor.load_model(path)` | `Booster(model_file=path)` |

Use trusted model files. An old mixture model can be served unchanged. Migrating its predictions to residual experts requires retraining with the original features and targets. Native callbacks, custom objectives, SHAP and incremental training do not carry over to the Python estimator.

## How an expert earns its place

The joint regression starts with standardized features and an intercept. At each of up to four stages, it searches the training residuals for changes in slope. An expert adds a linear function of the input multiplied by a gate. Each candidate triggers a new ridge solve over the shared coefficients and **all** local effects. Existing gate boundaries stay fixed. Several corrections can apply to the same row.

The candidate gates include a threshold, a small LightGBM predictor and sigmoid projections with or without pairwise products. For a sigmoid gate the search alternates changes in direction with an exact linear solve at each objective evaluation. Projections run only in the first two stages with fewer than 120,000 training feature values. Pairwise projections require at most 32 features. Use care with wide data because the covariance search and dense ridge solves grow quickly with feature count.

- The validation set controls growth. An update must reduce its mean squared error by more than 0.5%.
- The two selection sets together determine the best prefix. The joint path falls back to its ungated fit when the average paired gain on the calibration rows does not exceed one estimated standard error. This is a screening heuristic. Repeated searches and correlated rows prevent interpreting it as a significance test.
- Four ordinary tree configurations and a global ridge compete alongside the joint fit. Each tree path selects a prefix on the combined selection rows. A regularized nonnegative fit with weights summing to one combines their predictions. If the joint fit used gates, it pays twice the usual penalty on its blend weight because it searched gate shapes as well as path length. To reduce the influence of rare shared misses, observations with a large absolute error of the median prediction receive less weight when fitting this blend. Neither selection set is a final test set.
- The maximum leaf count is 4,024 including four learned gates. Linear coefficients, the projection search and discarded candidates are additional costs. With fewer than 60 selection rows, the model averages six shallow forests and skips gate search and blend fitting. A constant training target yields a constant predictor.
- For a control without the joint path, set `local=False` and keep the split unchanged. This control still has four tree configurations and a ridge estimate.

## Inspecting the result

`model.history` lists successful growth steps with the gate type, validation RMSE and whether the step survived selection. `model.weights` contains global blend coefficients. `model.gate_weights(X)` has one column per retained local correction, possibly zero columns. These values depend on the input. `model.contributions(X)` starts with the shared prediction, then the signed contribution of each gate, already weighted. Summing the columns reproduces `model.predict(X)`.

[Evaluation and limitations](replacement.ja.md) · [Per-split results](../../bench_results/replacement/folds.csv) · [Final replication](../../bench_results/replacement/replicate.csv) · [Tests](../../tests/python_package_test/test_mixture_residual.py)
