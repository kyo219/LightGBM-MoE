# Growing local experts from shared trees

This page documents the [first prototype](https://github.com/kyo219/LightGBM-MoE/tree/0f075d4d6e9a637250b4ee9ab8c2a25e8c8a39ff). Use that checkout to run the examples below. For new models, use [`fit_moe`](residual.md).

[`fit_adaptive`](https://github.com/kyo219/LightGBM-MoE/blob/0f075d4d6e9a637250b4ee9ab8c2a25e8c8a39ff/python-package/lightgbm_moe/local_growth.py) is an experimental Python regressor in the prototype. Install it with the [source build instructions](https://github.com/kyo219/LightGBM-MoE/blob/0f075d4d6e9a637250b4ee9ab8c2a25e8c8a39ff/README.md#quick-start). It accepts finite numeric features in a fixed column order and one unweighted numeric target. It does not change the native `boosting="mixture"` API.

## Train, inspect and reload

This example has two overlapping regions with different effects. Only the data generator sees their definitions. Use separate rows for training, growth decisions, calibration and final testing. Split groups or time series before calling the API. Overlapping NumPy views are rejected, but copies of the same observations cannot be detected.

```python
import numpy as np
from lightgbm_moe.local_growth import LocalModel, fit_adaptive

rng = np.random.default_rng(9616)
x = rng.normal(size=(6000, 10))
strong = x[:, :2].max(axis=1) > 1.8
weak = x[:, 2:4].max(axis=1) > 1.8
y = 3 * x[:, 4] + x[:, 5] + 0.5 * rng.normal(size=len(x))
y += 6 * strong * x[:, 4:].sum(axis=1)
y += 3 * weak * (x[:, 4:] @ np.tile([1, -1], 3))

model = fit_adaptive(
    x[:4000], y[:4000],
    validation=(x[4000:4500], y[4000:4500]),
    calibration=(x[4500:5000], y[4500:5000]),
)
print(model.selection)
for step in model.history:
    print(step["stage"], step["choice"], step.get("removed", False))

model.save_model("adaptive.json")
restored = LocalModel.load_model("adaptive.json")
test = x[5000:]
pred = restored.predict(test)
np.testing.assert_allclose(pred, model.predict(test), atol=1e-10)
np.testing.assert_allclose(pred, restored.contributions(test).sum(axis=1), atol=1e-10)
print("Test RMSE", np.sqrt(np.mean((pred - y[5000:]) ** 2)))
for expert in restored.experts:
    print("Fraction with weight above 0.5", (expert.weight(test) > 0.5).mean())
```

## What gets selected

1. Start with 16 shared trees. After each accepted update, recompute training residuals. Compare stopping, 24 more trees, a global ridge correction and local proposals for up to 10 stages. A local correction must beat the best shared choice on validation rows and pass checks for coverage and stability.
2. Try regional ridge regressions, a product of two tree models, and a ridge regression weighted by a learned gate. The last proposal uses a regional coefficient estimate to learn where that effect helps, then refits the coefficients with the gate fixed. At prediction time only the features determine the weights. Local corrections can overlap and their weights need not sum to one.
3. Use calibration rows to choose shorter prefixes of the local and shared-only paths. Keep the local path only if its mean squared error falls by more than 1% and neither half worsens by more than 1%. A short or shifted calibration period can still lead to poor choices. The API does not refit on held-out rows.

`selection` records calibration errors and the candidate path even when rejected. `history` describes the returned path. `contributions` starts with the initial trees and includes one column for each retained update. Save and load the JSON with this API. It includes native tree models and linear coefficients. Use trusted model files.

Use `freeze_gates=True` to reuse all first-stage gates while refitting their effects. Use `learned_gate=False` to exclude the multivariate ridge gates. For the shared control, use `fit(x, y, valid, labels, local=False).checkpoint(check, targets)` from the same module.

## Evidence and limitations

In 40 simulations with overlapping effects, rescanning reduced pooled test RMSE by 12.63% relative to frozen gates. Only four runs had very poor initial coverage of the weaker region. Rescanning recovered three of those four. In 53 previously examined real-data splits, just two retained an expert. On five additional targets, one electricity series worsened by 1.85% overall. Validate against ordinary boosting and a shared-only fit on your own data. Pairwise feature search is quadratic in the feature count and rejected candidates add training cost.

[Results and reproduction steps in Japanese](rediscovery.ja.md) · [Per-split measurements](../../bench_results/local_growth/rediscovery.csv)
