<img align="right" src="docs/logo.png" width="108" alt="LightGBM-MoE" />

# LightGBM-MoE

**English** · [日本語](README.ja.md)　[Design goals (Japanese)](docs/moe/principles.ja.md) · [Quick start](#quick-start) · [Comparison with LightGBM](#comparison-with-lightgbm)

**LightGBM-MoE starts with one LightGBM and grows specialist regressions when the data reveal different regimes.** For example, a compressor may draw different amounts of current in response to the same pressure change during startup and steady operation. The uncertainty can change too. The model learns without operating-state labels and predicts how much weight to give each expert before observing the next current reading.

This README covers the experimental growing mixture **v6** (`lightgbm_moe.growing.fit`). The default [`fit_moe` API](docs/moe/residual.md) remains available.

![Two fitted response curves on the left. On the right, the teal line shows the weight assigned to the teal expert before each of the first 120 test outcomes. The background marks the hidden regime.](docs/moe/growing-quickstart.png)

The [quick start](#quick-start) produces these two experts. Their responses to the same input run in opposite directions, with different noise scales. The background shows the true regime, which the model never sees. Around row 40, the weight on the teal expert drops after the model observes an outcome from the new regime. [Reproduce the figure](examples/plot_growing_quickstart.py)

## How it learns

1. **Look for structure in the residuals.** Fit one LightGBM and look for changes in the mean, the effect of an input, or the size of the errors.
2. **Revisit assignments as the trees grow.** In each round of expert training, add at most one tree per expert, then estimate how likely each expert was to have generated each row. These probabilities weight the next round. This EM-like update lets the model correct an initial split.
3. **Keep the differences that help.** Experts can learn separate mean functions and input-dependent variances. They can also share a mean when only the variance changes. Validation can favor merging or removing experts, or keeping just one.
4. **Predict the next assignment.** A gate uses the inputs and observed history to weight the experts' predictive distributions. When the inputs include the previous measurement, the model can also learn whether a switch becomes likely after several readings at a similar level.

You fit one mixture without specifying the number of experts or their initial assignments. During sequential prediction the model can reuse an expert and checks for additions or replacements every 64 observations. It currently supports up to five experts. [Training and limitations](docs/moe/growing.ja.md) · [Equations and selection rules](bench_results/predictive_em/method.ja.md) (Japanese)

## Quick start

Use Python 3.10+, CMake 3.28+ and a C++17 compiler. We tested this example with Python 3.14. On macOS, install OpenMP with `brew install libomp`. Run these commands from the repository root.

```bash
git submodule update --init --recursive
python -m pip install ./python-package
```

Use a finite numeric matrix `X` and a one-dimensional target `y`. Here the slope and noise level switch together. The inputs are the current signal and the last observed outcome. Only the generator uses `state`. Training, validation and calibration all contribute to fitting, so the last 1,200 rows are reserved for testing.

```python
import numpy as np
from lightgbm_moe import growing

rng = np.random.default_rng(7)
signal = rng.normal(size=6001)
state = np.cumsum(rng.random(len(signal)) < 0.04) % 2
y = np.where(state, 2.5, -2.5) * signal + np.sin(3 * signal)
y += rng.normal(size=len(y)) * np.where(state, 0.4, 1.0)

X = np.column_stack([signal[1:], y[:-1]])
y = y[1:]
model = growing.fit(
    X[:3000],
    y[:3000],
    validation=(X[3000:3800], y[3000:3800]),
    calibration=(X[3800:4800], y[3800:4800]),
)

X_test, y_test = X[4800:], y[4800:]
independent = model.predict(X_test)
stream = model.filter()
forecast = stream.predict_then_observe(X_test, y_test)
print("Experts", model.n_experts)
print("Independent RMSE", np.sqrt(np.mean((independent - y_test) ** 2)))
print("One-step RMSE", np.sqrt(np.mean((forecast.mean - y_test) ** 2)))
```

The model learned **two experts**. Test RMSE was **2.60** for independent rows and **1.26** for one-step forecasts. Both receive the previous outcome as a feature. The sequential forecast can also use earlier observations and the history of expert assignments.

### Forecasting a sequence

| Goal | Call |
|---|---|
| Predict independent rows | `model.predict(X)` |
| Predict each row before using its outcome | `stream.predict_then_observe(X, y)` |
| Predict now and update when labels arrive | `stream.predict_distribution(X)` followed by `stream.observe(X, y)` |
| Get a 90% prediction interval | `low, high = forecast.interval(0.90)` |

Start a new `model.filter()` for each sequence. Pass each outcome to the filter once and use only lags available at forecast time. Reserve `model.responsibilities(X, y)` for retrospective analysis because it can use future outcomes. [Prediction, saving and resuming (Japanese)](docs/moe/growing.ja.md#予測と観測)

## Comparison with LightGBM

Each model predicted the next row before receiving its outcome in 10 held-out periods. The table shows RMSE pooled over test rows within each task. Lower is better. For each single-model baseline, validation selected one of eight configurations of official LightGBM 4.6.0. Both growing models could add or replace experts during testing.

| Task | Predictions | Single, level | Single, change | Growing v5.1 | Growing v6 |
|---|---:|---:|---:|---:|---:|
| Compressor motor current | 5,200 | 0.50713 | 0.48551 | 0.52693 | **0.47944** |
| Household power | 10,800 | 1.34686 | **1.33849** | 1.34281 | 1.34281 |

- **Where it helped.** On motor current, v6 improved on v5.1 in all four periods, reducing pooled RMSE by 9.0%. The two versions tied in all six household power periods.
- **Where it fell short.** A single LightGBM given extra features including run length achieved **0.41548** on motor current, beating v6 in all four periods. Keeping the v6 structure fixed gave **0.43759**. Online edits hurt accuracy in two periods. [Issue #66](https://github.com/kyo219/LightGBM-MoE/issues/66)

### How much did initialization matter?

Across 70 simulations, v6 beat v5.1 in 38 and tied in 32. In 40 separate simulations, we flipped 25% of the initial assignments. Keeping assignments fixed gave 0.72700 RMSE. Updating every round gave 0.67036. Updating only during the first six regression steps gave 0.66797, so this test showed no additional gain from updating after each tree.

### Tables without a row order

We tested a new rule that settles assignments before adding trees. On 12 public datasets never used before, it beat v6 on 11 for predictive density and on 6 for RMSE. It also added experts to a simulated population that needed only one, so v6 remains in place. [Full results](bench_results/path/README.ja.md) (Japanese)

[All 10 field periods and 70 simulations](bench_results/predictive_em/README.ja.md) · [Assignment experiment](bench_results/predictive_em/em.ja.md) · [Reproduction instructions](bench_results/predictive_em/reproduce.ja.md) (Japanese)

## Default API and further reading

<details>
<summary>Use the default fit_moe on the same data</summary>

Reuse `X`, `y` and `X_test` from the quick start. The default `fit_moe` follows a different training procedure and has its own [comparison with single LightGBM](bench_results/single_lgbm/summary.csv).

```python
from lightgbm_moe import fit_moe

baseline = fit_moe(
    X[:3000],
    y[:3000],
    validation=(X[3000:3800], y[3000:3800]),
    calibration=(X[3800:4800], y[3800:4800]),
)
pred = baseline.predict(X_test)
```

</details>

- [Default regression API](docs/moe/residual.md) · [Migration guide](docs/moe/migration.md) · [Earlier additive and EM baselines (Japanese)](docs/moe/regime-opening.ja.md)
- [Native `boosting="mixture"`](docs/moe/native.md) · [Parameters](docs/moe/parameters.md) · [Architecture and EM](docs/moe/architecture.md) · [SHAP](docs/moe/shap.md)

## License

[MIT](LICENSE) · Based on [Microsoft LightGBM](https://github.com/microsoft/LightGBM).
