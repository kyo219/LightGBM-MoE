<img align="right" src="docs/logo.png" width="108" alt="LightGBM-MoE" />

# LightGBM-MoE

**English** · [日本語](README.ja.md)  |  [Quick start](#quick-start) · [Regression API](docs/moe/residual.md) · [Migration guide](docs/moe/migration.md)

**LightGBM-MoE learns when different groups need different regressions.** `fit_moe` starts with a shared model and checks whether separate means and noise levels improve predictions on held-out rows. It chooses how many experts to keep. You supply neither the count nor the initial assignments.

## Quick start

Use Python 3.10+ on Linux (x86_64, aarch64) or macOS (Intel, Apple Silicon). Source builds use CMake 3.28+ and a C++17 compiler. On macOS, install OpenMP with `brew install libomp`.

Run these commands from the root of the checkout containing this README.

```bash
git submodule update --init --recursive
python -m pip install ./python-package
```

In this example, the slope changes sign and the noise level changes with it. The model never sees `state`. Validation and calibration both contribute to fitting, so we reserve the last 1,000 rows for testing.

```python
import lightgbm_moe as lgb
import numpy as np

rng = np.random.default_rng(42)
X = rng.normal(size=(5000, 4))
state = np.cumsum(rng.random(len(X)) < 0.04) % 2
noise = rng.normal(size=len(X)) * np.where(state, 0.3, 1.1)
y = np.where(state, 3.0, -3.0) * X[:, 1] + X[:, 2] + noise

model = lgb.fit_moe(
    X[:3000], y[:3000],
    validation=(X[3000:3500], y[3000:3500]),
    calibration=(X[3500:4000], y[3500:4000]),
)
pred = model.predict(X[4000:])
print(pred[:3])
```

`model.predict` treats each row independently. Use `model.predict_distribution(X)` for a predictive distribution.

## Forecasting a sequence

Start a new `model.filter()` for each sequence. When outcomes arrive one at a time, `predict_then_observe` forecasts each row before using that row’s outcome to update the next forecast.

```python
stream = model.filter()
dist = stream.predict_then_observe(X[4000:], y[4000:])
low, high = dist.interval(0.90)
print(dist.mean[:3], low[:3], high[:3])
```

For delayed outcomes, forecast with `stream.predict_distribution(X)`, then advance with `stream.observe(X, y)` as consecutive labels arrive. See [saving, resuming and model selection](docs/moe/residual.md).

## Evaluation

In the [prespecified evaluation](docs/moe/regime-opening.ja.md), the model achieved lower RMSE than the earlier additive model on 91 of 96 synthetic splits and 10 of 12 sensor periods. [Replay these splits](examples/README.md) to compare results.

For existing C++ models and `boosting="mixture"`, see the [native example and comparison](docs/moe/native.md).

## Documentation

- **Configuration** · [Parameters and prediction API](docs/moe/parameters.md) · [Optuna](docs/moe/optuna-recipes.md) · [Migration guide](docs/moe/migration.md)
- **Internals** · [Architecture and EM](docs/moe/architecture.md) · [SHAP](docs/moe/shap.md) · [Quantization](docs/moe/int8-compat.md)
- **Design reviews (Japanese)** · [Review of 24 former settings](docs/moe/design-review.ja.md) · [Leaf budgets and time-based evaluation](docs/moe/release-review.ja.md)

## License

[MIT](LICENSE) · Based on [Microsoft LightGBM](https://github.com/microsoft/LightGBM).
