<img align="right" src="docs/logo.png" width="108" alt="LightGBM-MoE" />

# LightGBM-MoE

**English** · [日本語](README.ja.md)　[Quick start](#quick-start) · [Comparison with LightGBM](#comparison-with-lightgbm) · [Regression API](docs/moe/residual.md) · [Migration](docs/moe/migration.md)

**LightGBM-MoE fits regressions for data where the same inputs can lead to different outcomes.** For example, a compressor's operating state can change both the relationship between sensor readings and pressure, and the size of the forecast errors.

**[Our design goals](docs/moe/principles.ja.md) (Japanese)** are to start with one LightGBM, discover regimes during training, and grow experts that can learn their own means and variances. The model should predict which experts to use before seeing the outcome and reuse, add or replace experts as conditions change.

`fit_moe` starts with a shared model. It uses held-out data to decide whether to keep experts with different regressions or noise levels. It can retain a single regression. You do not need to specify the number of experts or their initial assignments.

**Where it helped.** On four public tasks with feedback after each forecast, MoE had lower RMSE than a tuned single LightGBM model on three tasks. The geometric mean of the task RMSE ratios was 0.896. On 15 grouped tabular tasks the ratio was 1.002, essentially a tie.

## Quick start

Use Python 3.10+ on Linux (x86_64, aarch64) or macOS (Intel, Apple Silicon). Source builds use CMake 3.28+ and a C++17 compiler. On macOS, install OpenMP with `brew install libomp`.

Run these commands from the root of the checkout containing this README.

```bash
git submodule update --init --recursive
python -m pip install ./python-package
```

Use a finite numeric feature matrix and a one-dimensional target. Training, validation and calibration require disjoint rows. All three blocks contribute to fitting, so keep a separate test set.

In this example the slope changes sign and the noise level changes with it. The model never sees `state`.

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
print(np.sqrt(np.mean((pred - y[4000:]) ** 2)))
```

`predict` treats each row independently. Use `model.predict_distribution(X)` when you also need prediction intervals.

## Forecasting a sequence

Start a new `filter()` for each sequence using the same fitted model. `predict_then_observe` forecasts each row before using its outcome to update the next forecast.

```python
stream = model.filter()
dist = stream.predict_then_observe(X[4000:], y[4000:])
low, high = dist.interval(0.90)
print(np.sqrt(np.mean((dist.mean - y[4000:]) ** 2)))
```

For this example, RMSE is about 3.05 for independent rows and 1.54 for one-step forecasts. States persist, so recent outcomes help predict the next slope. For delayed outcomes, forecast with `stream.predict_distribution(X)` and call `stream.observe(X, y)` as consecutive labels arrive.

## Comparison with LightGBM

We tested eight configurations of official `lightgbm==4.6.0` with up to 1,000 trees each. We chose the configuration and tree count on calibration data and refit one booster on all three fitting blocks. Both models received the same splits. For one-step predictions, LightGBM could also use lagged targets and the previous inputs.

| Evaluation | Splits | MoE task wins / losses | RMSE ratio | MAE ratio |
| --- | ---: | ---: | ---: | ---: |
| Public data, grouped holdout | 75 | 8 / 7 | 1.002 | 1.022 |
| Public data, time holdout with fixed models | 11 | 1 / 2 | 1.007 | 1.006 |
| Public data, one-step forecasts | 12 | 3 / 1 | **0.896** | **0.800** |
| Synthetic data, independent rows | 130 | 10 / 3 | 0.971 | 0.973 |
| Synthetic data, one-step subset | 40 | 4 / 0 | 0.666 | 0.597 |

Each ratio is the geometric mean of MoE error divided by single LightGBM error across tasks. Each task pools all its test rows. Below 1 favors MoE. Wins use RMSE. The 40 one-step synthetic splits reuse rows from the preceding group, giving 228 distinct splits in total.

- For one-step forecasts, RMSE fell 19.4% for changes in compressor pressure and 16.6% for changes in office CO₂. It rose 0.05% for steel plant energy use.
- For grouped data, RMSE fell 63.8% for naval propulsion degradation but rose to 4.39 times the baseline for yacht resistance. Small datasets can skip expert discovery.
- Compute budgets differed. Across the 12 public one-step splits, median fit time was 10.1 seconds for MoE and 3.2 seconds for LightGBM including tuning.

<details>
<summary>All 22 public tasks by split (teal favors MoE, orange favors LightGBM)</summary>

![RMSE change on 98 public splits with pooled task scores on the right](bench_results/single_lgbm/accuracy.png)

</details>

[Results with default settings and periodic refits](bench_results/single_lgbm/summary.csv) · [Scores by task](bench_results/single_lgbm/tasks.csv) · [Protocol and limitations (Japanese)](docs/moe/single-lightgbm.ja.md) · [Reproduce](examples/README.md)

## Experimental single growing mixture

[`lightgbm_moe.growing.fit`](docs/moe/growing.ja.md) starts with one LightGBM. Each expert can learn its own mean and input-dependent variance. Training updates assignments after each round of one tree per expert. With sequential feedback, the model can reuse, add or replace experts. The scores above describe the default `fit_moe`. See the [regime experiments](docs/moe/growing.ja.md#検証結果).

Growing v6 looks for changes in how the response depends on its inputs. With observed target lags, it can also learn when a recurring transition is likely from the length of the current run. Use `model.filter().predict_then_observe(X, y)` for sequential forecasts.

In [10 held-out field periods and 70 simulations](bench_results/predictive_em/README.ja.md), v6 reduced motor-current RMSE by 9.0% against v5.1 and tied on household power. A single LightGBM given explicit run-length features did better on motor current. The simulations yielded 38 wins and 32 ties against v5.1. In a [separate test with perturbed initial assignments](bench_results/predictive_em/em.ja.md), most of the recovery came from the first six EM steps.

In [nine forecasting tasks and a separate follow-up](bench_results/mean_specialization/README.ja.md), v5.1 beat a single LightGBM trained on changes on three of four follow-up tasks by RMSE. Against its own unsplit root, growing experts improved RMSE on one task and tied on three. Negative log-likelihood improved on three and tied on one.

## Learn more

- [Fitting, saving and resuming](docs/moe/residual.md) · [Migration guide](docs/moe/migration.md) · [Earlier additive and EM baselines (Japanese)](docs/moe/regime-opening.ja.md)
- [Native `boosting="mixture"`](docs/moe/native.md) · [Parameters](docs/moe/parameters.md) · [Architecture and EM](docs/moe/architecture.md) · [SHAP](docs/moe/shap.md)

## License

[MIT](LICENSE) · Based on [Microsoft LightGBM](https://github.com/microsoft/LightGBM).
