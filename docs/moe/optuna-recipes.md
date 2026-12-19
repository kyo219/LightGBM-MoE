# Optuna search for regression

Start with four MoE settings. Use the same validation folds for a single LightGBM and reserve a final holdout. For time series, keep each validation window after the training window. Include the gate trees when comparing leaf budgets.

```python
import lightgbm_moe as lgb
import numpy as np
import optuna


def tune_moe(x_train, y_train, x_valid, y_valid):
    def objective(trial):
        params = {
            "objective": "regression",
            "boosting": "mixture",
            "mixture_num_experts": trial.suggest_int("mixture_num_experts", 2, 4),
            "mixture_init": trial.suggest_categorical("mixture_init", ["interaction", "projected_interaction"]),
            "mixture_gate_num_leaves": trial.suggest_categorical("mixture_gate_num_leaves", [2, 4, 6, 8]),
            "mixture_gate_mse_weight": trial.suggest_categorical("mixture_gate_mse_weight", [0.0, 1.0]),
        }
        model = lgb.train(params, lgb.Dataset(x_train, label=y_train), num_boost_round=60)
        return float(np.sqrt(np.mean((model.predict(x_valid) - y_valid) ** 2)))

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=20)
    return study
```

These initializers need at least two eligible numeric features. For wide data, try `auto` to screen slope candidates. With fewer than two eligible features, compare `kmeans_features` and `gmm_features`. Keep `mixture_gate_mse_weight=0` when using refit, Markov smoothing or a non-L2 objective.

[comparative_study.py](../../examples/comparative_study.py) also tunes shared LightGBM parameters. Use `--moe-space wide` to vary additional settings or `--moe-refit-mode search` for a conditional interval search. See [migration](migration.md) before reusing a saved study.
