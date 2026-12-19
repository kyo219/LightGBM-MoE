# Does routing improve prediction?

Reserve a holdout outside training and tuning. For a sequence model supply one chronological sequence per call.

```python
import lightgbm_moe as lgb

report = lgb.diagnose_moe(model, X_test, y_test)
print(report["routing_delta"])
```

The same set of expert outputs supports three comparisons.

| Key | RMSE on the supplied rows |
|---|---|
| `moe_rmse` | Learned probabilities per row, including sequence smoothing when enabled |
| `fixed_rmse` | Every row uses the mean gate probabilities across these features |
| `uniform_rmse` | Every expert has weight 1/K |

`routing_delta = fixed_rmse − moe_rmse`. Positive values mean input-dependent weights helped on these rows. `routing_gain` is the reduction as a percentage of `fixed_rmse`, or `None` if the denominator is zero. This is an unweighted, retrospective comparison. The fixed weights use no labels, but they summarize the whole evaluation batch. For a streaming baseline freeze weights on an earlier period.

`best_single_rmse` is the best internal expert evaluated in isolation. Train an independent LightGBM on the same training rows to decide whether to use a mixture. Compare across multiple windows or seeds and inspect rare groups separately. A small positive delta on one sample is weak evidence.

`utilization` counts argmax assignments. `mean_gate_weights` measures average probability mass. Highly correlated predictions can differ by a useful offset, and a rare expert can matter on few rows. The report flags identical expert outputs and constant gates explicitly. Correlations exclude constant columns and return `None` if fewer than two columns vary. No correlation or utilization threshold stops training or removes an expert.
