# Leaf-budget comparison

Run `PYTHONPATH=python-package python examples/moe_ablation.py` with the rebuilt library. Three seeds (17, 42, 73) generate 4,000 rows each with six independent Gaussian inputs. The last 800 rows are held out. The conditional mean is `3 sign(x0) x1 + x2` for the switching task and `3 x1 + x2` for the control. Gaussian noise has standard deviation 0.5.

Every model has a cap of 720 leaves. A single model uses up to 90 eight-leaf trees. The ensemble averages three independently seeded models with 85% feature sampling and 240 leaves each. The current MoE uses two six-leaf experts and two four-leaf gate trees per round. `previous_study` replays the previous comparison with `uniform` initialization, three six-leaf experts and three two-leaf gate trees. All other MoE variants change one setting relative to `moe`. Training stops before another full round could exceed the budget. Training time can differ.

| Data | Model | RMSE (mean ± SD) | Actual leaves (min–max) |
|---|---|---:|---:|
| switch | single | 1.0177 ± 0.1199 | 720–720 |
| switch | ensemble | 1.9464 ± 0.1318 | 720–720 |
| switch | moe | 0.6449 ± 0.0188 | 720–720 |
| switch | previous_study | 1.6222 ± 0.1473 | 720–720 |
| switch | quantile | 2.3486 ± 0.1601 | 720–720 |
| switch | gmm_features | 1.0037 ± 0.2968 | 720–720 |
| switch | soft | 0.6705 ± 0.0215 | 720–720 |
| switch | balance | 0.6475 ± 0.0189 | 720–720 |
| switch | expert_choice | 0.6498 ± 0.0110 | 720–720 |
| switch | refit | 0.6435 ± 0.0182 | 720–720 |
| switch | predictive | 0.6009 ± 0.0185 | 720–720 |
| control | single | 0.5269 ± 0.0071 | 720–720 |
| control | ensemble | 0.6592 ± 0.0338 | 720–720 |
| control | moe | 0.5392 ± 0.0095 | 714–714 |
| control | previous_study | 0.8547 ± 0.0861 | 720–720 |
| control | quantile | 0.6063 ± 0.0148 | 720–720 |
| control | gmm_features | 0.6276 ± 0.0175 | 720–720 |
| control | soft | 0.5392 ± 0.0095 | 714–714 |
| control | balance | 0.5392 ± 0.0095 | 714–714 |
| control | expert_choice | 0.5392 ± 0.0095 | 714–714 |
| control | refit | 0.5392 ± 0.0095 | 714–714 |
| control | predictive | 0.5392 ± 0.0095 | 714–714 |

On the switching task the current MoE reduced mean holdout RMSE from 1.0177 for single LightGBM to 0.6449. Adding the prediction term reduced it further to 0.6009. The single model still won on the control. This three-seed synthetic comparison tests the combined settings and does not establish gains on other datasets.

## Historical results before parameter removal

The earlier experiment included options retired from training. See [migration](migration.md).

| Data | Model | RMSE (mean ± SD) | Actual leaves (min–max) |
|---|---|---:|---:|
| switch | single | 1.0177 ± 0.1199 | 720–720 |
| switch | ensemble | 1.9464 ± 0.1318 | 720–720 |
| switch | moe | 1.6222 ± 0.1473 | 720–720 |
| switch | quantile | 2.9630 ± 0.0568 | 720–720 |
| switch | gmm_features | 1.7630 ± 0.0706 | 720–720 |
| switch | soft | 2.0407 ± 0.1946 | 720–720 |
| switch | diversity | 1.9679 ± 0.3331 | 720–720 |
| switch | balance | 1.7103 ± 0.3517 | 720–720 |
| switch | dropout | 1.6093 ± 0.0825 | 708–713 |
| switch | leaf_reuse | 2.0144 ± 0.3159 | 720–720 |
| switch | expert_choice | 1.9640 ± 0.0844 | 720–720 |
| switch | refit | 1.3661 ± 0.2984 | 700–720 |
| switch | regrow + refit | 1.3361 ± 0.3499 | 713–720 |
| control | single | 0.5269 ± 0.0071 | 720–720 |
| control | ensemble | 0.6592 ± 0.0338 | 720–720 |
| control | moe | 0.8547 ± 0.0861 | 720–720 |
| control | quantile | 0.7410 ± 0.0094 | 720–720 |
| control | gmm_features | 0.8090 ± 0.0236 | 720–720 |
| control | soft | 0.7079 ± 0.0199 | 720–720 |
| control | diversity | 0.8969 ± 0.0218 | 720–720 |
| control | balance | 0.9029 ± 0.0068 | 720–720 |
| control | dropout | 0.8634 ± 0.0491 | 708–713 |
| control | leaf_reuse | 1.0040 ± 0.0777 | 720–720 |
| control | expert_choice | 1.0192 ± 0.0349 | 720–720 |
| control | refit | 0.8498 ± 0.0431 | 720–720 |
| control | regrow + refit | 0.8362 ± 0.0424 | 720–720 |

The single model had the lowest mean error on both tasks. Refit helped on switching data while leaf reuse increased error on both tasks. Three seeds on synthetic data are insufficient to recommend defaults across datasets. The historical Optuna study used a different protocol.
