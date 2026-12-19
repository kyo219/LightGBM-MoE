"""No arbitrary row-order partition if the data contain no usable split."""

import numpy as np

import lightgbm_moe as lgb


def test_constant_features_do_not_create_regimes_by_row_number():
    x = np.ones((400, 3))
    y = np.arange(len(x), dtype=float)
    model = lgb.Booster(
        {"boosting": "mixture", "num_threads": 1, "verbosity": -1, "mixture_num_experts": 3},
        lgb.Dataset(x, label=y),
    )
    np.testing.assert_allclose(model.get_responsibilities(), 1 / 3)
    for _ in range(8):
        model.update()
    np.testing.assert_allclose(model.predict_regime_proba(x), 1 / 3)
