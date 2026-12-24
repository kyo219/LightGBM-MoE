"""Interaction initialization must find a change of slope without access to regime labels."""

import lightgbm_moe as lgb
import numpy as np
import pytest
from scipy.sparse import csr_matrix


def _model(x, y, k=2, weights=None, **params):
    return lgb.Booster(
        {
            "boosting": "mixture",
            "mixture_num_experts": k,
            "mixture_init": "interaction",
            "mixture_gate_num_leaves": 2,
            "num_leaves": 6,
            "min_data_in_leaf": 5,
            "verbosity": -1,
            "num_threads": 1,
            **params,
        },
        lgb.Dataset(x, label=y, weight=weights),
    )


@pytest.mark.parametrize("sparse", [False, True])
def test_recovers_noncentral_split_and_is_order_independent(sparse):
    rng = np.random.default_rng(396)
    x = rng.normal(size=(2400, 5))
    group = x[:, 3] > 0.4
    y = np.where(group, -3, 3) * x[:, 2] + rng.normal(scale=0.3, size=len(x))
    if sparse:
        x[:, :2] *= rng.random((len(x), 2)) < 0.05
        x = csr_matrix(x)
    model = _model(x, y)
    r = model.get_responsibilities()
    assert np.mean(r.argmax(axis=1) == group) > 0.98
    order = rng.permutation(len(y))
    permuted = _model(x[order], y[order])
    np.testing.assert_array_equal(permuted.get_responsibilities(), r[order])


def test_recovers_multiple_slope_changes():
    rng = np.random.default_rng(128)
    x = rng.normal(size=(3600, 4))
    group = np.digitize(x[:, 1], [-0.45, 0.45])
    y = np.array([-4, 0, 4])[group] * x[:, 0]
    r = _model(x, y, k=3).get_responsibilities()
    np.testing.assert_allclose(r.sum(axis=1), 1)
    counts = np.zeros((3, 3), dtype=int)
    np.add.at(counts, (group, r.argmax(axis=1)), 1)
    assert counts.max(axis=0).sum() / len(x) > 0.97


def test_ignores_zero_weight_rows_for_split_search():
    rng = np.random.default_rng(52)
    x = rng.normal(size=(1200, 4))
    y = np.sign(x[:, 2]) * x[:, 1]
    weights = np.ones(len(y))
    weights[::3] = 0
    original = _model(x, y, weights=weights).get_responsibilities()
    y[::3] = 1000 * np.sign(x[::3, 0]) * x[::3, 3]
    np.testing.assert_array_equal(original, _model(x, y, weights=weights).get_responsibilities())


def test_degenerate_input_falls_back_without_partial_groups():
    x = np.arange(200).reshape(-1, 1).astype(float)
    r = _model(x, x[:, 0], k=3).get_responsibilities()
    np.testing.assert_allclose(r.sum(axis=1), 1)
    assert np.all((r > 0) & (r < 1))


def test_holdout_routing_adds_value_and_survives_save_load():
    rng = np.random.default_rng(925)
    x = rng.normal(size=(3000, 4))
    y = 3 * np.sign(x[:, 2]) * x[:, 1] + x[:, 0] + rng.normal(scale=0.5, size=len(x))
    model = _model(x[:2400], y[:2400])
    for _ in range(45):
        model.update()
    test, target = x[2400:], y[2400:]
    pred = model.predict(test)
    unweighted = model.predict_expert_pred(test).mean(axis=1)
    assert np.mean((pred - target) ** 2) < 0.2 * np.mean((unweighted - target) ** 2)
    assert np.mean(model.predict_regime(test) == (test[:, 2] > 0)) > 0.97
    loaded = lgb.Booster(model_str=model.model_to_string())
    np.testing.assert_allclose(pred, loaded.predict(test))


@pytest.mark.parametrize("init", ["auto", "interaction", "kmeans_features", "gmm_features", "gmm"])
def test_initial_assignments_require_a_warmup_round(init):
    x = np.random.default_rng(18).normal(size=(200, 2))
    with pytest.raises(lgb.basic.LightGBMError, match="mixture_warmup_iters"):
        lgb.Booster(
            {"boosting": "mixture", "mixture_init": init, "mixture_warmup_iters": 0, "num_threads": 1},
            lgb.Dataset(x, label=x[:, 0]),
        )


@pytest.mark.parametrize("direction", [-1, 1])
def test_projected_split_recovers_oblique_boundary(direction):
    rng = np.random.default_rng(927)
    x = rng.normal(size=(3200, 6))
    group = x[:, 4] + direction * x[:, 2] > 0
    y = 4 * np.where(group, 1, -1) * x[:, 0] + rng.normal(size=len(x))

    def assignment(data, labels):
        return _model(data, labels, mixture_init="projected_interaction").get_responsibilities().argmax(axis=1)

    r = assignment(x, y)
    assert max(np.mean(r == group), np.mean(r != group)) > 0.97
    order = rng.permutation(len(x))
    np.testing.assert_array_equal(assignment(x[order], y[order]), r[order])


@pytest.mark.parametrize("temperature", [1.0, 1.7])
def test_predictive_gate_newton_step(temperature):
    # Four repeated inputs let us check both terms of the gate gradient.
    x = np.tile([[-1.0, -1], [-1, 1], [1, -1], [1, 1]], (100, 1))
    y = 3 * x[:, 0] * x[:, 1]
    weights = np.where(x[:, 0] > 0, 2.0, 1.0)
    model = _model(
        x,
        y,
        weights=weights,
        mixture_gate_mse_weight=1.0,
        mixture_warmup_iters=1,
        mixture_gate_temperature_init=temperature,
        mixture_gate_temperature_final=temperature,
    )
    model.update()
    p = model.predict_regime_proba(x)
    mse = np.average((model.predict(x) - y) ** 2, weights=weights)
    model.update()
    f = model.predict_expert_pred(x)
    mean = (p * f).sum(axis=1)
    jac = p * (f - mean[:, None]) / temperature
    grad = (p - model.get_responsibilities()) / temperature + (mean - y)[:, None] * jac / mse
    hess = 2 * (p * (1 - p) / temperature**2 + jac**2 / mse)
    for side in (0, 1):
        mask = p.argmax(axis=1) == side
        w = weights[mask, None]
        delta = -0.1 * (w * grad[mask]).sum(axis=0) / (1 + (w * hess[mask]).sum(axis=0))
        expected = p[mask] * np.exp(delta / temperature)
        expected /= expected.sum(axis=1, keepdims=True)
        np.testing.assert_allclose(model.predict_regime_proba(x)[mask], expected, atol=1e-7)


@pytest.mark.parametrize(
    "options",
    [
        {"objective": "regression_l1"},
        {"mixture_smoothing_lambda": 0.3},
        {"mixture_refit_every_n": 1},
    ],
)
def test_predictive_gate_rejects_incompatible_settings(options):
    x = np.random.default_rng(928).normal(size=(200, 3))
    with pytest.raises(lgb.basic.LightGBMError, match="mixture_gate_mse_weight"):
        _model(x, x[:, 0], mixture_gate_mse_weight=1, **options)


def test_predictive_gate_roundtrip_and_warmup():
    x = np.random.default_rng(931).normal(size=(1500, 5))
    y = np.choose(np.digitize(x[:, 0], [-0.45, 0.45]), [-4, 0, 4]) * x[:, 2] + x[:, 3]
    options = {"k": 3, "mixture_init": "projected_interaction"}
    legacy = _model(x, y, **options)
    model = _model(x, y, mixture_gate_mse_weight=1, **options)
    for _ in range(5):
        legacy.update()
        model.update()
    np.testing.assert_array_equal(legacy.predict(x), model.predict(x))
    for _ in range(10):
        legacy.update()
        model.update()
    assert not np.allclose(legacy.predict(x), model.predict(x))
    loaded = lgb.Booster(model_str=model.model_to_string())
    np.testing.assert_allclose(loaded.predict(x), model.predict(x))
    np.testing.assert_allclose(model.predict(x), (model.predict_regime_proba(x) * model.predict_expert_pred(x)).sum(1))


@pytest.mark.parametrize("signal", ["noise", "additive", "constant"])
def test_projected_split_does_not_force_an_unsupported_partition(signal):
    rng = np.random.default_rng(372)
    x = rng.normal(size=(3200, 10))
    y = rng.normal(size=len(x))
    if signal == "additive":
        y += x[:, 0] + 3 * x[:, 1]
    elif signal == "constant":
        y.fill(1)
    model = _model(x, y, mixture_init="projected_interaction", mixture_gate_mse_weight=1)
    np.testing.assert_array_equal(model.get_responsibilities(), np.full((len(x), 2), 0.5))
    for _ in range(8):
        model.update()
    assert np.isfinite(model.predict(x)).all()
    np.testing.assert_allclose(model.predict_regime_proba(x), 0.5)


def test_projected_split_sparse_with_zero_weight_outliers():
    rng = np.random.default_rng(342)
    x = rng.normal(size=(3200, 6))
    x[:, :2] *= rng.random((len(x), 2)) < 0.05
    y = np.sign(x[:, 2] - x[:, 4]) * x[:, 3]
    w = np.ones(len(y))
    w[::4] = 0
    r = _model(x, y, weights=w, mixture_init="projected_interaction").get_responsibilities()
    assert np.all(r.max(axis=1) == 1)
    y[::4] = 1000 * np.sign(x[::4, 0]) * x[::4, 1]
    other = _model(csr_matrix(x), y, weights=w, mixture_init="projected_interaction")
    np.testing.assert_array_equal(other.get_responsibilities(), r)


@pytest.mark.parametrize(
    "options",
    [{}, {"mixture_gate_mse_weight": 1}, {"mixture_refit_every_n": 2}],
)
def test_zero_weight_labels_do_not_change_predictions(options):
    rng = np.random.default_rng(407)
    x = rng.normal(size=(2000, 6))
    y = 3 * np.sign(x[:, 0] + x[:, 3]) * x[:, 1] + x[:, 2] + rng.normal(scale=0.5, size=len(x))
    w = np.ones(len(y))
    w[::5] = 0
    other = y.copy()
    other[::5] *= 1000
    a, b = [_model(x, labels, weights=w, **options) for labels in (y, other)]
    for _ in range(12):
        a.update()
        b.update()
    np.testing.assert_allclose(a.predict(x), b.predict(x), atol=1e-10)


@pytest.mark.parametrize("scale", [1, 100])
def test_extreme_residuals_preserve_probability_mass(scale):
    x = np.random.default_rng(407).normal(size=(2000, 6))
    y = scale * (3 * np.sign(x[:, 0] + x[:, 3]) * x[:, 1] + x[:, 2])
    m = _model(x, y)
    for _ in range(8):
        m.update()
        r = m.get_responsibilities()
        np.testing.assert_allclose(r.sum(axis=1), 1)
        assert np.all(r >= 0)


def test_partial_projection_keeps_supported_boundary():
    x = np.random.default_rng(407).normal(size=(3000, 5))
    y = np.sign(x[:, 0]) * x[:, 1]
    r = _model(x, y, k=4, mixture_init="projected_interaction").get_responsibilities()
    np.testing.assert_allclose(r.sum(axis=1), 1)
    assert np.mean((r[:, 0] > 0) == (x[:, 0] < 0)) > 0.98


def test_default_routing_and_gate_learning_rate():
    x = np.random.default_rng(408).normal(size=(2000, 5))
    y = np.sign(x[:, 0] + x[:, 2]) * x[:, 1]
    params = {"boosting": "mixture", "learning_rate": 0.2, "num_threads": 1, "verbosity": -1}
    default = lgb.train(params, lgb.Dataset(x, label=y), num_boost_round=10)
    explicit = lgb.train(
        {
            **params,
            "mixture_num_experts": 2,
            "mixture_gate_num_leaves": 4,
            "mixture_init": "projected_interaction",
            "mixture_gate_learning_rate": np.sqrt(0.2),
        },
        lgb.Dataset(x, label=y),
        num_boost_round=10,
        callbacks=[lgb.reset_parameter(mixture_gate_learning_rate=[np.sqrt(0.2)] * 5 + [0.2] * 5)],
    )
    np.testing.assert_allclose(default.predict(x), explicit.predict(x))
    np.testing.assert_allclose(default.predict_regime_proba(x), explicit.predict_regime_proba(x))


@pytest.mark.parametrize(
    ("columns", "expected"),
    [
        (1, "kmeans_features"),
        (2, "projected_interaction"),
        (32, "projected_interaction"),
    ],
)
def test_auto_init_feature_limits(columns, expected):
    rng = np.random.default_rng(409)
    x = rng.normal(size=(500, columns))
    y = rng.normal(size=len(x))
    auto = _model(x, y, mixture_init="auto")
    explicit = _model(x, y, mixture_init=expected)
    np.testing.assert_allclose(auto.get_responsibilities(), explicit.get_responsibilities())


@pytest.mark.parametrize("init", ["auto", "kmeans_features", "gmm_features", "gmm"])
@pytest.mark.parametrize("sparse", [False, True])
def test_rare_cluster_stays_intact_through_warmup(init, sparse):
    x = np.zeros((1000, 1))
    x[::25] = 1
    group = x[:, 0].astype(bool)
    model = _model(csr_matrix(x) if sparse else x, 6.0 * group, mixture_init=init)
    for step in range(6):
        if step:
            model.update()
        r = model.get_responsibilities()
        np.testing.assert_array_equal(np.sort(r.sum(axis=0)), [40, 960])
        assert np.unique(r[group], axis=0).shape[0] == 1
        assert np.unique(r[~group], axis=0).shape[0] == 1


def test_kmeans_shares_duplicate_centers_without_splitting_identical_rows():
    x = np.r_[np.zeros(900), np.ones(100)][:, None]
    r = _model(x, x[:, 0], k=5, mixture_init="kmeans_features").get_responsibilities()
    np.testing.assert_allclose(r.sum(axis=1), 1)
    assert np.unique(r, axis=0).shape[0] == 2
    assert np.all(r.sum(axis=0) > 0)
    assert not np.any(r[0] * r[-1])


@pytest.mark.parametrize("init", ["kmeans_features", "gmm_features", "gmm"])
def test_weighted_duplicate_centers_share_all_experts(init):
    x = np.tile([[0.0, 3.0], [1.0, 0.0], [2.0, 1.0]], (100, 1))
    weights = np.tile([0.3, 1.1, 4.7], 100)
    y = np.tile([0.1, -2.3, 1.7], 100)
    r = _model(x, y, k=7, weights=weights, mixture_init=init).get_responsibilities()
    np.testing.assert_allclose(r.sum(axis=1), 1)
    np.testing.assert_allclose(r, np.tile(r[:3], (100, 1)))
    # All seven experts share one of three distinct inputs, including
    # when the label is an extra clustering coordinate.
    np.testing.assert_array_equal((r[:3] > 0).sum(axis=0), np.ones(7))
    np.testing.assert_array_equal(np.sort((r[:3] > 0).sum(axis=1)), [2, 2, 3])


@pytest.mark.parametrize("init", ["kmeans_features", "gmm_features", "gmm"])
def test_zero_weight_outliers_do_not_take_a_center(init):
    x = np.repeat([0.0, 1.0, 2.0], [900, 50, 50])[:, None]
    weights = (x[:, 0] != 2).astype(float)
    model = _model(x, x[:, 0], weights=weights, mixture_init=init)
    np.testing.assert_array_equal(np.sort(weights @ model.get_responsibilities()), [50, 900])


@pytest.mark.parametrize("rare", [True, False])
def test_wide_auto_finds_switch_beyond_first_32_features(rare):
    rng = np.random.default_rng(74)
    x = rng.normal(size=(2400, 48))
    switch = x[:, 46] > (1.96 if rare else 0.0)
    y = 3 * np.where(switch, x[:, 45], -x[:, 45]) + rng.normal(scale=0.1, size=len(x))
    r = _model(x, y, mixture_init="auto").get_responsibilities()
    accuracy = np.mean(r.argmax(axis=1) == switch)
    assert max(accuracy, 1 - accuracy) > 0.99
    assert np.min(r.mean(axis=0)) == pytest.approx(min(switch.mean(), 1 - switch.mean()), abs=0.01)


def test_auto_keeps_rare_regime_in_40_columns():
    x = np.random.default_rng(74).normal(size=(1000, 40))
    rare = x[:, 0] > 1.96
    y = 3 * np.where(rare, 1, -1) * x[:, 1]
    model = _model(x, y, mixture_init="auto", min_data_in_leaf=20)
    r = model.get_responsibilities()
    minority = r.argmax(axis=1) == r.sum(axis=0).argmin()
    assert minority[rare].mean() > 0.95
    assert minority.sum() <= rare.sum() + 3


def test_gmm_refines_overlapping_clusters_with_soft_assignments():
    x = np.linspace(-1.0, 1.0, 500)[:, None]
    r = _model(x, x[:, 0], mixture_init="gmm_features").get_responsibilities()
    np.testing.assert_allclose(r.sum(axis=1), 1)
    assert np.any((r[:, 0] > 0.1) & (r[:, 0] < 0.9))


@pytest.mark.parametrize("hard", [False, True])
def test_small_expert_leaf_updates_taper_nonwinner_mass(hard):
    rng = np.random.default_rng(801)
    x = rng.normal(size=(5000, 6))
    y = 3 * np.where(x[:, 0] > 2.36, x[:, 1], -x[:, 1]) + x[:, 2] + rng.normal(scale=0.5, size=len(x))
    x, y = x[:4000], y[:4000].astype(np.float32)
    model = _model(
        x,
        y,
        mixture_init="auto",
        min_data_in_leaf=20,
        mixture_gate_num_leaves=4,
        learning_rate=0.15,
        seed=801,
        mixture_hard_m_step=hard,
    )
    for _ in range(5):
        model.update()
    before = model.predict_expert_pred(x)
    model.update()
    r = model.get_responsibilities()
    winners = r == r.max(axis=1, keepdims=True)
    k = int(np.argmin(winners.sum(axis=0)))
    n = int(winners[:, k].sum())
    assert 0 < n < 40
    w = r[:, k] * np.where(winners[:, k], 1, 1 - n / 40 if hard else 1)
    delta = model.predict_expert_pred(x)[:, k] - before[:, k]
    leaves = model.get_expert_booster(k).predict(x, pred_leaf=True)[:, -1]
    assert leaves.max() > 0
    for leaf in np.unique(leaves):
        mask = leaves == leaf
        expected = 0.15 * np.average((y - before[:, k])[mask], weights=w[mask])
        np.testing.assert_allclose(delta[mask], expected, atol=1e-6)


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        ({}, [0.3, 0.3, 0.09]),
        ({"mixture_gate_learning_rate": 0.04}, [0.04] * 3),
        ({"objective": "regression_l1"}, [0.09] * 3),
        ({"k": 3}, [0.09] * 3),
        ({"learning_rate": 1.1}, [1.1] * 3),
    ],
)
def test_gate_rate_scope_and_override(options, expected):
    x = np.random.default_rng(101).normal(size=(1200, 4))
    y = np.sign(x[:, 0]) * x[:, 2]
    model = _model(x, y, mixture_warmup_iters=2, **{"learning_rate": 0.09, **options})
    for _ in range(3):
        model.update()
    gate = model.get_gate_booster()
    trees = gate.dump_model()["tree_info"]
    rates = [t["shrinkage"] for t in trees[:: gate.num_model_per_iteration()]]
    np.testing.assert_allclose(rates, expected)


def test_gate_warmup_follows_rate_resets():
    x = np.random.default_rng(101).normal(size=(1200, 4))
    y = np.sign(x[:, 0]) * x[:, 2]
    model = _model(x, y, mixture_warmup_iters=3, learning_rate=0.04)
    explicit = _model(x, y, mixture_warmup_iters=3, learning_rate=0.04, mixture_gate_learning_rate=0.2)
    for rate, gate_rate in [(0.04, 0.2), (0.09, 0.3), (0.16, 0.4), (0.16, 0.16), (0.09, 0.09)]:
        model.reset_parameter({"learning_rate": rate})
        explicit.reset_parameter({"learning_rate": rate, "mixture_gate_learning_rate": gate_rate})
        model.update()
        explicit.update()
        np.testing.assert_allclose(model.predict_regime_proba(x), explicit.predict_regime_proba(x))
        np.testing.assert_allclose(model.predict(x), explicit.predict(x))
