"""Prediction, checkpoint and parameter contracts for mixture training."""

import numpy as np
import pytest

import lightgbm_moe as lgb
from lightgbm_moe.basic import LightGBMError


@pytest.fixture
def data():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(600, 5))
    y = 3 * np.where(x[:, 0] > 0, x[:, 1], x[:, 2]) + rng.normal(size=600) * 0.2
    return x, y.astype(np.float32)


def fit(data, stop=False, rounds=30, **options):
    x, y = data
    train = lgb.Dataset(x[:400], label=y[:400])
    # Reverse the relationship on validation to force an early optimum.
    valid = lgb.Dataset(x[400:], label=-y[400:], reference=train)
    params = {
        "boosting": "mixture",
        "mixture_num_experts": 3,
        "mixture_init": "interaction",
        "metric": "rmse",
        "num_threads": 1,
        "verbose": -1,
        "num_leaves": 8,
    }
    callbacks = [lgb.early_stopping(7, verbose=False)] if stop else []
    return lgb.train(
        {**params, **options},
        train,
        rounds,
        valid_sets=[train, valid],
        valid_names=["train", "valid"],
        callbacks=callbacks,
    )


def test_training_rmse_matches_prediction(data):
    x, y = data
    model = fit(data)
    actual = np.sqrt(np.mean((model.predict(x[:400]) - y[:400]) ** 2))
    assert model.best_score["train"]["rmse"] == pytest.approx(actual)


@pytest.mark.parametrize(
    "opts",
    [{}, {"mixture_gate_temperature_init": 3.0, "mixture_gate_temperature_final": 0.3}, {"mixture_refit_every_n": 1}],
    ids=["default", "annealing", "refit"],
)
def test_best_score_matches_returned_model(data, opts):
    x, y = data
    model = fit(data, stop=True, **opts)
    actual = np.sqrt(np.mean((model.predict(x[400:]) + y[400:]) ** 2))
    assert model.best_score["valid"]["rmse"] == pytest.approx(actual)


def test_custom_objective_is_rejected(data):
    with pytest.raises(LightGBMError, match="objective"):
        fit(data, objective=lambda preds, dataset: (np.zeros_like(preds), np.ones_like(preds)))


def test_tree_count(data):
    model = fit(data, rounds=10)
    assert model.num_model_per_iteration() == 6
    assert model.num_trees() == model.current_iteration() * model.num_model_per_iteration()


@pytest.mark.parametrize(("objective", "classes"), [("binary", 1), ("multiclass", 3), ("poisson", 1)])
def test_unsupported_objective(data, objective, classes):
    x, y = data
    with pytest.raises(LightGBMError, match="objective"):
        lgb.train(
            {"boosting": "mixture", "objective": objective, "num_class": classes, "verbosity": -1},
            lgb.Dataset(x, label=(y > 0).astype(int)),
            num_boost_round=3,
        )


@pytest.mark.parametrize("param", ["mixture_gate_retrain_interval", "mixture_progressive_mode", "mixture_adaptive_lr"])
def test_removed_parameters(data, param):
    with pytest.raises(LightGBMError, match=param):
        fit(data, **{param: 1})


def test_unsplittable_rounds_keep_tree_positions(data):
    model = fit(data, rounds=8, min_data_in_leaf=500)
    assert model.current_iteration() == 8
    assert model.num_trees() == 8 * 6


@pytest.mark.parametrize("refit", [False, True])
def test_checkpoint_multiple_metrics_and_cv(data, refit):
    x, y = data
    params = {
        "boosting": "mixture",
        "mixture_num_experts": 2,
        "mixture_gate_temperature_init": 2.0,
        "mixture_refit_every_n": int(refit),
        "metric": ["rmse", "l1"],
        "num_threads": 1,
        "verbosity": -1,
    }
    folds = [(np.arange(400), np.arange(400, 600))]
    results = lgb.cv(
        params,
        lgb.Dataset(x, label=np.r_[y[:400], -y[400:]]),
        folds=folds,
        num_boost_round=20,
        callbacks=[lgb.early_stopping(9, verbose=False)],
        return_cvbooster=True,
    )
    model = results["cvbooster"].boosters[0]
    assert model.current_iteration() == model.best_iteration < 20
    assert results["valid rmse-mean"][-1] == pytest.approx(np.mean((model.predict(x[400:]) + y[400:]) ** 2) ** 0.5)
    restored = lgb.Booster(model_str=model.model_to_string())
    np.testing.assert_allclose(restored.predict(x), model.predict(x))


def test_chronological_windows():
    from lightgbm_moe.auto_k import _windows

    pairs = list(_windows(101, 4, 3))
    assert len(pairs) == 4
    assert all(train.start == 0 and train.stop + 3 == valid.start for train, valid in pairs)
    assert pairs[-1][1].stop == 101


def test_legacy_header_without_gate_type(data):
    x, _ = data
    model = fit(data, rounds=5)
    legacy = model.model_to_string().replace("mixture_gate_type=gbdt\n", "")
    restored = lgb.Booster(model_str=legacy)
    np.testing.assert_allclose(restored.predict(x), model.predict(x))


@pytest.mark.parametrize("boosting", ["gbdt", "mixture"])
@pytest.mark.parametrize("enable", [True, False])
def test_legacy_enable_rejected(data, boosting, enable):
    x, y = data
    with pytest.raises(LightGBMError, match="boosting=mixture"):
        lgb.train({"mixture_enable": enable, "boosting": boosting}, lgb.Dataset(x, label=y), num_boost_round=2)


@pytest.mark.parametrize("patience", [8, 30])
def test_cli_checkpoint(data, tmp_path, patience):
    import subprocess
    from pathlib import Path

    cli = Path(__file__).resolve().parents[2] / "lightgbm"
    if not cli.is_file():
        pytest.skip("requires the native CLI build")
    x, y = data
    np.savetxt(tmp_path / "train.tsv", np.c_[y[:400], x[:400]], delimiter="\t")
    np.savetxt(tmp_path / "valid.tsv", np.c_[-y[400:], x[400:]], delimiter="\t")
    subprocess.run(
        [
            str(cli),
            "task=train",
            "data=train.tsv",
            "valid=valid.tsv",
            "boosting=mixture",
            "mixture_num_experts=3",
            "num_iterations=15",
            f"early_stopping_round={patience}",
            "metric=rmse",
            "objective=regression",
            "mixture_refit_every_n=1",
            "mixture_gate_temperature_init=2",
            "output_model=best.txt",
            "num_threads=1",
        ],
        cwd=tmp_path,
        check=True,
    )
    model = lgb.Booster(model_file=tmp_path / "best.txt")
    assert model.current_iteration() == 1
    assert model.num_trees() == 6


def test_training_surface_and_legacy_leaf_reuse(data):
    native = {k for k in lgb.basic._ConfigAliases._get_all_param_aliases() if k.startswith("mixture_")}
    assert len(native) == 12
    retired = (
        "refit_leaves refit_decay_rate refit_l2_reg refit_trigger elbo_drop_threshold elbo_plateau_threshold "
        "elbo_window elbo_min_iter_for_plateau regrow_oldest_trees regrow_per_fire regrow_min_remaining "
        "regrow_mode gate_entropy_lambda diversity_lambda expert_dropout_rate dropout_schedule dropout_rate_min "
        "dropout_rate_max expert_choice_boost balance_factor gate_iters_per_round e_step_alpha estimate_variance "
        "e_step_loss gate_max_depth expert_choice_score e_step_mode load_balance_alpha gate_type "
        "routing_mode expert_choice_hard expert_capacity_factor expert_max_depths expert_num_leaves "
        "expert_min_data_in_leaf expert_min_gain_to_split expert_extra_trees r_smoothing"
    ).split()
    assert len(retired) == 38
    assert native.isdisjoint({"mixture_" + name for name in retired})
    for name in retired:
        key = "mixture_" + name
        with pytest.raises(LightGBMError, match=key):
            fit(data, **{key: 0})
    for key, mode in [
        ("mixture_init", "tree_hierarchical"),
        ("mixture_init", "uniform"),
        ("mixture_init", "balanced_kmeans"),
        ("mixture_init", "quantile"),
        ("mixture_init", "random"),
    ]:
        with pytest.raises(LightGBMError, match=key):
            fit(data, **{key: mode})
    model = fit(data)
    saved = model.model_to_string()
    assert "mixture_enable=" not in saved
    assert all(f"mixture_{name}=" not in saved for name in retired)
    legacy = saved.replace("mixture\n", "mixture\nmixture_gate_type=leaf_reuse\n", 1)
    restored = lgb.Booster(model_str=legacy)
    np.testing.assert_allclose(restored.predict(data[0]), model.predict(data[0]))


@pytest.mark.parametrize(
    ("key", "value"),
    [("mixture_init", "kmeans_features"), ("mixture_gate_num_leaves", 131073)],
)
def test_invalid_dynamic_changes_are_rejected(data, key, value):
    x, y = data
    m = lgb.Booster({"boosting": "mixture", "num_threads": 1}, lgb.Dataset(x, label=y))
    with pytest.raises(LightGBMError, match=key):
        m.reset_parameter({key: value})
    # A rejected update must not leak into the next parameter merge.
    m.reset_parameter({"learning_rate": 0.2})
    m.update()
    assert np.isfinite(m.predict(x)).all()


def test_temperature_reaches_configured_endpoint(data):
    m = fit(data, rounds=4, mixture_gate_temperature_init=2, mixture_gate_temperature_final=0.5)
    assert "mixture_gate_temperature=0.5\n" in m.model_to_string()


def test_legacy_bias_is_inference_only(data):
    model = fit(data)
    x, _ = data
    text = model.model_to_string()
    assert "mixture_expert_bias=0,0,0" in text
    legacy = text.replace("mixture_expert_bias=0,0,0", "mixture_expert_bias=0,1,0")
    biased = lgb.Booster(model_str=legacy)
    p = model.predict_regime_proba(x) * np.exp([0, 1, 0])
    np.testing.assert_allclose(biased.predict_regime_proba(x), p / p.sum(axis=1, keepdims=True))
    restored = lgb.Booster(model_str=biased.model_to_string())
    np.testing.assert_allclose(biased.predict(x), restored.predict(x))


def test_quantile_posterior_accounts_for_each_experts_noise_scale(data):
    x, y = data
    tau = 0.8
    model = lgb.Booster(
        {
            "boosting": "mixture",
            "objective": "quantile",
            "alpha": tau,
            "mixture_warmup_iters": 1,
            "mixture_init": "interaction",
            "num_threads": 1,
            "verbosity": -1,
        },
        lgb.Dataset(x, label=y),
    )

    def pinball():
        diff = y[:, None] - model.predict_expert_pred(x)
        return np.maximum(tau * diff, (tau - 1) * diff)

    model.update()
    loss = pinball()
    model.update()
    weights = model.get_responsibilities()
    scale = (weights * loss).sum(axis=0) / weights.sum(axis=0)
    assert not np.isclose(*scale)
    expected = (model.predict_regime_proba(x) + 1e-12) * np.exp(-pinball() / scale) / scale
    expected /= expected.sum(axis=1, keepdims=True)
    model.update()
    np.testing.assert_allclose(model.get_responsibilities(), expected, rtol=1e-6)


@pytest.mark.parametrize("options", [{}, {"mixture_refit_every_n": 5}, {"mixture_gate_mse_weight": 1}])
def test_shifted_target_preserves_routing_and_residuals(options):
    rng = np.random.default_rng(11)
    x = rng.normal(size=(1200, 5))
    # Exactly representable with and without the shift. Start at zero so
    # the first-tree shrinkage is exercised both with and without AddBias.
    y = np.rint(32 * np.where(x[:, 0] > 0, x[:, 1], -x[:, 1])) / 8
    y[-1] -= y.sum()
    params = {
        "boosting": "mixture",
        "objective": "regression",
        "num_threads": 1,
        "num_leaves": 8,
        "verbosity": -1,
        **options,
    }
    a, b = [lgb.Booster(params, lgb.Dataset(x, label=y + offset)) for offset in (0, 500)]
    for i in range(12):
        if i == 2:
            for m in (a, b):
                m.reset_parameter({"learning_rate": 0.15})
        for m in (a, b):
            m.update()
        if i in (0, 5, 11):
            np.testing.assert_allclose(b.predict_expert_pred(x) - 500, a.predict_expert_pred(x), atol=1e-7)
            np.testing.assert_allclose(b.predict_regime_proba(x), a.predict_regime_proba(x), atol=1e-7)
            np.testing.assert_allclose(b.predict(x) - 500, a.predict(x), atol=1e-7)
    restored = lgb.Booster(model_str=b.model_to_string())
    np.testing.assert_allclose(restored.predict(x), b.predict(x))
    for k in range(2):
        np.testing.assert_allclose(b.get_expert_booster(k).predict(x), b.predict_expert_pred(x)[:, k])


@pytest.mark.parametrize("objective", ["regression", "regression_l1", "quantile", "huber", "fair", "mape"])
def test_initial_constant_agrees_with_single_gbdt(objective):
    x = np.ones((120, 2))
    y = np.repeat([4.0, 11, 80, 999], 30)
    weights = np.repeat([1.0, 3, 2, 0], 30)
    params = {"num_threads": 1, "objective": objective, "verbosity": -1, "alpha": 0.75}
    single = lgb.train(params, lgb.Dataset(x, label=y, weight=weights), num_boost_round=1)
    params.update(boosting="mixture", mixture_refit_every_n=5)
    mix = lgb.train(params, lgb.Dataset(x, label=y, weight=weights), num_boost_round=7)
    np.testing.assert_allclose(mix.predict(x), single.predict(x))
    if objective == "regression":
        np.testing.assert_allclose(mix.predict(x), np.average(y, weights=weights))
    assert mix.num_trees() == 7 * 3


def test_initial_score_disable_rollback_and_validation(data):
    x, y = data
    y = np.full_like(y, 125)
    for enable, expected in [(True, 125), (False, 0)]:
        params = {
            "boosting": "mixture",
            "boost_from_average": enable,
            "num_threads": 1,
            "verbosity": -1,
            "metric": "rmse",
            "min_data_in_leaf": 500,
        }
        train = lgb.Dataset(x[:400], label=y[:400])
        valid = lgb.Dataset(x[400:], label=y[400:], reference=train)
        model = lgb.Booster(params, train)
        model.add_valid(valid, "valid")
        model.update()
        np.testing.assert_allclose(model.predict(x), expected)
        assert model.eval_valid()[0][2] == pytest.approx(125 - expected)
        model.rollback_one_iter()
        model.update()
        np.testing.assert_allclose(model.predict(x), expected)
        assert model.eval_valid()[0][2] == pytest.approx(125 - expected)


@pytest.mark.parametrize("average", [True, False])
def test_first_expert_tree_shrinks_only_the_residual(average):
    # With two feature values the leaf means are exact, including under
    # equal responsibility ties. Validation labels must never seed the fit.
    x = np.repeat([0.0, 1.0], 120)[:, None]
    y = np.where(x[:, 0] == 0, 100.0, 140.0)
    weights = np.where(x[:, 0] == 0, 3.0, 1.0)
    train = lgb.Dataset(x, label=y, weight=weights)
    valid = lgb.Dataset(x, label=y + 7, reference=train)
    model = lgb.train(
        {
            "boosting": "mixture",
            "boost_from_average": average,
            "learning_rate": 0.2,
            "mixture_init": "interaction",
            "metric": "rmse",
            "num_threads": 1,
            "verbosity": -1,
        },
        train,
        num_boost_round=1,
        valid_sets=[valid],
        valid_names=["valid"],
    )
    start = np.average(y, weights=weights) if average else 0.0
    expected = start + 0.2 * (y - start)
    np.testing.assert_allclose(model.predict(x), expected)
    np.testing.assert_allclose(model.predict_expert_pred(x), np.column_stack([expected, expected]))
    assert model.best_score["valid"]["rmse"] == pytest.approx(np.sqrt(np.mean((expected - y - 7) ** 2)))


@pytest.mark.parametrize("smoothing", [0.0, 0.35])
def test_binary_gate_predictions(data, tmp_path, smoothing):
    from scipy.sparse import csr_matrix

    x, y = data
    model = fit(
        data,
        rounds=12,
        mixture_num_experts=2,
        mixture_gate_temperature_init=1.5,
        mixture_gate_temperature_final=1.5,
        mixture_refit_every_n=2,
        mixture_smoothing_lambda=smoothing,
    )
    model.save_model(tmp_path / "binary.txt")
    restored = lgb.Booster(model_file=tmp_path / "binary.txt")
    assert restored.num_model_per_iteration() == 3
    gate = restored.get_gate_booster()
    assert gate.num_trees() == 12
    z = gate.predict(x, raw_score=True)
    assert z.shape == (len(x),)
    p = 1 / (1 + np.exp(-2 * z / 1.5))
    proba = np.column_stack([p, 1 - p])
    np.testing.assert_allclose(restored.predict_regime_proba(x), proba, atol=1e-14)
    np.testing.assert_array_equal(restored.predict_regime(x), proba.argmax(axis=1))
    prediction = (proba * restored.predict_expert_pred(x)).sum(axis=1)
    np.testing.assert_allclose(model.predict(x), prediction, atol=1e-14)
    np.testing.assert_allclose(restored.predict(csr_matrix(x)), prediction, atol=1e-14)
    if smoothing:
        np.testing.assert_allclose(restored.predict_markov(x), model.predict_markov(x))
    valid = restored.predict_markov(x[400:]) if smoothing else prediction[400:]
    actual = np.sqrt(np.mean((valid + y[400:]) ** 2))
    assert model.best_score["valid"]["rmse"] == pytest.approx(actual)


def test_legacy_two_output_gate_preserved(data):
    x, y = data
    compact = fit(data, rounds=5, mixture_num_experts=2).model_to_string()
    with pytest.raises(LightGBMError, match="Gate output count"):
        lgb.Booster(model_str=compact.replace("[binary_gate_model]", "[gate_model]"))
    # An imbalanced prior makes these logits asymmetric. Neither may be discarded.
    gate = lgb.train(
        {"objective": "multiclass", "num_class": 2, "num_threads": 1, "verbose": -1},
        lgb.Dataset(x, label=(y > 1).astype(int)),
        num_boost_round=5,
    )
    header, rest = compact.split("[binary_gate_model]\n")
    experts = rest[rest.index("[expert_model_0]") :]
    legacy = lgb.Booster(model_str=header + "[gate_model]\n" + gate.model_to_string() + "\n" + experts)
    saved = legacy.model_to_string()
    assert "[gate_model]" in saved
    restored = lgb.Booster(model_str=saved)
    assert restored.num_model_per_iteration() == 4
    assert restored.get_gate_booster().num_trees() == 10
    np.testing.assert_allclose(restored.predict_regime_proba(x), gate.predict(x))
    np.testing.assert_allclose(restored.predict(x), (gate.predict(x) * restored.predict_expert_pred(x)).sum(axis=1))
