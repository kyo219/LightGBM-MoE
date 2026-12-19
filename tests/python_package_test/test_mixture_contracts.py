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
        "mixture_init": "quantile",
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


@pytest.mark.parametrize("gate", ["gbdt", "none"])
def test_training_rmse_matches_prediction(data, gate):
    x, y = data
    model = fit(data, mixture_gate_type=gate)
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


def test_reject_misspelled_gate(data):
    with pytest.raises((LightGBMError, ValueError), match="mixture_gate_type"):
        fit(data, mixture_gate_type="gbtd")


@pytest.mark.parametrize("gate", ["gbdt", "none"])
def test_tree_count(data, gate):
    model = fit(data, rounds=10, mixture_gate_type=gate)
    assert model.num_model_per_iteration() == (6 if gate == "gbdt" else 3)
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
    assert len(native) == 24
    retired = (
        "refit_leaves refit_decay_rate refit_l2_reg refit_trigger elbo_drop_threshold elbo_plateau_threshold "
        "elbo_window elbo_min_iter_for_plateau regrow_oldest_trees regrow_per_fire regrow_min_remaining "
        "regrow_mode gate_entropy_lambda diversity_lambda expert_dropout_rate dropout_schedule dropout_rate_min "
        "dropout_rate_max expert_choice_boost balance_factor gate_iters_per_round e_step_alpha estimate_variance "
        "e_step_loss gate_max_depth expert_choice_score"
    ).split()
    assert len(retired) == 26
    assert native.isdisjoint({"mixture_" + name for name in retired})
    for name in retired:
        key = "mixture_" + name
        with pytest.raises(LightGBMError, match=key):
            fit(data, **{key: 0})
    for key, mode in [
        ("mixture_gate_type", "leaf_reuse"),
        ("mixture_init", "tree_hierarchical"),
        ("mixture_r_smoothing", "momentum"),
    ]:
        with pytest.raises(LightGBMError, match=key):
            fit(data, **{key: mode})
    model = fit(data)
    saved = model.model_to_string()
    assert "mixture_enable=" not in saved
    assert all(f"mixture_{name}=" not in saved for name in retired)
    legacy = model.model_to_string().replace("mixture_gate_type=gbdt\n", "mixture_gate_type=leaf_reuse\n")
    restored = lgb.Booster(model_str=legacy)
    np.testing.assert_allclose(restored.predict(data[0]), model.predict(data[0]))


@pytest.mark.parametrize(
    ("key", "value"),
    [("mixture_init", "uniform"), ("mixture_expert_capacity_factor", 0.5), ("mixture_expert_num_leaves", [3])],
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


@pytest.mark.parametrize(
    "options",
    [
        {"mixture_gate_num_leaves": 131073},
        {"mixture_expert_num_leaves": [1, 2, 3]},
        {"mixture_expert_extra_trees": [0, 1, 2]},
        {"mixture_expert_min_data_in_leaf": [1, -1, 2]},
        {"mixture_expert_min_gain_to_split": [0, -1, 0]},
        {"mixture_smoothing_lambda": 0.1},
        {"mixture_r_smoothing": "ema"},
        {"mixture_r_smoothing": "markov"},
        {"mixture_gate_type": "none", "mixture_gate_num_leaves": 6},
        {"mixture_gate_type": "none", "mixture_e_step_mode": "gate_only"},
        {"mixture_routing_mode": "expert_choice", "mixture_load_balance_alpha": 0.1},
        {"mixture_expert_choice_hard": True},
        {"mixture_expert_capacity_factor": 1.5},
    ],
)
def test_inactive_settings_are_rejected(data, options):
    with pytest.raises(LightGBMError, match="mixture_"):
        fit(data, **options)


@pytest.mark.parametrize("mode", ["em", "gate_only", "loss_only"])
def test_all_selected_expert_choice_uses_token_scores(data, mode):
    x, _ = data
    opts = {"mixture_e_step_mode": mode, "mixture_num_experts": 2}
    token = fit(data, **opts)
    choice = fit(data, **opts, mixture_routing_mode="expert_choice", mixture_expert_capacity_factor=2)
    np.testing.assert_allclose(token.predict(x), choice.predict(x), atol=1e-9)
