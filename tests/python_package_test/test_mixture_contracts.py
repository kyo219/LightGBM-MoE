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


@pytest.mark.parametrize(("gate", "steps"), [("gbdt", 1), ("gbdt", 2), ("none", 1)])
def test_tree_count(data, gate, steps):
    model = fit(data, rounds=10, mixture_gate_type=gate, mixture_gate_iters_per_round=steps)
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
    model = fit(data, rounds=8, min_data_in_leaf=500, mixture_gate_iters_per_round=2)
    assert model.current_iteration() == 8
    assert model.num_trees() == 8 * 9


@pytest.mark.parametrize("refit", [False, True])
def test_checkpoint_multiple_metrics_and_cv(data, refit):
    x, y = data
    params = {
        "boosting": "mixture",
        "mixture_num_experts": 2,
        "mixture_gate_iters_per_round": 2,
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


def test_legacy_enable_cannot_silently_train_gbdt(data):
    x, y = data
    with pytest.raises(LightGBMError, match="boosting=mixture"):
        lgb.train({"mixture_enable": True}, lgb.Dataset(x, label=y), num_boost_round=2)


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
    assert len(native) == 31
    retired = (
        "refit_leaves refit_decay_rate refit_l2_reg refit_trigger elbo_drop_threshold elbo_plateau_threshold "
        "elbo_window elbo_min_iter_for_plateau regrow_oldest_trees regrow_per_fire regrow_min_remaining "
        "regrow_mode gate_entropy_lambda diversity_lambda expert_dropout_rate dropout_schedule dropout_rate_min "
        "dropout_rate_max expert_choice_boost"
    ).split()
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
    legacy = model.model_to_string().replace("mixture_gate_type=gbdt\n", "mixture_gate_type=leaf_reuse\n")
    restored = lgb.Booster(model_str=legacy)
    np.testing.assert_allclose(restored.predict(data[0]), model.predict(data[0]))


@pytest.mark.parametrize(
    ("key", "value"),
    [("mixture_e_step_loss", "l1"), ("mixture_expert_capacity_factor", 0.5), ("mixture_expert_num_leaves", [3])],
)
def test_invalid_dynamic_changes_are_rejected(data, key, value):
    x, y = data
    m = lgb.Booster({"boosting": "mixture", "num_threads": 1}, lgb.Dataset(x, label=y))
    with pytest.raises(LightGBMError, match=key):
        m.reset_parameter({key: value})


def test_temperature_reaches_configured_endpoint(data):
    m = fit(data, rounds=4, mixture_gate_temperature_init=2, mixture_gate_temperature_final=0.5)
    assert "mixture_gate_temperature=0.5\n" in m.model_to_string()
