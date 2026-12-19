# coding: utf-8
"""
Acceptance tests for MoE (Mixture-of-Experts) extension.
Based on specification section 8:
- toy data training with boosting=mixture, K=2 should not produce NaN
- predict_regime_proba rows should sum to 1 (tolerance 1e-6)
- save->load should produce consistent predict / predict_regime_proba
- Python import works
"""

import numpy as np
import pytest

import lightgbm_moe as lgb


def make_toy_regression_data(n_samples=500, n_features=10, n_regimes=2, random_state=42):
    """Generate toy regression data with underlying regimes."""
    rng = np.random.RandomState(random_state)
    X = rng.randn(n_samples, n_features)

    # Create regime-based y
    regime = (X[:, 0] > 0).astype(int)  # Simple regime based on first feature
    y = np.zeros(n_samples)

    # Regime 0: y = 2*x1 + noise
    mask0 = regime == 0
    y[mask0] = 2 * X[mask0, 1] + rng.randn(mask0.sum()) * 0.5

    # Regime 1: y = -3*x2 + 5 + noise
    mask1 = regime == 1
    y[mask1] = -3 * X[mask1, 2] + 5 + rng.randn(mask1.sum()) * 0.5

    return X, y, regime


class TestMixtureImport:
    """Test that the rebranded package imports correctly."""

    def test_import_lightgbm_moe(self):
        """Test that import lightgbm_moe works."""
        import lightgbm_moe

        assert hasattr(lightgbm_moe, "Dataset")
        assert hasattr(lightgbm_moe, "train")
        assert hasattr(lightgbm_moe, "Booster")

    def test_basic_train_predict(self):
        """Test basic train/predict works (non-MoE)."""
        X, y, _ = make_toy_regression_data(n_samples=100)
        train_data = lgb.Dataset(X, label=y)

        params = {
            "objective": "regression",
            "verbose": -1,
            "num_leaves": 8,
            "num_threads": 1,
        }
        bst = lgb.train(params, train_data, num_boost_round=10)
        pred = bst.predict(X)

        assert pred.shape == (100,)
        assert not np.any(np.isnan(pred))


class TestMixtureTraining:
    """Test MoE training functionality."""

    def test_mixture_training_no_nan(self):
        """Toy data training with boosting=mixture, K=2 should not produce NaN."""
        X, y, _ = make_toy_regression_data(n_samples=200, n_regimes=2)
        train_data = lgb.Dataset(X, label=y)

        params = {
            "boosting": "mixture",
            "mixture_num_experts": 2,
            "objective": "regression",
            "verbose": -1,
            "num_leaves": 8,
            "num_threads": 1,
        }

        bst = lgb.train(params, train_data, num_boost_round=20)
        pred = bst.predict(X)

        # Check no NaN in predictions
        assert not np.any(np.isnan(pred)), "Predictions contain NaN"
        assert pred.shape == (200,)

    def test_mixture_training_k4(self):
        """Test MoE training with K=4 experts."""
        X, y, _ = make_toy_regression_data(n_samples=300)
        train_data = lgb.Dataset(X, label=y)

        params = {
            "boosting": "mixture",
            "mixture_num_experts": 4,
            "objective": "regression",
            "verbose": -1,
            "num_leaves": 8,
            "num_threads": 1,
        }

        bst = lgb.train(params, train_data, num_boost_round=15)
        pred = bst.predict(X)

        assert not np.any(np.isnan(pred))
        assert bst.is_mixture()
        assert bst.num_experts() == 4


class TestMixturePrediction:
    """Test MoE prediction functionality."""

    @pytest.fixture
    def trained_mixture_model(self):
        """Create a trained MoE model for prediction tests."""
        X, y, _ = make_toy_regression_data(n_samples=200)
        train_data = lgb.Dataset(X, label=y)

        params = {
            "boosting": "mixture",
            "mixture_num_experts": 3,
            "objective": "regression",
            "verbose": -1,
            "num_leaves": 8,
            "num_threads": 1,
        }

        bst = lgb.train(params, train_data, num_boost_round=20)
        return bst, X

    def test_predict_regime_proba_sum_to_one(self, trained_mixture_model):
        """predict_regime_proba rows should sum to 1 (tolerance 1e-6)."""
        bst, X = trained_mixture_model
        regime_proba = bst.predict_regime_proba(X)

        # Check shape
        assert regime_proba.shape == (200, 3), f"Expected shape (200, 3), got {regime_proba.shape}"

        # Check rows sum to 1
        row_sums = regime_proba.sum(axis=1)
        np.testing.assert_allclose(row_sums, 1.0, rtol=1e-6, err_msg="regime_proba rows do not sum to 1")

        # Check all values are in [0, 1]
        assert np.all(regime_proba >= 0), "regime_proba contains negative values"
        assert np.all(regime_proba <= 1), "regime_proba contains values > 1"

    def test_predict_regime_returns_valid_indices(self, trained_mixture_model):
        """predict_regime should return valid expert indices."""
        bst, X = trained_mixture_model
        regimes = bst.predict_regime(X)

        # Check shape
        assert regimes.shape == (200,), f"Expected shape (200,), got {regimes.shape}"

        # Check values are valid indices
        assert np.all(regimes >= 0), "regime contains negative values"
        assert np.all(regimes < 3), "regime contains values >= num_experts"

    def test_predict_expert_pred_shape(self, trained_mixture_model):
        """predict_expert_pred should return (n_samples, n_experts) array."""
        bst, X = trained_mixture_model
        expert_preds = bst.predict_expert_pred(X)

        # Check shape
        assert expert_preds.shape == (200, 3), f"Expected shape (200, 3), got {expert_preds.shape}"

        # Check no NaN
        assert not np.any(np.isnan(expert_preds)), "expert_pred contains NaN"

    def test_is_mixture_and_num_experts(self, trained_mixture_model):
        """Test is_mixture() and num_experts() methods."""
        bst, _ = trained_mixture_model

        assert bst.is_mixture() is True
        assert bst.num_experts() == 3

    def test_native_leaf_count_matches_serialized_model(self, trained_mixture_model):
        """Auto-K's native leaf count is identical to the old text scan."""
        bst, _ = trained_mixture_model
        assert bst._mixture_num_leaves() == sum(
            int(line.split("=")[1]) for line in bst.model_to_string().splitlines() if line.startswith("num_leaves=")
        )


class TestMixtureMarkovPrediction:
    """Test the fused native Markov prediction paths."""

    @pytest.fixture
    def markov_model(self):
        X, y, _ = make_toy_regression_data(n_samples=180, random_state=19)
        params = {
            "boosting": "mixture",
            "mixture_num_experts": 3,
            "mixture_smoothing_lambda": 0.35,
            "objective": "regression",
            "verbose": -1,
            "num_leaves": 8,
            "num_threads": 1,
        }
        return lgb.train(params, lgb.Dataset(X, label=y), num_boost_round=12), X

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_markov_probabilities_match_native_one_step_recurrence(self, markov_model, dtype):
        bst, X = markov_model
        X = X.astype(dtype)
        base = bst.predict_regime_proba(X)
        expected = base.copy()
        expected[1:] = 0.65 * base[1:] + 0.35 * base[:-1]
        expected[1:] /= expected[1:].sum(axis=1, keepdims=True)

        actual = bst.predict_regime_proba_markov(X)
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)

    def test_fused_markov_prediction_matches_component_result(self, markov_model):
        bst, X = markov_model
        expected = np.einsum(
            "ij,ij->i",
            bst.predict_regime_proba_markov(X),
            bst.predict_expert_pred(X),
        )
        np.testing.assert_allclose(bst.predict_markov(X), expected, rtol=1e-12, atol=1e-12)

    def test_empty_markov_prediction(self, markov_model):
        bst, X = markov_model
        empty = X[:0]
        assert bst.predict_regime_proba_markov(empty).shape == (0, 3)
        assert bst.predict_markov(empty).shape == (0,)


class TestMixtureSaveLoad:
    """Test MoE model save/load functionality."""

    def test_save_load_predict_consistency(self, tmp_path):
        """save->load should produce consistent predict / predict_regime_proba."""
        X, y, _ = make_toy_regression_data(n_samples=150)
        train_data = lgb.Dataset(X, label=y)

        params = {
            "boosting": "mixture",
            "mixture_num_experts": 2,
            "objective": "regression",
            "verbose": -1,
            "num_leaves": 8,
            "num_threads": 1,
        }

        # Train and save
        bst = lgb.train(params, train_data, num_boost_round=15)
        model_path = tmp_path / "mixture_model.txt"
        bst.save_model(str(model_path))

        # Get predictions before reload
        pred_before = bst.predict(X)
        regime_proba_before = bst.predict_regime_proba(X)
        regime_before = bst.predict_regime(X)
        expert_pred_before = bst.predict_expert_pred(X)

        # Load model
        bst_loaded = lgb.Booster(model_file=str(model_path))

        # Get predictions after reload
        pred_after = bst_loaded.predict(X)
        regime_proba_after = bst_loaded.predict_regime_proba(X)
        regime_after = bst_loaded.predict_regime(X)
        expert_pred_after = bst_loaded.predict_expert_pred(X)

        # Check consistency
        np.testing.assert_allclose(
            pred_before,
            pred_after,
            rtol=1e-6,
            err_msg="predict differs after save/load",
        )
        np.testing.assert_allclose(
            regime_proba_before,
            regime_proba_after,
            rtol=1e-6,
            err_msg="predict_regime_proba differs after save/load",
        )
        np.testing.assert_array_equal(
            regime_before,
            regime_after,
            err_msg="predict_regime differs after save/load",
        )
        np.testing.assert_allclose(
            expert_pred_before,
            expert_pred_after,
            rtol=1e-6,
            err_msg="predict_expert_pred differs after save/load",
        )

        # Check loaded model properties
        assert bst_loaded.is_mixture() is True
        assert bst_loaded.num_experts() == 2


class TestMixtureNonMixtureErrors:
    """Test that MoE methods raise errors on non-mixture models."""

    def test_predict_regime_on_non_mixture_raises(self):
        """predict_regime on non-mixture model should raise error."""
        X, y, _ = make_toy_regression_data(n_samples=50)
        train_data = lgb.Dataset(X, label=y)

        params = {
            "objective": "regression",
            "verbose": -1,
            "num_leaves": 8,
        }
        bst = lgb.train(params, train_data, num_boost_round=5)

        with pytest.raises(lgb.basic.LightGBMError):
            bst.predict_regime(X)

    def test_predict_regime_proba_on_non_mixture_raises(self):
        """predict_regime_proba on non-mixture model should raise error."""
        X, y, _ = make_toy_regression_data(n_samples=50)
        train_data = lgb.Dataset(X, label=y)

        params = {
            "objective": "regression",
            "verbose": -1,
            "num_leaves": 8,
        }
        bst = lgb.train(params, train_data, num_boost_round=5)

        with pytest.raises(lgb.basic.LightGBMError):
            bst.predict_regime_proba(X)


class TestMixtureWithDifferentObjectives:
    """Test MoE with different objective functions."""

    @pytest.mark.parametrize("objective", ["regression", "regression_l1", "huber"])
    def test_mixture_with_objective(self, objective):
        """Test MoE works with various regression objectives."""
        X, y, _ = make_toy_regression_data(n_samples=100)
        train_data = lgb.Dataset(X, label=y)

        params = {
            "boosting": "mixture",
            "mixture_num_experts": 2,
            "objective": objective,
            "verbose": -1,
            "num_leaves": 8,
            "num_threads": 1,
        }

        bst = lgb.train(params, train_data, num_boost_round=10)
        pred = bst.predict(X)

        assert not np.any(np.isnan(pred))
        assert bst.is_mixture()


class TestMixtureRefitLeaves:
    """A single interval controls all replay of expert and gate leaves."""

    @staticmethod
    def _base_params():
        """Deterministic base config for refit tests."""
        return {
            "boosting": "mixture",
            "mixture_num_experts": 2,
            "objective": "regression",
            "verbose": -1,
            "num_leaves": 8,
            "num_threads": 1,
            "mixture_warmup_iters": 3,
            "seed": 42,
            "deterministic": True,
            "force_col_wise": True,
        }

    def test_refit_interval(self):
        x, y, _ = make_toy_regression_data(n_samples=300, random_state=7)

        def predict(rounds, **options):
            params = {**self._base_params(), "mixture_init": "interaction", **options}
            return lgb.train(params, lgb.Dataset(x, label=y), num_boost_round=rounds).predict(x)

        baseline = predict(20)
        np.testing.assert_array_equal(baseline, predict(20, mixture_refit_every_n=0))
        np.testing.assert_array_equal(baseline, predict(20, mixture_refit_every_n=20))
        np.testing.assert_array_equal(predict(5), predict(5, mixture_refit_every_n=5))
        assert not np.allclose(predict(6), predict(6, mixture_refit_every_n=5))
        assert not np.allclose(baseline, predict(20, mixture_refit_every_n=1))
        assert not np.allclose(predict(20, mixture_refit_every_n=1), predict(20, mixture_refit_every_n=5))

    def test_refit_with_validation_does_not_diverge(self):
        """Validation-time predictions stay consistent with the model after refit.

        Refit's score-updater reconciliation must update both train_score_updater_
        and every valid_score_updater_; if it skipped valid, evaluation metrics
        would silently drift from what predict() returns.
        """
        X, y, _ = make_toy_regression_data(n_samples=300, random_state=7)
        # Held-out set
        rng = np.random.RandomState(13)
        X_valid = rng.randn(100, X.shape[1])
        y_valid = np.where(X_valid[:, 0] > 0, 2 * X_valid[:, 1], -3 * X_valid[:, 2] + 5) + rng.randn(100) * 0.5

        train_data = lgb.Dataset(X, label=y)
        valid_data = lgb.Dataset(X_valid, label=y_valid, reference=train_data)

        params = dict(self._base_params(), mixture_refit_every_n=1, metric="rmse")
        evals_result = {}
        bst = lgb.train(
            params,
            train_data,
            num_boost_round=20,
            valid_sets=[valid_data],
            valid_names=["valid"],
            callbacks=[lgb.record_evaluation(evals_result)],
        )

        # Cross-check: the metric the engine reported must match a fresh predict().
        last_iter_metric = evals_result["valid"]["rmse"][-1]
        recomputed = float(np.sqrt(np.mean((bst.predict(X_valid) - y_valid) ** 2)))
        np.testing.assert_allclose(
            last_iter_metric,
            recomputed,
            rtol=1e-5,
            err_msg=(
                "Validation RMSE reported during training does not match a "
                "fresh predict() — valid_score_updater_ likely fell out of "
                "sync with the refitted leaf values"
            ),
        )


class TestAutoKSelection:
    def test_select_num_experts_chronological(self):
        X, y, _ = make_toy_regression_data(n_samples=300)
        data = lgb.Dataset(X, label=y)
        params = {"boosting": "mixture", "verbose": -1, "num_threads": 1}
        best_k, results = lgb.select_num_experts(
            params, data, k_range=[2, 3], nfold=3, num_boost_round=10, verbose=False
        )
        assert data.free_raw_data
        assert data.data is X
        assert results["k_values"] == [2, 3]
        assert all(np.isfinite(results["criterion_values"]))
        assert best_k == results["k_values"][np.argmin(results["criterion_values"])]
        assert all(1 <= d["best_iteration"] <= 10 for d in results["details"])

    def test_leaf_budget_counts_gate_trees_and_resolves_aliases(self):
        x, y, _ = make_toy_regression_data(n_samples=400)
        params = {
            "boosting": "mixture",
            "num_leaf": 8,
            "mixture_gate_num_leaves": 2,
            "num_iterations": 50,
            "num_threads": 1,
            "verbosity": -1,
        }
        _, result = lgb.select_num_experts(params, lgb.Dataset(x, label=y), nfold=2, verbose=False)
        assert result["leaf_budget"] == 400
        assert [d["round_limit"] for d in result["details"]] == [50, 20, 13, 10]
        for d in result["details"]:
            assert d["best_iteration"] <= d["round_limit"]
            assert d["leaves_per_round"] * d["round_limit"] <= result["leaf_budget"]
            assert (d["round_limit"] + 1) * d["leaves_per_round"] > result["leaf_budget"]
        with pytest.raises(ValueError, match="at least"):
            lgb.select_num_experts({**params, "num_iterations": 2}, lgb.Dataset(x, label=y), nfold=2)

    def test_depth_cap_and_tie_with_early_stopping(self):
        params = {
            "boosting": "mixture",
            "num_leaves": 31,
            "max_depth": 2,
            "early_stopping_rounds": 3,
            "num_threads": 1,
            "verbosity": -1,
        }
        data = lgb.Dataset(np.ones((100, 2)), label=np.zeros(100))
        k, result = lgb.select_num_experts(params, data, [3, 2, 1], nfold=2, num_boost_round=60, verbose=False)
        assert k == 1
        assert result["leaf_budget"] == 240
        assert [d["round_limit"] for d in result["details"]] == [10, 15, 60]
        assert all("early_stopping_rounds" not in d["params"] for d in result["details"])

    def test_refit_preserves_temperature_and_predictions_of_selected_prefix(self):
        rng = np.random.default_rng(74)
        x = rng.normal(size=(1500, 6))
        y = 3 * np.sign(x[:, 0]) * x[:, 1] + rng.normal(scale=2, size=len(x))
        params = {
            "boosting": "mixture",
            "verbosity": -1,
            "num_threads": 1,
            "seed": 0,
            "mixture_gate_temperature_init": 2.0,
            "mixture_gate_temperature_final": 0.5,
        }
        _, results = lgb.select_num_experts(
            params, lgb.Dataset(x, label=y), [2], num_boost_round=226, nfold=3, verbose=False
        )
        best = results["details"][0]
        n = best["best_iteration"]
        assert 1 < n < best["round_limit"]
        assert best["round_limit"] == 100
        prefix = lgb.Booster({**params, "num_iterations": 100}, lgb.Dataset(x, label=y))
        for _ in range(n):
            prefix.update()
        refit = lgb.train(best["params"], lgb.Dataset(x, label=y), num_boost_round=n)
        np.testing.assert_allclose(refit.predict_regime_proba(x), prefix.predict_regime_proba(x), atol=1e-10)
        np.testing.assert_allclose(refit.predict(x), prefix.predict(x), atol=1e-10)
        assert params["mixture_gate_temperature_final"] == 0.5

    @pytest.mark.parametrize("option", ["criterion", "valid_sets"])
    def test_retired_selection_inputs(self, option):
        with pytest.raises(TypeError, match=option):
            lgb.select_num_experts({"boosting": "mixture"}, None, **{option: None})

    @pytest.mark.parametrize("k_range", [[], [0], [True], [2.5]])
    def test_invalid_candidates(self, k_range):
        data = lgb.Dataset(np.ones((100, 2)), label=np.ones(100))
        with pytest.raises(ValueError, match="k_range"):
            lgb.select_num_experts({"boosting": "mixture"}, data, k_range)

    def test_single_model_can_win_without_passing_mixture_options(self):
        rng = np.random.default_rng(123)
        x = rng.normal(size=(500, 4))
        data = lgb.Dataset(x, label=np.ones(len(x)))
        params = {
            "boosting": "mixture",
            "mixture_init": "interaction",
            "num_iterations": 5,
            "num_threads": 1,
            "verbosity": -1,
        }
        k, results = lgb.select_num_experts(params, data, nfold=2, verbose=False)
        assert k == 1
        assert results["k_values"] == [1, 2, 3, 4]
        best = results["details"][0]
        assert best["params"]["boosting"] == "gbdt"
        assert not any(key.startswith("mixture_") for key in best["params"])
        assert "num_iterations" not in best["params"]
        assert params["num_iterations"] == 5
        assert params["boosting"] == "mixture"
        model = lgb.train(best["params"], data, num_boost_round=best["best_iteration"])
        np.testing.assert_allclose(model.predict(x), 1)
        assert results["details"][1]["params"]["mixture_num_experts"] == 2


class TestMixtureIterationRange:
    """Test start_iteration / num_iteration support in MoE predict methods."""

    def test_predict_regime_num_iteration(self):
        """num_iteration truncates the ensemble used by the MoE predict methods."""
        X, y, _ = make_toy_regression_data(n_samples=300)
        train_data = lgb.Dataset(X, label=y)

        params = {
            "boosting": "mixture",
            "mixture_num_experts": 3,
            "objective": "regression",
            "verbose": -1,
            "num_leaves": 8,
            "num_threads": 1,
        }

        bst = lgb.train(params, train_data, num_boost_round=30)

        proba_early = bst.predict_regime_proba(X, num_iteration=5)
        proba_full = bst.predict_regime_proba(X)

        # Shape / validity hold regardless of the installed lib's support level.
        assert proba_early.shape == proba_full.shape == (300, 3)
        assert not np.any(np.isnan(proba_early))
        np.testing.assert_allclose(proba_early.sum(axis=1), 1.0, rtol=1e-6)

        # The sibling methods accept the same iteration-range arguments.
        regimes_early = bst.predict_regime(X, num_iteration=5)
        assert regimes_early.shape == (300,)
        expert_early = bst.predict_expert_pred(X, num_iteration=5)
        assert expert_early.shape == (300, 3)
        assert not np.any(np.isnan(expert_early))

        # Truncating to 5 of 30 iterations must change the gate output.
        assert np.abs(proba_early - proba_full).max() > 1e-12, (
            "num_iteration=5 produced gate probabilities identical to the full "
            "model — start/num_iteration_predict appears to be ignored by the C side"
        )
