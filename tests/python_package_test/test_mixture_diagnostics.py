"""Counterexamples to interpreting correlation and load as evidence of useful routing."""

import numpy as np
import pytest

import lightgbm_moe as lgb


class Predictions:
    def __init__(self, gate, experts):
        self.p = gate
        self.f = experts

    def predict_regime_proba_markov(self, x):
        return self.p

    def predict_expert_pred(self, x):
        return self.f


def test_fixed_blend_is_not_routing():
    x = np.arange(100)
    model = Predictions(np.tile([0.75, 0.25], (len(x), 1)), np.c_[x - 1, x + 3])
    result = lgb.diagnose_moe(model, x, x)
    assert result["best_single_rmse"] > 0
    assert result["fixed_rmse"] == result["moe_rmse"] == 0
    assert result["routing_gain"] is None
    assert result["verdict"] == "Constant gate"


def test_rare_switch_with_perfectly_correlated_experts():
    x = np.arange(1000)
    model = Predictions(np.eye(2)[(x < 4).astype(int)], np.c_[x, x + 10])
    result = lgb.diagnose_moe(model, x, np.where(x < 4, x + 10, x))
    assert result["utilization_min"] < 0.01
    assert result["expert_corr_max"] == pytest.approx(1)
    assert not result["expert_collapsed"]
    assert result["routing_gain"] == pytest.approx(100)
    assert result["verdict"] == "Routing lowered RMSE"


def test_constant_experts_can_route_but_wrong_gate_hurts():
    x = np.arange(10)
    model = Predictions(np.eye(2)[x % 2], np.tile([1, 0], (len(x), 1)))
    result = lgb.diagnose_moe(model, x, x % 2)
    assert result["expert_corr_max"] is None
    assert result["routing_gain"] == pytest.approx(-100)
    assert result["verdict"] == "Routing raised RMSE"


def test_diagnostics_match_sequence_predictions():
    x = np.random.default_rng(34).normal(size=(1200, 4))
    y = x[:, 1] * np.sign(x[:, 0])
    model = lgb.train(
        {"boosting": "mixture", "mixture_smoothing_lambda": 0.4, "num_threads": 1, "verbosity": -1},
        lgb.Dataset(x[:900], label=y[:900]),
        num_boost_round=15,
    )
    result = lgb.diagnose_moe(model, x[900:], y[900:])
    assert result["moe_rmse"] == pytest.approx(np.sqrt(np.mean((model.predict_markov(x[900:]) - y[900:]) ** 2)))
