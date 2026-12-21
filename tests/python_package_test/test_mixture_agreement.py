"""Nonlinear corrections must transfer and agree before changing predictions."""

import json

import lightgbm_moe as lgb
import numpy as np
import pytest
from lightgbm_moe import _agreement
from lightgbm_moe._tree_first import _automatic
from lightgbm_moe.residual import _Gate, _prepare


def _shift(case):
    rng = np.random.default_rng(150)
    x = rng.normal(size=(9000, 8))
    y = x[:, 4] + (x[:, 5] > 0.3) * 1.5 + rng.normal(scale=0.6, size=len(x))
    change = 1.0 * ((x[:, 0] > 0.15) & (x[:, 1] < 0))
    change -= (x[:, 2] > 0.25) & (x[:, 3] > 0.2)
    y[4000:5500] += change[4000:5500]
    if case != "one":
        y[5500:7000] += change[5500:7000] * (-1 if case == "opposite" else 1)
    y[7000:] += change[7000:]
    return x, y


@pytest.mark.parametrize("case", ["persistent", "one", "opposite"])
def test_agreement_expert(case, tmp_path, monkeypatch):
    x, y = _shift(case)
    args = {
        "validation": (x[4000:5500], y[4000:5500]),
        "calibration": (x[5500:7000], y[5500:7000]),
    }
    train = x[:4000], y[:4000]
    old = _automatic(_prepare(*train, **args))
    expected = [args["validation"], args["calibration"]]
    learn = _agreement._learn

    def capture(features, errors):
        xx, yy = expected.pop(0)
        np.testing.assert_array_equal(features, xx)
        np.testing.assert_allclose(errors, yy - old.predict(xx), atol=1e-10)
        return learn(features, errors)

    monkeypatch.setattr(_agreement, "_learn", capture)
    model = lgb.fit_experts(*train, **args)
    assert not expected
    test = x[7000:]
    parts = model.contributions(test)
    if case != "persistent":
        assert model.selection["agreement"] == "rejected"
        assert model.evolution == old.evolution
        np.testing.assert_allclose(parts, old.contributions(test))
        return

    assert model.selection["agreement"] == "accepted"
    assert model.selection["reason"] == "no_local_slope"
    assert model.history[-1] == {"gate": "agreement", "retained": True}
    assert model.evolution[-2]["added"] == len(old.history)
    assert model.evolution[-1]["count"] == len(model.gates) == len(old.gates) + 1
    assert len(model.coefficients) == parts.shape[1] == len(model.gates) + 1
    np.testing.assert_allclose(parts[:, :-1], old.contributions(test))
    p, q = (m.predict(test, num_threads=1) for m in model.gates[-1].rule)
    active = p * q > 0
    assert active.any() and not active.all()
    np.testing.assert_array_equal(model.gate_weights(test)[:, -1], active)
    np.testing.assert_allclose(
        parts[:, -1], np.median([p, q, np.zeros_like(p)], axis=0)
    )
    np.testing.assert_allclose(parts.sum(axis=1), model.predict(test))
    assert np.linalg.norm(y[7000:] - model.predict(test)) < 0.9 * np.linalg.norm(
        y[7000:] - old.predict(test)
    )

    path = tmp_path / "agreement.json"
    model.save_model(path)
    obj = json.loads(path.read_text())
    assert obj["format"] == "residual-experts-v3"
    restored = lgb.ExpertRegressor.load_model(path)
    assert restored.history == model.history and restored.selection == model.selection
    assert restored.evolution == model.evolution
    for calibrated in (False, True):
        np.testing.assert_allclose(
            restored.contributions(test, calibrated=calibrated),
            model.contributions(test, calibrated=calibrated),
        )
    assert restored.gate_weights(test[:0]).shape == (0, len(model.gates))
    stream = restored.monitor()
    np.testing.assert_array_equal(stream.predict(test), restored.predict(test))
    # Reverse only the last specialist, then feed back its original predictions.
    stream.observe(test, parts[:, :-1].sum(axis=1) - parts[:, -1])
    assert stream.weights[-1] == 0
    checkpoint = tmp_path / "monitor.json"
    stream.save_model(checkpoint)
    resumed = lgb.ExpertMonitor.load_model(checkpoint)
    np.testing.assert_allclose(resumed.predict(test), stream.predict(test))
    resumed.observe(test, parts.sum(axis=1))
    assert resumed.weights[-1] > 0.99
    assert stream.weights[-1] == 0

    obj["format"] = "residual-experts-v2"
    path.write_text(json.dumps(obj))
    with pytest.raises(ValueError, match="v3"):
        lgb.ExpertRegressor.load_model(path)


def test_leaf_budget_covers_both_forests(monkeypatch):
    x, y = _shift("persistent")
    monkeypatch.setattr(_agreement, "_leaves", lambda _: 4096)
    model = lgb.fit_experts(
        x[:4000],
        y[:4000],
        validation=(x[4000:5500], y[4000:5500]),
        calibration=(x[5500:7000], y[5500:7000]),
    )
    assert model.selection["agreement"] == "leaf_budget"
    assert not any(g.kind == "agreement" for g in model.gates)


def test_pointwise_abstention_and_signed_bounds():
    class Fake:
        def __init__(self, output):
            self.output = np.array(output)

        def predict(self, x, num_threads):
            return self.output

    gate = _Gate("agreement", (Fake([2, -1, 0, 1, -1, 0]), Fake([1, -3, 1, -1, 1, 0])))
    active, delta = gate.agreement(None)
    np.testing.assert_array_equal(active, [1, 1, 0, 0, 0, 0])
    np.testing.assert_array_equal(delta, [1, -1, 0, 0, 0, 0])


def test_constant_offset_and_single_outlier_do_not_justify_a_local_expert():
    assert _agreement._evidence(np.ones(100), np.full(100, 0.9)) == "offset"
    spike = np.r_[100.0, np.zeros(99)]
    assert _agreement._evidence(spike, spike) == "insufficient_gain"
    rare = np.r_[100.0, 1.0, np.zeros(98)]
    assert _agreement._evidence(rare, rare) == "unstable"
