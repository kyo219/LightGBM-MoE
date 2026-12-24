"""Causal state creation must affect the whole distribution, including gated returns."""

import json

import numpy as np
import pytest
from lightgbm_moe import AdaptiveRegimeFilter, AdaptiveRegimeRegressor
from lightgbm_moe._regime_birth import _Law, _regress, _Tracker
from lightgbm_moe._regime_model import _Branch, _Mixture


def model():
    base = _Mixture(
        np.zeros(4), np.ones(4), np.zeros((5, 1)), (None,), np.array([0.5]), np.ones(1)
    )
    branch = _Branch("single", base)
    return AdaptiveRegimeRegressor(branch, branch, [])


def sequence():
    rng = np.random.default_rng(415)
    x = rng.normal(size=(1800, 4))
    y = 0.5 * rng.normal(size=len(x))
    new = 1 + 3.4 * x[:, 2] - 2.2 * x[:, 3] + rng.normal(scale=1.4, size=len(x))
    active = (np.arange(len(y)) // 47) % 2 == 1
    y[active] = new[active]
    return x, y


def test_recurring_law_gets_its_own_mean_scale_and_posterior(tmp_path):
    x, y = sequence()
    m = model()
    stream = m.filter()
    dist = stream.predict_then_observe(x, y)
    assert 1 <= len(stream.states) <= 3
    assert np.mean((dist.mean[800:] - y[800:]) ** 2) < 0.65 * np.mean(y[800:] ** 2)
    regression = next(e for e in stream.states if e["kind"] == "regression")
    assert regression["scale"] > 0.8
    assert regression["beta"][3] > 2 and regression["beta"][4] < -1
    assert m.filter().states == ()
    np.testing.assert_allclose(
        dist.mean, (dist.probabilities * dist.component_means).sum(1)
    )
    np.testing.assert_allclose(dist.probabilities.sum(1), 1)
    assert np.all(np.diff(dist.scales) >= 0)
    # The first 192 observations are required before any admission.
    new = dist.scales != 0.5
    np.testing.assert_array_equal(dist.probabilities[:192, new], 0)
    np.testing.assert_array_equal(dist.component_means[:192, new], 0)
    assert stream.predict_distribution(x[:0]).mean.size == 0
    first = stream.states[0]["created_at"]
    stream = m.filter()
    path = tmp_path / "state.json"
    start = 0
    for stop in (first - 1, first + 17, first + 201, len(x)):
        idx = slice(start, stop)
        part = stream.predict_then_observe(x[idx], y[idx])
        np.testing.assert_allclose(part.mean, dist.mean[idx], atol=1e-11)
        np.testing.assert_allclose(part.logpdf(y[idx]), dist.logpdf(y)[idx], atol=1e-11)
        np.testing.assert_allclose(part.cdf(y[idx]), dist.cdf(y)[idx], atol=1e-11)
        for bound, full in zip(part.interval(), dist.interval(), strict=True):
            np.testing.assert_allclose(bound, full[idx], atol=1e-10)
        stream.save_model(path)
        copy = AdaptiveRegimeFilter.load_model(path)
        assert copy.states == stream.states
        np.testing.assert_allclose(copy.predict(x[:11]), stream.predict(x[:11]))
        stream = copy
        start = stop


def test_variance_only_change_can_switch_back():
    rng = np.random.default_rng(21)
    x = rng.normal(size=(1600, 4))
    y = rng.normal(size=len(x)) * 0.5
    y[300:950] *= 4
    stream = model().filter()
    dist = stream.predict_then_observe(x, y)
    np.testing.assert_array_equal(dist.mean, 0)
    assert stream.states and all(law["kind"] == "scale" for law in stream.states)
    assert dist.std[650:925].mean() > 1.4
    assert dist.std[1100:].mean() < 1.0
    assert dist.std[:300].max() == 0.5


def test_repeated_forecasts_and_current_target_cannot_change_issued_distribution():
    x, y = sequence()
    left = model().filter()
    left.observe(x[:1200], y[:1200])
    assert left.states
    snapshot = left.states
    right = left.predict_distribution(x[1200:1210])
    snapshot_again = left.predict_distribution(x[1200:1210])
    assert left.states == snapshot
    np.testing.assert_array_equal(right.probabilities, snapshot_again.probabilities)
    changed = y.copy()
    changed[1200:] *= -3
    batch = model().filter().predict_then_observe(x, changed)
    np.testing.assert_allclose(right.mean[0], batch.mean[1200], atol=1e-10)
    np.testing.assert_allclose(right.std[0], batch.std[1200], atol=1e-10)
    pred = left.predict_then_observe(x[1200:1201], y[1200:1201])
    np.testing.assert_allclose(
        pred.probabilities[0], right.probabilities[0], atol=1e-10
    )
    np.testing.assert_allclose(pred.mean[0], right.mean[0], atol=1e-10)


def test_markov_gate_returns_inactive_mass_to_base():
    law = _Law(192, 3.0, gate=(1, 0.0, True))
    tracker = _Tracker((law,), np.array([[0.9, 0.1], [0.2, 0.8]]), np.array([0.0, 1.0]))
    x = np.zeros((2, 4))
    x[1, 1] = 1
    d = tracker.predict(x, model().predict_distribution(x))
    np.testing.assert_allclose(d.probabilities, [[1, 0], [0.34, 0.66]])
    np.testing.assert_allclose(d.variance, [0.25, 0.25 * 0.34 + 9 * 0.66])


def test_checkpoint_validation_and_v3_restart(tmp_path):
    x, y = sequence()
    stream = model().filter()
    stream.observe(x[:1200], y[:1200])
    path = tmp_path / "checkpoint.json"
    stream.save_model(path)
    raw = path.read_text()
    for key, value in [
        ("transition", [[1.0]]),
        ("previous", [-1, 2]),
        ("laws", []),
        ("rows", [[np.nan]]),
    ]:
        obj = json.loads(raw)
        obj["tracker"][key] = value
        path.write_text(json.dumps(obj))
        with pytest.raises(ValueError, match="online"):
            AdaptiveRegimeFilter.load_model(path)
    for key, value in [
        ("created_at", 1),
        ("scale", 0),
        ("gate", [100, 0, True]),
        ("beta", [1.0]),
    ]:
        obj = json.loads(raw)
        obj["tracker"]["laws"][0][key] = value
        path.write_text(json.dumps(obj))
        with pytest.raises(ValueError, match="online"):
            AdaptiveRegimeFilter.load_model(path)
    obj = json.loads(raw)
    obj["format"] = "adaptive-regime-filter-v3"
    del obj["tracker"]
    path.write_text(json.dumps(obj))
    legacy = AdaptiveRegimeFilter.load_model(path)
    assert legacy.states == ()
    assert legacy.experts == stream.experts
    assert legacy.discoveries == stream.discoveries


def test_wide_regression_keeps_original_feature_indices():
    rng = np.random.default_rng(309)
    x = rng.normal(size=(128, 300))
    y = 3 + 2 * x[:, 276] - 4 * x[:, 82]
    beta = _regress(x, y, np.ones(len(x)))
    assert np.count_nonzero(beta) <= 17
    np.testing.assert_allclose(beta[0] + x @ beta[1:], y, atol=0.08)
