"""Residual scales must change independently of the mean and never use future outcomes."""

import json

import lightgbm_moe as lgb
import numpy as np
import pytest
from lightgbm_moe._additive import _Additive, _fit_additive
from lightgbm_moe._regime_model import _Branch
from lightgbm_moe._switching import _TwoState
from scipy.special import ndtr


def _model(base, x, y):
    candidate = _TwoState(base, x, y)
    return lgb.MoERegressor(
        _Branch("shared", candidate), _Branch("shared", candidate, ordered=True), []
    )


def _constant(width=4):
    return _Additive(
        np.zeros(width), np.ones(width), np.zeros((1, width + 1)), [], {}, [], {}
    )


def _hidden():
    rng = np.random.default_rng(143)
    x = rng.normal(size=(3500, 4))
    high = np.cumsum(rng.random(len(x)) < 0.03) % 2
    return x, rng.normal(size=len(x)) * np.where(high, 6.0, 0.5)


def test_gaussian_mixture_density_and_exact_interval():
    mean = np.array([100.0, 100.0])
    weights = np.array([[0.999, 0.001], [0.6, 0.4]])
    scales = np.array([1.0, 50.0])
    d = lgb.PredictiveDistribution(mean, weights, scales)
    np.testing.assert_allclose(d.variance, weights @ scales**2)
    np.testing.assert_allclose(d.std**2, d.variance)
    y = np.array([102.0, 95.0])
    z = (y - mean)[:, None] / scales
    pdf = (weights * np.exp(-0.5 * z**2) / (np.sqrt(2 * np.pi) * scales)).sum(axis=1)
    np.testing.assert_allclose(np.exp(d.logpdf(y)), pdf)
    np.testing.assert_allclose(d.cdf(y), (weights * ndtr(z)).sum(axis=1))
    assert np.isfinite(d.logpdf(np.full(2, 1e5))).all()
    for coverage in (0.5, 0.9, 0.99):
        lo, hi = d.interval(coverage)
        np.testing.assert_allclose(d.cdf(lo), (1 - coverage) / 2, atol=1e-10)
        np.testing.assert_allclose(d.cdf(hi), (1 + coverage) / 2, atol=1e-10)
    assert not np.allclose(hi, d.mean + 2.575829 * d.std)
    for invalid in (-1, 0, 1, np.nan):
        with pytest.raises(ValueError, match="coverage"):
            d.interval(invalid)


@pytest.mark.parametrize("kind", ["split", "tree"])
def test_equal_means_reveal_scale_regimes_and_roundtrip(tmp_path, kind):
    rng = np.random.default_rng(171)
    x = rng.normal(size=(5000, 4))
    high = x[:, 0] > 0
    if kind == "tree":
        high &= x[:, 1] > 0
    y = rng.normal(size=len(x)) * np.where(high, 50, 1)
    model = _model(_constant(), x[:3500], y[:3500])
    assert model.selection["static"] == kind
    test = x[3500:]
    d = model.predict_distribution(test)
    np.testing.assert_allclose(d.mean, 0)
    np.testing.assert_allclose(d.probabilities.sum(1), 1)
    np.testing.assert_allclose(d.scales, [1, 50], rtol=0.2)
    assert np.mean(d.probabilities.argmax(1) == high[3500:]) > 0.95
    assert np.median(d.std[high[3500:]]) > 8 * np.median(d.std[~high[3500:]])
    np.testing.assert_allclose(model.predict_distribution(test[::-1]).std[::-1], d.std)
    path = tmp_path / "model.json"
    model.save_model(path)
    copy = lgb.MoERegressor.load_model(path)
    assert copy.selection == model.selection
    np.testing.assert_allclose(
        copy.predict_distribution(test).logpdf(y[3500:]), d.logpdf(y[3500:])
    )
    assert copy.predict_distribution(test[:0]).probabilities.shape == (0, 2)
    with pytest.raises(ValueError, match="format"):
        _Additive._restore(json.loads(path.read_text()))


def test_filter_matches_manual_bayes_update_and_is_causal(tmp_path):
    x, y = _hidden()
    model = _model(_constant(), x[:3000], y[:3000])
    rho = model._ordered.law.persistence
    assert model.selection["ordered"] == "mixture" and 0.7 < rho < 1
    x, y = x[3000:], y[3000:]
    stream = model.filter()
    d = stream.predict_then_observe(x, y)
    prior = d.probabilities[0, 1]
    p = prior
    for i, target in enumerate(y[:60]):
        assert d.probabilities[i, 1] == pytest.approx(p)
        likelihood = np.exp(-0.5 * (target / d.scales) ** 2) / d.scales
        q = p * likelihood[1] / ((1 - p) * likelihood[0] + p * likelihood[1])
        p = (1 - rho) * prior + rho * q

    replay = model.filter()
    replay.observe(x[:60], y[:60])
    forecast = replay.predict_distribution(x[60:65])
    np.testing.assert_allclose(
        forecast.probabilities[:, 1], prior + rho ** np.arange(5) * (p - prior)
    )
    path = tmp_path / "filter.json"
    replay.save_model(path)
    resumed = lgb.MoEFilter.load_model(path)
    np.testing.assert_allclose(
        resumed.predict_then_observe(x[60:], y[60:]).std, d.std[60:]
    )
    np.testing.assert_allclose(replay.predict_distribution(x[60:65]).std, forecast.std)
    changed = y.copy()
    changed[83:] = 100
    alt = model.filter().predict_then_observe(x, changed)
    np.testing.assert_allclose(alt.std[:84], d.std[:84])
    assert not np.allclose(alt.std[84:], d.std[84:])
    obj = json.loads(path.read_text())
    obj["previous"] = 1.1
    path.write_text(json.dumps(obj))
    with pytest.raises(ValueError, match="probability"):
        lgb.MoEFilter.load_model(path)


def test_fallback_validation_and_atomic_feedback(tmp_path):
    x, y = _hidden()
    base = _constant()
    for size in (4, 191, 1000):
        model = _model(base, x[:size], np.zeros(size))
        d = model.predict_distribution(x[:8])
        assert model.selection["static"] == "normal"
        np.testing.assert_array_equal(d.probabilities, np.ones((8, 1)))
        assert (d.std > 0).all() and np.isfinite(d.logpdf(np.zeros(8))).all()
    assert _model(base, x[:100], y[:100]).selection["static"] == "normal"
    with pytest.raises(ValueError, match="finite"):
        _model(base, x, y[:, None])
    with pytest.raises(ValueError, match="finite"):
        _model(base, x[:, :-1], y)
    model = _model(base, x, y)
    stream = model.filter()
    stream.observe(x[:10], y[:10])
    expected = stream.predict_distribution(x[:2]).std
    for invalid in ([1], [1, np.inf], [1, np.nan], [[0], [0]]):
        with pytest.raises(ValueError, match="finite"):
            stream.observe(x[:2], invalid)
        np.testing.assert_array_equal(stream.predict_distribution(x[:2]).std, expected)
    assert stream.predict_then_observe(x[:0], []).mean.size == 0
    np.testing.assert_array_equal(stream.predict_distribution(x[:2]).std, expected)
    path = tmp_path / "bad.json"
    model.save_model(path)
    obj = json.loads(path.read_text())
    obj["static"]["model"]["static"]["scales"] = [1.0, -1.0]
    path.write_text(json.dumps(obj))
    with pytest.raises(ValueError, match="scales"):
        lgb.MoERegressor.load_model(path)


def test_real_experts_preserve_point_forecasts(tmp_path):
    rng = np.random.default_rng(235)
    x = rng.normal(size=(6400, 4))
    y = 3 * np.sign(x[:, 0]) * x[:, 1] + rng.normal(size=len(x)) * np.where(
        x[:, 2] > 0, 1.2, 0.2
    )
    base = _fit_additive(
        x[:2200],
        y[:2200],
        validation=(x[2200:2800], y[2200:2800]),
        calibration=(x[2800:3400], y[2800:3400]),
    )
    assert base.gates
    test = x[5400:]
    expected = base.predict(test)
    path = tmp_path / "base.json"
    path.write_text(json.dumps(base._record(), allow_nan=False))
    before = path.read_bytes()
    model = _model(base, x[3400:5400], y[3400:5400])
    d = model.predict_distribution(test)
    assert np.mean(d.std[test[:, 2] > 0]) > 2 * np.mean(d.std[test[:, 2] <= 0])
    np.testing.assert_array_equal(model.predict(test), expected)
    np.testing.assert_array_equal(d.mean, expected)
    np.testing.assert_array_equal(
        model.filter().predict_then_observe(test, y[5400:]).mean, expected
    )
    path.write_text(json.dumps(base._record(), allow_nan=False))
    assert path.read_bytes() == before


def test_invalid_mixture_shapes_and_order():
    for weights, scales in (
        ([[0.2, 0.3]], [1, 2]),
        ([[0.5, 0.5]], [2, 1]),
        ([[1]], [0]),
        ([[1]], [1, 2]),
    ):
        with pytest.raises(ValueError, match="mixture"):
            lgb.PredictiveDistribution([20], weights, scales)
    lo, hi = lgb.PredictiveDistribution([0], [[1]], [1]).interval()
    np.testing.assert_allclose([lo[0], hi[0]], [-1.64485362695, 1.64485362695])
