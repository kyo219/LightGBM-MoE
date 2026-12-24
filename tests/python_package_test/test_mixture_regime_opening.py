"""Tests for the first forecast, handoff, and noisy-series calibration."""

import json

import lightgbm_moe as lgb
import numpy as np
import pytest
from lightgbm_moe._regime_calibration import _Scale, _State
from lightgbm_moe._regime_compact import _estimate, _solve, _structure
from lightgbm_moe._regime_model import AdaptiveRegimeRegressor, _Branch, _Mixture
from lightgbm_moe._switching import PredictiveDistribution


def mixture(slopes, scales, transition=None):
    beta = np.array(slopes, dtype=float).T
    k = beta.shape[1]
    return _Mixture(
        np.zeros(beta.shape[0] - 1),
        np.ones(beta.shape[0] - 1),
        beta,
        (None,) * k,
        np.array(scales),
        np.ones(k) / k,
        transition,
    )


def test_fit_common_and_distinct_coefficients_together():
    rng = np.random.default_rng(144)
    z = np.column_stack([np.ones(4500), rng.normal(size=(4500, 3))])
    state = rng.integers(2, size=len(z))
    sd = np.array([0.35, 1.25])
    y = (
        0.7
        + 1.8 * z[:, 1]
        + np.where(state, -2, 2) * z[:, 2]
        + sd[state] * rng.normal(size=len(z))
    )
    weights = np.eye(2)[state]
    pattern = _structure(z, y, weights, sd)
    np.testing.assert_array_equal(pattern, [1, 1, 2, 0])
    beta = _solve(z, y, weights, sd, pattern)
    np.testing.assert_allclose(
        beta, [[0.7, 0.7], [1.8, 1.8], [2, -2], [0, 0]], atol=0.08
    )
    np.testing.assert_array_equal(beta[:2, 0], beta[:2, 1])
    # Collinear columns cannot provide independent Wald tests.
    z[:, 3] = z[:, 1]
    assert _structure(z, y, weights, sd) is None


def test_shared_mean_preserves_switching_noise():
    rng = np.random.default_rng(415)
    x = rng.normal(size=(4000, 2))
    state = (np.arange(len(x)) // 65) % 2
    y = x[:, 0] * 1.6 + np.where(state, 1.4, 0.25) * rng.normal(size=len(x))
    m = mixture(
        [[0, 1.5, 0], [0, 1.7, 0]], [0.3, 1.2], np.array([[0.95, 0.05], [0.05, 0.95]])
    )
    result, _ = _estimate(m, x, y, 3000)
    np.testing.assert_array_equal(result.beta[:, 0], result.beta[:, 1])
    np.testing.assert_allclose(result.scales, [0.25, 1.4], atol=0.07)
    assert np.min(np.diag(result.transition)) > 0.95


def manual(opening):
    branch = _Branch("single", mixture([[0, 0.95, 0]], [0.7]))
    m = AdaptiveRegimeRegressor(branch, branch, [])
    if opening:
        m._opening = _Branch(
            "compact",
            mixture(
                [[0, 1, 0], [0, 1, 0]],
                [0.4, 0.95],
                np.array([[0.94, 0.06], [0.05, 0.95]]),
            ),
        )
    else:
        m._calibration = _Scale(0.1, 1.4, 0.7)
    return m


@pytest.mark.parametrize("opening", [True, False])
def test_opening_is_causal_and_resumes_across_state_changes(tmp_path, opening):
    rng = np.random.default_rng(521)
    x = rng.normal(size=(1350, 2))
    y = x[:, 0] + 0.5 * rng.normal(size=len(x))
    y[416:] = 8 * x[416:, 1] - 2
    m = manual(opening)
    path = tmp_path / "stream.json"
    m.save_model(path)
    copy = AdaptiveRegimeRegressor.load_model(path)
    assert copy.selection == m.selection
    full = m.filter()
    d = full.predict_then_observe(x, y)
    if opening:
        assert full._opening is None
        assert full.weights[0] == 0
        assert m.filter().weights[0] == 1
        assert len(d.scales) > 2
    stream = copy.filter()
    start = 0
    for stop in (1, 191, 192, 405, 417, 422, 671, 911, len(y)):
        block = slice(start, stop)
        before = stream.predict_distribution(x[block])
        q = stream.predict_then_observe(x[block], y[block])
        np.testing.assert_allclose(before.mean[0], q.mean[0], atol=1e-11)
        np.testing.assert_allclose(before.std[0], q.std[0], atol=1e-11)
        np.testing.assert_allclose(q.mean, d.mean[block], atol=1e-10)
        np.testing.assert_allclose(q.logpdf(y[block]), d.logpdf(y)[block], atol=1e-9)
        np.testing.assert_allclose(q.cdf(y[block]), d.cdf(y)[block], atol=1e-10)
        stream.save_model(path)
        assert json.loads(path.read_text())["format"] == "adaptive-regime-filter-v7"
        stream = lgb.AdaptiveRegimeFilter.load_model(path)
        start = stop
    assert stream.states == full.states
    assert stream.experts == full.experts
    assert stream.state_updates == full.state_updates
    # Later outcomes cannot affect the prefix, including the next forecast.
    changed = y.copy()
    changed[412:] = 0
    np.testing.assert_allclose(
        m.filter().predict_then_observe(x, changed).mean[:413], d.mean[:413], atol=1e-12
    )


@pytest.mark.parametrize("opening", [True, False])
def test_invalid_opening_files(tmp_path, opening):
    stream = manual(opening).filter()
    file = tmp_path / "model.json"
    stream.observe(np.zeros((11, 2)), np.ones(11))
    stream.save_model(file)
    original = file.read_text()
    for bad in ("model", "state", "version"):
        obj = json.loads(original)
        if bad == "version":
            obj["format"] = "adaptive-regime-filter-v6"
        elif bad == "model":
            obj["model"]["format"] = "adaptive-regimes-v2"
        elif opening:
            obj["opening"][1] = -1
        else:
            obj["calibration"][0][0][0] += 1
        file.write_text(json.dumps(obj))
        with pytest.raises(ValueError):
            lgb.AdaptiveRegimeFilter.load_model(file)


def test_log_density_keeps_a_component_with_subnormal_weight():
    q = PredictiveDistribution(
        np.array([0.0]), np.array([[1.0, 1e-318]]), np.ones(2), np.array([[0.0, 0.1]])
    )
    with np.errstate(over="raise"):
        np.testing.assert_allclose(q.logpdf([0.1]), [-0.005 - 0.5 * np.log(2 * np.pi)])


def test_calibration_density_uses_past_odds_only():
    rng = np.random.default_rng(12)
    x = rng.normal(size=256)
    y = 1.2 * x + 0.5 + rng.normal(size=len(x))
    d = PredictiveDistribution(x, np.ones((len(x), 1)), np.ones(1))
    q, state = _State.start().forecast(_Scale(0.0, 1.0, 1.0), d, x, y)
    assert q.mean[0] == x[0]
    # Equal prior over two full prequential paths.
    np.testing.assert_allclose(
        q.logpdf(y).sum(),
        d.logpdf(y).sum() + np.logaddexp(0, state.odds) - np.log(2),
        atol=1e-10,
    )
    assert _Scale.estimate(d, x) is None
    y[100] = 100
    assert _Scale.estimate(d, y) is not None


def test_rare_but_predicted_shocks_need_no_correction():
    rng = np.random.default_rng(427)
    shock = np.arange(2000) % 20 == 0
    y = rng.normal(size=len(shock)) * np.where(shock, 15.0, 1.0)
    p = np.column_stack((~shock, shock)).astype(float)
    d = PredictiveDistribution(np.zeros(len(y)), p, np.array([1.0, 15.0]))
    assert np.mean((y / np.std(y)) ** 4) > 9
    assert _Scale.estimate(d, y) is None
    uncalibrated = PredictiveDistribution(np.zeros(len(y)), p, np.array([1.0, 1.0]))
    assert _Scale.estimate(uncalibrated, y) is not None


def test_fit_selects_a_compact_opening_without_changing_static_prediction(tmp_path):
    rng = np.random.default_rng(121700)
    x = rng.normal(size=(7600, 10))
    y = 0.4 + 1.5 * x[:, 0] - 0.8 * x[:, 1] + 0.65 * rng.normal(size=len(x))
    m = lgb.fit_adaptive_regimes(
        x[:3000],
        y[:3000],
        validation=(x[3000:3800], y[3000:3800]),
        calibration=(x[3800:5400], y[3800:5400]),
    )
    assert m.selection["ordered_source"] == "compact"
    assert m.history[-1]["coefficients"] == [1, 1, 1] + [0] * 8
    file = tmp_path / "fit.json"
    m.save_model(file)
    restored = lgb.AdaptiveRegimeRegressor.load_model(file)
    np.testing.assert_allclose(
        restored.predict(x[-50:]), m._static.distribution(x[-50:])[0].mean
    )
    np.testing.assert_allclose(
        restored.filter().predict(x[-50:]), m.filter().predict(x[-50:])
    )
