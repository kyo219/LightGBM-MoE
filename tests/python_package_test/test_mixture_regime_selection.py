"""End-to-end checks for the dynamic regression and blocked stacking paths."""

import json

import lightgbm_moe as lgb
import numpy as np
from lightgbm_moe._regime_growth import _fit_guarded, _transition
from lightgbm_moe._regime_selection import _stack


def test_switching_autoregression_recovers_signed_feedback(tmp_path):
    rng = np.random.default_rng(13)
    x = rng.normal(size=(9000, 5))
    jumps = rng.integers(1, 4, size=len(x)) * (rng.random(len(x)) < 0.04)
    jumps[0] = rng.integers(4)
    state = np.cumsum(jumps) % 4
    slopes = np.array([-4, -1.3, 1.3, 4])
    lag = np.array([0.85, -0.42, 0.30, -0.70])
    scales = np.linspace(0.3, 0.9, 4)
    y = x[:, 1] * slopes[state] + x[:, 2] + scales[state] * rng.normal(size=len(x))
    for i in range(1, len(x)):
        y[i] += lag[state[i]] * y[i - 1]
    model, control, _ = _fit_guarded(
        x[:4000],
        y[:4000],
        validation=(x[4000:5000], y[4000:5000]),
        calibration=(x[5000:7000], y[5000:7000]),
        audit=True,
    )
    assert model.selection["ordered_source"] == "arx_markov"
    assert model.selection["ordered_count"] == 4
    assert any(s["mode"] == "arx_markov" and s["accepted"] for s in model.history)
    test, target = x[7000:], y[7000:]
    dist = model.filter().predict_then_observe(test, target)
    np.testing.assert_allclose(dist.scales, scales, atol=0.08)
    expected = test[1:, [1]] * slopes + test[1:, [2]] + target[:-1, None] * lag
    assert np.mean((dist.component_means[1:] - expected) ** 2) < 0.03
    other = control.filter().predict_then_observe(test, target)
    assert np.mean((dist.mean - target) ** 2) < 0.55 * np.mean(
        (other.mean - target) ** 2
    )
    stream = model.filter()
    stream.observe(test[:117], target[:117])
    path = tmp_path / "checkpoint.json"
    stream.save_model(path)
    record = json.loads(path.read_text())
    assert record["format"] == "adaptive-regime-filter-v4"
    restored = lgb.AdaptiveRegimeFilter.load_model(path)
    np.testing.assert_allclose(restored.predict(test[117:118]), dist.mean[117:118])
    altered = target[117:].copy()
    altered[24:] *= -4
    forecast = restored.predict_then_observe(test[117:], altered)
    np.testing.assert_allclose(forecast.mean[:25], dist.mean[117:142])


def test_transition_pooling_depends_on_evidence():
    counts = np.array([[920, 21, 23], [20, 910, 22], [22, 20, 920]], dtype=float)
    tied, flag = _transition(counts)
    assert flag
    np.testing.assert_allclose(tied.sum(1), 1)
    np.testing.assert_allclose(tied, tied.T)
    changing, flag = _transition(
        np.array([[900, 70, 0], [2, 50, 360], [320, 0, 10]], dtype=float)
    )
    assert not flag
    assert changing[1, 2] > changing[1, 1]
    assert (changing > 0).all()
    np.testing.assert_allclose(changing.sum(1), 1)


def test_simplex_fit_does_not_depend_on_column_order():
    rng = np.random.default_rng(345)
    errors = rng.normal(size=(320, 4))
    density = -0.5 * errors**2
    groups = np.array_split(np.arange(320), 8)
    prior = np.array([0.5, 0, 0.5, 0])
    actual = _stack(errors, density, groups, prior)
    np.testing.assert_allclose(actual.sum(), 1)
    assert (actual >= 0).all()
    order = [2, 0, 3, 1]
    changed = _stack(errors[:, order], density[:, order], groups, prior[order])
    np.testing.assert_allclose(actual[order], changed, atol=1e-8)
    assert np.mean((errors @ actual) ** 2) < np.mean(errors**2, axis=0).min()
