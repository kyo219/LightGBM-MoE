"""Discover regimes without observing their labels or specifying their number."""

import inspect

import lightgbm_moe as lgb
import numpy as np
import pytest
from lightgbm_moe._regime_growth import (
    _linear_ar,
    _Search,
    _shrink_weights,
    _split_weights,
)


def _fit(x, y):
    return lgb.fit_adaptive_regimes(
        x[:3000],
        y[:3000],
        validation=(x[3000:4000], y[3000:4000]),
        calibration=(x[4000:5600], y[4000:5600]),
    )


def test_split_merge_delete():
    r = np.array([[0.8, 0.2], [0, 1.0], [1.0, 0]])
    split = _split_weights(r, 0, np.array([True, True, False]))
    np.testing.assert_allclose(split.sum(1), 1)
    np.testing.assert_allclose(split[:, 1], r[:, 1])
    np.testing.assert_allclose(_shrink_weights(split, 2, 0), r)
    np.testing.assert_allclose(_shrink_weights(split, 0, 2), r[:, ::-1])
    deleted = _shrink_weights(split, 1, None)
    np.testing.assert_allclose(deleted.sum(1), 1)
    np.testing.assert_allclose(deleted[1], [0.5, 0.5])
    np.testing.assert_allclose(deleted[0], [0.015, 0.985])


@pytest.mark.parametrize("visible", [True, False])
def test_multiple_regressions_without_labels(visible, tmp_path):
    rng = np.random.default_rng(321)
    x = rng.normal(size=(6400, 4))
    if visible:
        state = np.digitize(x[:, 3], [-0.45, 0.51])
        slopes = np.array([-2.0, 0, 3.0])
    else:
        state = np.cumsum((rng.random(len(x)) < 0.03) * rng.integers(1, 4, len(x))) % 4
        slopes = np.array([-4.0, -1, 1, 4.0])
    scales = np.linspace(0.2, 0.7, len(slopes))
    y = slopes[state] * x[:, 0] + x[:, 1] + rng.normal(size=len(x)) * scales[state]
    model = _fit(x, y)
    test, target = x[5600:], y[5600:]
    mode = "static" if visible else "ordered"
    assert model.selection[mode + "_count"] == len(slopes)
    assert model.selection[mode] == ("intervals" if visible else "markov")
    steps = [
        s for s in model.history if s["mode"] == ("input" if visible else "markov")
    ]
    assert {s["action"] for s in steps} >= {"split", "merge", "delete"}
    assert steps[0]["count"] == 1
    path = tmp_path / "regimes.json"
    model.save_model(path)
    restored = lgb.AdaptiveRegimeRegressor.load_model(path)
    assert restored.history == model.history
    d = restored.filter().predict_then_observe(test, target)
    expected = test[:, [0]] * slopes + test[:, [1]]
    np.testing.assert_allclose(d.scales, scales, atol=0.09)
    assert np.mean((d.component_means - expected) ** 2) < 0.02
    assert np.mean(d.probabilities.argmax(1) == state[5600:]) > 0.87
    if not visible:
        assert np.mean((d.mean - target) ** 2) < 0.35 * np.mean(
            (model.predict(test) - target) ** 2
        )
    altered = target.copy()
    altered[200:] *= -3
    other = model.filter().predict_then_observe(test, altered)
    np.testing.assert_allclose(d.mean[:201], other.mean[:201])


def test_one_regression_does_not_need_to_split():
    rng = np.random.default_rng(14)
    x = rng.normal(size=(6200, 3))
    y = 0.5 + x[:, 1] + rng.normal(size=len(x))
    model = _fit(x, y)
    assert model.selection["static_count"] == model.selection["ordered_count"] == 1
    assert np.std(model.predict(x[5600:]) - x[5600:, 1]) < 0.12


def test_linear_autoregression_tracks_only_past_labels():
    rng = np.random.default_rng(395)
    x = rng.normal(size=(2200, 2))
    e = rng.normal(size=len(x))
    for i in range(1, len(x)):
        e[i] += 0.8 * e[i - 1]
    y = 20 + x[:, 0] + e
    branch = _linear_ar(_Search(x[:1600], y[:1600], x[1600:2000], y[1600:2000]))
    assert branch.lag == pytest.approx(0.8, abs=0.06)
    prediction, _ = branch.distribution(x[2000:], y[2000:])
    np.testing.assert_allclose(
        prediction.mean[1:], 20 + x[2001:, 0] + 0.8 * e[2000:-1], atol=0.25
    )


def test_disjoint_validation_and_small_data_fallback():
    assert list(inspect.signature(lgb.fit_adaptive_regimes).parameters) == [
        "x",
        "y",
        "validation",
        "calibration",
    ]
    x = np.arange(128.0)[:, None]
    y = np.full(128, 3.25)
    kwargs = {"validation": (x[64:96], y[64:96]), "calibration": (x[96:], y[96:])}
    with pytest.raises(ValueError, match="disjoint"):
        lgb.fit_adaptive_regimes(x[:65], y[:65], **kwargs)
    with pytest.raises(ValueError, match="8 validation"):
        lgb.fit_adaptive_regimes(
            x[:64],
            y[:64],
            validation=(x[64:71], y[64:71]),
            calibration=kwargs["calibration"],
        )
    model = lgb.fit_adaptive_regimes(x[:64], y[:64], **kwargs)
    assert model.history == []
    np.testing.assert_allclose(model.predict(x), y)
    with pytest.raises(ValueError):
        model.predict(np.full((2, 1), np.nan))
