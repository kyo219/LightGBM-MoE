"""Conditional expert refitting, historical EM reference and feedback robustness."""

from dataclasses import replace

import lightgbm_moe as lgb
import numpy as np
import pytest
from lightgbm_moe._regime_model import (
    AdaptiveRegimeRegressor,
    _Branch,
    _Intervals,
    _Mixture,
    _Portfolio,
)
from lightgbm_moe._regime_refit import _cuts, _lag_tree, _native, _smooth, _tree, finish
from lightgbm_moe._regime_selection import _loss_floor, _shrink_static
from lightgbm_moe._regime_weights import update_weights


def test_persistent_series_keeps_native_em_out_of_the_ordered_search():
    rng = np.random.default_rng(41)
    x = rng.normal(size=(1800, 3))
    x[:, 0] = np.sin(np.arange(len(x)) / 12)
    y = 3 * x[:, 0] + 0.15 * rng.normal(size=len(x))
    model = lgb.fit_adaptive_regimes(
        x[:900],
        y[:900],
        validation=(x[900:1100], y[900:1100]),
        calibration=(x[1100:1600], y[1100:1600]),
    )
    # Check all candidates before pruning, including those with zero weight.
    sources = {
        mode: {
            event["source"]
            for event in model.history
            if event["action"] == "select" and event["mode"] == mode
        }
        for mode in ("static", "ordered")
    }
    assert {"recent", "robust"} <= sources["static"] & sources["ordered"]
    assert "native" in sources["static"] - sources["ordered"]
    assert "lag_tree" in sources["ordered"] - sources["static"]
    test, target = x[1600:], y[1600:]
    stream = model.filter()
    batch = stream.predict_then_observe(test, target)
    stream = model.filter()
    for i in range(5):
        np.testing.assert_allclose(
            stream.predict(test[i : i + 1]), batch.mean[i : i + 1]
        )
        stream.observe(test[i : i + 1], target[i : i + 1])


def test_conditional_refit_retains_experts_and_updates_cut(tmp_path):
    rng = np.random.default_rng(145)
    x = rng.normal(size=(3000, 3))
    y = np.where(x[:, 0] < 0.3, -3 * x[:, 1], 3 * x[:, 1] + np.sin(x[:, 2] * 3))
    y += rng.normal(scale=0.15, size=len(x))
    forest = _tree("recent", x[:500], np.zeros(500), 1).model.forests[0]
    # Column 1 covers the lower interval. Columns follow increasing noise.
    mixture = _Mixture(
        np.zeros(3),
        np.ones(3),
        np.array([[0, 0], [0, 0], [3, -3], [0, 0]], dtype=float),
        (forest, None),
        np.array([0.3, 0.5]),
        np.full(2, 0.5),
        intervals=_Intervals(0, np.array([0.1]), np.array([1, 0])),
    )
    old = mixture.distribution(x[2500:])[0]
    new = _smooth(mixture, x[:2500], y[:2500])
    assert abs(new.intervals.cuts[0] - 0.3) < 0.025
    assert _cuts(mixture, np.zeros_like(x), y) is mixture.intervals
    branch = _Branch("smooth", new)
    model = AdaptiveRegimeRegressor(branch, branch, [])
    pred = model.predict(x[2500:])
    assert np.mean((pred - y[2500:]) ** 2) < 0.25 * np.mean((old.mean - y[2500:]) ** 2)
    path = tmp_path / "smooth.json"
    model.save_model(path)
    np.testing.assert_allclose(
        lgb.AdaptiveRegimeRegressor.load_model(path).predict(x[2500:]), pred
    )


def test_native_scalar_mean_and_lagged_tree_resume(tmp_path):
    rng = np.random.default_rng(90)
    x = rng.normal(size=(1400, 3))
    y = 4 + np.sign(x[:, 0]) + x[:, 2] + 0.2 * rng.normal(size=len(x))
    for t in range(1, len(y)):
        y[t] += 0.6 * (y[t - 1] - 4)
    args = x[:900], y[:900], x[900:1200], y[900:1200]
    native = _native(*args)
    lag = _lag_tree(*args, 1.0)
    assert lag.kind == "ar_tree"
    booster = native.model.forests[0]
    assert booster.is_mixture() and booster.num_model_per_iteration() == 3
    test, target = x[1200:], y[1200:]
    expected = booster.predict(test, num_threads=1) + y[:900].mean()
    np.testing.assert_allclose(native.distribution(test)[0].mean, expected)
    pair = _Portfolio(
        (lag, _tree("robust", x[:900], y[:900], 1.0)),
        np.array([0.35, 0.65]),
        True,
        0.8,
        2.5,
    )
    model = AdaptiveRegimeRegressor(native, pair, [])
    np.testing.assert_allclose(model.predict(test[::-1]), expected[::-1])
    all_rows = model.filter().predict_then_observe(test, target)
    altered = target.copy()
    altered[30:] += 3
    alt = model.filter().predict_then_observe(test, altered)
    np.testing.assert_allclose(alt.mean[:31], all_rows.mean[:31])
    assert not np.allclose(alt.mean[31:], all_rows.mean[31:])
    stream = model.filter()
    stream.observe(test[:30], target[:30])
    path = tmp_path / "live.json"
    stream.save_model(path)
    restored = lgb.AdaptiveRegimeFilter.load_model(path)
    np.testing.assert_allclose(restored._model.predict(test), expected)
    assert restored._model._ordered.loss_floor == 2.5
    np.testing.assert_allclose(restored.predict(test[30:31]), all_rows.mean[30:31])
    rest = restored.predict_then_observe(test[30:], target[30:])
    np.testing.assert_allclose(rest.probabilities, all_rows.probabilities[30:])
    np.testing.assert_allclose(rest.component_means, all_rows.component_means[30:])
    record = pair._record()
    del record["loss_floor"]
    assert _Portfolio._restore(record).loss_floor == 0
    with pytest.raises(ValueError, match="portfolio"):
        replace(pair, loss_floor=np.nan)


def test_scale_refit_uses_predictions_from_before_confirmation():
    rng = np.random.default_rng(5)
    x = rng.normal(size=(1000, 3))
    y = x[:, 0] * 3 + rng.normal(size=len(x))
    branch = _tree("recent", x[:600], y[:600], 0.25)
    original = AdaptiveRegimeRegressor(branch, branch, [])
    y[-200:] += 15
    held_out = np.mean((y[-200:] - original.predict(x[-200:])) ** 2)
    updated = finish(original, x, y, 400, 200)
    assert updated._static is updated._ordered
    assert updated._static.model.scales[0] ** 2 == pytest.approx(
        (0.25**2 + held_out) / 2
    )
    assert original._static.model.scales[0] == 0.25


def test_concentrated_errors_limit_weight_movement_without_changing_first_prediction():
    errors = np.r_[np.zeros(199), 10]
    floor = _loss_floor(errors, np.sqrt(np.mean(errors**2)))
    assert floor == pytest.approx(np.sqrt(200 / 3 - 1))
    assert _loss_floor(np.ones(200), 1) == 0
    initial = np.array([0.5, 0.5])
    means = np.tile([0.0, 0.1], (400, 1))
    y = np.zeros(len(means))
    old, _ = update_weights(initial, 1, means, y)
    new, _ = update_weights(initial, 1, means, y, loss_floor=floor)
    np.testing.assert_array_equal(new[0], initial)
    assert new[-1, 0] < old[-1, 0] - 0.25


def test_static_reference_requires_stable_improvement():
    w = np.array([1.0, 0, 0])
    reference = np.array([0.0, 0.5, 0.5])
    blocks = np.array_split(np.arange(80), 4)
    errors = np.tile([0.4, 1.0, 1.0], (80, 1))
    np.testing.assert_allclose(_shrink_static(w, errors, blocks, reference), w)
    errors[20:40, 0] = 1.7
    combination = _shrink_static(w, errors, blocks, reference)
    assert 0 < combination[0] < 0.2
    assert combination.sum() == pytest.approx(1)
    errors[:, 0] = 2
    np.testing.assert_allclose(_shrink_static(w, errors, blocks, reference), reference)
