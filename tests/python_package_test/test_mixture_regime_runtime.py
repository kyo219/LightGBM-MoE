"""Hand-built adaptive regimes isolate forecasting and checkpoint behavior from search."""

import json
from dataclasses import replace

import numpy as np
import pytest
from lightgbm_moe._regime_model import (
    AdaptiveRegimeFilter,
    AdaptiveRegimeRegressor,
    _Branch,
    _Mixture,
)
from lightgbm_moe._switching import _gate, _Law
from lightgbm_moe.local_growth import trees
from lightgbm_moe.residual import ExpertRegressor


def _mixture():
    return _Mixture(
        np.array([1.0]),
        np.array([2.0]),
        np.array([[-2.0, 0.0, 3.0], [1.0, 0.0, -2.0]]),
        (None,) * 3,
        np.array([0.4, 1.0, 2.0]),
        np.array([0.3, 0.2, 0.5]),
    )


def _model():
    static = _mixture()
    transition = np.array([[0.8, 0.1, 0.1], [0.1, 0.7, 0.2], [0.3, 0.1, 0.6]])
    chain = replace(static, transition=transition)
    return AdaptiveRegimeRegressor(
        _Branch("iid", static), _Branch("chain", chain), [{"count": 3}]
    )


def test_observe_after_prediction_and_resume(tmp_path):
    model = _model()
    x = np.arange(9.0)[:, None]
    y = np.array([2.0, 0.0, 1.0, 0.25, -0.8, 0.4, -1.0, 0.0, 1.1])
    means = np.column_stack([(x[:, 0] - 1) / 2 - 2, np.zeros(len(x)), 4 - x[:, 0]])
    mixture = model._ordered.model
    np.testing.assert_allclose(model.predict(x), means @ mixture.initial)
    dist = model.filter().predict_then_observe(x, y)
    np.testing.assert_allclose(dist.component_means, means)
    p = mixture.initial
    for i, target in enumerate(y):
        np.testing.assert_allclose(dist.probabilities[i], p)
        weights = (
            p * np.exp(-0.5 * ((target - means[i]) / dist.scales) ** 2) / dist.scales
        )
        p = weights @ mixture.transition / weights.sum()

    stream = model.filter()
    stream.observe(x[:4], y[:4])
    expected = stream.predict_distribution(x[4:])
    p = dist.probabilities[4]
    for prob in expected.probabilities:
        np.testing.assert_allclose(prob, p)
        p = p @ mixture.transition
    path = tmp_path / "checkpoint.json"
    stream.save_model(path)
    resumed = AdaptiveRegimeFilter.load_model(path)
    np.testing.assert_array_equal(resumed.predict(x[4:]), expected.mean)
    tail = resumed.predict_then_observe(x[4:], y[4:])
    np.testing.assert_allclose(tail.probabilities, dist.probabilities[4:])
    np.testing.assert_allclose(tail.logpdf(y[4:]), dist.logpdf(y)[4:])
    np.testing.assert_allclose(model.predict(x), means @ mixture.initial)


def test_input_gate_and_forest_roundtrip(tmp_path):
    x = np.linspace(-2, 2, 256)[:, None]
    gate = tuple(_gate(x, (x[:, 0] > cut).astype(float)) for cut in (-1, 0, 1))
    forest = trees(x, x[:, 0] ** 2, 4)
    mixture = replace(_mixture(), forests=(None, forest, None), gate=gate)
    branch = _Branch("input", mixture)
    model = AdaptiveRegimeRegressor(branch, branch, [{"score": 0.5}])
    raw = np.column_stack([tree.predict(x) for tree in gate]).clip(1e-6, 1 - 1e-6)
    dist = model.predict_distribution(x)
    np.testing.assert_allclose(dist.probabilities, raw / raw.sum(axis=1, keepdims=True))
    np.testing.assert_allclose(dist.component_means[:, 1], forest.predict(x))
    path = tmp_path / "model.json"
    model.save_model(path)
    copy = AdaptiveRegimeRegressor.load_model(path)
    assert copy.selection == model.selection
    assert copy.selection["static_count"] == 3
    assert copy.history == model.history
    np.testing.assert_array_equal(copy.predict(x), dist.mean)
    np.testing.assert_allclose(copy.predict(x[::-1]), dist.mean[::-1])
    assert copy.predict_distribution(x[:0]).component_means.shape == (0, 3)


def _switching():
    base = ExpertRegressor(
        np.zeros(1), np.ones(1), np.array([[2.0, 1.0]]), [], {}, [], {}
    )
    return base.fit_switching(np.zeros((4, 1)), np.zeros(4))


def test_residual_lag_uses_unadjusted_errors(tmp_path):
    base = _switching()
    model = AdaptiveRegimeRegressor(
        _Branch("base", base), _Branch("ar", base, -0.5), []
    )
    assert model.selection["ordered_count"] == 1
    x = np.arange(4.0)[:, None]
    np.testing.assert_array_equal(model.predict(x), [1, 3, 5, 7])
    stream = model.filter()
    dist = stream.predict_then_observe(x[:2], [5, -3])
    np.testing.assert_array_equal(dist.mean, [1, 1])
    np.testing.assert_array_equal(stream.predict(x[2:]), [8, 5.5])
    path = tmp_path / "ar.json"
    stream.save_model(path)
    copy = AdaptiveRegimeFilter.load_model(path)
    np.testing.assert_array_equal(
        copy.predict_then_observe(x[2:], [2, 9]).mean, [8, 8.5]
    )


def test_switching_filter_preserves_scalar_posterior(tmp_path):
    base = _switching()
    base._ordered = _Law("mixture", np.array([1.0, 8.0]), 0.25, 0.8)
    model = AdaptiveRegimeRegressor(
        _Branch("base", base), _Branch("sticky", base, ordered=True), []
    )
    stream = model.filter()
    stream.observe([[1]], [100])
    path = tmp_path / "sticky.json"
    stream.save_model(path)
    copy = AdaptiveRegimeFilter.load_model(path)
    assert copy.predict_distribution([[1]]).probabilities[0, 1] == pytest.approx(0.85)
    assert model.predict_distribution([[1]]).probabilities.shape == (1, 1)


def test_invalid_or_empty_feedback_preserves_filter():
    stream = _model().filter()
    stream.observe([[1]], [2])
    x = np.ones((2, 1))
    expected = stream.predict(x)
    for bad_x, y in (
        (x.T, [1]),
        (x * np.nan, [1, 2]),
        (x, [1, np.inf]),
        (x, [1]),
        (x, [[1], [2]]),
    ):
        with pytest.raises(ValueError, match="finite"):
            stream.observe(bad_x, y)
    assert stream.predict_then_observe(x[:0], []).mean.size == 0
    np.testing.assert_array_equal(stream.predict(x), expected)


@pytest.mark.parametrize(
    ("field", "bad"),
    [
        ("previous", [0.2, 0.8]),
        ("previous", [-0.5, 1.0, 0.5]),
        ("transition", [[0.5, 0.5]] * 3),
        ("transition", [[0.5, 0.5, 0.5]] * 3),
        ("initial", [0.2, 0.4, 0.5]),
        ("beta", [[0.0] * 3]),
        ("scales", [1.0, 0.5, 2.0]),
    ],
)
def test_invalid_checkpoint(tmp_path, field, bad):
    path = tmp_path / "bad.json"
    _model().filter().save_model(path)
    obj = json.loads(path.read_text())
    target = obj if field == "previous" else obj["model"]["ordered"]["model"]
    target[field] = bad
    path.write_text(json.dumps(obj))
    with pytest.raises(ValueError, match="Invalid regime"):
        AdaptiveRegimeFilter.load_model(path)
