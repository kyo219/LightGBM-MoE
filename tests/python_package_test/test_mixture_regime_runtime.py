"""Hand-built adaptive regimes isolate forecasting and checkpoint behavior from search."""

import json
from dataclasses import replace
from itertools import product

import numpy as np
import pytest
from lightgbm_moe._regime_model import (
    AdaptiveRegimeFilter,
    AdaptiveRegimeRegressor,
    _Branch,
    _Dynamic,
    _Mixture,
    _Portfolio,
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


def _dynamic():
    model = _Mixture(
        np.array([0.0, 0.0, 1.0]),
        np.array([1.0, 1.0, 2.0]),
        np.array([[1, -1], [1, 1], [-1, -1], [1, -0.5]]),
        (None, None),
        np.array([0.4, 1.5]),
        np.array([0.6, 0.4]),
        np.array([[0.8, 0.2], [0.3, 0.7]]),
    )
    return _Dynamic("dynamic", model, 2.0)


def test_dynamic_multi_step_means_match_path_enumeration(tmp_path):
    branch = _dynamic()
    model = AdaptiveRegimeRegressor(_model()._static, branch, [])
    stream = model.filter()
    x = np.array([[1.0], [3.0], [2.0], [0.0]])
    y = np.array([1.0, 2.5, 3.5, -2.0])
    observed = model.filter().predict_then_observe(x, y)
    changes = np.diff(x[:, 0], prepend=x[0, 0])
    expected = (
        changes[:, None] + [1, -1] + (np.r_[2, y[:-1]] - 3)[:, None] * [0.5, -0.25]
    )
    np.testing.assert_allclose(observed.component_means, expected)
    stream.observe(x[:1], y[:1])
    path = tmp_path / "dynamic.json"
    stream.save_model(path)
    copy = AdaptiveRegimeFilter.load_model(path)
    dist = copy.predict_distribution(x[1:])
    np.testing.assert_array_equal(dist.mean, stream.predict(x[1:]))
    joint = np.zeros_like(dist.probabilities)
    mass = np.zeros_like(joint)
    for states in product(range(2), repeat=3):
        p = observed.probabilities[1, states[0]]
        for i in (1, 2):
            p *= branch.model.transition[states[i - 1], states[i]]
        mean = y[0]
        for i, state in enumerate(states):
            mean = changes[i + 1] + (1, -1)[state] + (mean - 3) * (0.5, -0.25)[state]
            mass[i, state] += p
            joint[i, state] += p * mean
    np.testing.assert_allclose(dist.probabilities, mass)
    np.testing.assert_allclose(dist.component_means, joint / mass)
    np.testing.assert_allclose(
        copy.predict_then_observe(x[1:], y[1:]).mean, observed.mean[1:]
    )


def test_dynamic_forest_uses_predicted_lag_without_feedback():
    data = np.random.default_rng(42).normal(size=(200, 3))
    forest = trees(data, data[:, 2] ** 2, 3)
    linear = _dynamic().model
    model = _Mixture(
        linear.center,
        linear.scale,
        linear.beta[:, :1],
        (forest,),
        np.ones(1),
        np.ones(1),
    )
    branch = _Dynamic("forest", model, 1.5)
    assert branch.kind == "ar_linear"
    x = np.arange(5.0)[:, None]
    stream = AdaptiveRegimeRegressor(_model()._static, branch, []).filter()
    replay = stream.predict(x)
    for row, target in zip(x, replay, strict=True):
        current = stream.predict_then_observe([row], [target])
        assert current.mean[0] == pytest.approx(target)


def _portfolio_model():
    first = _model()._static
    other = _Branch("shared", _switching())
    static = _Portfolio((first, other), np.array([0.25, 0.75]), False, 1.0)
    ordered = _Portfolio(
        (_dynamic(), _model()._ordered, other), np.array([0.5, 0.3, 0.2]), True, 1.0
    )
    return AdaptiveRegimeRegressor(static, ordered, [])


def test_portfolio_prequential_weights_components_and_resume(tmp_path):
    model = _portfolio_model()
    assert model.selection["static_count"] == 1
    assert model.selection["ordered"] == "ar_markov"
    assert model.selection["ordered_members"][0] == {
        "source": "dynamic",
        "count": 2,
        "weight": 0.5,
    }
    x = np.arange(8.0)[:, None]
    y = np.arange(8.0) * 2 + 1
    static = model.predict_distribution(x)
    np.testing.assert_allclose(static.mean, 0.25 * _model().predict(x) + 0.75 * y)
    np.testing.assert_allclose(model.predict(x[::-1]), static.mean[::-1])
    path = tmp_path / "portfolio.json"
    model.save_model(path)
    restored = AdaptiveRegimeRegressor.load_model(path)
    assert restored.selection == model.selection
    np.testing.assert_array_equal(restored.predict(x), static.mean)

    # Equal scales retain member order. Column 0 belongs to the dynamic
    # member, column 1 to the chain. Their combined masses use pre-label weights.
    batch = model.filter().predict_then_observe(x, y)
    np.testing.assert_array_equal(batch.scales, [0.4, 0.4, 1.0, 1.0, 1.5, 2.0])
    stream = restored.filter()
    for i in range(len(x)):
        if i == 4:
            stream.save_model(path)
            copy = AdaptiveRegimeFilter.load_model(path)
            np.testing.assert_array_equal(copy.weights, stream.weights)
            np.testing.assert_array_equal(copy.predict(x), stream.predict(x))
            stream = copy
        p = batch.probabilities[i]
        np.testing.assert_allclose(
            stream.weights, [p[0] + p[4], p[1] + p[2] + p[5], p[3]]
        )
        assert stream.predict(x[i:])[0] == pytest.approx(batch.mean[i])
        stream.observe(x[i : i + 1], y[i : i + 1])
    assert stream.weights[-1] > 0.2


def test_portfolio_invalid_state_or_observation_is_atomic(tmp_path):
    model = _portfolio_model()
    stream = model.filter()
    stream.observe([[0.0]], [3.0])
    x = np.arange(4.0)[:, None]
    expected = stream.predict(x)
    stream.weights[:] = 0.0
    assert stream.predict_then_observe(x[:0], []).mean.size == 0
    with pytest.raises(ValueError, match="finite"):
        stream.observe(x, [1.0, 2.0, 3.0, np.nan])
    np.testing.assert_array_equal(stream.predict(x), expected)
    path = tmp_path / "bad.json"
    stream.save_model(path)
    original = path.read_text()
    for index, bad in enumerate(([[0.0, 1.0]], [np.nan], [[0.1, 0.2]])):
        obj = json.loads(original)
        obj["previous"][0][0][index] = bad
        path.write_text(json.dumps(obj))
        with pytest.raises(ValueError):
            AdaptiveRegimeFilter.load_model(path)
    obj = json.loads(original)
    obj["previous"][1] = [-1.0]
    path.write_text(json.dumps(obj))
    with pytest.raises(ValueError):
        AdaptiveRegimeFilter.load_model(path)
    obj = json.loads(original)
    obj["previous"][0][0] = None
    path.write_text(json.dumps(obj))
    with pytest.raises(ValueError, match="Missing portfolio member state"):
        AdaptiveRegimeFilter.load_model(path)
    with pytest.raises(ValueError):
        replace(model._ordered, weights=np.array([0, 0, 1.0]))
    with pytest.raises(ValueError):
        replace(model._ordered, online=False)
