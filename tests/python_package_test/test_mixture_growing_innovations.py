"""One-step residual laws, independent predictions and causal state checkpoints."""

import json

import numpy as np
import pytest
from lightgbm_moe import growing
from lightgbm_moe._growing_chain import Gate, Model
from lightgbm_moe._growing_online import _attach
from lightgbm_moe._growing_train import _innovations
from lightgbm_moe._growing_variance import VarianceTree


def _example():
    gate = Gate((), np.array([[0.8, 0.2]]), 0.8)
    trend = np.array([[0, 1], [1, -1]])
    noise = (VarianceTree(((0, 0, 0.0),), np.array([1, 3])), None)
    lag = np.array([[0.7, 0.6], [-0.5, 0.8]])
    return growing.GrowingMoE(
        Model((None, None), np.array([1, 2]), gate, trend, noise, lag), []
    )


def test_forecast_lags_raw_standardized_errors_in_expert_order():
    model = _example()
    x = np.array([[-2], [3], [-1], [0]], dtype=float)
    y = np.array([1.5, 2.25, 100.0, -1.5])
    means = model.predict_experts(x)
    scales = model.predict_scales(x)
    history = np.clip((y[:, None] - means) / scales, -4, 4)
    adjusted, noise, final = model._model.forecast(x, y)
    np.testing.assert_allclose(adjusted[0], means[0])
    np.testing.assert_allclose(noise[0], scales[0])
    np.testing.assert_allclose(
        adjusted[1:], means[1:] + scales[1:] * history[:-1] * [0.7, -0.5]
    )
    np.testing.assert_allclose(noise[1:], scales[1:] * [0.6, 0.8])
    np.testing.assert_allclose(final, history[-1])
    stream = model.filter()
    stream.observe(x[:1], y[:1])
    alone = stream.predict_distribution(x[1:])
    # All later predecessors are unobserved in a batch forecast.
    np.testing.assert_allclose(alone.component_means[1:], means[2:])
    np.testing.assert_allclose(alone.scales[1:], scales[2:])
    np.testing.assert_allclose(
        alone.mean[:1], stream.predict_then_observe(x[1:], y[1:]).mean[:1]
    )
    np.testing.assert_allclose(model.predict_experts(x), means)


def test_fit_validates_on_fresh_rows_and_ignores_future_labels(tmp_path):
    rng = np.random.default_rng(1501)
    x = rng.normal(size=(3200, 3))
    e = rng.normal(scale=0.5, size=len(x))
    for i in range(1, len(e)):
        e[i] += 0.91 * e[i - 1]
    y = x[:, 0] + e
    m = growing.fit(
        x[:1400],
        y[:1400],
        validation=(x[1400:1900], y[1400:1900]),
        calibration=(x[1900:2400], y[1900:2400]),
    )
    assert m._model.innovation is not None
    assert any(h["action"] == "innovation" and h["accepted"] for h in m.history)
    x, y = x[2400:], y[2400:]
    expected = m.filter().predict_then_observe(x, y)
    assert np.mean((expected.mean - y) ** 2) < 0.65 * np.mean((m.predict(x) - y) ** 2)
    path = tmp_path / "sequence.json"
    m.save_model(path)
    stream = growing.GrowingMoE.load_model(path).filter()
    for part in np.split(np.arange(len(y)), [1, 2, 64, 65, 121, 300, 680]):
        look = stream.predict_distribution(x[part])
        stream.save_model(path)
        stream = growing.GrowingFilter.load_model(path)
        actual = stream.predict_then_observe(x[part], y[part])
        np.testing.assert_allclose(look.mean[0], actual.mean[0], atol=1e-10)
        np.testing.assert_allclose(expected.mean[part], actual.mean, atol=1e-10)
        np.testing.assert_allclose(
            expected.logpdf(y)[part], actual.logpdf(y[part]), atol=1e-10
        )
    changed = y.copy()
    changed[115:] += 100 * rng.normal(size=len(y) - 115)
    with_future = m.filter().predict_then_observe(x[:150], changed[:150])
    np.testing.assert_allclose(expected.mean[:116], with_future.mean[:116], atol=1e-10)
    np.testing.assert_allclose(expected.std[:116], with_future.std[:116], atol=1e-10)


def test_confirmation_rejects_autocorrelation_that_does_not_repeat():
    rng = np.random.default_rng(12)
    model = Model((None,), np.ones(1), Gate((), np.ones((1, 1)), 0), np.zeros((2, 1)))
    x = np.zeros((400, 1))
    y = np.repeat(rng.normal(size=40), 10)
    history = []
    assert _innovations(model, (x, y), (x, rng.normal(size=len(x))), history) is None
    assert not history[-1]["accepted"]


def test_replacement_preserves_lag_law_and_checkpoint_validation(tmp_path):
    model = _example()
    gate = Gate((), np.array([[0.3, 0.7]]), 0.7)
    child = Model((None,), np.ones(1), Gate((), np.ones((1, 1)), 0), np.zeros((2, 1)))
    revised = _attach(model._model, gate, np.array([1]), child)
    np.testing.assert_allclose(revised.innovation, [[-0.5, 0.8], [0, 1]])
    stream = model.filter()
    stream.observe([[0], [1]], [3, -1])
    path = tmp_path / "checkpoint.json"
    stream.save_model(path)
    checkpoint = json.loads(path.read_text())
    for lag in (None, [1], [1, np.nan], [5, 0]):
        path.write_text(json.dumps(dict(checkpoint, residual=lag)))
        with pytest.raises(ValueError):
            growing.GrowingFilter.load_model(path)
    for params in (
        None,
        [[0, 1]],
        [[0, 1], [0.5, 0]],
        [[2, 1], [0, 1]],
        [[0, 1], [np.inf, 1]],
    ):
        with pytest.raises(ValueError):
            growing.GrowingMoE._restore(dict(model._record(), innovation=params))


def test_structural_split_can_discover_opposite_residual_dynamics():
    rng = np.random.default_rng(807900)
    x = rng.normal(size=(6200, 4))
    state = (1 + np.cumsum(rng.random(len(x)) < 0.03)) % 2
    error = rng.normal(scale=0.5, size=len(x))
    for i in range(1, len(error)):
        error[i] += 0.6 * (2 * state[i] - 1) * error[i - 1]
    y = 1.2 * x[:, 0] + error
    m = growing.fit(
        x[:2600],
        y[:2600],
        validation=(x[2600:3500], y[2600:3500]),
        calibration=(x[3500:4400], y[3500:4400]),
    )
    assert m.n_experts == 2
    split = next(h for h in m.history if h.get("seed") == "innovation")
    assert split["accepted"] and split["innovation_movement"]
    slopes = m._model.innovation[:, 0]
    assert slopes.min() < -0.3 and slopes.max() > 0.3
    x, y = x[4400:], y[4400:]
    np.testing.assert_allclose(*m.predict_experts(x).T)
    seq = m.filter().predict_then_observe(x, y)
    assert ((seq.mean - y) ** 2).mean() < 0.85 * ((m.predict(x) - y) ** 2).mean()


def test_lag_gap_is_cold_even_when_it_crosses_a_checkpoint(tmp_path):
    from lightgbm_moe._growing_memory import design, expanded
    from lightgbm_moe._switching import _log_density

    example = _example()._model
    trend = np.zeros((expanded(1) + 1, 2))
    trend[:2] = example.trend
    model = growing.GrowingMoE(
        Model(
            example.trees,
            example.scales,
            example.gate,
            trend,
            example.noise,
            example.innovation,
        ),
        [],
        lag=0,
    )
    params = model.innovation_parameters
    params[:] = 0
    np.testing.assert_array_equal(model.innovation_parameters, example.innovation)
    x = np.array([0, 1, 2, 3, 4, 10, 6, 7, 8], dtype=float)[:, None]
    y = np.arange(1, 10, dtype=float)
    z = design(x, 0, y=y)
    means, sigma, _ = model._model.forecast(z, y)
    cold = [0, 1, 5, 6]
    np.testing.assert_allclose(means[cold], model.predict_experts(x)[cold])
    np.testing.assert_allclose(sigma[cold], model.predict_scales(x)[cold])
    assert not np.allclose(means[7], model.predict_experts(x)[7])
    prior = example.gate.infer(
        model.predict_proba(x), _log_density(y[:, None] - means, sigma)
    )[0]
    stream = model.filter()
    stream.observe(x[:5], y[:5])
    path = tmp_path / "gap.json"
    stream.save_model(path)
    stream = growing.GrowingFilter.load_model(path)
    np.testing.assert_allclose(stream.predict(x[5:6]), (means[5] @ prior[5]))
    result = stream.predict_then_observe(x[5:], y[5:])
    np.testing.assert_allclose(result.mean, (means * prior).sum(1)[5:])


def test_unrelated_state_is_not_created_for_independent_errors():
    from lightgbm_moe._growing_innovation import _lag_split

    rng = np.random.default_rng(6927)
    model = Model((None,), np.ones(1), Gate((), np.ones((1, 1)), 0), np.zeros((2, 1)))
    x, y = np.zeros((3600, 1)), rng.normal(size=3600)
    valid, cal = (x[2000:2800], y[2000:2800]), (x[2800:], y[2800:])
    assert _innovations(model, valid, cal, []) is None
    assert (
        _lag_split(
            model,
            None,
            x[:2000],
            y[:2000],
            validation=valid,
            calibration=cal,
            history=[],
        )
        is None
    )
