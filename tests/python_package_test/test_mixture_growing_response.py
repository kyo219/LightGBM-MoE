"""A coupled mean update may unshare the response of initially identical experts."""

from dataclasses import replace

import numpy as np
import pytest
from lightgbm_moe import growing
from lightgbm_moe._growing_chain import Gate, Model
from lightgbm_moe._growing_innovation import _lag_losses
from lightgbm_moe._growing_online import _attach
from lightgbm_moe._growing_response import _columns, _fit, response


def _series(seed):
    rng = np.random.default_rng(seed)
    y = np.zeros(6003)
    high = np.cumsum(rng.random(len(y)) < 0.02) % 2
    for i in range(3, len(y)):
        drift = (0.75 if high[i] else -0.75) * (y[i - 1] - y[i - 2])
        y[i] = 0.85 * y[i - 1] + drift + rng.normal(scale=1 if high[i] else 0.2)
    x = np.column_stack([y[:-3], y[2:-1], y[1:-2]])
    g = Gate((), np.array([[0.5, 0.5]]), 0.96)
    trend = np.zeros((4, 2))
    trend[2] = 0.85
    return Model((None, None), np.array([0.2, 1.0]), g, trend), x, y[3:]


def test_fit_couples_the_issued_mean_and_beats_tied_response():
    model, x, y = _series(84309)
    validation = x[1000:3000], y[1000:3000]
    calibration = x[3000:4500], y[3000:4500]
    history = []
    law = response(model, x[:1000], y[:1000], validation, calibration, history=history)
    assert history[-1]["accepted"]
    cols, beta = law
    assert cols == (1, 2, 0)
    assert beta[0, 1] < -0.3 and beta[1, 1] > 0.3
    pooled = _fit(model, cols, *validation, shared=True)
    test = x[4500:], y[4500:]
    full, _ = _lag_losses(replace(model, response=law), *test)
    tied, _ = _lag_losses(replace(model, response=pooled), *test)
    assert full.mean() < 0.9 * tied.mean()
    assert not _columns(x[::-1], y)
    assert not _columns(np.ones_like(x), np.ones_like(y))


def test_response_is_causal_and_survives_replacement_and_resume(tmp_path):
    base, x, y = _series(31790)
    beta = np.array([[0.3, -0.5, 0.1], [0.2, 0.6, 0]])
    law = (1, 2, 0), beta
    ar = np.array([[0.2, 0.9], [-0.4, 1.0]])
    model = replace(base, response=law, innovation=ar)
    fitted = growing.GrowingMoE(model, [])
    forecast = fitted.filter().predict_then_observe(x[:40], y[:40])
    changed = y[:40].copy()
    changed[18:] += 100
    other = fitted.filter().predict_then_observe(x[:40], changed)
    np.testing.assert_allclose(forecast.mean[:19], other.mean[:19])
    stream = fitted.filter()
    stream.observe(x[:17], y[:17])
    path = tmp_path / "state.json"
    stream.save_model(path)
    resumed = growing.GrowingFilter.load_model(path)
    np.testing.assert_allclose(
        resumed.predict_then_observe(x[17:40], y[17:40]).mean, forecast.mean[17:]
    )
    child = Model((None,), np.ones(1), Gate((), np.ones((1, 1)), 0), np.zeros((4, 1)))
    attached = _attach(model, model.gate, np.array([1]), child)
    np.testing.assert_allclose(attached.means(x)[:, 0], model.means(x)[:, 1])
    np.testing.assert_allclose(attached.means(x)[:, 1], 0)
    for malformed in (None, [[], [[], []]], [[3], [[1], [1]]], [[0], [[1], [2]]]):
        with pytest.raises(ValueError):
            growing.GrowingMoE._restore(dict(fitted._record(), response=malformed))


@pytest.mark.parametrize("width", [1, 2, 3])
def test_single_expert_can_only_learn_the_tied_update(width):
    _, x, y = _series(301)
    cols = (1, 2, 0)[:width]
    model = Model((None,), np.ones(1), Gate((), np.ones((1, 1)), 0), np.zeros((4, 1)))
    law = _fit(model, cols, x, y)
    np.testing.assert_allclose(law[1], _fit(model, cols, x, y, shared=True)[1])
    m = growing.GrowingMoE(replace(model, response=law), [])
    indices, beta = m.response_parameters
    assert indices == cols
    expected = x[:, 1] * beta[0, 0]
    for i in range(1, width):
        expected += (x[:, cols[i - 1]] - x[:, cols[i]]) * beta[0, i]
    beta[:] = 0
    np.testing.assert_allclose(m.predict(x), expected, atol=1e-12)


def test_unsupported_response_is_dropped_and_history_columns_are_excluded():
    from lightgbm_moe._growing_memory import design

    model, x, y = _series(914)
    expanded = design(x[:, 1:2], 0, y=y)
    assert _columns(expanded, y) == (0,)
    history = []
    # Erase all previous changes in the confirmation block.
    cal = np.zeros_like(x[3000:4500]), np.zeros(1500)
    assert (
        response(
            model,
            x[:1000],
            y[:1000],
            (x[1000:3000], y[1000:3000]),
            cal,
            history=history,
        )
        is None
    )
    assert not history[-1]["accepted"]


def test_interaction_requires_repeated_reversals_and_rejects_level_drift():
    from lightgbm_moe._growing_scores import _interaction

    rng = np.random.default_rng(7153)
    x = rng.normal(size=(3000, 12))
    direction = np.sign(x[:, 3] * x[:, 8])
    state = np.repeat([1.0, -1.0] * 30, 50)
    noise = rng.normal(scale=0.15, size=len(x))
    signal = state * direction + noise
    side = _interaction(x, signal)
    assert side is not None
    assert abs(np.corrcoef(side, state)[0, 1]) > 0.85
    assert _interaction(x, state + noise) is None
    assert _interaction(x, direction + noise) is None
    assert _interaction(x, np.r_[signal[:1500], noise[1500:]]) is None
    assert _interaction(np.tile(x, (1, 3)), signal) is None


def test_offset_belongs_to_one_model_and_excludes_derived_lags(tmp_path):
    from lightgbm_moe._growing_memory import design
    from lightgbm_moe._growing_train import _level, _offset_column

    rng = np.random.default_rng(9968)
    y = np.cumsum(rng.normal(size=1601))
    x = np.column_stack((rng.normal(size=1600), y[:-1]))
    y = y[1:]
    assert _offset_column(x, y) == 1
    assert _offset_column(x[::-1], y) is None
    assert _offset_column(design(x[:, :1], 0, y=y), y) is None
    alternating = (-1.0) ** np.arange(len(y) + 1)
    assert _offset_column(alternating[:-1, None], alternating[1:]) is None
    model, inputs, _ = _series(20340)
    before = model.means(inputs)
    shifted = _level(model, 1)
    np.testing.assert_allclose(shifted.means(inputs), before + inputs[:, 1, None])
    np.testing.assert_array_equal(model.means(inputs), before)
    fitted = growing.fit(
        x[:800],
        y[:800],
        validation=(x[800:1100], y[800:1100]),
        calibration=(x[1100:1400], y[1100:1400]),
    )
    assert fitted.history[0]["offset_column"] == 1
    assert sum(h["action"] == "root" for h in fitted.history) == 1
    path = tmp_path / "delta.json"
    fitted.save_model(path)
    restored = growing.GrowingMoE.load_model(path)
    np.testing.assert_allclose(
        restored.predict_experts(x[1400:]), fitted.predict_experts(x[1400:])
    )
    forecast = restored.filter().predict_then_observe(x[1400:], y[1400:])
    assert np.sqrt(np.mean((forecast.mean - y[1400:]) ** 2)) < 1.5
