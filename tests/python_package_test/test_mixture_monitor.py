"""Feedback must never influence its own prediction or mutate the fitted model."""

import json

import lightgbm_moe as lgb
import numpy as np
import pytest
from lightgbm_moe.residual import _Gate


def _model(count=2):
    return lgb.ExpertRegressor(
        np.zeros(2),
        np.ones(2),
        np.array([[0.0, 0.0, 5.0], [1.0, 0.0, 0.0], [0.0, -2.0, 0.0]])[: count + 1],
        [_Gate("axis", (j, 0.0)) for j in range(count)],
        {},
        [],
        {},
    )


def test_stop_abstain_recover_and_isolate():
    model = _model()
    monitor = model.monitor()
    other = model.monitor()
    x = np.tile([1.0, 0.0], (64, 1))
    query = np.array([[1.0, 1.0], [0.0, 1.0]])
    monitor.observe(x[:1], [-1000])
    np.testing.assert_array_equal(monitor.weights, [1, 1])
    monitor.observe(x, np.full(len(x), 4.0))
    monitor.weights[:] = 1
    np.testing.assert_array_equal(monitor.weights, [0, 1])
    np.testing.assert_array_equal(
        monitor.contributions(query), [[5, 0, -2], [5, 0, -2]]
    )
    np.testing.assert_array_equal(monitor.predict(query), [3, 3])
    monitor.observe(np.zeros_like(x), np.full(len(x), 99.0))
    np.testing.assert_array_equal(monitor.weights, [0, 1])
    monitor.observe(x, np.full(len(x), 7.0))
    np.testing.assert_array_equal(monitor.weights, [1, 1])
    np.testing.assert_array_equal(other.predict(query), [4, 3])
    np.testing.assert_array_equal(model.predict(query), [4, 3])


def test_replay_matches_conditional_discounted_fit_and_live_stream():
    model = _model()
    rng = np.random.default_rng(342)
    x = rng.normal(size=(180, 2))
    y = rng.normal(5, 1, size=len(x))
    x[70:100] = 0.0
    parts = model.contributions(x)
    errors = y - model.predict(x)
    stream = model.monitor()
    expected = []
    for i in range(len(x)):
        for j, column in enumerate(parts[:, 1:].T):
            mask = column[:i] != 0
            effects = column[:i][mask]
            if not len(effects):
                continue
            discount = (15 / 16) ** np.arange(len(effects))[::-1]
            terms = discount * effects * errors[:i][mask]
            slope = (terms.sum() + np.linalg.norm(terms)) / (discount @ effects**2)
            assert stream.weights[j] == pytest.approx(np.clip(1 + slope, 0, 1))
        row = x[i : i + 1]
        expected.append(stream.predict(row)[0])
        stream.observe(row, y[i : i + 1])
    replay = model.monitor()
    np.testing.assert_allclose(replay.predict_then_observe(x, y), expected)
    np.testing.assert_allclose(replay.weights, stream.weights)
    # Mutating label t cannot change predictions up to and including t.
    altered = y.copy()
    altered[112:] -= 20
    new = model.monitor().predict_then_observe(x, altered)
    np.testing.assert_allclose(new[:113], expected[:113])
    assert not np.allclose(new[113:], expected[113:])


def test_late_labels_and_restart(tmp_path):
    model = _model()
    stream = model.monitor()
    x = np.tile([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], (32, 1))
    y = np.full(len(x), 5.0)
    original = model.predict(x)
    np.testing.assert_array_equal(stream.predict(x), original)
    stream.observe(x[:27], y[:27])
    assert np.any(stream.weights < 1)
    batch = stream.predict(x)
    np.testing.assert_array_equal(stream.predict(x), batch)
    assert not np.allclose(batch, original)
    checkpoint = tmp_path / "feedback.json"
    stream.save_model(checkpoint)
    restored = lgb.ExpertMonitor.load_model(checkpoint)
    np.testing.assert_array_equal(restored.predict(x), batch)
    np.testing.assert_allclose(
        restored.predict_then_observe(x[27:], y[27:]),
        model.monitor().predict_then_observe(x, y)[27:],
    )
    with pytest.raises(ValueError, match="format"):
        lgb.ExpertRegressor.load_model(checkpoint)
    data = json.loads(checkpoint.read_text())
    for invalid in ([], [[-1, 0], [0, 0], [0, 0]], [[np.nan, 0], [0, 0], [0, 0]]):
        data["state"] = invalid
        checkpoint.write_text(json.dumps(data))
        with pytest.raises(ValueError, match="state"):
            lgb.ExpertMonitor.load_model(checkpoint)
    model.save_model(checkpoint)
    with pytest.raises(ValueError, match="format"):
        lgb.ExpertMonitor.load_model(checkpoint)


def test_reject_invalid_feedback_atomically():
    stream = _model().monitor()
    x = np.ones((2, 2))
    stream.observe(x, [1, 1])
    before = stream.weights
    for invalid in ([0], [[0], [0]], [0, np.inf], [0, np.nan], [0, 1e250]):
        with pytest.raises(ValueError, match="finite"):
            stream.observe(x, invalid)
        np.testing.assert_array_equal(stream.weights, before)
    with pytest.raises(ValueError, match="finite"):
        stream.predict_then_observe(x[:, :1], [1, 1])
    np.testing.assert_array_equal(stream.weights, before)


@pytest.mark.parametrize("count", [0, 2])
def test_empty_stream_and_no_experts(count):
    model = _model(count)
    stream = model.monitor()
    x = np.ones((5, 2))
    assert stream.predict_then_observe(x[:0], []).shape == (0,)
    assert stream.contributions(x[:0]).shape == (0, 1 + count)
    np.testing.assert_array_equal(
        stream.predict_then_observe(x, model.predict(x)), model.predict(x)
    )
    np.testing.assert_array_equal(stream.weights, np.ones(count))


def test_no_attenuation_when_tiny_corrections_have_zero_energy():
    monitor = _model(1).monitor()
    x = np.tile([1e-200, 0.0], (8, 1))
    monitor.observe(x, np.zeros(len(x)))
    np.testing.assert_array_equal(monitor.weights, [1.0])
    np.testing.assert_array_equal(monitor.predict([[1.0, 0.0]]), [6.0])
