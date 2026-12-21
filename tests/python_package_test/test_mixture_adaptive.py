"""Feedback-driven discovery, bounded growth, chronology and checkpoint parity."""

import json

import lightgbm_moe as lgb
import numpy as np
import pytest
from lightgbm_moe import _adaptive


def _empty(width=6):
    return lgb.ExpertRegressor(
        np.zeros(width), np.ones(width), np.zeros((1, width + 1)), [], {}, [], {}
    )


def _example():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(2048, 6))
    y = 4 * (x[:, 0] > 0) * x[:, 1] + rng.normal(scale=0.15, size=len(x))
    return x, y


def test_first_expert_needs_fresh_confirmation_and_cannot_extrapolate():
    x, y = _example()
    model = _empty()
    stream = model.adaptive_stream()
    cold = stream.predict_then_observe(x[:383], y[:383])
    np.testing.assert_array_equal(cold, np.zeros(383))
    assert not stream.experts
    assert stream.predict_then_observe(x[383:384], y[383:384])[0] == 0
    (expert,) = stream.experts
    assert expert["created_at"] == 384
    assert (expert["kind"], expert["axis"], expert["feature"]) == ("slope", 0, 1)
    expert["beta"] = -1
    query = np.array([[1, 1e8, 0, 0, 0, 0], [-1, 1e8, 0, 0, 0, 0]], dtype=float)
    positive, outside = stream.predict(query)
    assert 0 < positive <= 4.1 * np.max(x[:256, 1])
    assert outside == 0
    np.testing.assert_allclose(
        stream.contributions(query).sum(1), stream.predict(query)
    )
    np.testing.assert_array_equal(model.predict(query), [0, 0])
    np.testing.assert_array_equal(model.monitor().predict(query), [0, 0])
    assert not model.adaptive_stream().experts
    opposite = y[:384].copy()
    opposite[256:] *= -1
    rejected = model.adaptive_stream()
    rejected.observe(x[:384], opposite)
    assert rejected.discoveries == 0


def test_removing_a_stale_expert_can_beat_adding_its_opposite(tmp_path):
    x, y = _example()
    stream = _empty().adaptive_stream()
    stream.observe(x[:384], y[:384])
    stream.observe(x[384:768], np.zeros(384))
    assert stream.discoveries == 1 and not stream.experts
    path = tmp_path / "pruned.json"
    stream.save_model(path)
    restored = lgb.AdaptiveStream.load_model(path)
    restored.observe(x[:384], y[:384])
    assert restored.discoveries == 2
    assert restored.experts[0]["created_at"] == 1152


def test_no_constant_expert_or_future_labels():
    x, y = _example()
    model = _empty()
    stream = model.adaptive_stream()
    stream.observe(x, np.full(len(x), 7.0))
    assert stream.discoveries == 0
    pred = model.adaptive_stream().predict_then_observe(x, y)
    other = y.copy()
    other[577:] *= -1
    changed = model.adaptive_stream().predict_then_observe(x, other)
    np.testing.assert_allclose(changed[:578], pred[:578])
    assert not np.allclose(changed[578:], pred[578:])
    assert np.linalg.norm(pred[384:] - y[384:]) < 0.2 * np.linalg.norm(y[384:])


def test_online_tree_and_slope_checkpoints_match_live_updates(tmp_path):
    x, y = _example()
    tree = 3.0 * ((x[:, 0] > 0) & (x[:, 1] > 0)) - 3.0 * ((x[:, 2] > 0) & (x[:, 3] > 0))
    for labels, kind in ((tree + 0.1 * y, "tree"), (y, "slope")):
        model = _empty()
        replay = model.adaptive_stream()
        expected = replay.predict_then_observe(x, labels)
        stream = model.adaptive_stream()
        stream.observe(x[:377], labels[:377])
        path = tmp_path / "stream.json"
        for i in range(377, 421):
            if i in (377, 384, 404):
                stream.save_model(path)
                stream = lgb.AdaptiveStream.load_model(path)
            row = x[i : i + 1]
            assert stream.predict(row)[0] == pytest.approx(expected[i])
            stream.observe(row, labels[i : i + 1])
        assert stream.experts[0]["kind"] == kind
        np.testing.assert_allclose(
            stream.predict_then_observe(x[421:], labels[421:]), expected[421:]
        )
        np.testing.assert_allclose(stream.weights, replay.weights)
        assert stream.experts == replay.experts
        assert stream.contributions(x[:0]).shape == (0, len(stream.weights) + 1)


def test_replacement_preserves_a_bounded_stream_and_restarts(tmp_path):
    rng = np.random.default_rng(172)
    x = rng.normal(size=(384 * 7, 14))
    y = rng.normal(scale=0.1, size=len(x))
    for k in range(7):
        sl = slice(384 * k, 384 * (k + 1))
        y[sl] += 4 * (x[sl, k] > 0) * x[sl, k + 7]
    stream = _empty(14).adaptive_stream()
    stream.observe(x, y)
    assert stream.discoveries > 4
    assert len(stream.experts) == len(stream.weights) == 4
    path = tmp_path / "full.json"
    stream.save_model(path)
    loaded = lgb.AdaptiveStream.load_model(path)
    np.testing.assert_allclose(loaded.predict(x), stream.predict(x))
    assert loaded.experts == stream.experts


def test_bad_feedback_and_failed_fit_leave_state_unchanged(tmp_path, monkeypatch):
    x, y = _example()
    stream = _empty().adaptive_stream()
    stream.observe(x[:20], y[:20])
    path = tmp_path / "state.json"
    stream.save_model(path)
    original = path.read_bytes()
    for bad in ([0], [[0], [0]], [1, np.inf]):
        with pytest.raises(ValueError, match="finite"):
            stream.observe(x[:2], bad)

    def fail(*_):
        raise RuntimeError("fit failed")

    monkeypatch.setattr(_adaptive, "_learn", fail)
    with pytest.raises(RuntimeError, match="fit failed"):
        stream.observe(x[20:], y[20:])
    stream.save_model(path)
    assert path.read_bytes() == original
    with pytest.raises(ValueError, match="format"):
        lgb.ExpertMonitor.load_model(path)
    with pytest.raises(ValueError, match="format"):
        lgb.ExpertRegressor.load_model(path)
    for key, value in (
        ("rows", []),
        ("state", [[1], [2], [3]]),
        ("discoveries", 1),
        ("changed", -128),
    ):
        data = json.loads(original)
        data[key] = value
        path.write_text(json.dumps(data))
        with pytest.raises(ValueError):
            lgb.AdaptiveStream.load_model(path)


def test_discovery_beyond_the_fitted_monitor(tmp_path):
    rng = np.random.default_rng(612)
    x = rng.normal(size=(5400, 6))
    y = x[:, 1] * np.where(x[:, 0] > 0, 3.0, -3.0) + rng.normal(scale=0.4, size=len(x))
    model = lgb.fit_experts(
        x[:2400],
        y[:2400],
        validation=(x[2400:2900], y[2400:2900]),
        calibration=(x[2900:3400], y[2900:3400]),
    )
    assert model.gates
    test = x[3400:]
    target = y[3400:] + 3 * test[:, 3] * (test[:, 2] > 0.5)
    baseline = model.monitor()
    before = baseline.predict_then_observe(test, target)
    stream = model.adaptive_stream()
    np.testing.assert_allclose(stream.predict(test), model.predict(test))
    pred = stream.predict_then_observe(test, target)
    np.testing.assert_allclose(pred[:384], before[:384])
    assert stream.discoveries > 0
    assert np.linalg.norm(pred - target) < 0.8 * np.linalg.norm(before - target)
    np.testing.assert_allclose(stream.weights[: len(model.gates)], baseline.weights)
    path = tmp_path / "existing.json"
    stream.save_model(path)
    resumed = lgb.AdaptiveStream.load_model(path)
    np.testing.assert_allclose(resumed.contributions(test), stream.contributions(test))
    np.testing.assert_allclose(
        stream.contributions(test)[:, : len(model.gates) + 1],
        baseline.contributions(test),
    )
