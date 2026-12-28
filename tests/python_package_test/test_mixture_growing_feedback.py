"""Invariants for history-aware means and post-birth updates of a single mixture."""

import json

import numpy as np
import pytest
from lightgbm_moe import growing
from lightgbm_moe._growing_chain import Gate, affine
from lightgbm_moe._growing_memory import design, expanded, linked, paired
from lightgbm_moe._growing_online import CHECKPOINTS
from lightgbm_moe._growing_train import WINDOW, _rebuild, _trend


def test_standardized_leaf_step_solves_weighted_ridge():
    rng = np.random.default_rng(407)
    x = rng.normal(size=(128, 4)) * [10, 2, 3, 1] + [20, 1, 0, 2]
    y = x[:, 0] - 2 * x[:, 1] + rng.normal(size=len(x))
    gamma = rng.dirichlet([1, 2], size=len(x))
    center, scale = x.mean(0), x.std(0)
    z = (x - center) / scale
    beta = _trend(z, y, gamma, center, scale)
    residual = y[:, None] - affine(x, beta)
    np.testing.assert_allclose((gamma * residual).sum(0), 0, atol=1e-10)
    np.testing.assert_allclose(
        z.T @ (gamma * residual), scale[:, None] * beta[1:], atol=1e-10
    )


def test_rebuild_can_remove_all_copied_trees_and_roundtrip(tmp_path):
    rng = np.random.default_rng(555)
    x = rng.normal(size=(500, 2))
    state = (x[:, 0] > 0).astype(int)
    y = (2 * state - 1) * x[:, 1] + 0.2 * rng.normal(size=len(x))
    gamma = np.eye(2)[state]
    gate = Gate(((0, 0.0),), np.array([[0.99, 0.01], [0.01, 0.99]]), 0)
    model, _, _ = _rebuild(gate, gamma, x, y, (x[:0], y[:0]), reference=1.0, rounds=0)
    assert model.lengths() == [0, 0]
    m = growing.GrowingMoE(model, [])
    m.save_model(tmp_path / "m.json")
    other = growing.GrowingMoE.load_model(tmp_path / "m.json")
    assert np.mean((other.predict(x) - y) ** 2) < 0.1
    np.testing.assert_allclose(other.predict(x), m.predict(x))
    for trend in (None, [[0]], [[0, 0], [0, np.inf], [0, 0]]):
        with pytest.raises(ValueError):
            growing.GrowingMoE._restore(dict(m._record(), history=[], trend=trend))


def test_memory_encodes_observed_rows_and_stops_at_a_gap():
    y = np.arange(1000, dtype=float)
    x = np.column_stack([y - 1, np.sin(y)])
    k = linked(x, y)
    assert k == 0
    assert linked(x[:30], y[:30]) is None
    assert linked(x[::-1], y) is None
    assert linked(x, np.ones(len(x))) is None
    z = design(x, k, y=y)
    assert z.shape == (len(x), expanded(2))
    assert np.isnan(z[:2, 2:]).all()
    assert np.isfinite(z[2:]).all()
    broken = y.copy()
    broken[20:] += 100
    changed = design(x, k, y=broken)
    np.testing.assert_equal(z[:21], changed[:21])
    assert np.isnan(changed[21:, 2:]).all()
    a, b, w = paired(z, y)
    np.testing.assert_equal(a[: len(y)], z)
    assert np.isnan(a[len(y) :, 2:]).all()
    np.testing.assert_array_equal(b, np.tile(y, 2))
    np.testing.assert_allclose(w[: len(y)] + w[len(y) :], 1.0)


def test_same_experts_receive_the_same_history_after_resume(tmp_path):
    rng = np.random.default_rng(900)
    x = rng.normal(size=(1800, 2))
    y = 2 * np.roll(x[:, 1], 1) + rng.normal(size=len(x)) * 0.35
    x[1:, 0] = y[:-1]
    m = growing.fit(
        x[:920],
        y[:920],
        validation=(x[920:1120], y[920:1120]),
        calibration=(x[1120:1320], y[1120:1320]),
    )
    assert m._lag == 0
    x, y = x[1320:], y[1320:]
    d = m.filter().predict_then_observe(x, y)
    static = m.predict(x)
    np.testing.assert_allclose(d.mean[:2], static[:2])
    assert np.mean((d.mean - y) ** 2) < 0.35 * np.mean((static - y) ** 2)
    f = m.filter()
    path = tmp_path / "stream.json"
    for lo, hi in zip([0, 1, 2, 64, 65, 170], [1, 2, 64, 65, 170, len(y)], strict=True):
        one = f.predict_distribution(x[lo:hi])
        np.testing.assert_allclose(one.mean[0], d.mean[lo])
        f.save_model(path)
        f = growing.GrowingFilter.load_model(path)
        part = f.predict_then_observe(x[lo:hi], y[lo:hi])
        np.testing.assert_allclose(part.mean, d.mean[lo:hi], atol=1e-10)
        np.testing.assert_allclose(
            part.logpdf(y[lo:hi]), d.logpdf(y)[lo:hi], atol=1e-10
        )
    np.testing.assert_allclose(m.predict(x), static)
    data = json.loads(path.read_text())
    for field in ("past", "tail"):
        path.write_text(json.dumps(dict(data, **{field: []})))
        with pytest.raises(ValueError):
            growing.GrowingFilter.load_model(path)


def test_child_revisits_are_causal_and_bounded(tmp_path):
    rng = np.random.default_rng(103)
    x = rng.normal(size=(3600, 5))
    y = x[:, 0] + rng.normal(size=len(x)) * 0.4
    m = growing.fit(
        x[:1200],
        y[:1200],
        validation=(x[1200:1600], y[1200:1600]),
        calibration=(x[1600:2000], y[1600:2000]),
    )
    x = x[2000:]
    y = (
        2 * np.sin(2 * x[:, 1])
        + 1.5 * x[:, 2] ** 2
        - x[:, 3]
        + 0.4 * rng.normal(size=len(x))
    )
    stream = m.filter()
    stream.observe(x[:256], y[:256])
    assert stream.model.n_experts > m.n_experts
    path = tmp_path / "recent.json"
    stream.save_model(path)
    data = json.loads(path.read_text())
    assert data["recent"] is not None
    first = stream.predict(x[256:257])
    restored = growing.GrowingFilter.load_model(path)
    f = restored.predict_then_observe(x[256:], y[256:])
    np.testing.assert_allclose(f.mean[:1], first)
    expected = m.filter().predict_then_observe(x, y)
    np.testing.assert_allclose(f.mean, expected.mean[256:], atol=1e-10)
    np.testing.assert_allclose(f.std, expected.std[256:], atol=1e-10)
    assert restored._recent is None
    assert [e["revisit"] for e in restored.history if e.get("revisit")][-4:] == list(
        CHECKPOINTS
    )
    assert any(e.get("refitted") for e in restored.history)
    assert (
        np.mean((f.mean[-400:] - y[-400:]) ** 2)
        < np.mean((m.predict(x[-400:]) - y[-400:]) ** 2) * 0.5
    )
    path.write_text(json.dumps(dict(data, recent=None)))
    with pytest.raises(ValueError):
        growing.GrowingFilter.load_model(path)


def test_previous_stream_retains_block_boundaries(tmp_path):
    x = np.arange(500.0)[:, None]
    y = np.ones(len(x))
    model = growing.fit(
        x[:40],
        y[:40],
        validation=(x[40:60], y[40:60]),
        calibration=(x[60:80], y[60:80]),
    )
    record = model._record()
    record.pop("lag")
    record.pop("trend")
    record["format"] = "growing-moe-v1"
    legacy = {
        "model": record,
        "format": "growing-filter-v1",
        "observed": 127,
        "x": x[:127].tolist(),
        "y": y[:127].tolist(),
        "posterior": [1.0],
        "history": [],
    }
    path = tmp_path / "v1.json"
    path.write_text(json.dumps(legacy))
    f = growing.GrowingFilter.load_model(path)
    f.observe(x[127:384], y[127:384])
    assert f.history[0]["observed"] == 384
    f.save_model(path)
    assert growing.GrowingFilter.load_model(path)._window == 384
    assert model.filter()._window == WINDOW
