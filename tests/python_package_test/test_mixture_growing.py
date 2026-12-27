"""Single-model invariants, structural EM, causal feedback and checkpoint tests."""

import inspect
import itertools
import json

import lightgbm_moe as lgb
import numpy as np
import pytest
from lightgbm_moe import _growing_train, growing
from lightgbm_moe._growing_chain import Gate, Model, cells, maximize
from lightgbm_moe._growing_train import WINDOW, _edits, _params, _split


def _train(x, y):
    return growing.fit(
        x[:3000],
        y[:3000],
        validation=(x[3000:3800], y[3000:3800]),
        calibration=(x[3800:5400], y[3800:5400]),
    )


def _sample(kind):
    rng = np.random.default_rng(292900)
    x = rng.normal(size=(7600, 10))
    y = 0.4 + 1.5 * x[:, 0] - 0.8 * x[:, 1]
    scale = 0.65
    state = None
    if kind in ("scale", "persistent"):
        state = np.cumsum(rng.random(len(x)) < 0.045) % 2
        scale = np.where(state, 0.32, 1.25)
        if kind == "persistent":
            y += np.where(state, 1.7, -2.3) * x[:, 2]
    if kind == "late":
        y[5860:] = 1.5 * x[5860:, 2] - 2.6 * x[5860:, 3]
    y += scale * rng.normal(size=len(x))
    return x, y, state


@pytest.fixture(scope="module")
def switching():
    x, y, state = _sample("persistent")
    return _train(x, y), x, y, state


def test_gate_posterior_and_copy_counts_agree_with_enumeration():
    gate = Gate(((0, 0.0),), np.array([[0.9, 0.1], [0.35, 0.65]]), 0.78)
    x = np.array([[-1], [2], [1], [-2]])
    likelihood = np.array([[0.3, 0.7], [0.6, 0.1], [0.1, 0.9], [0.8, 0.2]])
    q = gate.probabilities(x)
    prior, posterior, lp = gate.infer(q, np.log(likelihood))
    gamma, copy = gate.infer(q, np.log(likelihood), smooth=True)
    expected = np.zeros_like(q)
    copied = np.zeros_like(q)
    normalizer = 0
    for states in itertools.product(range(2), repeat=len(x)):
        for stays in itertools.product(range(2), repeat=len(x) - 1):
            p = q[0, states[0]] * likelihood[0, states[0]]
            for i, stick in enumerate(stays, 1):
                k = states[i]
                p *= likelihood[i, k] * (
                    gate.stay * (k == states[i - 1])
                    if stick
                    else (1 - gate.stay) * q[i, k]
                )
            normalizer += p
            for i, k in enumerate(states):
                expected[i, k] += p
                if i and stays[i - 1]:
                    copied[i, k] += p
    np.testing.assert_allclose(gamma, expected / normalizer, atol=1e-13)
    np.testing.assert_allclose(copy, copied / normalizer, atol=1e-13)
    np.testing.assert_allclose(lp.sum(), np.log(normalizer))
    np.testing.assert_allclose(
        prior[1:], (1 - gate.stay) * q[1:] + gate.stay * posterior[:-1]
    )
    updated = maximize(gate.cuts, cells(gate.cuts, x), gamma, copy)
    np.testing.assert_allclose(updated.table.sum(1), 1)
    np.testing.assert_allclose(updated.stay, copy.sum() / 5)


def test_one_root_is_an_ordinary_lightgbm(monkeypatch):
    # Independent rows now leave this search. Check the root it still uses for sequences.
    monkeypatch.setattr(_growing_train, "_independent", lambda *_, **__: False)

    def forbidden(*args, **kwargs):
        raise AssertionError("The automatic portfolio must not run")

    monkeypatch.setattr(lgb, "fit_moe", forbidden)
    assert list(inspect.signature(growing.fit).parameters) == [
        "x",
        "y",
        "validation",
        "calibration",
    ]
    x, y, _ = _sample("single")
    m = _train(x, y)
    assert m.n_experts == 1
    assert m.history[0]["action"] == "root"
    b = lgb.train(
        _params(3000),
        lgb.Dataset(x[:5400], label=y[:5400]),
        num_boost_round=m.history[0]["trees"],
    )
    np.testing.assert_allclose(
        m.predict(x[5400:]), b.predict(x[5400:], num_threads=1), atol=1e-12
    )
    assert m.predict(x[:0]).shape == (0,)
    assert m.filter().predict_then_observe(x[:0], y[:0]).mean.shape == (0,)


def test_sticky_split_reassigns_rows_and_specializes(switching):
    m, x, y, state = switching
    assert m.n_experts == 2 and m.persistence > 0.7
    split = next(h for h in m.history if h["action"] == "split" and h["accepted"])
    assert split["rounds"] > 1 and len(split["movement"]) == split["rounds"]
    assert split["reassigned"] > 0.01 and split["movement"][-1] > 0
    test = x[5400:]
    truth = y[5400:]
    p = m.predict_proba(test)
    np.testing.assert_allclose((m.predict_experts(test) * p).sum(1), m.predict(test))
    gamma = m.responsibilities(test, truth)
    np.testing.assert_allclose(gamma.sum(1), 1)
    match = np.mean(gamma.argmax(1) == state[5400:])
    assert max(match, 1 - match) > 0.85
    forecast = m.filter().predict_then_observe(test, truth)
    assert np.mean((forecast.mean - truth) ** 2) < 0.8 * np.mean(
        (m.predict(test) - truth) ** 2
    )
    assert m.history[-1]["count"] == 2


def test_scale_only_switch_improves_predictive_density():
    x, y, _ = _sample("scale")
    m = _train(x, y)
    assert m.n_experts >= 2 and m.scales.max() > 2 * m.scales.min()
    z = x[5400:]
    t = y[5400:]
    d = m.filter().predict_then_observe(z, t)
    rms = np.mean((t - d.mean) ** 2) ** 0.5
    assert d.logpdf(t).mean() > -np.log(rms * np.sqrt(2 * np.pi)) - 0.5 + 0.04


def test_split_merge_and_delete_conserve_mass(switching):
    m, x, y, _ = switching
    r = m.responsibilities(x[:200], y[:200])
    expanded = _split(r, 0, np.arange(len(r)) % 2 == 1)
    np.testing.assert_allclose(expanded[:, 0] + expanded[:, 2], r[:, 0])
    assert (expanded[:, 1] == r[:, 1]).all()
    model = m._model
    gate = Gate((), np.array([[0.6, 0.35, 0.05]]), 0.1)
    redundant = Model(
        (*model.trees, model.trees[0]), np.r_[model.scales, model.scales[0]], gate
    )
    before = redundant.posterior(x[:50], y[:50])
    merge, delete = list(_edits(redundant, x[:50], y[:50]))
    assert (merge.action, delete.action) == ("merge", "delete")
    assert (merge.parent, merge.partner) == (2, 0)
    np.testing.assert_allclose(merge.weights[:, 0], before[:, 0] + before[:, 2])
    np.testing.assert_allclose(delete.weights.sum(1), 1)
    assert len(merge.trees) == len(delete.trees) == 2


def test_filter_uses_only_past_outcomes_and_restores(tmp_path, switching):
    m, x, y, _ = switching
    x, y = x[-850:], y[-850:]
    expected = m.filter().predict_then_observe(x, y)
    stream = m.filter()
    stream.observe(x[:130], y[:130])
    pred = stream.predict_distribution(x[130:150])
    np.testing.assert_allclose(pred.mean[0], expected.mean[130])
    stream.predict(x[130:200])
    np.testing.assert_allclose(pred.mean, stream.predict(x[130:150]))
    changed = y[130:].copy()
    changed[0] += 30
    other = m.filter()
    other.observe(x[:130], y[:130])
    np.testing.assert_allclose(
        other.predict_then_observe(x[130:131], changed[:1]).mean[0], expected.mean[130]
    )
    path = tmp_path / "stream.json"
    stream.save_model(path)
    after = growing.GrowingFilter.load_model(path)
    actual = after.predict_then_observe(x[130:], y[130:])
    for a, b in (
        (actual.mean, expected.mean),
        (actual.std, expected.std),
        (actual.logpdf(y[130:]), expected.logpdf(y)),
    ):
        np.testing.assert_allclose(a, b[130:], atol=1e-10)
    assert after.observed == len(y)
    assert m.filter().observed == 0


def test_feedback_discovers_an_unseen_law_and_is_chunk_invariant(tmp_path):
    x, y, _ = _sample("late")
    m = _train(x, y)
    x, y = x[5400:], y[5400:]
    original = m.predict(x)
    full = m.filter()
    d = full.predict_then_observe(x, y)
    assert full.model.n_experts > m.n_experts == 1
    assert any(h["accepted"] and h["observed"] >= WINDOW for h in full.history)
    assert np.mean((d.mean[1200:] - y[1200:]) ** 2) < 0.6 * np.mean(
        (original[1200:] - y[1200:]) ** 2
    )
    np.testing.assert_allclose(original, m.predict(x))
    stream = m.filter()
    outputs = []
    for part in np.array_split(np.arange(len(x)), 7):
        forecast = stream.predict_then_observe(x[part], y[part])
        outputs.append(
            np.column_stack([forecast.mean, forecast.std, forecast.logpdf(y[part])])
        )
        path = tmp_path / "state.json"
        stream.save_model(path)
        stream = growing.GrowingFilter.load_model(path)
    np.testing.assert_allclose(
        np.vstack(outputs), np.column_stack([d.mean, d.std, d.logpdf(y)]), atol=1e-10
    )


def test_model_roundtrip_and_reject_corrupt_state(switching, tmp_path):
    m, x, _, _ = switching
    path = tmp_path / "model.json"
    m.save_model(path)
    loaded = growing.GrowingMoE.load_model(path)
    np.testing.assert_allclose(
        loaded.predict_experts(x[:100]), m.predict_experts(x[:100])
    )
    assert loaded.history == m.history
    for key, value in (
        ("format", "adaptive-regimes-v3"),
        ("scales", [-1, 0]),
        ("table", [[1, 1]]),
        ("stay", 1),
    ):
        path.write_text(json.dumps(dict(m._record(), **{key: value})))
        with pytest.raises(ValueError):
            growing.GrowingMoE.load_model(path)
    f = m.filter()
    f.save_model(path)
    data = json.loads(path.read_text())
    data["posterior"] = [1, 0]
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        growing.GrowingFilter.load_model(path)


def test_invalid_training_and_feedback():
    x = np.arange(60.0)[:, None]
    y = np.full(60, 2.0)
    with pytest.raises(ValueError, match="disjoint"):
        growing.fit(
            x[:22],
            y[:22],
            validation=(x[20:30], y[20:30]),
            calibration=(x[30:40], y[30:40]),
        )
    m = growing.fit(
        x[:20],
        y[:20],
        validation=(x[20:30], y[20:30]),
        calibration=(x[30:40], y[30:40]),
    )
    np.testing.assert_allclose(m.predict(x), 2)
    f = m.filter()
    with pytest.raises(ValueError, match="finite"):
        f.observe(x[:2], [1, np.nan])
    with pytest.raises(ValueError, match="finite"):
        f.predict(x[:2, :0])
    assert f.observed == 0


def test_long_sequence_does_not_add_components_for_unchanged_windows():
    x = np.ones((60, 1))
    y = np.ones(len(x))
    m = growing.fit(
        x[:20], y[:20], validation=(x[20:40], y[20:40]), calibration=(x[40:], y[40:])
    )
    rows = WINDOW * 10 + 1
    stream = m.filter()
    d = stream.predict_then_observe(np.ones((rows, 1)), np.ones(rows))
    assert d.probabilities.shape == (rows, 1)
    assert len(stream.history) == 10
    np.testing.assert_allclose(d.mean, 1.0)
