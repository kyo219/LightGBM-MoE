"""Causal regression tests for lagged slope discovery and time-dependent gates."""

from dataclasses import replace

import numpy as np
import pytest
from lightgbm_moe import growing
from lightgbm_moe._growing_chain import Gate, Model
from lightgbm_moe._growing_duration import Duration, attach, duration_split
from lightgbm_moe._growing_memory import design
from lightgbm_moe._growing_train import _direction


def _gate(matrix=False):
    fixed = np.array([[0.85, 0.15], [0.2, 0.8]]) if matrix else None
    gate = Gate((), np.array([[0.5, 0.5]]), 0.8, fixed)
    trend = np.zeros((10, 2))
    trend[1] = 1.0
    return Model((None, None), np.array([0.2, 0.8]), gate, trend)


def _spec():
    return Duration(0, 2, (0.5, 1.5), (1e-12, 1e-12, 0.25, 0.85)), 0.0, 0.1


@pytest.mark.parametrize("directed", [True, False])
def test_timed_gate_routes_probability_before_feedback_and_survives_resume(
    tmp_path, directed
):
    raw = _gate(directed)
    model = attach(raw, _spec())
    gate = model.gate
    # Initial run is left censored. Subsequent complete runs start at age 1.
    x = np.array([1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0] * 21)[:, None]
    y = np.roll(x[:, 0], -1)
    q, elapsed = gate.sequence(x)
    assert elapsed == 0
    expected = [0, 0, 0, 0, 0, 0.25, 0.85, 0]
    np.testing.assert_allclose(q[:8, -1], expected, atol=2e-12)
    T = gate._transition(q)
    np.testing.assert_allclose(T.sum(2), 1.0)
    np.testing.assert_allclose(T[:, :, 2], np.repeat(q[:, 2, None], 3, axis=1))
    actual = gate.infer(q, np.zeros_like(q))[0]
    np.testing.assert_allclose(actual[:, 2], q[:, 2])
    fitted = growing.GrowingMoE(model, [], 0)
    dist = fitted.filter().predict_then_observe(x, y)
    stream = fitted.filter()
    stream.observe(x[:5], y[:5])
    path = tmp_path / "timer.json"
    stream.save_model(path)
    restored = growing.GrowingFilter.load_model(path)
    peek = restored.predict(x[5:6])
    np.testing.assert_allclose(peek, dist.mean[5:6])
    other = restored.predict_then_observe(x[5:], y[5:])
    np.testing.assert_allclose(other.mean, dist.mean[5:], atol=1e-11)
    np.testing.assert_allclose(other.std, dist.std[5:], atol=1e-11)
    changed = y.copy()
    changed[6:] += 7
    compare = fitted.filter().predict_then_observe(x, changed)
    np.testing.assert_allclose(compare.mean[:7], dist.mean[:7])
    np.testing.assert_allclose(fitted.predict(x), x[:, 0], atol=1e-10)
    np.testing.assert_array_equal(fitted.predict_proba(x), gate.probabilities(x))
    with pytest.raises(ValueError):
        growing.GrowingMoE._restore(
            dict(
                fitted._record(),
                duration={
                    "column": 0,
                    "component": 7,
                    "bounds": [0.5, 1.5],
                    "rates": [0.1, 0.2],
                },
            )
        )


def test_repeated_exits_need_independent_confirmation():
    rng = np.random.default_rng(1730)

    def block(width):
        levels = np.concatenate(
            [
                np.repeat(
                    [0.0, 1.0, 2.0], [rng.integers(15, 70), width, rng.integers(10, 50)]
                )
                for _ in range(40)
            ]
        )
        levels += rng.normal(0, 0.015, len(levels))
        return design(levels[:-1, None], 0, y=levels[1:]), levels[1:]

    x, y = block(8)
    valid = block(8)
    cal = block(8)
    model = _gate()
    spec = duration_split(model, x, y, valid, cal, history=[], limit=5)
    assert spec is not None
    assert duration_split(model, x, y, valid, block(4), history=[], limit=5) is None
    assert duration_split(model, x, y, valid, cal, history=[], limit=2) is None


def test_recovered_slope_requires_history_and_beats_reset():
    rng = np.random.default_rng(849032)
    n = 5403
    shock = rng.normal(size=(n, 4))
    features = shock.copy()
    y = np.zeros(n)
    state = np.cumsum(rng.random(n) < 0.028) % 2
    noise = rng.normal(size=n)
    for i in range(1, n):
        features[i] = 0.91 * features[i - 1] + 0.4 * shock[i]
        y[i] = (
            0.85 * y[i - 1]
            + (0.3 + 1.35 * state[i]) * shock[i, 0]
            + 0.4 * noise[i]
            + 0.5 * np.tanh(2 * features[i, 2])
        )
    x = np.column_stack([features[3:], y[2:-1], y[1:-2], y[:-3]])
    y = y[3:]
    fitted = growing.fit(
        x[:2400],
        y[:2400],
        validation=(x[2400:3200], y[2400:3200]),
        calibration=(x[3200:4000], y[3200:4000]),
    )
    selected = [
        e for e in fitted.history if e.get("seed") == "contrast" and e["accepted"]
    ]
    assert len(selected) == 1 and selected[0]["movement"]
    assert np.max(selected[0]["movement"]) > 0
    normal = fitted._model
    reset = replace(normal, gate=replace(normal.gate, stay=0, matrix=None))

    def mse(m):
        test = design(x[4000:], fitted._lag, y=y[4000:])
        error, sigma = m.errors(test, y[4000:])
        from lightgbm_moe._switching import _log_density

        p, _, _ = m.gate.infer(m.gate.probabilities(test), _log_density(error, sigma))
        return np.mean((p * error).sum(1) ** 2)

    assert mse(normal) < 0.85 * mse(reset)
    assert _direction(x[:500], np.zeros(500)) is None


@pytest.mark.parametrize("matrix", [False, True])
def test_retiring_a_state_keeps_the_timer_on_the_right_expert(matrix):
    from lightgbm_moe._growing_online import _admit

    gate = attach(_gate(matrix), _spec()).gate
    moved = _admit(gate, np.array([1, 2]), 32)
    assert moved.duration.component == 1
    q, elapsed = moved.sequence(np.array([[1.0], [1.0]]), 1)
    assert elapsed == 3
    np.testing.assert_allclose(q[:, 1], [0.25, 0.85])
    assert _admit(gate, np.array([0, 1]), 32).duration is None
    empty, age = moved.sequence(np.empty((0, 1)), elapsed)
    assert empty.shape == (0, 3) and age == elapsed
