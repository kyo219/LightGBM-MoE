"""Causality and restart checks for the experimental edit rules in issue 66."""

import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from lightgbm_moe import growing
from lightgbm_moe._growing_chain import Gate, Model
from lightgbm_moe._growing_memory import expanded

pytest.importorskip("pandas")
pytest.importorskip("lightgbm")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples"))
import benchmark_online_value as bench


def test_removing_useful_expert_earns_credit_but_duplicate_does_not():
    x = np.ones((32, 1))
    gate = Gate((), np.array([[0.5, 0.5]]), 0.0)
    model = Model((None, None), np.ones(2), gate, np.array([[0.0, 2.0], [0.0, 0.0]]))
    np.testing.assert_allclose(bench.credit(model, x, np.zeros(32)), [0.75, 0.0])
    np.testing.assert_allclose(bench.credit(model, x, np.ones(32)), [1.0, 1.0])
    model.trend[0, :] = 1.0
    np.testing.assert_allclose(bench.credit(model, x, np.ones(32)), [0.0, 0.0])


def test_guard_uses_only_available_lag_and_confirmation_tail():
    y = np.arange(64, dtype=float)
    x = (y - 1)[:, None]
    candidate = Model(
        (None,), np.ones(1), Gate((), np.ones((1, 1)), 0.0), np.array([[0.0], [0.0]])
    )
    assert bench.guard(candidate, x, y, 0)
    assert not bench.guard(candidate, x, y, None)
    broken = x.copy()
    broken[21] = 0
    assert not bench.guard(candidate, broken, y, 0)
    assert not bench.guard(candidate, np.zeros_like(x), np.zeros_like(y), 0)
    candidate.trend[:, 0] = [1.0, 1.0]
    assert not bench.guard(candidate, x, y, 0)


def test_new_regime_is_still_admitted_and_replays_after_resume(tmp_path):
    rng = np.random.default_rng(721043)
    x = rng.normal(size=(640, 6))
    y = (
        3 * x[np.arange(len(x)), np.repeat([0, 5], [128, 512])]
        + rng.normal(size=len(x)) * 0.45
    )
    x = np.column_stack([x, np.r_[0.0, y[:-1]]])
    gate = Gate((), np.full((1, 5), 0.2), 0.97)
    trend = np.zeros((expanded(7) + 1, 5))
    trend[1:6] = 3 * np.eye(5)
    m = growing.GrowingMoE(Model((None,) * 5, np.full(5, 0.45), gate, trend), [], 6)

    def start():
        stream = m.filter()
        stream._usage = np.array([0.3, 0.02, 0.7, 0.1, 0.9])
        return stream

    with patch.object(growing, "revise", bench.guarded_revision(6)):
        full = start()
        pred = full.predict_then_observe(x, y)
        assert any(event["accepted"] for event in full.history)
        stream = start()
        path = tmp_path / "stream.json"
        for ix in np.split(np.arange(len(x)), [51, 171, 400]):
            chunk = stream.predict_then_observe(x[ix], y[ix])
            np.testing.assert_allclose(chunk.mean, pred.mean[ix], atol=1e-10)
            np.testing.assert_allclose(chunk.std, pred.std[ix], atol=1e-10)
            stream.save_model(path)
            stream = growing.GrowingFilter.load_model(path)
        assert [e.get("retired") for e in full.history] == [
            e.get("retired") for e in stream.history
        ]
        other = y.copy()
        other[191:] += 10
        changed = start().predict_then_observe(x[:192], other[:192])
        np.testing.assert_allclose(changed.mean, pred.mean[:192], atol=1e-10)
