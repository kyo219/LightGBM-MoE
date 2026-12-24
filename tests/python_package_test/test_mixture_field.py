"""Real-series benchmark contracts. The CI run does not need any downloads."""

import sys
from pathlib import Path

import numpy as np
import pytest
from lightgbm_moe import growing
from lightgbm_moe._growing_chain import Gate, Model
from lightgbm_moe._growing_memory import design, expanded

pd = pytest.importorskip("pandas")
pytest.importorskip("lightgbm")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples"))
import benchmark_field as bench
import field_tasks as tasks
import report_field as report


def test_future_changes_and_hidden_states_cannot_enter_features():
    y = np.arange(9800, dtype=float)
    x = (y + 100)[:, None]
    states = (y % 2) == 1
    parts = list(tasks.windows("office", x, y, states))
    for fold in parts:
        a, v, c = fold.cuts
        assert 0 < a <= 4000 and v == a + 800 and c == v + 800
        np.testing.assert_array_equal(fold.x[:, 0], fold.y + 99)
        np.testing.assert_array_equal(fold.lag, fold.y[:, None] - [1, 2, 3])
        np.testing.assert_array_equal(fold.state, fold.y % 2)
    np.testing.assert_array_equal(
        np.concatenate([f.y[f.cuts[-1] :] for f in parts]), y[-5400:]
    )
    changed = y.copy()
    changed[-1800:] += 10
    other = list(tasks.windows("office", (changed + 100)[:, None], changed, ~states))[
        -1
    ]
    stop = parts[-1].cuts[-1] + 1
    np.testing.assert_array_equal(other.x[:stop], parts[-1].x[:stop])
    np.testing.assert_array_equal(other.lag[:stop], parts[-1].lag[:stop])
    assert other.fingerprint() != parts[-1].fingerprint()
    early = next(tasks.windows("hydraulic", x, y, states, within_cycle=True))
    np.testing.assert_array_equal(early.x[:, 0], early.y + 100)


def test_compressor_segments_never_cross_time_breaks():
    t = pd.Series(pd.to_datetime([1, 2, 3, 55, 56, 56, 57, 58, 59, 35], unit="s"))
    assert tasks.continuous(t) == [(5, 9), (0, 3), (3, 5), (9, 10)]


def test_frozen_probabilities_are_pre_observation_in_expert_order():
    gate = Gate((), np.array([[0.45, 0.55]]), 0.94)
    trend = np.zeros((expanded(1) + 1, 2))
    trend[0] = [-1, 1]
    trend[2] = [0.1, -0.2]
    model = Model((None, None), np.array([1.2, 0.4]), gate, trend)
    y = np.repeat([-1.5, 1.5], 9)
    x = np.r_[0, y[:-1]][:, None]
    means, scales, prior, independent = bench.frozen(model, design(x, 0, y=y), y)
    np.testing.assert_allclose(independent, gate.probabilities(x))
    assert prior[4, 0] > 0.9
    dist = growing.GrowingMoE(model, [], lag=0).filter().predict_then_observe(x, y)
    np.testing.assert_allclose((means * prior).sum(1), dist.mean)
    np.testing.assert_allclose(
        growing._distribution(means, prior, scales).logpdf(y), dist.logpdf(y)
    )
    y[5:] += 8
    _, _, changed, _ = bench.frozen(model, design(x, 0, y=y), y)
    np.testing.assert_allclose(changed[:6], prior[:6])
    mapping = np.array([[0.1, 0.9], [0.9, 0.1]])
    assert bench.identify(mapping, np.array([1, 0]), prior)[-1]
    assert not bench.identify(mapping, np.array([0, 0]), prior).any()


def test_summary_requires_full_paired_folds(monkeypatch):
    monkeypatch.setattr(tasks, "LENGTH", {"office": 3})
    rows = []
    for lags in (True, False):
        for fold in range(3):
            for method in report.REFERENCE + report.CANDIDATE:
                y = np.array([0, 0, 1])
                predictions = y if method.endswith(("_fixed", "_reset")) else None
                stats = bench.score(y, y + fold, np.ones(3), y, predictions)
                rows.append(
                    {
                        "task": "office",
                        "method": method,
                        "start": fold * 3,
                        "fold": fold,
                        "lags": lags,
                        "changes": False,
                        "sha256": str(fold) * 64,
                        **stats,
                    }
                )
    data = pd.DataFrame(rows)
    summary = report.summarize(data, candidate=True)
    np.testing.assert_allclose(summary.rmse, np.sqrt(5 / 3))
    np.testing.assert_allclose(summary.balanced.dropna(), 1.0)
    with pytest.raises(ValueError, match="Missing or duplicate"):
        report.summarize(data.iloc[:-1], candidate=True)
    with pytest.raises(ValueError, match="Mismatched"):
        report.summarize(
            data.assign(sha256=lambda d: d.sha256.mask(d.method == "lgbm", "e" * 64)),
            candidate=True,
        )
    with pytest.raises(ValueError, match="Overlapping"):
        report.summarize(data.assign(start=1), candidate=True)


def test_change_target_uses_exactly_the_same_past_information():
    y = np.random.default_rng(1357).normal(size=9700)
    fold = next(tasks.windows("home", y[:, None], y))
    z, target = bench.inputs(fold, True, True)
    level, d1, d2 = z[:, -3:].T
    np.testing.assert_allclose(
        np.column_stack([level, level - d1, level - d1 - d2]), fold.lag
    )
    np.testing.assert_allclose(target + level, fold.y)
    np.testing.assert_allclose(d1[1:], target[:-1])
