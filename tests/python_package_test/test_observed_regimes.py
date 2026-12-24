"""Causality and aggregation checks for the cached daily-series benchmark."""

import sys
from pathlib import Path

import numpy as np
import pytest
from lightgbm_moe import growing
from lightgbm_moe._growing_chain import Gate, Model
from lightgbm_moe._growing_memory import expanded

pd = pytest.importorskip("pandas")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples"))
import benchmark_observed_regimes as observed


def test_features_and_annual_splits_are_strictly_causal():
    close = np.exp(np.cumsum(np.linspace(-0.02, 0.03, 80)))
    x, y = observed.features(close)
    r = 100 * np.diff(np.log(close))
    np.testing.assert_allclose(x[0], [r[19], np.sqrt((r[:20] ** 2).mean())])
    np.testing.assert_array_equal(y, r[20:])
    np.testing.assert_array_equal(x[1:, 0], y[:-1])
    close[40:] *= 2
    changed, target = observed.features(close)
    assert target[19] != y[19]
    np.testing.assert_array_equal(x[:20], changed[:20])

    dates = np.repeat(np.arange(2010, 2025), 3)
    tests = []
    for year in observed.YEARS:
        a, v, c, t = observed.split(dates, year)
        assert np.all(dates[a] < year - 3)
        assert set(dates[v]) == {year - 3, year - 2}
        assert np.all(dates[c] == year - 1)
        assert np.all(dates[t] == year)
        np.testing.assert_array_equal(np.r_[a, v, c, t], np.flatnonzero(dates <= year))
        tests.append(t)
    np.testing.assert_array_equal(np.concatenate(tests), np.flatnonzero(dates >= 2018))


def test_reset_removes_only_state_memory():
    gate = Gate((), np.array([[0.6, 0.4]]), 0.9)
    trend = np.zeros((expanded(1) + 1, 2))
    trend[0] = [-2.0, 2.0]
    trend[2] = 1.0  # Both means depend on a feature available only with history.
    model = Model((None, None), np.array([0.7, 1.5]), gate, trend)
    m = growing.GrowingMoE(model, [], lag=0)
    y = np.resize([-2.0, -2.2, 2.5], 12)
    x = np.r_[0, y[:-1]][:, None]
    filtered, reset, _ = observed.replay(m, x, y)
    expected = m.filter().predict_then_observe(x, y)
    np.testing.assert_allclose(filtered.logpdf(y), expected.logpdf(y))
    np.testing.assert_allclose(reset.component_means, filtered.component_means)
    np.testing.assert_allclose(reset.component_means[2:, 0], y[:-2] - 2)
    np.testing.assert_allclose(reset.probabilities, m.predict_proba(x))
    assert not np.allclose(reset.probabilities, filtered.probabilities)
    changed = y.copy()
    changed[5:] += 7
    other, other_reset, _ = observed.replay(m, x, changed)
    np.testing.assert_allclose(other.mean[:6], filtered.mean[:6])
    np.testing.assert_allclose(other_reset.mean[:6], reset.mean[:6])


def test_report_rejects_missing_folds_and_pools_by_observation():
    rows = []
    for name, digest in observed.FILES.items():
        for i, year in enumerate(observed.YEARS, 1):
            row = {"series": name, "year": year, "dataset_sha256": digest, "test": i}
            for method in observed.METHODS:
                row[method + "_nll"] = i
                row[method + "_coverage90"] = 0.9
                row[method + "_rmse"] = i
            rows.append(row)
    scores = pd.DataFrame(rows)
    summary = observed.summarize(scores)
    n = np.arange(1, len(observed.YEARS) + 1)
    np.testing.assert_allclose(summary.nll, np.average(n, weights=n))
    np.testing.assert_allclose(summary.rmse, np.sqrt(np.average(n**2, weights=n)))
    with pytest.raises(ValueError, match="annual folds"):
        observed.summarize(scores.iloc[:-1])
    with pytest.raises(ValueError, match="fingerprint"):
        observed.summarize(scores.assign(dataset_sha256="changed"))
