"""Paired model and data checks for the mean-specialization benchmark."""

import sys
from pathlib import Path

import numpy as np
import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("lightgbm")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples"))
import benchmark_specialization as bench
import report_specialization as report
import specialization_tasks as tasks


def test_pollution_folds_respect_missing_measurements_and_future_labels():
    calendar = pd.date_range("2014-01-01", periods=4000, freq="h")
    data = pd.DataFrame(
        {
            "year": calendar.year,
            "month": calendar.month,
            "day": calendar.day,
            "hour": calendar.hour,
            "PM2.5": np.arange(len(calendar), dtype=float),
        }
    )
    data.loc[[1100, 2500], "PM2.5"] = np.nan
    folds = list(tasks._pollution(data))
    assert [d.origin for d in folds] == [3700, 2200, 800]
    for d in folds:
        np.testing.assert_array_equal(d.lag, d.y[:, None] - [1, 2, 3])
        assert len(d.y) - d.cuts[-1] == 300
    data.loc[3750:, "PM2.5"] += 5000
    first = next(tasks._pollution(data))
    t = first.cuts[-1] + 50
    np.testing.assert_array_equal(first.lag[: t + 1], folds[0].lag[: t + 1])
    assert first.fingerprint() != folds[0].fingerprint()


def test_aggregate_requires_paired_complete_trials(monkeypatch):
    monkeypatch.setattr(report, "SIZES", {"steel": 3})
    rows = []
    for fold in range(3):
        for method in bench.OLD + bench.NEW:
            rows.append(
                {
                    "task": "steel",
                    "fold": fold,
                    "sha256": str(fold) * 64,
                    "method": method,
                    "start": 3 * fold,
                    "n": 3,
                    "distinct": 0,
                    "experts": 1,
                    "sse": 3 * fold**2,
                    "sae": 3 * fold,
                    "nll_sum": 3.0,
                }
            )
    scores = pd.DataFrame(rows)
    np.testing.assert_allclose(report.summarize(scores).rmse, np.sqrt(5 / 3))
    with pytest.raises(ValueError, match="Incomplete"):
        report.summarize(scores.iloc[:-1])
    with pytest.raises(ValueError, match="Unpaired"):
        report.summarize(
            scores.assign(sha256=scores.sha256.mask(scores.method == "v5", "f" * 64))
        )
    with pytest.raises(ValueError, match="Overlapping"):
        report.summarize(scores.assign(start=0))
    with pytest.raises(ValueError, match="fixed-structure"):
        report.summarize(
            scores.assign(experts=scores.experts.mask(scores.method == "tied", 2))
        )
