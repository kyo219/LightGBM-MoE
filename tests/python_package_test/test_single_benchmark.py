"""Fast offline checks of the upstream LightGBM comparison."""

import sys
from pathlib import Path

import numpy as np
import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("lightgbm")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "examples"))

import benchmark_single as bench
import report_single as report


def test_history_is_causal_and_resets_at_gaps():
    x = np.arange(28.0).reshape(14, 2)
    y = np.arange(len(x)) + 100
    starts = np.arange(len(y)) == 10
    full = bench.history(x, y, starts)
    np.testing.assert_equal(full[9, 2:], [108, 107, 105, 101, *x[8]])
    assert np.isnan(full[[0, 10], 2:]).all()
    for i in range(len(y)):
        changed = y.copy()
        changed[i:] = -999
        np.testing.assert_equal(
            bench.history(x, changed, starts)[: i + 1], full[: i + 1]
        )
    np.testing.assert_equal(full[10:], bench.history(x[10:], y[10:], starts[10:]))


def test_refits_see_only_the_past_and_restart_at_each_gap(monkeypatch):
    monkeypatch.setattr(bench, "STEP", 2)
    monkeypatch.setattr(bench, "WINDOW", 5)
    fits = []

    def fit(x, y, choice):
        fits.append(list(y))
        np.testing.assert_equal(x[:, 0], y)
        return y[-1]

    monkeypatch.setattr(bench, "train_single", fit)
    monkeypatch.setattr(bench, "forecast", lambda model, x: np.full(len(x), model))
    train, test = np.arange(-2, 0), np.arange(10)
    actual = bench.rolling(
        -1, (), train[:, None], train, test[:, None], test, test == 7
    )
    np.testing.assert_equal(actual, [-1, -1, 1, 1, 3, 3, 5, -1, -1, 8])
    assert fits == [[-2, -1, 0, 1], [-1, 0, 1, 2, 3], [1, 2, 3, 4, 5], [-2, -1, 7, 8]]


def test_test_labels_do_not_steer_selection():
    rng = np.random.default_rng(47)
    x = rng.normal(size=(132, 3))
    y = x[:, 0] + rng.normal(size=len(x)) * 0.2
    parts = np.split(np.arange(len(y)), [60, 80, 110])
    starts = np.zeros(len(y), bool)

    def run(labels):
        return bench.evaluate(("stream", "office", 0), (x, labels, parts, starts))

    original = run(y)
    y[110:] += 20
    changed = run(y)
    for field in (
        "config",
        "rounds",
        "use_history",
        "ordered_config",
        "ordered_rounds",
    ):
        assert original[field] == changed[field]
    assert original["dataset_sha256"] != changed["dataset_sha256"]
    for model in ("default", "tuned", "moe", "ordered", "rolling", "filter"):
        assert original[model + "_rmse"] < changed[model + "_rmse"]


def test_reject_reused_or_reversed_rows():
    job = "stream", "office", 0
    x = np.ones((90, 1))
    a, b, c, t = np.split(np.arange(len(x)), [40, 60, 70])
    for parts in ((a, b, c, c), (a, b, c, t[::-1])):
        with pytest.raises(ValueError, match="Overlapping or out-of-order"):
            bench.evaluate(job, (x, x[:, 0], parts, np.zeros(len(x), bool)))


def test_pool_rows_before_weighting_tasks_equally():
    data = pd.DataFrame({"test": [1, 3], "m_rmse": [1.0, 3.0], "m_mae": [1.0, 2.0]})
    assert report.pooled(data, "m", "rmse") == pytest.approx(np.sqrt(7))
    assert report.pooled(data, "m", "mae") == 1.75
    assert report.counts([0.98, 1 + 1e-10, 1.2]) == (1, 1, 1)


def test_published_tables_cover_the_full_plan():
    root = ROOT / "bench_results" / "single_lgbm"
    data = pd.read_csv(root / "folds.csv")
    report.validate(data)
    table = report.compare(data)
    pd.testing.assert_frame_equal(table, pd.read_csv(root / "tasks.csv"), rtol=1e-10)
    pd.testing.assert_frame_equal(
        report.summarize(table), pd.read_csv(root / "summary.csv"), rtol=1e-10
    )
    with pytest.raises(ValueError, match="exactly once"):
        report.validate(pd.concat([data.iloc[1:], data.iloc[1:2]]))
    with pytest.raises(ValueError, match="Invalid filter"):
        report.validate(data.assign(filter_rmse=np.nan))
