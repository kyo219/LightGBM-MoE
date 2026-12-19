"""Protocol checks for the regression benchmark. No network access is required."""

import csv
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples"))

import benchmark as bench  # noqa: E402
import benchmark_expert_updates as updates  # noqa: E402
import benchmark_report as report  # noqa: E402
import benchmark_tasks as tasks  # noqa: E402


def test_clock_based_lags_survive_missing_hours():
    times = np.arange(np.datetime64("2011-01-01T00"), np.datetime64("2013-01-01T00"), np.timedelta64(1, "h"))
    ids = np.arange(len(times))
    mask = ids != 9000
    d = tasks.demand(times[mask], ids[mask], True)
    assert 9024 not in d.y
    np.testing.assert_array_equal(d.x[:, -4:], d.y[:, None] - [24, 48, 168, 336])
    for split in d.splits:
        for train, test in [*split.inner, (split.train, split.test)]:
            assert d.y[train].max() < d.y[test].min() - 24


def test_no_overlap_between_groups():
    groups = np.repeat(np.arange(25), 3)
    data = tasks.grouped(np.column_stack([groups, np.arange(len(groups))]), groups[:, None])
    tests = []
    for s in data.splits:
        tests.extend(s.test)
        for train, valid in s.inner:
            assert set(train) | set(valid) == set(s.train)
            assert not set(groups[train]) & set(groups[valid])
        assert not set(groups[s.train]) & set(groups[s.test])
    assert sorted(tests) == list(range(len(groups)))


def test_corrupted_file_fails_before_parsing(tmp_path, monkeypatch):
    monkeypatch.setattr(tasks, "CACHE", tmp_path)
    (tmp_path / "275.zip").write_bytes(b"not the pinned archive")
    with pytest.raises(ValueError, match="Unexpected UCI"):
        tasks.archive("bike")


@pytest.mark.parametrize("name", [*tasks.SOURCES, *tasks.AUDIT])
def test_cached_protocol(name):
    if not (tasks.CACHE / ((tasks.SOURCES | tasks.AUDIT)[name][0].split("/")[0] + ".zip")).exists():
        pytest.skip("UCI cache not present")
    if name in ("concrete", "plant"):
        pytest.importorskip("xlrd" if name == "concrete" else "openpyxl")
    data = tasks.load(name)
    assert (
        data.x.shape
        == {
            "plant": (9568, 4),
            "abalone": (4177, 9),
            "wine": (6497, 12),
            "yacht": (308, 6),
            "concrete": (1030, 8),
            "airfoil": (1503, 5),
            "bike": (16553, 7),
            "power": (51408, 7),
            "turbine": (36733, 9),
        }[name]
    )
    assert len(data.splits) == bench.FOLDS.get(name, 5)
    seen = set()
    for split in data.splits:
        assert not seen.intersection(split.test)
        seen.update(split.test)
        assert not set(split.train).intersection(split.test)
        assert len(split.blocks) == len(split.test) > 0
        for fit, valid in split.inner:
            assert len(fit)
            assert len(valid)
            assert not set(fit).intersection(valid)
            assert (set(fit) | set(valid)) <= set(split.train)
            if name in bench.FOLDS:
                assert max(fit) < min(valid) < min(split.test)


def test_search_checks_caps_and_breaks_ties():
    scores = np.ones((len(bench.GRID), len(bench.CHECKPOINTS)))
    scores[-1, -1] = 0.5
    assert bench.choose(scores, 512)[:2] == (1, 128)
    assert bench.choose(scores, 4096)[:2] == (0.5, 4096)
    assert [bench.cost(m, 8) for m in bench.MODELS] == [8, 16, 20]


@pytest.mark.parametrize("method", bench.MODELS)
def test_checkpoint_agrees_with_fresh_fit_and_ignores_test_labels(method):
    data = tasks.control("switch", 1801)
    split = data.splits[0]
    config = (8, 0.15, 5)
    scores = bench.curve(method, config, data, split.train, split.test, center=True)
    choice = (0.0, 512, config)
    pred, stats = bench.fit(method, data, split, choice, center=True)
    assert stats["leaves"] <= 512
    assert np.sqrt(np.mean((pred[method] - data.y[split.test]) ** 2)) == pytest.approx(scores[2])
    data.y[split.test] += 10000
    changed, _ = bench.fit(method, data, split, choice, center=True)
    for key in pred:
        np.testing.assert_allclose(pred[key], changed[key])


def test_report_pools_rows_and_resamples_pairs():
    rows = [{"test": 3, "rmse": 1.0, "mae": 1.0}, {"test": 1, "rmse": 3.0, "mae": 3.0}]
    assert report.pool(rows, "rmse") == pytest.approx(np.sqrt(3))
    assert report.pool(rows, "mae") == pytest.approx(1.5)
    blocks = [np.array([[4.0, 1.0], [100.0, 25.0]]), np.array([[36.0, 9.0]])]
    np.testing.assert_allclose(report.paired_intervals(blocks, repeats=70), [[100], [100]])


def test_full_pipeline_without_network(tmp_path, monkeypatch):
    monkeypatch.setattr(bench, "GRID", ((8, 0.15, 5),))
    monkeypatch.setattr(bench, "CHECKPOINTS", (128, 256, 512))
    monkeypatch.setattr(bench, "CAPS", (512,))
    bench.evaluate("rare", 0, tmp_path)
    report.report(tmp_path, tmp_path, [("rare", 0)], bench.GRID, bench.CHECKPOINTS)
    with (tmp_path / "folds.csv").open() as f:
        rows = {r["method"]: r for r in csv.DictReader(f)}
    chosen = min(("single", "moe"), key=lambda m: float(rows[m]["inner_rmse"]))
    assert chosen == rows["selected"]["selected"]
    assert rows[chosen]["rmse"] == rows["selected"]["rmse"]
    assert float(rows["moe"]["rare_rmse"]) > 0


def test_cli_uses_task_ids_for_report(monkeypatch, tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    # Keep the miniature grid in this process and exercise real Future objects.
    monkeypatch.setattr(bench, "ProcessPoolExecutor", ThreadPoolExecutor)
    monkeypatch.setattr(bench, "GRID", ((8, 0.15, 5),))
    monkeypatch.setattr(bench, "CHECKPOINTS", (128,))
    monkeypatch.setattr(bench, "CAPS", (128,))
    monkeypatch.setattr(bench, "FOLDS", {"null": 1})
    monkeypatch.setattr(sys, "argv", ["benchmark.py", "--tasks", "null", "--center", "--output", str(tmp_path)])
    bench.main()
    with (tmp_path / "centered" / "summary.csv").open() as f:
        row = next(csv.DictReader(f))
    assert row["task"] == "null"
    assert row["folds"] == "1"


def test_ablation_allocations_include_every_tree():
    for cap in bench.CHECKPOINTS:
        for leaves, _, _ in bench.GRID:
            full = bench.cost("moe", leaves)
            prefix, rounds = updates.allocation("prefix", leaves, cap)
            assert prefix >= 1
            assert rounds >= 1
            assert cap - full < prefix * leaves + rounds * full <= cap
            _, rounds = updates.allocation("alternate", leaves, cap)
            used = min(rounds, 5) * full + max(rounds - 5, 0) * (leaves + 5)
            assert used <= cap < used + (full if rounds < 5 else leaves + 5)


def test_prefix_curve_retrains_residuals_for_each_checkpoint():
    data = tasks.control("switch", 1801)
    split = data.splits[0]
    args = ("prefix", bench.GRID[0], data, split.train, split.test)
    curve = list(updates.curve(*args, budgets=[128, 256]))
    for cap, (error, _, _) in zip([128, 256], curve, strict=True):
        fresh, _, _ = next(updates.curve(*args, budgets=[cap]))
        np.testing.assert_allclose(error, fresh)
