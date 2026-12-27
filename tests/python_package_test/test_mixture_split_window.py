"""Check slope discovery without external data or expert labels at fit time."""

import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pandas")
pytest.importorskip("lightgbm")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples"))
import benchmark_split_window as window


def test_slope_gain_removes_group_intercepts():
    x = np.linspace(-1, 1, 100)
    z = np.tile(x, 2)[:, None]
    side = np.repeat([True, False], 100)
    errors = np.column_stack((z[:, 0], z[:, 0] * np.where(side, 1, -1)))
    scores = window.slope_gain(z, errors, side)
    np.testing.assert_allclose(
        scores, window.slope_gain(z, errors + side[:, None] * 20, ~side)
    )
    assert scores[0] <= 0 and scores[1] > 0.95


def test_cross_cut_keeps_ties_together():
    z = np.column_stack((np.repeat([-1, 1], 100), np.tile(np.linspace(-1, 1, 100), 2)))
    z /= z.std(0)
    j, i = window.cross_cut(z, z[:, 0] * z[:, 1])
    assert j == 0
    np.testing.assert_array_equal(z[:, j] > z[i, j], z[:, 0] > 0)
    assert window.cross_cut(np.ones_like(z), z[:, 0]) is None


def test_interior_candidate_uses_only_training_rows():
    x, y, (a, b, _, _), state = window.sample("axis", 17404)
    root = window.tr._root(x[a], y[a], x[b], y[b])
    results = window.discover(x[a], y[a], root)
    _, at, (_, side) = results["window"]
    assert 0 < at < root.lengths()[0]
    assert abs(2 * np.mean(side == state[a]) - 1) > 0.95
    for key in ("zero", "late"):
        if key in results:
            assert abs(2 * np.mean(results[key][2][1] == state[a]) - 1) < 0.5
