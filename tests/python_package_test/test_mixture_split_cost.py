"""Test the discontinuity fit and the matched expert replay."""

import sys
from pathlib import Path

import numpy as np
import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("lightgbm")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "examples"))
from audit_split_cost import replay, setup
from benchmark_split_cost import jump, tr


def test_jump_matches_explicit_ridge_with_ties():
    rng = np.random.default_rng(23)
    x = rng.normal(size=(300, 3)).round(1)
    y = 3 * x[:, 0] + 7 * (x[:, 0] > 0.3) + rng.normal(size=len(x))
    j, t, beta = jump(x, y)
    _, z, _, _ = tr._basis(x, history=False)
    fits = []
    for col in range(x.shape[1]):
        for cut in np.unique(x[:, col]):
            side = x[:, col] > cut
            if min(side.sum(), (~side).sum()) < 40:
                continue
            design = np.column_stack((z, side - side.mean()))
            coef = np.linalg.solve(
                design.T @ design + np.eye(4), design.T @ (y - y.mean())
            )
            loss = np.sum((y - y.mean() - design @ coef) ** 2) + coef @ coef
            fits.append((loss, col, cut, coef[-1]))
    _, col, cut, height = min(fits)
    assert col == j
    np.testing.assert_array_equal(x[:, j] > t, x[:, col] > cut)
    np.testing.assert_allclose(beta, height)
    assert jump(x, np.ones(len(x))) is None


def test_freezing_replay_preserves_gate_and_rounds():
    rng = np.random.default_rng(70)
    x = rng.normal(size=(500, 3))
    y = np.where(x[:, 0] > 0, 3, -3) * x[:, 1] + rng.normal(size=len(x))
    gate, gamma = setup(x, x[:, 0] > 0)
    frozen = replay(x, y, gate, gamma, 4, 0)
    updated = replay(x, y, gate, gamma, 4, 10)
    assert frozen.gate is gate
    assert updated.gate is not gate
    assert frozen.lengths() == updated.lengths() == [4, 4]


def test_matched_replay_reproduces_previous_means():
    folder = ROOT / "bench_results"
    saved = (
        pd.read_csv(folder / "split_window/oracle.csv")
        .set_index(["task", "fold"])
        .sort_index()
    )
    replayed = pd.read_csv(folder / "split_cost/replay.csv")
    em = replayed[replayed.method == "em"].set_index(["task", "fold"]).sort_index()
    pd.testing.assert_index_equal(saved.index, em.index)
    np.testing.assert_allclose(saved.forced_rmse, em.rmse)
    np.testing.assert_array_equal(saved.trees, em.rounds)
