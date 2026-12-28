"""Verify structural inheritance on independent rows without external datasets."""

import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pandas")
pytest.importorskip("lightgbm")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples"))
from benchmark_inherit import abrupt, learn, tr, transform


def test_abrupt_distinguishes_a_jump_from_a_slope():
    x = np.linspace(-1, 1, 200)
    k = np.array([100])
    t = np.array([0.0])
    r = 3 * x + 0.01 * np.sin(np.arange(len(x)))
    assert not abrupt(x, r, k, t, 20)[0]
    assert abrupt(x, r + 2 * (x > 0), k, t, 20)[0]


def test_steps_are_learned_from_training_rows_and_reused():
    rng = np.random.default_rng(10492)
    x = rng.normal(size=(1200, 3))
    y = (
        2 * x[:, 1]
        + 6 * (x[:, 0] > 0.1)
        - 4 * (x[:, 2] < -0.25)
        + rng.normal(size=len(x)) * 0.2
    )
    terms, _ = learn(x, y, local=True)
    assert {j for kind, j, t in terms if kind == "step"} == {0, 2}
    order = rng.permutation(len(x))
    permuted, _ = learn(x[order], y[order], local=True)
    assert terms == permuted
    np.testing.assert_array_equal(
        transform(x, terms)[order], transform(x[order], terms)
    )
    assert learn(x, np.ones(len(x)), local=True)[0] == []


def test_first_term_matches_direct_ridge_fit():
    rng = np.random.default_rng(82)
    x = rng.normal(size=(200, 2)).round(1)
    y = np.maximum(x[:, 1] - 0.2, 0) * 4 + x[:, 0] + rng.normal(size=len(x)) * 0.2
    terms, _ = learn(x, y)
    losses = []
    for j, col in enumerate(x.T):
        values = np.unique(col)
        for t in (values[1:] + values[:-1]) * 0.5:
            if min((col > t).sum(), (col <= t).sum()) < 40:
                continue
            for kind in ("step", "hinge"):
                term = (kind, j, t)
                _, z, _, _ = tr._basis(transform(x, [term]), history=False)
                b = np.linalg.solve(z.T @ z + np.eye(z.shape[1]), z.T @ (y - y.mean()))
                losses.append((((y - y.mean() - z @ b) ** 2).sum() + b @ b, term))
    assert terms[0] == min(losses)[1]
    assert terms[0][0] == "hinge"
