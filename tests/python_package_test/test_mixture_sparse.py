"""Single-slope discovery and consolidation of local regressions."""

import json

import numpy as np
import pytest
from lightgbm_moe._additive import (
    _Additive,
    _design,
    _Gate,
    _residual_specialist,
)
from lightgbm_moe._sparse import _directions, _finish, _merge, _transfer

from ._moe_controls import _dense_fit, _fit_experts, _iterative_fit


def _six(task, seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(10000, 14))
    y = x[:, 13] + rng.normal(scale=0.5, size=len(x))
    for j in range(6):
        y += (
            (x[:, j] > (1.35 if task == "tails" else 0.9))
            * x[:, j + 6]
            * (4 if task == "tails" else 1)
        )
    if task == "weak":
        y += (
            4 * ((x[:, 9] > 0.5) & (x[:, 10] < 0.2))
            + 3 * (x[:, 8] > 1)
            - 6.0 * (x[:, 12] > 0.3)
        )
    kwargs = {
        "validation": (x[5000:6500], y[5000:6500]),
        "calibration": (x[6500:8000], y[6500:8000]),
    }
    return x, y, kwargs


def test_no_initial_local_regression_can_find_weak_slopes():
    x, y, kwargs = _six("weak", 46001)
    model = _fit_experts(x[:5000], y[:5000], **kwargs, local=False)
    assert "joint" not in model.weights
    _residual_specialist(model, x[:5000], y[:5000], **kwargs)
    before = model.predict(x[8000:])
    assert not model.gates
    _finish(model, x[:5000], y[:5000], **kwargs)
    effects = {
        (h["rule"][0], h["slope"])
        for h in model.history
        if h["retained"] and abs(h["rule"][1] - 0.9) < 0.02
    }
    assert {(j, j + 6) for j in range(6)} <= effects
    assert np.all(np.count_nonzero(model.coefficients[1:], axis=1) == 1)
    assert np.linalg.norm(y[8000:] - model.predict(x[8000:])) < 0.9 * np.linalg.norm(
        y[8000:] - before
    )


@pytest.mark.parametrize("seed,action", [(46000, "merge"), (46001, "absorb")])
def test_consolidate_dense_and_sparse_experts(tmp_path, seed, action):
    x, y, kwargs = _six("tails", seed)
    before = _dense_fit(x[:5000], y[:5000], **kwargs)
    model = _iterative_fit(x[:5000], y[:5000], **kwargs)
    assert model.evolution[-1]["action"] == "stop"
    assert (
        sum(h["retained"] for h in model.history)
        == len(model.gates)
        == model.evolution[-1]["count"]
    )
    events = model.evolution[len(before.evolution) - 1 : -1]
    assert events[-1]["action"] == action
    if action == "merge":
        assert len(before.gates) == 7 and len(model.gates) == 6
        assert events[-1]["exact"]
        np.testing.assert_allclose(model.predict(x), before.predict(x), atol=1e-12)
    else:
        assert sum(e["action"] == "absorb" for e in events) == 3
        assert len(model.gates) == 7
        assert all(
            not model.history[e["removed"]]["retained"]
            for e in events
            if e["action"] == "absorb"
        )
        gain = (y - before.predict(x)) ** 2 - (y - model.predict(x)) ** 2
        assert gain[8000:].mean() > 0
        for ix, key in [(slice(5000), "training"), (slice(5000, 8000), "pooled")]:
            assert sum(e[key + "_mse_gain"] for e in events) == pytest.approx(
                gain[ix].mean()
            )
    path = tmp_path / "sparse.json"
    path.write_text(json.dumps(model._record(), allow_nan=False))
    restored = _Additive._restore(json.loads(path.read_text()))
    assert restored.history == model.history
    assert restored.evolution == model.evolution
    np.testing.assert_allclose(restored.contributions(x), model.contributions(x))


def _two_steps(a, b):
    return _Additive(
        np.zeros(2),
        np.ones(2),
        np.array([[0.0, 0.5, 1.0], [0.0, 3.0, 2.0], [0.0, -2.0, 1.0]]),
        [_Gate("region", ((a,), False)), _Gate("region", ((b,), False))],
        {},
        [{"gate": "region", "retained": True} for _ in range(2)],
        {},
    )


@pytest.mark.parametrize("right", [True, False])
@pytest.mark.parametrize("other", [True, False])
def test_exact_merge_preserves_values_at_and_around_cut(right, other):
    model = _two_steps((0, 0.0, right), (0, 0.0, other))
    x = np.tile([[-1.0, 1.0], [0.0, 4.0], [1.0, -2.0]], (40, 1))
    z = _design(x, model.center, model.scale)
    before = model.predict(x)
    _merge(model, x, z, np.zeros(len(x)), start=40, split=40)
    assert len(model.gates) == 1
    assert model.evolution[0]["exact"]
    np.testing.assert_allclose(model.predict(x), before)
    np.testing.assert_allclose(model.predict(x, calibrated=False), before)


@pytest.mark.parametrize("conflict", [True, False])
def test_distinct_cuts_need_evidence_in_each_set(conflict):
    model = _two_steps((0, -0.3, True), (0, 0.3, True))
    x = np.tile([[-1.0, 1.0], [0.0, 3.0], [1.0, -2.0]], (60, 1))
    z = _design(x, model.center, model.scale)
    before = model.predict(x)
    target = before + (np.abs(x[:, 0]) < 0.3) * (z @ model.coefficients[2])
    if conflict:
        target[120:] = before[120:]
    _merge(model, x, z, target - before, start=60, split=60)
    if conflict:
        assert len(model.gates) == 2
        np.testing.assert_allclose(model.predict(x), before)
    else:
        assert len(model.gates) == 1
        assert not model.evolution[-1]["exact"]
        np.testing.assert_allclose(model.predict(x), target)


def test_slope_search_respects_ties_and_rejects_single_row():
    rng = np.random.default_rng(403)
    x = rng.normal(size=(500, 3))
    x[:, 0] = x[:, 0] > 0.3
    z = _design(x, np.zeros(3), np.ones(3))
    error = x[:, 0] * x[:, 1]
    assert next(_directions(x, z, error, set())) == ((0, 0.5, True), 1)
    assert not list(_directions(np.ones_like(x), z, error, set()))
    assert _transfer(np.r_[100.0, np.zeros(100)], np.zeros(101)) == 0
    assert _transfer(np.ones(101), np.full(101, 0.9999)) == 0
