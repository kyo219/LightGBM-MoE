"""Regression tests for the experimental additive corrections."""

import numpy as np
import pytest
from lightgbm_moe.local_growth import Expert, Linear, LocalModel, fit, stable_gain


def dataset(kind):
    rng = np.random.default_rng(9201)
    x = rng.normal(size=(6000, 7))
    active = x[:, 0] > 1.5
    y = 3 * x[:, 1] + x[:, 2] + 0.5 * rng.normal(size=len(x))
    if kind == "local":
        y[active] += 3 * x[active, 1:].sum(1)
    if kind == "xor":
        y += 5 * (x[:, 0] * x[:, 4] < 0) * x[:, 5]
    return x, y


@pytest.mark.parametrize(("kind", "expert"), [("local", Linear), ("xor", Expert)])
def test_grows_and_reloads(kind, expert, tmp_path):
    x, y = dataset(kind)
    args = x[:4000], y[:4000], x[4000:5000], y[4000:5000]
    m = fit(*args, stages=5)
    baseline = fit(*args, stages=5, local=False)
    assert not baseline.experts
    assert any(isinstance(e, expert) for e in m.experts)
    test = x[5000:]
    pred = m.predict(test)
    assert np.mean((pred - y[5000:]) ** 2) < np.mean(
        (baseline.predict(test) - y[5000:]) ** 2
    )
    np.testing.assert_allclose(pred, m.contributions(test).sum(axis=1), atol=1e-12)
    for e in m.experts:
        w = e.weight(test)
        assert np.all((0 <= w) & (w <= 1))
        assert np.all(e.predict(test)[w == 0] == 0)
    path = tmp_path / "model.json"
    m.save_model(path)
    restored = LocalModel.load_model(path)
    assert restored.history == m.history
    np.testing.assert_allclose(
        restored.contributions(test), m.contributions(test), atol=1e-12
    )


def test_zero_residual_and_invalid_shapes():
    x, y = dataset("null")
    model = fit(x[:200], np.ones(200), x[200:300], np.ones(100))
    assert not model.experts
    assert model.history[0]["choice"] == "stop"
    np.testing.assert_allclose(model.predict(x[:3]), 1)
    with pytest.raises(ValueError):
        model.predict(x[:3, :2])
    with pytest.raises(ValueError):
        fit(x[:200], y[:200, None], x[200:300], y[200:300])
    with pytest.raises(ValueError):
        fit(x[:200], y[:200], x[200:300], y[200:300], stages=-1)


def test_rejects_concentrated_gain():
    weights = np.tile([0.0, 1.0], 120)
    reference = np.ones(240)
    assert stable_gain(reference, reference * (1 - weights), weights)
    assert not stable_gain(reference, reference * (1 - weights), np.ones(240))
    candidate = reference.copy()
    candidate[:20] = 0
    assert not stable_gain(reference, candidate, weights)


def test_prune_only_local_corrections_and_preserve_history(tmp_path):
    x, y = dataset("local")
    model = fit(x[:4000], y[:4000], x[4000:5000], y[4000:5000], stages=5)
    assert model.experts
    test = x[5000:]
    before = model.predict(test)
    keep = model.prune(test, before, tolerance=0.0)
    assert len(keep.experts) == len(model.experts)
    np.testing.assert_allclose(keep.predict(test), before)
    # Give the model a calibration set where the local terms are redundant.
    target = before - sum(e.predict(test) for e in model.experts)
    reduced = model.prune(test, target)
    assert not reduced.experts
    assert len(model.blocks) - len(reduced.blocks) == len(model.experts)
    assert not any(h.get("removed") for h in model.history)
    assert sum(h.get("removed", False) for h in reduced.history) == len(model.experts)
    np.testing.assert_allclose(reduced.predict(test), target, atol=1e-12)
    path = tmp_path / "pruned.json"
    reduced.save_model(path)
    reloaded = LocalModel.load_model(path).prune(test, target)
    np.testing.assert_allclose(reloaded.predict(test), target, atol=1e-12)
    with pytest.raises(ValueError):
        model.prune(test, target, tolerance=-0.1)
    with pytest.raises(ValueError):
        model.prune(test[:2], target[:2])


def test_prune_respects_cumulative_and_half_window_limits():
    x = np.ones((100, 2))
    initial = fit(x, np.zeros(100), x, np.zeros(100), stages=0).initial

    def constant_region(bias):
        return Linear(0, 0.0, True, np.zeros(2), np.ones(2), np.array([0.0, 0.0, bias]))

    expert = constant_region(0.06)
    m = LocalModel(
        initial,
        [expert, expert],
        [{"choice": "local_linear", "stage": i} for i in (1, 2)],
    )
    # A single deletion increases MSE by 0.36%, two by 1.44%.
    y = m.predict(x) + np.tile([-1.0, 1.0], 50)
    assert len(m.prune(x, y).experts) == 1
    # A near-zero total change may conceal a large loss in the second half.
    y = m.predict(x) + np.repeat([-1.0, 1.0], 50)
    assert len(m.prune(x, y).experts) == 2


def test_checkpoint_can_undo_ordinary_trees_after_expert(tmp_path):
    x, y = dataset("local")
    m = fit(x[:4000], y[:4000], x[4000:5000], y[4000:5000], stages=5)
    test = x[5000:]
    assert m.history[0]["choice"] == "local_linear"
    assert any(h["choice"] == "trees" for h in m.history[1:])
    target = m.contributions(test)[:, :2].sum(axis=1)
    kept = m.checkpoint(test, target)
    assert len(kept.blocks) == len(kept.experts) == 1
    assert len(m.blocks) > 1
    np.testing.assert_allclose(kept.predict(test), target)
    assert not any(h.get("removed") for h in m.history)
    path = tmp_path / "prefix.json"
    kept.save_model(path)
    restored = LocalModel.load_model(path)
    only_shared = restored.checkpoint(test, restored.contributions(test)[:, 0])
    assert len(only_shared.blocks) == 0
    assert not only_shared.prune(test, target).experts
