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
