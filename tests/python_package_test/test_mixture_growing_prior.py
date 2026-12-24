"""Isolate the intercept update using a known volatility gate."""

from dataclasses import replace

import numpy as np
from lightgbm_moe._growing_chain import Gate, Model
from lightgbm_moe._growing_innovation import _lag_losses
from lightgbm_moe._growing_memory import design
from lightgbm_moe._growing_prior import prior_shift, shifted


def _blocks(strength=0.3, bias=0.0):
    rng = np.random.default_rng(0)
    direction = 1 - 2 * (np.cumsum(rng.random(3400) < 0.03) % 2)
    noise = rng.normal(size=len(direction)) * np.where(direction > 0, 1.0, 0.25)
    values = np.r_[0, np.cumsum(strength * direction + bias + noise)]
    x, y = values[:-1, None], values[1:]
    trend = np.zeros((10, 2))
    trend[1] = 1.0
    model = Model(
        (None, None),
        np.array([0.25, 1.0]),
        Gate((), np.array([[0.5, 0.5]]), 0.94),
        trend,
    )
    return model, [
        (design(x[start:stop], 0, y=y[start:stop]), y[start:stop])
        for start, stop in ((0, 800), (800, 1600), (1600, 3400))
    ]


def test_persistent_volatility_contrast():
    model, (valid, cal, test) = _blocks()
    history = [{"trees": 0}]
    shift = prior_shift(model, valid, cal, history=history)
    assert history[-1]["accepted"]
    assert shift[0] < 0 < shift[1]
    fitted = shifted(model, shift)
    np.testing.assert_array_equal(fitted.trend[1:], model.trend[1:])
    base, _ = _lag_losses(model, *test)
    improved, _ = _lag_losses(fitted, *test)
    wrong, _ = _lag_losses(shifted(model, -shift), *test)
    assert improved.sum() < base.sum() < wrong.sum()
    reset = replace(fitted, gate=replace(fitted.gate, stay=0))
    np.testing.assert_allclose(_lag_losses(reset, *test)[0], base, atol=1e-12)
    assert prior_shift(reset, valid, cal, history=history) is None


def test_common_bias_does_not_justify_specialization():
    for bias in (0, 0.4):
        model, (valid, cal, _) = _blocks(0, bias)
        history = [{"trees": 0}]
        assert prior_shift(model, valid, cal, history=history) is None
        assert history[-1]["action"] == "prior_shift"
        assert not history[-1]["accepted"]
        if bias:
            assert history[-1]["gain"] > 0 and history[-1]["reduction"] > 0
            assert history[-1]["centered"] < 0
