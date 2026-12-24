"""Independent variance laws, occupancy-based retirement and causal checkpoints."""

import json

import numpy as np
import pytest
from lightgbm_moe import growing
from lightgbm_moe._growing_chain import Gate, Model
from lightgbm_moe._growing_online import _admit, _change
from lightgbm_moe._growing_variance import VarianceTree, precision
from lightgbm_moe._switching import PredictiveDistribution
from scipy.special import logsumexp
from scipy.stats import norm


def _two():
    gate = Gate((), np.array([[0.7, 0.3]]), 0.92)
    rules = (
        VarianceTree(((0, 0, 0.0),), np.array([1.5, 0.3])),
        VarianceTree(((0, 1, 0.0),), np.array([0.2, 0.9])),
    )
    trend = np.array([[2, -1], [1, 0], [0, 2]])
    return growing.GrowingMoE(Model((None, None), np.ones(2), gate, trend, rules), [])


def test_row_specific_mixture_keeps_experts_aligned_across_scale_crossings():
    m = _two()
    x = np.array([[-2, -2], [3, 1], [-3, 4]], dtype=float)
    y = np.array([0.1, 0.8, -1.2])
    d = m.predict_distribution(x)
    means, p, sigma = m.predict_experts(x), m.predict_proba(x), m.predict_scales(x)
    np.testing.assert_allclose(sigma, [[1.5, 0.2], [0.3, 0.9], [1.5, 0.9]])
    np.testing.assert_allclose(d.scales, np.sort(sigma, axis=1))
    np.testing.assert_allclose(d.mean, (means * p).sum(1))
    np.testing.assert_allclose(
        d.variance, (p * (means**2 + sigma**2)).sum(1) - d.mean**2
    )
    lp = norm.logpdf(y[:, None], loc=means, scale=sigma)
    np.testing.assert_allclose(d.logpdf(y), logsumexp(lp + np.log(p), axis=1))
    for block in (x, x[:1], x[:0]):
        one = m.predict_distribution(block)
        lo, hi = one.interval()
        np.testing.assert_allclose(one.cdf(lo), 0.05, atol=1e-12)
        np.testing.assert_allclose(one.cdf(hi), 0.95, atol=1e-12)
    for bad in (sigma, sigma[:1], sigma[:, :1], sigma * 0):
        with pytest.raises(ValueError, match="mixture"):
            PredictiveDistribution(d.mean, d.probabilities, bad, d.component_means)


def test_precision_preserves_mass_but_downweights_noisy_rows():
    w = np.array([[0.1, 0.9], [0.8, 0.2]])
    sigma = np.array([[1.0, 2.0], [2.0, 1.0]])
    weight = precision(w, sigma)
    np.testing.assert_allclose(weight.sum(0), w.sum(0))
    np.testing.assert_allclose((weight / w)[0] / (weight / w)[1], [4, 0.25])
    np.testing.assert_allclose(precision(w, sigma[0]), w)


def test_variance_alone_discovers_switches_before_observing_the_target(tmp_path):
    rng = np.random.default_rng(72100)
    x = rng.normal(size=(8480, 8))
    state = np.cumsum(rng.random(len(x)) < 0.035) % 2
    high = (x[:, 2] > 0) != state
    y = 0.55 * x[:, 0] + rng.normal(size=len(x)) * np.where(high, 1.28, 0.19)
    m = growing.fit(
        x[:3400],
        y[:3400],
        validation=(x[3400:4400], y[3400:4400]),
        calibration=(x[4400:5600], y[4400:5600]),
    )
    assert m.n_experts == 2
    assert all(m.history[-1]["variance_splits"])
    # Compare between-state structure before permitting the one-state
    # variance surface to explain the whole residual.
    assert m.history[1]["action"] == "split"
    assert any(
        e.get("seed") == "volatility" and e["accepted"] and e["variance_movement"]
        for e in m.history
    )
    test, truth = x[5600:], y[5600:]
    d = m.filter().predict_then_observe(test, truth)
    # An observable property of the next row, without matching hidden labels.
    assert ((d.probabilities[:, -1] > 0.5) == high[5600:]).mean() > 0.8
    assert (
        d.logpdf(truth).mean()
        > m.predict_distribution(test).logpdf(truth).mean() + 0.07
    )
    path = tmp_path / "noise.json"
    m.save_model(path)
    loaded = growing.GrowingMoE.load_model(path)
    np.testing.assert_allclose(loaded.predict_scales(test), m.predict_scales(test))
    other = truth.copy()
    other[20:] += 2
    issued = loaded.filter().predict_then_observe(test[:32], other[:32])
    np.testing.assert_allclose(d.std[:21], issued.std[:21], atol=1e-10)


def test_retirement_on_sustained_change_and_reuse_after_resume(tmp_path):
    rng = np.random.default_rng(72103)
    # Use known independent regressions to isolate admission and retirement.
    gate = Gate((), np.ones((1, 5)) / 5, 0.97)
    trend = np.vstack([np.zeros(5), 3 * np.eye(6, 5)])
    model = Model((None,) * 5, np.full(5, 0.45), gate, trend)
    m = growing.GrowingMoE(model, [])
    x = rng.normal(size=(640, 6))
    y = (
        3 * x[np.arange(len(x)), np.repeat([2, 5, 2], [128, 320, 192])]
        + rng.normal(size=len(x)) * 0.45
    )
    full = m.filter()
    d = full.predict_then_observe(x, y)
    events = [h for h in full.history if h["accepted"]]
    assert len(events) == 1
    e = events[0]
    assert e["action"] == "replace" and e["observed"] > 128
    assert e["retired"] == np.argmin(e["usage"]) != 2
    assert full.model.n_experts == 5 and d.probabilities.shape == (640, 5)
    assert np.mean((d.mean[320:448] - y[320:448]) ** 2) < 0.6
    assert np.mean((d.mean[-128:] - y[-128:]) ** 2) < 0.6
    stream = m.filter()
    path = tmp_path / "pending.json"
    for part in np.split(np.arange(len(y)), [29, 170, 262, 449]):
        result = stream.predict_then_observe(x[part], y[part])
        np.testing.assert_allclose(
            result.logpdf(y[part]), d.logpdf(y)[part], atol=1e-10
        )
        stream.save_model(path)
        stream = growing.GrowingFilter.load_model(path)
    np.testing.assert_allclose(stream._usage, full._usage)
    record = json.loads(path.read_text())
    path.write_text(json.dumps(dict(record, usage=[-1] * 5)))
    with pytest.raises(ValueError, match="usage"):
        growing.GrowingFilter.load_model(path)


def test_change_statistic_and_directional_admission():
    assert _change(np.ones(128)) is None
    assert _change(np.r_[np.ones(32), 16, np.ones(96)]) is None
    for amount in (0.1, 4.0):
        assert _change(np.r_[np.ones(32), np.full(72, amount)]) == 32
    gate = Gate((), np.array([[0.5, 0.5]]), 0, np.array([[0.1, 0.9], [0.8, 0.2]]))
    enlarged = _admit(gate, np.arange(2), 50)
    np.testing.assert_allclose(enlarged.matrix.sum(1), 1)
    assert enlarged.matrix[0, 1] > 0.85 and enlarged.matrix[1, 0] > 0.75
    assert enlarged.matrix[-1, -1] > 0.95


def test_v2_read_and_invalid_noise_tree():
    m = _two()
    record = json.loads(json.dumps(m._record()))
    old = dict(record, format="growing-moe-v2")
    del old["noise"], old["matrix"]
    loaded = growing.GrowingMoE._restore(old)
    np.testing.assert_equal(loaded.predict_scales([[1, 2]]), [[1, 1]])
    for bad in ([], [0, 2], [np.inf, 1], [1, 1, 2]):
        record["noise"][0]["levels"] = bad
        with pytest.raises(ValueError):
            growing.GrowingMoE._restore(record)
    record["noise"][0]["levels"] = [0.4, 2.0]
    for rule in ([1, 0, 0], [0, 2, 0], [0, 0, np.nan]):
        record["noise"][0]["rules"] = [rule]
        with pytest.raises(ValueError):
            growing.GrowingMoE._restore(record)
