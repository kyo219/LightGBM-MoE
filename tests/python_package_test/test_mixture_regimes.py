"""Joint regression mixtures must learn distinct functions and filter without lookahead."""

import inspect
import itertools
import json

import lightgbm_moe as lgb
import numpy as np
import pytest
from lightgbm_moe._regime_model import _Branch
from lightgbm_moe._regimes import _fit_two_state, _smooth
from lightgbm_moe._switching import _forward
from scipy.stats import norm


def _series(kind):
    rng = np.random.default_rng(6)
    x = rng.normal(size=(9000, 5))
    state = np.cumsum(rng.random(len(x)) < 0.04) % 2
    means = np.column_stack([2 * x[:, 1] + x[:, 2], -3 * x[:, 1] + x[:, 2]])
    if kind == "visible":
        state = (x[:, 0] > 0.1).astype(int)
    if kind == "curves":
        means[:, 0] = 3 * np.sin(2 * x[:, 2])
        means[:, 1] = np.where(x[:, 3] > 0.2, 3.0, -3.0)
    if kind == "shared":
        means[:, 1] = means[:, 0]
    y = means[np.arange(len(x)), state] + np.where(state, 1.0, 0.25) * rng.normal(
        size=len(x)
    )
    return x, y, state, means


def _fit(kind):
    x, y, state, means = _series(kind)
    model = _fit_two_state(
        x[:4000],
        y[:4000],
        validation=(x[4000:5000], y[4000:5000]),
        calibration=(x[5000:7000], y[5000:7000]),
    )
    model = lgb.MoERegressor(
        _Branch("pair", model), _Branch("pair", model, ordered=True), []
    )
    return model, x[7000:], y[7000:], state[7000:], means[7000:]


def test_asymmetric_distribution_uses_both_means():
    p = np.array([[0.8, 0.2], [0.1, 0.9], [1.0, 0.0]])
    m = np.array([[-5, 15], [4, -9], [0, 100]])
    s = np.array([1.0, 3.0])
    mean = (p * m).sum(axis=1)
    d = lgb.PredictiveDistribution(mean, p, s, m)
    np.testing.assert_allclose(d.variance, (p * (s**2 + m**2)).sum(axis=1) - mean**2)
    y = np.array([13.0, -8.0, 0.0])
    np.testing.assert_allclose(
        np.exp(d.logpdf(y)), (p * norm.pdf(y[:, None], m, s)).sum(axis=1)
    )
    np.testing.assert_allclose(d.cdf(y), (p * norm.cdf(y[:, None], m, s)).sum(axis=1))
    lo, hi = d.interval()
    assert not np.allclose((lo + hi) / 2, mean)
    np.testing.assert_allclose(d.cdf(lo), 0.05, atol=1e-10)
    np.testing.assert_allclose(d.cdf(hi), 0.95, atol=1e-10)
    for invalid in (m + 1, m[:1], m * np.nan):
        with pytest.raises(ValueError, match="component means"):
            lgb.PredictiveDistribution(mean, p, s, invalid)


def test_training_smoother_matches_enumerated_states_and_resets():
    g, rho = 0.3, 0.8
    likelihood = np.array([[0.8, 0.2], [0.2, 0.4], [0.3, 0.7], [0.9, 0.1]])
    prior, _ = _forward(np.full(4, g), likelihood, rho, None)
    posterior = (
        prior
        * likelihood[:, 1]
        / ((1 - prior) * likelihood[:, 0] + prior * likelihood[:, 1])
    )
    # Draw either state afresh (0/1), or copy the last state (2).
    paths, mass = [], []
    for first in range(2):
        for actions in itertools.product(range(3), repeat=3):
            states = [first]
            probability = (g if first else 1 - g) * likelihood[0, first]
            for i, action in enumerate(actions, 1):
                states.append(states[-1] if action == 2 else action)
                probability *= [(1 - rho) * (1 - g), (1 - rho) * g, rho][
                    action
                ] * likelihood[i, states[-1]]
            paths.append([*states, first + actions.count(1), actions.count(2)])
            mass.append(probability)
    expected = np.average(paths, axis=0, weights=mass)
    r, gate, persistence = _smooth(prior, posterior, g, rho)
    np.testing.assert_allclose(r, expected[:4])
    assert gate == pytest.approx((expected[4] + 0.5) / (5 - expected[5]))
    assert persistence == pytest.approx((expected[5] + 0.5) / 4)


@pytest.mark.parametrize("kind", ["visible", "hidden", "curves"])
def test_recover_regressions_and_resume_causal_filter(kind, tmp_path):
    model, x, y, state, means = _fit(kind)
    out = model.filter().predict_then_observe(x, y)
    assert np.mean(out.probabilities.argmax(axis=1) == state) > 0.88
    assert np.sqrt(np.mean((out.component_means - means) ** 2)) < 0.3
    np.testing.assert_allclose(out.scales, [0.25, 1.0], rtol=0.3)
    np.testing.assert_allclose(
        (out.component_means * out.probabilities).sum(axis=1), out.mean
    )
    assert 0 < model._ordered.law.experts.reassigned < 1
    if kind == "visible":
        assert model.selection["static"] == "tree"
        np.testing.assert_allclose(model.predict(x), out.mean)
    else:
        assert model._ordered.law.persistence > 0.7
        assert np.mean((out.mean - y) ** 2) < 0.65 * np.mean(
            (model.predict(x) - y) ** 2
        )
        changed = y.copy()
        changed[37:] = 100
        alt = model.filter().predict_then_observe(x, changed)
        np.testing.assert_allclose(out.mean[:38], alt.mean[:38])
        assert not np.allclose(out.mean[38:], alt.mean[38:])
    if kind == "curves":
        assert model._ordered.law.experts.kinds == ["boosted", "boosted"]
        assert model._ordered.law.experts.start == "temporal"
    path = tmp_path / "model.json"
    model.save_model(path)
    loaded = lgb.MoERegressor.load_model(path)
    assert loaded.selection == model.selection
    np.testing.assert_allclose(loaded.predict(x), model.predict(x))
    assert loaded.predict(x[:0]).shape == (0,)
    stream = loaded.filter()
    stream.observe(x[:77], y[:77])
    np.testing.assert_allclose(
        stream.predict_distribution(x[77:78]).mean, out.mean[77:78]
    )
    stream.save_model(path)
    later = lgb.MoEFilter.load_model(path).predict_then_observe(x[77:], y[77:])
    np.testing.assert_allclose(later.mean, out.mean[77:])
    np.testing.assert_allclose(later.logpdf(y[77:]), out.logpdf(y)[77:])
    bad = json.loads(path.read_text())
    candidate = bad["model"]["ordered"]["model"]
    law = candidate["ordered"] or candidate["static"]
    law["experts"]["beta"].pop()
    path.write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="expert parameters"):
        lgb.MoEFilter.load_model(path)


def test_scale_only_fallback_and_input_contract():
    assert list(inspect.signature(_fit_two_state).parameters) == [
        "x",
        "y",
        "validation",
        "calibration",
    ]
    model, x, y, _, _ = _fit("shared")
    assert model._ordered.law.experts is None
    dist = model.filter().predict_then_observe(x, y)
    assert len(dist.scales) == 2
    np.testing.assert_allclose(dist.component_means[:, 0], dist.component_means[:, 1])
    train = x[:500], y[:500]
    v = x[500:700], y[500:700]
    c = x[700:800], y[700:800]
    small = _fit_two_state(*train, validation=v, calibration=c)
    assert small._static.kind == "normal"
    with pytest.raises(ValueError, match="disjoint"):
        _fit_two_state(*train, validation=v, calibration=train)
    with pytest.raises(ValueError, match="8 validation"):
        _fit_two_state(*train, validation=(v[0][:7], v[1][:7]), calibration=c)
