"""Switching forecasts must be causal and independent of regime annotations."""

import sys
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples"))
import benchmark_switching as bench  # noqa: E402
import switching_regression as ms  # noqa: E402
import switching_tasks as tasks  # noqa: E402


@pytest.mark.parametrize("restart", [False, True])
def test_filter_against_all_state_paths(restart):
    transition = np.array([[0.94, 0.06], [0.21, 0.79]])
    density = np.array([[0.6, 0.1], [0.2, 0.9], [0.7, 0.25], [0.05, 0.8]])
    start = np.array([True, False, restart, False])
    prior, filtered, likelihood = ms.forward(np.log(density), transition, start)
    gamma, counts = ms.backward(prior, filtered, transition, start)
    for i in range(len(start)):
        paths = np.array(list(product([0, 1], repeat=i + 1)))
        prob = np.full(len(paths), 0.5)
        for t in range(i):
            prob *= density[t, paths[:, t]]
            prob *= 0.5 if start[t + 1] else transition[paths[:, t], paths[:, t + 1]]
        assert prior[i] == pytest.approx(np.average(paths[:, -1], weights=prob))
        prob *= density[i, paths[:, i]]
        assert filtered[i] == pytest.approx(np.average(paths[:, -1], weights=prob))
    assert likelihood == pytest.approx(np.log(prob.sum()))
    np.testing.assert_allclose(gamma, np.average(paths, weights=prob, axis=0))
    exact = np.zeros((2, 2))
    for path, weight in zip(paths, prob / prob.sum(), strict=True):
        for t in range(1, len(start)):
            if not start[t]:
                exact[path[t - 1], path[t]] += weight
    np.testing.assert_allclose(counts, exact)


@pytest.mark.parametrize("separate", [True, False])
def test_emission_is_invariant_to_renaming_states(separate):
    rng = np.random.default_rng(17)
    x = np.column_stack([np.ones(70), rng.normal(size=(70, 2))])
    y = rng.normal(size=70)
    w = rng.dirichlet([1, 3], size=70)
    var = np.array([1.5, 0.25])
    config = (separate, True, 0.01)
    beta, v = ms.emission(x, y, w, var, config)
    other, ov = ms.emission(x, y, w[:, ::-1], var[::-1], config)
    np.testing.assert_allclose(beta, other[:, ::-1])
    np.testing.assert_allclose(v, ov[::-1])


def test_forecast_precedes_observation_and_ignores_annotations():
    d = tasks.synthetic("latent", 0)
    train, test = np.arange(200), np.arange(200, 230)
    config = (True, False, 0.01)
    pred, p, stats = ms.forecast(d, train, test, config)
    changed = replace(d, y=d.y.copy(), state=1 - d.state)
    changed.y[210:] += 100
    other, q, new_stats = ms.forecast(changed, train, test, config)
    np.testing.assert_allclose(pred[:11], other[:11])
    np.testing.assert_allclose(p[:211], q[:211])
    assert stats == new_stats
    assert np.max(abs(p[211:] - q[211:])) > 0.01


def test_matched_switching_controls():
    a, b = [tasks.synthetic(m, 0) for m in ("visible", "latent")]
    np.testing.assert_array_equal(a.state, b.state)
    np.testing.assert_array_equal(a.y, b.y)
    np.testing.assert_array_equal(a.x[:, 1:], b.x[:, 1:])
    np.testing.assert_array_equal(a.x[:, 0] > 0.5 * a.x[:, 3], a.state)
    np.testing.assert_array_equal(b.x[1:, -1], b.y[:-1])
    assert not tasks.synthetic("constant", 0).switched.any()


def test_no_feature_or_transition_across_missing_observations():
    values = np.arange(16, dtype=float) ** 2
    start = np.isin(np.arange(16), [0, 8])
    t, x, y, state, reset = tasks.increments(values, values * 3, values >= 8, start)
    np.testing.assert_array_equal(t, [4, 5, 6, 12, 13, 14])
    np.testing.assert_array_equal(reset, [True, False, False, True, False, False])
    np.testing.assert_array_equal(x[0], [16, 7, 5, 3, 1, 48])
    np.testing.assert_array_equal(y, values[t + 1] - values[t])
    assert not tasks.Series(x, y, state, reset, []).switched.any()


def test_state_alignment_uses_only_training_labels():
    split = tasks.Split(np.arange(4), np.arange(4, 8), [], np.arange(4))
    state = np.tile([0, 1, 0, 1], 2)
    p = np.array([0.8, 0.1, 0.7, 0.4, 0.1, 0.9, 0.1, 0.9])
    assert bench.routing(state, p, split) == 0


@pytest.mark.parametrize("name", tasks.REAL)
def test_chronological_real_data(name):
    if not all((tasks.CACHE / f).exists() for f in tasks.FILES):
        pytest.skip("Switching archives not cached")
    pytest.importorskip("pandas")
    d = tasks.load(name, 0)
    for split in d.splits:
        assert split.train[-1] + 1 == split.test[0]
        for train, valid in split.inner:
            assert train[-1] + 1 == valid[0]
            assert valid[-1] < split.test[0]
    assert np.all(~d.switched[d.start])
    if name == "metro_current":
        other = tasks.load("metro", 0)
        np.testing.assert_array_equal(other.x, d.x[:, :-1])
        np.testing.assert_array_equal(other.state, d.state)
        np.testing.assert_array_equal(other.y, d.y)
