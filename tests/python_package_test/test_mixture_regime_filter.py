"""Numerical and causal checks for the multi-state regime filter."""

from itertools import product

import numpy as np
import pytest
from lightgbm_moe._regime_filter import forecast, forward, smooth


@pytest.mark.parametrize(
    "transition",
    [
        np.array([[0.3, 0.5, 0.2], [0.1, 0.2, 0.7], [0.3, 0.1, 0.6]]),
        np.array([[0.3, 0.7, 0.0], [0.0, 0.2, 0.8], [0.3, 0.0, 0.7]]),
    ],
)
def test_forward_backward_matches_all_paths(transition):
    initial = np.array([0.2, 0.5, 0.3])
    likelihood = np.array(
        [[1.2, 0.3, 0.4], [0.1, 0.4, 0.8], [0.3, 0.7, 0.2], [0.9, 0.5, 0.1]]
    )
    n, k = likelihood.shape
    prior, posterior, logp = forward(initial, transition, np.log(likelihood))
    gamma, counts = smooth(prior, posterior, transition)

    paths = np.array(list(product(range(k), repeat=n)))
    weights = initial[paths[:, 0]] * transition[paths[:, :-1], paths[:, 1:]].prod(
        axis=1
    )
    states = np.eye(k)[paths]
    for t in range(n):
        np.testing.assert_allclose(
            prior[t], np.average(states[:, t], axis=0, weights=weights)
        )
        old_mass = weights.sum()
        weights *= likelihood[t, paths[:, t]]
        assert logp[t] == pytest.approx(np.log(weights.sum() / old_mass))
        np.testing.assert_allclose(
            posterior[t], np.average(states[:, t], axis=0, weights=weights)
        )
    np.testing.assert_allclose(gamma, np.average(states, axis=0, weights=weights))
    transitions = states[:, :-1].transpose(0, 2, 1) @ states[:, 1:]
    np.testing.assert_allclose(counts, np.average(transitions, axis=0, weights=weights))


@pytest.mark.parametrize(("n", "k"), [(0, 3), (1, 3), (17, 1), (1025, 2), (1024, 6)])
def test_filter_lengths_and_forecast(n, k):
    rng = np.random.default_rng(19)
    initial = rng.dirichlet(np.ones(k))
    transition = rng.dirichlet(np.ones(k), size=k)
    emission = rng.normal(size=(n, k))
    prior, posterior, logp = forward(initial, transition, emission)
    gamma, counts = smooth(prior, posterior, transition)
    assert prior.shape == posterior.shape == gamma.shape == (n, k)
    assert logp.shape == (n,)
    assert counts.shape == (k, k)
    for probabilities in (prior, posterior, gamma):
        np.testing.assert_allclose(probabilities.sum(axis=1), 1)
    np.testing.assert_allclose(counts.sum(axis=1), gamma[:-1].sum(axis=0))
    np.testing.assert_allclose(counts.sum(axis=0), gamma[1:].sum(axis=0))
    np.testing.assert_allclose(prior[1:], posterior[:-1] @ transition)
    if k == 1:
        np.testing.assert_allclose(logp, emission[:, 0])
    predicted = forecast(initial, transition, n)
    assert predicted.shape == (n, k)
    if n:
        np.testing.assert_allclose(predicted[0], initial)
    np.testing.assert_allclose(predicted[1:], predicted[:-1] @ transition)


def test_resume_and_predict_before_observing():
    rng = np.random.default_rng(81)
    initial = np.ones(4) / 4
    transition = rng.dirichlet(np.ones(4), size=4)
    emission = rng.normal(size=(73, 4))
    prior, posterior, logp = forward(initial, transition, emission)
    cut = 31
    changed = emission.copy()
    changed[cut:, 1] += 80
    alternative = forward(initial, transition, changed)
    np.testing.assert_allclose(alternative[0][: cut + 1], prior[: cut + 1])
    np.testing.assert_allclose(alternative[1][:cut], posterior[:cut])
    assert not np.allclose(alternative[0][cut + 1], prior[cut + 1])

    previous = forward(initial, transition, emission[:cut])[1][-1]
    resumed = forward(initial, transition, emission[cut:], previous=previous)
    for whole, part in zip((prior, posterior, logp), resumed, strict=True):
        np.testing.assert_allclose(part, whole[cut:], atol=1e-14)
    prediction = forecast(initial, transition, 17, previous=previous)
    np.testing.assert_allclose(prediction[0], prior[cut])
    np.testing.assert_allclose(prediction[1:], prediction[:-1] @ transition)


def test_dense_extreme_log_likelihoods():
    transition = np.array([[0.8, 0.2], [0.4, 0.6]])
    emission = np.array([[-1e6, -2e6], [-2e6, -1e6], [-1e6, -1e6]])
    prior, posterior, logp = forward([0.2, 0.8], transition, emission)
    np.testing.assert_allclose(prior[1:], transition)
    np.testing.assert_allclose(posterior, [[1, 0], [0, 1], [0.4, 0.6]])
    np.testing.assert_allclose(logp + 1e6, np.log([0.2, 0.2, 1]))


def test_structural_zeros():
    transition = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    emission = np.array([[-1e6, 0, 0], [0, -1e6, 0], [-1e6, 0, 0]])
    prior, posterior, logp = forward([1, 0, 0], transition, emission)
    gamma, counts = smooth(prior, posterior, transition)
    for probabilities in (prior, posterior, gamma):
        np.testing.assert_array_equal(probabilities, np.eye(3)[[0, 1, 0]])
    np.testing.assert_allclose(logp, -1e6)
    np.testing.assert_allclose(counts, [[0, 1, 0], [1, 0, 0], [0, 0, 0]])

    # Both constant-state paths have the same total log likelihood, even
    # though the first path's filtered mass rounds to zero after one step.
    prior, posterior, logp = forward([0.5, 0.5], np.eye(2), [[-1000, 0], [0, -1000]])
    gamma, counts = smooth(prior, posterior, np.eye(2))
    np.testing.assert_allclose(gamma, 0.5)
    np.testing.assert_allclose(counts, 0.5 * np.eye(2))
    assert logp.sum() == pytest.approx(-1000)
