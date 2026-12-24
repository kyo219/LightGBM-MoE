"""Causality, checkpointing and recovery of the online forecast portfolio."""

import numpy as np
import pytest
from lightgbm_moe._regime_weights import current_weights, update_weights, validate_state


def test_issue_before_observing_and_resume_exactly():
    rng = np.random.default_rng(375)
    initial = rng.dirichlet(np.ones(7))
    means = rng.normal(size=(307, 7))
    y = rng.normal(size=len(means))
    weights, end = update_weights(initial, 1.3, means, y)
    np.testing.assert_array_equal(weights[0], initial)
    np.testing.assert_array_equal(current_weights(initial, None), initial)
    np.testing.assert_allclose(weights.sum(axis=1), 1)
    assert (weights > 0).all()
    cut = 17
    changed = y.copy()
    changed[cut:] += 10
    alternative, _ = update_weights(initial, 1.3, means, changed)
    np.testing.assert_array_equal(alternative[: cut + 1], weights[: cut + 1])
    assert not np.allclose(alternative[cut + 1], weights[cut + 1])

    first, state = update_weights(initial, 1.3, means[:cut], y[:cut])
    assert state.ndim == 1
    saved = state.tolist()
    np.testing.assert_array_equal(current_weights(initial, saved), weights[cut])
    empty, unchanged = update_weights(initial, 1.3, means[:0], y[:0], state)
    assert empty.shape == (0, len(initial))
    np.testing.assert_array_equal(unchanged, saved)
    rest, resumed = update_weights(initial, 1.3, means[cut:], y[cut:], state)
    np.testing.assert_array_equal(state, saved)
    np.testing.assert_array_equal(np.vstack([first, rest]), weights)
    np.testing.assert_array_equal(resumed, end)


def test_units_and_method_order_do_not_affect_weights():
    rng = np.random.default_rng(28)
    initial = np.array([0.8, 0.05, 0.15])
    means = rng.normal(size=(500, 3))
    y = rng.normal(size=len(means))
    weights, state = update_weights(initial, 0.7, means, y)
    order = [1, 2, 0]
    other = initial[order]
    changed, end = update_weights(other, 70, 5 - 100 * means[:, order], 5 - 100 * y)
    np.testing.assert_allclose(changed, weights[:, order])
    np.testing.assert_allclose(
        current_weights(other, end), current_weights(initial, state)[order]
    )


def test_repeated_switches_revive_low_prior_method():
    rng = np.random.default_rng(83)
    initial = np.array([0.95, 0.05])
    target = np.tile(np.repeat([-1.0, 1.0], 100), 6)
    y = target + rng.normal(scale=0.5, size=len(target))
    means = np.tile([-1.0, 1.0], (len(y), 1))
    weights, _ = update_weights(initial, 0.7, means, y)
    prediction = (weights * means).sum(axis=1)
    assert (prediction[50::100] * target[50::100] > 0.8).all()
    assert np.mean((prediction - y) ** 2) < 0.3 * np.mean((means @ initial - y) ** 2)


def test_stable_method_and_stable_blend():
    rng = np.random.default_rng(83)
    means = np.tile([-1.0, 1.0], (1200, 1))
    noise = rng.normal(scale=0.5, size=len(means))
    weights, _ = update_weights([0.95, 0.05], 0.7, means, 1 + noise)
    assert weights[-300:, 1].mean() > 0.97
    # When neither method alone is accurate, keep the calibrated combination.
    weights, _ = update_weights([0.5, 0.5], 0.7, means, noise)
    assert np.abs(weights[-300:, 1] - 0.5).mean() < 0.02


def test_perfect_run_and_extreme_outlier_remain_bounded():
    initial = [0.5, 0.5]
    _, state = update_weights(initial, 1, np.zeros((2000, 2)), np.zeros(2000))
    _, after = update_weights(initial, 1, [[-1e308, 0]], [1e308], state)
    validate_state(initial, after)
    np.testing.assert_allclose(current_weights(initial, after), initial)
    assert 0 < after[0] <= 1.25 * state[0]


def test_invalid_checkpoint_is_rejected():
    initial = [0.4, 0.6]
    _, state = update_weights(initial, 1, [[0, 1]], [1])
    for bad in (
        {},
        state[:-1],
        state[:, None],
        state * 2,
        -state,
        np.full_like(state, np.nan),
    ):
        with pytest.raises(ValueError, match="weight state"):
            validate_state(initial, bad)
