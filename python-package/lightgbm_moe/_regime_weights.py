"""Online fixed-share aggregation for a portfolio of ordered point forecasts."""

import numpy as np

# Joint probabilities over restart rates and methods. The two rates let
# reliable methods persist for long runs while tracking repeated switches.
_SHARE = np.array([[1 / 16], [1 / 256]])
_FLOOR = 1e-4  # keep at least 1% of calibration RMSE after a perfect run


def validate_state(initial, state):
    """Check calibration weights and a flat checkpoint of relative MSE and joint probabilities."""
    initial = np.asarray(initial, dtype=float)
    if initial.ndim != 1 or not np.isfinite(initial).all() or (initial <= 0).any() or abs(initial.sum() - 1) > 1e-10:
        raise ValueError("Invalid initial portfolio weights")
    if state is None:
        return
    try:
        state = np.asarray(state, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Invalid portfolio weight state") from exc
    if (
        state.shape != (1 + len(_SHARE) * (len(initial) + 1),)
        or not np.isfinite(state).all()
        or state[0] < _FLOOR
        or (state[1:] < 0).any()
        or abs(state[1:].sum() - 1) > 1e-10
    ):
        raise ValueError("Invalid portfolio weight state")


def _marginal(initial, joint):
    # The last candidate is the calibrated blend itself. It can outperform
    # every single model, even in a stationary series.
    mass = joint.sum(axis=0)
    return mass[:-1] + mass[-1] * initial


def current_weights(initial, state):
    """Return weights for the next forecast without advancing the stream."""
    validate_state(initial, state)
    if state is None:
        return np.array(initial, dtype=float)
    joint = np.asarray(state, dtype=float)[1:].reshape(len(_SHARE), -1)
    return _marginal(np.asarray(initial, dtype=float), joint)


def update_weights(initial, scale, means, y, state=None, *, loss_floor=0.0):
    """Issue weights before each observation, then update using bounded squared losses."""
    initial = np.asarray(initial, dtype=float)
    validate_state(initial, state)
    means = np.asarray(means, dtype=float)
    y = np.asarray(y, dtype=float)
    if (
        not np.isfinite(loss_floor)
        or loss_floor < 0
        or not np.isfinite(scale)
        or scale <= 0
        or y.ndim != 1
        or means.shape != (len(y), len(initial))
        or not np.isfinite(means).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("Invalid portfolio observations or calibration scale")
    prior = np.r_[initial / 2, 0.5]
    if state is None:
        mse = 1.0
        joint = np.tile(prior / len(_SHARE), (len(_SHARE), 1))
    else:
        state = np.asarray(state, dtype=float)
        mse = state[0]
        joint = state[1:].reshape(len(_SHARE), -1).copy()

    weights = np.empty_like(means)
    with np.errstate(over="ignore"):
        errors = np.clip((means - y[:, None]) / scale, -1e100, 1e100)
    losses = np.column_stack((errors, (errors * initial).sum(axis=1))) ** 2
    for t, error in enumerate(errors):
        weights[t] = _marginal(initial, joint)
        # Temper the Gaussian score and cap it at three past RMS errors.
        # The score multiplies relative odds by at most exp(9/4).
        # A run of quiet observations should not make a tiny difference
        # decisive. Keep the calibration error as a reference scale.
        loss = np.minimum(losses[t] / max(mse, loss_floor), 9)
        joint *= np.exp(-0.25 * loss)
        joint /= joint.sum()
        # Draw a new method from the calibration prior on each restart.
        restart = _SHARE * joint.sum(axis=1, keepdims=True)
        joint = (1 - _SHARE) * joint + restart * prior
        # Switch rates infrequently, preserving method marginals.
        joint += (joint[::-1] - joint) / 256
        # The reference error belongs to the forecast actually issued.
        squared = (weights[t] * error).sum() ** 2
        mse = max(_FLOOR, mse + (min(squared, 9 * mse) - mse) / 32)
    return weights, np.r_[mse, joint.ravel()]
