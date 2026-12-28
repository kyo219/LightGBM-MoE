"""Causal lag features inside the experts. No separate forecasting ensemble."""

import numpy as np


def expanded(width):
    """Input plus two lags, two differences, two relative changes and two responses."""
    return 7 * width + 2


def original(width):
    """Recover the input width from an expanded design."""
    if width <= 2 or (width - 2) % 7:
        raise ValueError("Invalid lag design width")
    return (width - 2) // 7


def has_history(x):
    # Public inputs are finite. Only the causal encoder introduces missing
    # values, and every fitting block starts with two cold rows.
    return bool(len(x) and np.isnan(x[0, -1]))


def lag_column(x, y, lag):
    """Find an observed lag on training rows, excluding nearly constant matches."""
    target = y[:-lag]
    if not len(target) or np.unique(target, return_counts=True)[1].max() >= len(target) * 0.9:
        return None
    matches = (x[lag:] == target[:, None]).mean(axis=0)
    col = int(matches.argmax())
    return col if matches[col] >= 0.95 else None


def linked(x, y):
    """Detect an observed lag of the response, allowing occasional sequence breaks."""
    # Budget two 20-row leaves per coordinate of the larger design.
    if len(y) < 40 * expanded(x.shape[1]) or np.ptp(y) == 0:
        return None
    return lag_column(x, y, 1)


def design(x, col, *, y=None, past=None):
    """Two previous input rows and outcomes, only from observed predecessors."""
    if col is None:
        return x
    n, d = x.shape
    features = np.full((n, expanded(d)), np.nan)
    features[:, :d] = x
    if not n:
        return features
    if past is None:
        past = np.empty((0, d + 1))
    # Without feedback only the first forecast has a fully observed context.
    stop = 1 if y is None else n
    observed = np.column_stack([x[: stop - 1], y[: stop - 1]]) if y is not None else past[:0]
    z = np.vstack([np.full((2 - len(past), d + 1), np.nan), past, observed])
    first, second = z[1:], z[:-1]
    values = x[:stop]
    valid = (values[:, col] == first[:, -1]) & (first[:, col] == second[:, -1])
    a, b, c = values[valid], first[valid, :d], second[valid, :d]
    change = (a - b) / np.maximum(abs(a) + abs(b), 1e-8)
    previous = (c - b) / np.maximum(abs(c) + abs(b), 1e-8)
    features[np.flatnonzero(valid), d:] = np.column_stack(
        [b, first[valid, -1], a - b, a - 2 * b + c, c, second[valid, -1], change, previous]
    )
    return features


def prepare(x, y, validation, calibration, col):
    v, t = validation
    c, target = calibration
    return (design(x, col, y=y), y, (design(v, col, y=t), t), (design(c, col, y=target), target))


def paired(x, y):
    """Repeat each history row once without lags, preserving total observation mass."""
    if not has_history(x):
        return x, y, None
    cold = x.copy()
    cold[:, original(x.shape[1]) :] = np.nan
    return np.vstack([x, cold]), np.tile(y, 2), np.full(len(y) * 2, 0.5)
