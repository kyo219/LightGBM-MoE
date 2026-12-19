"""Two-state Gaussian Markov-switching dynamic regression, fitted by regularized EM."""

from itertools import product

import numpy as np

try:
    from numba import njit
except ImportError:  # Small checks can also run with plain NumPy.

    def njit(**kwargs):
        return lambda f: f


GRID = tuple(product((False, True), (False, True), (0.0001, 0.01)))
MAX_STEPS = 80


@njit(cache=True)
def forward(log_density, transition, start):
    """Record the prior *before* observing each y, then filter for the next row."""
    n = len(start)
    prior = np.empty(n)
    posterior = np.empty(n)
    p = 0.5
    likelihood = 0.0
    for i in range(n):
        if start[i]:
            p = 0.5
        prior[i] = p
        a, b = log_density[i, 0], log_density[i, 1]
        offset = max(a, b)
        left = (1 - p) * np.exp(a - offset)
        right = p * np.exp(b - offset)
        likelihood += offset + np.log(left + right)
        q = right / (left + right)
        posterior[i] = q
        p = (1 - q) * transition[0, 1] + q * transition[1, 1]
    return prior, posterior, likelihood


@njit(cache=True)
def backward(prior, posterior, transition, start):
    """Smooth training states and accumulate expected transition counts."""
    gamma = posterior.copy()
    counts = np.zeros((2, 2))
    for t in range(len(gamma) - 2, -1, -1):
        if start[t + 1]:
            continue
        q = posterior[t]
        left = (1 - gamma[t + 1]) / (1 - prior[t + 1])
        right = gamma[t + 1] / prior[t + 1]
        a = (1 - q) * transition[0, 0] * left
        b = (1 - q) * transition[0, 1] * right
        c = q * transition[1, 0] * left
        d = q * transition[1, 1] * right
        counts[0, 0] += a
        counts[0, 1] += b
        counts[1, 0] += c
        counts[1, 1] += d
        gamma[t] = (c + d) / (a + b + c + d)
    return gamma, counts


def least_squares(x, y, w, ridge):
    gram = x.T @ (x * w[:, None])
    gram.flat[:: len(gram) + 1] += ridge
    return np.linalg.solve(gram, x.T @ (w * y))


def emission(x, y, weights, var, config):
    """Conditional maximization of coefficients, then residual variances."""
    separate, hetero, ridge = config
    w = weights / var
    penalty = len(x) * ridge
    if separate:
        beta = np.column_stack([least_squares(x, y, w[:, k], penalty) for k in range(2)])
    else:
        # Stack the sufficient statistics for two intercepts and common slopes.
        mass = w.sum(axis=1)
        gram = x.T @ (x * mass[:, None])
        rhs = x.T @ (mass * y)
        # Penalize the two intercepts symmetrically in the (base, offset) basis.
        cross = x.T @ w[:, 1]
        lhs = np.empty((len(rhs) + 1, len(rhs) + 1))
        lhs[:-1, :-1] = gram
        lhs[-1, :-1] = lhs[:-1, -1] = cross
        lhs[-1, -1] = w[:, 1].sum()
        lhs.flat[:: len(lhs) + 1] += penalty
        lhs[0, 0] += penalty
        lhs[0, -1] += penalty
        lhs[-1, 0] += penalty
        coef = np.linalg.solve(lhs, np.r_[rhs, w[:, 1] @ y])
        beta = np.column_stack([coef[:-1], coef[:-1]])
        beta[0, 1] += coef[-1]
    residual = (y[:, None] - x @ beta) ** 2
    sse = (weights * residual).sum(axis=0)
    if hetero:
        variance = sse / np.maximum(weights.sum(axis=0), 1e-12)
    else:
        variance = np.full(2, sse.sum() / len(y))
    return beta, np.maximum(variance, 1e-4)


def densities(mean, y, var):
    return -0.5 * (np.log(2 * np.pi * var) + (y[:, None] - mean) ** 2 / var)


def fit(x, y, start, config):
    """Fit on standardized training rows only. Keep the best penalized likelihood."""
    residual = y - x @ np.linalg.lstsq(x, y, rcond=None)[0]
    contrast = x[:, 1:] * residual[:, None]
    effect = contrast[:, np.argmax(np.mean(contrast**2, axis=0))]
    best = None
    for signal in (residual, abs(residual), effect):
        gamma = np.where(signal > np.median(signal), 0.9, 0.1)
        var = np.ones(2)
        transition = np.array([[0.95, 0.05], [0.05, 0.95]])
        previous = -np.inf
        for step in range(1, MAX_STEPS + 1):
            weights = np.column_stack([1 - gamma, gamma])
            beta, var = emission(x, y, weights, var, config)
            mean = x @ beta
            prior, post, ll = forward(densities(mean, y, var), transition, start)
            coef = beta if config[0] else np.r_[beta[:, 0], beta[0, 1]]
            objective = ll + 0.5 * np.log(transition).sum() - 0.5 * len(y) * config[2] * np.sum(coef**2)
            if best is None or objective > best[0]:
                best = (objective, beta, var, transition, step)
            if abs(objective - previous) < 1e-6 * (1 + abs(previous)):
                break
            previous = objective
            gamma, counts = backward(prior, post, transition, start)
            # Dirichlet(1.5,1.5) per row keeps predictive probabilities positive.
            transition = (counts + 0.5) / (counts.sum(axis=1, keepdims=True) + 1)
    if not np.isfinite(best[0]):
        raise ValueError("Non-finite switching regression fit")
    return best[1:]


def forecast(data, train, test, config):
    """Expanding training prefix followed by contiguous one-step-ahead forecasts."""
    end = test[-1] + 1
    if not np.array_equal(np.r_[train, test], np.arange(end)):
        raise ValueError("Expected contiguous prefix and forecast rows")
    x, y = data.x[:end], data.y[:end]
    center = y[train].mean()
    scale = max(y[train].std(), 1e-10)
    target = (y - center) / scale
    x = (x - x[train].mean(axis=0)) / np.maximum(x[train].std(axis=0), 1e-10)
    x = np.column_stack([np.ones(end), x])
    beta, var, transition, steps = fit(x[train], target[train], data.start[train], config)
    mean = x @ beta
    prior, _, _ = forward(densities(mean, target, var), transition, data.start[:end])
    pred = (1 - prior) * mean[:, 0] + prior * mean[:, 1]
    return center + scale * pred[test], prior, {"steps": steps, "p00": transition[0, 0], "p11": transition[1, 1]}


def settings(config):
    return {"switching_slopes": config[0], "switching_variance": config[1], "ridge": config[2]}


def select(data, split):
    scores = []
    candidates = []
    for config in GRID:
        errors = []
        for train, valid in split.inner:
            pred, _, _ = forecast(data, train, valid, config)
            errors.append(np.sqrt(np.mean((pred - data.y[valid]) ** 2)))
        score = np.mean(errors)
        scores.append((score, config))
        candidates.append({**settings(config), "rmse": score})
    if not np.isfinite([s for s, _ in scores]).all():
        raise ValueError("Non-finite validation score")
    score, config = min(scores)
    pred, prior, stats = forecast(data, split.train, split.test, config)
    return pred, prior, {"inner_rmse": score, **settings(config), **stats}, candidates
