"""Causal filtering and training-time smoothing for a finite Markov chain."""

import numpy as np


def project(x, beta):
    """Keep the same BLAS reduction for a single observation and a batch.

    Tiny changes in the summation order can break ties between two splits
    with identical training support. Use fixed matrix shapes even for the
    tail, without copying the complete input to pad the final block.
    """
    block = 16
    n, width = x.shape
    full = n - n % block
    if full:
        values = (x[:full].reshape(-1, block, width) @ beta).reshape(full, *beta.shape[1:])
        if n == full:
            return values
    tail = np.zeros((block, width), dtype=x.dtype)
    tail[: n - full] = x[full:]
    last = (tail @ beta)[: n - full]
    return np.concatenate([values, last]) if full else last.copy()


def _scan(start, matrices, *, normalize):
    """Apply successive row-vector updates, including the starting distribution."""
    result = np.empty((len(matrices) + 1, len(start)))
    if not len(matrices):
        result[0] = start
        return result

    # Compose pairs to get all even prefixes recursively, then fill the odd
    # prefixes in one batch. Each row depends only on its own prefix.
    even, odd = matrices[::2], matrices[1::2]
    pairs = even[: len(odd)] @ odd
    if normalize:
        # A scalar per product cancels at the next Bayes update.
        pairs /= pairs.sum(axis=(1, 2), keepdims=True)
    result[::2] = _scan(start, pairs, normalize=normalize)
    result[1::2] = (result[::2][: len(even), None, :] @ even)[:, 0, :]
    if normalize:
        result[1::2] /= result[1::2].sum(axis=1, keepdims=True)
    return result


def _log_forward(start, transition, emission):
    """Keep tiny path masses in log space when some transitions are forbidden."""
    prior = np.empty_like(emission)
    posterior = np.empty_like(emission)
    logp = np.empty(len(emission))
    with np.errstate(divide="ignore"):
        log_transition = np.log(transition)
        prediction = np.log(start)
    for t, row in enumerate(emission):
        prior[t] = np.exp(prediction)
        reachable = np.isfinite(prediction)
        offset = row[reachable].max()
        if not np.isfinite(offset):
            raise ValueError("No reachable state has a finite log likelihood")
        joint = prediction.copy()
        joint[reachable] += row[reachable] - offset
        normalizer = np.logaddexp.reduce(joint)
        filtered = joint - normalizer
        posterior[t] = np.exp(filtered)
        logp[t] = normalizer + offset
        prediction = np.logaddexp.reduce(filtered[:, None] + log_transition, axis=0)
    return prior, posterior, logp


def forward(initial, transition, log_emission, *, previous=None):
    """Return pre-observation probabilities, filtered probabilities and one-step log densities."""
    transition = np.asarray(transition, dtype=float)
    emission = np.asarray(log_emission, dtype=float)
    start = np.asarray(initial, dtype=float) if previous is None else previous @ transition
    offset = emission.max(axis=1)
    if not np.isfinite(offset).all():
        raise ValueError("Each observation must have a finite maximum log likelihood")
    if not len(emission) or emission.shape[1] == 1:
        return np.ones_like(emission), np.ones_like(emission), emission[:, 0].copy()

    # For a dense chain every predicted state has a lower bound. Use log
    # arithmetic if even a product of two such probabilities risks underflow.
    if min(start.min(), transition.min()) < np.sqrt(np.finfo(float).tiny):
        return _log_forward(start, transition, emission)
    likelihood = np.exp(emission - offset[:, None])
    prior = _scan(start, likelihood[:-1, :, None] * transition, normalize=True)
    posterior = prior * likelihood
    evidence = posterior.sum(axis=1)
    posterior /= evidence[:, None]
    return prior, posterior, offset + np.log(evidence)


def smooth(prior, posterior, transition):
    """Return training memberships and expected counts of transitions within this sequence."""
    transition = np.asarray(transition, dtype=float)
    if len(prior) <= 1:
        return posterior.copy(), np.zeros_like(transition)
    # Reverse conditionals P(S_t=i | S_{t+1}=j, y_0:t), indexed by (t,j,i).
    reverse = posterior[:-1, None, :] * transition.T
    denominator = prior[1:]
    if np.any(denominator == 0):
        # Unreachable destinations carry no mass. If a positive prior rounded
        # to zero but later evidence revives it, retain the allowed predecessors.
        np.copyto(reverse, transition.T, where=denominator[:, :, None] == 0)
        denominator = reverse.sum(axis=2)
        denominator[denominator == 0] = 1
    reverse /= denominator[:, :, None]
    gamma = _scan(posterior[-1], reverse[::-1], normalize=False)[::-1]
    gamma /= gamma.sum(axis=1, keepdims=True)
    counts = np.einsum("tji,tj->ij", reverse, gamma[1:])
    return gamma, counts


def forecast(initial, transition, n, *, previous=None):
    """Propagate through n unobserved rows, advancing once from a previous posterior."""
    transition = np.asarray(transition, dtype=float)
    prior = np.empty((n, len(initial)))
    if n:
        prior[0] = initial if previous is None else previous @ transition
        # Double the known prefix using the corresponding power of the chain.
        size = 1
        while size < n:
            prior[size : 2 * size] = prior[: min(size, n - size)] @ transition
            transition = transition @ transition
            size *= 2
        prior /= prior.sum(axis=1, keepdims=True)
    return prior
