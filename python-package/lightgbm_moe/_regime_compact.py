"""Estimate a parsimonious opening forecast before the first confirmed change."""

from dataclasses import replace

import numpy as np
from scipy.special import softmax

from ._regime_filter import forward, smooth
from ._regime_model import _Branch
from ._switching import _log_density


def _assign(m, z, y, cut):
    logp = _log_density(y[:, None] - z @ m.beta, m.scales)
    if m.transition is None:
        return softmax(logp + np.log(m.initial), axis=1), None
    # Do not infer a transition across the training / calibration boundary.
    parts, counts = [], np.zeros_like(m.transition)
    for block in (logp[:cut], logp[cut:]):
        prior, post, _ = forward(m.initial, m.transition, block)
        gamma, jumps = smooth(prior, post, m.transition)
        parts.append(gamma)
        counts += jumps
    return np.vstack(parts), counts


def _structure(z, y, weights, scales):
    """Approximate the cost of dropping, sharing or freeing each coefficient."""
    k = len(scales)
    estimates, precision = [], []
    for w, sd in zip(weights.T, scales, strict=True):
        gram = z.T @ (w[:, None] * z)
        if np.linalg.cond(gram) > 1e8:
            return None
        estimates.append(np.linalg.solve(gram, z.T @ (w * y)))
        precision.append(1 / (np.diag(np.linalg.inv(gram)) * sd**2))
    precision, beta = np.array(precision), np.array(estimates)
    # Wald costs in twice-negative-log-likelihood units, conditional on
    # the current memberships. Charge log(n) per free parameter.
    pooled = np.average(beta, axis=0, weights=precision)
    shared = np.sum(precision * (beta - pooled) ** 2, axis=0)
    null = np.sum(precision * beta**2, axis=0)
    null[0] = np.inf
    penalty = np.log(len(y))
    return np.argmin([null, shared + penalty, np.full_like(null, k * penalty)], axis=0)


def _solve(z, y, weights, scales, pattern):
    """Assemble the joint normal equations without expanding each row k times."""
    k = len(scales)
    cols = np.flatnonzero(pattern)
    free = pattern[cols] == 2
    start = np.cumsum(np.r_[0, np.where(free, k, 1)])
    indices = start[:-1] + np.arange(k)[:, None] * free
    gram = np.zeros((start[-1], start[-1]))
    rhs = np.zeros(start[-1])
    design = z[:, cols]
    for ix, w, sd in zip(indices, weights.T, scales, strict=True):
        weighted = design.T * (w / sd**2)
        gram[np.ix_(ix, ix)] += weighted @ design
        rhs[ix] += weighted @ y
    beta = np.zeros((z.shape[1], k))
    beta[cols] = np.linalg.solve(gram, rhs)[indices].T
    return beta


def _estimate(m, x, y, cut, structure=None):
    """Select restrictions once, then hold them fixed through the final EM refit."""
    k = len(m.scales)
    z = np.column_stack((np.ones(len(y)), (x - m.center) / m.scale))
    floor = max(1e-4 * np.std(y), np.finfo(float).eps)
    for _ in range(12 if k > 1 else 1):
        weights, counts = _assign(m, z, y, cut)
        mass = weights.sum(0)
        if mass.min() < max(40, 4 * z.shape[1]):
            return None
        p = (mass + 0.5) / (mass.sum() + 0.5 * k)
        if structure is None:
            pattern = _structure(z, y, weights, m.scales)
            if pattern is None:
                return None
            uniform = 2 * mass @ np.log(k * p) < (k - 1) * np.log(len(y))
            structure = pattern, bool(uniform)
        pattern, uniform = structure
        beta = _solve(z, y, weights, m.scales, pattern)
        scales = np.sqrt((weights * (y[:, None] - z @ beta) ** 2).sum(0) / mass)
        if not np.isfinite(scales).all() or np.any(scales <= floor):
            return None
        order = scales.argsort(kind="stable")
        transition = None
        if counts is not None:
            transition = counts + 0.5
            transition /= transition.sum(1, keepdims=True)
            transition = transition[np.ix_(order, order)]
        m = replace(
            m,
            initial=np.full(k, 1 / k) if uniform else p[order],
            beta=beta[:, order],
            scales=scales[order],
            transition=transition,
        )
    return m, structure


def _seeds(branches):
    for branch in branches:
        if branch.source not in {"single", "markov", "constant"}:
            continue
        m = branch.model
        if any(t is not None for t in m.forests):
            continue
        yield m
        # Switching variance can be missed if unconstrained EM first
        # spent degrees of freedom fitting separate conditional means.
        if branch.source == "constant":
            k = len(m.scales)
            yield replace(m, transition=0.9 * np.eye(k) + 0.1 * np.tile(m.initial, (k, 1)))


def _select(branches, incumbent, x, y, *, train, cut):
    """Prefer a compact linear model only when its later forecasts are competitive."""
    if x.shape[1] > 64 or cut < 4 * (x.shape[1] + 1) or not np.ptp(y[:cut]):
        return None
    seeds = list(_seeds(branches))
    if not seeds:
        return None
    check, labels = x[cut:], y[cut:]
    reference = incumbent.distribution(check, labels)[0]
    error = (labels - reference.mean) ** 2
    mse = error.mean()
    if mse <= 0:
        return None
    density = reference.logpdf(labels)
    best, score = None, -np.inf
    cost = np.log(len(labels))
    for seed in seeds:
        fitted = _estimate(seed, x[:cut], y[:cut], train)
        if fitted is None:
            continue
        m, structure = fitted
        d = m.distribution(check, labels)[0]
        if np.mean((reference.mean - d.mean) ** 2) > 0.025 * mse:
            continue
        gain = (error - (d.mean - labels) ** 2) / mse
        advantage = (d.logpdf(labels) - density).sum()
        if gain.sum() < -max(np.sqrt(len(labels)) * gain.std(), cost) or advantage < -cost:
            continue
        # Require evidence to introduce a Markov chain over an iid mixture.
        penalty = 0 if m.transition is None else (len(m.scales) - 1) ** 2 * cost / 2
        if advantage - penalty > score:
            score, best = advantage - penalty, (m, structure)
    if best is None:
        return None
    fitted = _estimate(best[0], x, y, train, best[1])
    if fitted is None:
        return None
    m, (pattern, uniform) = fitted
    return _Branch("compact", m), {"coefficients": pattern.tolist(), "uniform": uniform}


def select(branches, incumbent, x, y, *, train, cut):
    # A singular weighted solve should drop the optional refit, not the incumbent.
    try:
        return _select(branches, incumbent, x, y, train=train, cut=cut)
    except np.linalg.LinAlgError:
        return None
