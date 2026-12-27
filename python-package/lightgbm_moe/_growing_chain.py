"""One conditional Markov gate. Smoothing is confined to labelled training data."""

from dataclasses import dataclass

import numpy as np

from ._growing_duration import Duration, reroute
from ._growing_variance import conditional
from ._regime_filter import _scan
from ._switching import _log_density


@dataclass(frozen=True)
class _Flow:
    """Expected transition counts for an unpartitioned gate."""

    counts: np.ndarray
    copy: np.ndarray | None


@dataclass(frozen=True)
class Gate:
    """Copy or redraw, with a directed transition correction for gates without cuts."""

    cuts: tuple
    table: np.ndarray
    stay: float
    matrix: np.ndarray | None = None
    duration: Duration | None = None
    # Boosted prior scores. When present, table holds the marginal occupancy only.
    scores: object | None = None

    def __post_init__(self):
        k = self.table.shape[-1]
        if self.duration is not None and (k < 2 or not 0 <= self.duration.component < k):
            raise ValueError("Invalid duration component")
        p = self.matrix
        if p is not None and (
            self.cuts or p.shape != (k, k) or (p <= 0).any() or not np.allclose(p.sum(1), 1, rtol=0, atol=1e-12)
        ):
            raise ValueError("Invalid transition matrix")

    @property
    def temporal(self):
        return bool(self.stay or self.matrix is not None)

    def _start(self, q, previous):
        if previous is None:
            return q[0]
        if self.duration is not None:
            return previous @ self._transition(q[:1])[0]
        if self.matrix is not None:
            return previous @ self.matrix
        return previous * self.stay + q[0] * (1 - self.stay)

    def probabilities(self, x):
        if self.scores is not None:
            return self.scores.probabilities(x)
        return self.table[cells(self.cuts, x)]

    def sequence(self, x, elapsed=-1):
        q = self.probabilities(x)
        if self.duration is None:
            return q, -1
        return self.duration.apply(x, q, elapsed)

    def predict(self, q, previous=None):
        if not self.temporal or not len(q):
            return q
        start = self._start(q, previous)
        return _scan(start, self._transition(q[1:]), normalize=False)

    def _transition(self, q):
        if self.duration is not None:
            k = self.duration.component
            # Make the arrival of state k conditional on elapsed time.
            # Other destinations retain their relative Markov odds.
            base = reroute(q, k, np.full(len(q), 1.0e-12))
            return reroute(self._base_transition(base), k, q[:, k, None])
        return self._base_transition(q)

    def _base_transition(self, q):
        if self.matrix is not None:
            return np.broadcast_to(self.matrix, (len(q), *self.matrix.shape))
        return self.stay * np.eye(q.shape[1]) + (1 - self.stay) * q[:, None, :]

    def infer(self, q, emissions, *, previous=None, smooth=False):
        """Filter, or smooth and collect EM sufficient statistics for the gate."""
        offset = emissions.max(axis=1)
        if not np.isfinite(offset).all():
            raise ValueError("No component has a finite log density")
        likelihood = np.exp(emissions - offset[:, None])
        if self.temporal and len(q):
            start = self._start(q, previous)
            transition = self._transition(q[1:])
            prior = _scan(start, likelihood[:-1, :, None] * transition, normalize=True)
        else:
            prior = q
        filtered = prior * likelihood
        evidence = filtered.sum(axis=1)
        filtered /= evidence[:, None]
        if not smooth:
            return prior, filtered, offset + np.log(evidence)
        copy = np.zeros_like(q)
        collect = not self.cuts and q.shape[1] > 1 and len(q) > 1
        if not self.temporal or len(q) < 2:
            # Without memory consecutive posteriors factorize exactly.
            return filtered, _Flow(filtered[:-1].T @ filtered[1:], copy) if collect else copy
        reverse = filtered[:-1, None, :] * transition.transpose(0, 2, 1) / prior[1:, :, None]
        gamma = _scan(filtered[-1], reverse[::-1], normalize=False)[::-1]
        gamma /= gamma.sum(axis=1, keepdims=True)
        # Only redraws supply evidence for the conditional input gate.
        copy[1:] = gamma[1:] * (self.stay * filtered[:-1] / prior[1:])
        if collect:
            counts = np.einsum("tji,tj->ij", reverse, gamma[1:])
            return gamma, _Flow(counts, copy if self.matrix is None else None)
        return gamma, copy


def cells(cuts, x):
    index = np.zeros(len(x), dtype=int)
    for bit, (axis, cut) in enumerate(cuts):
        index += (x[:, axis] > cut).astype(int) << bit
    return index


def maximize(cuts, index, gamma, copy):
    """Estimate redraw probabilities with half counts and weak pooling for sparse cells."""
    if isinstance(copy, _Flow):
        ordinary = None if copy.copy is None else maximize(cuts, index, gamma, copy.copy)
        return directional(ordinary, gamma, copy.counts)
    redraw = np.maximum(0, gamma - copy)
    k = gamma.shape[1]
    counts = np.column_stack([np.bincount(index, weights=w, minlength=1 << len(cuts)) for w in redraw.T])
    marginal = (redraw.sum(axis=0) + 0.5) / (redraw.sum() + 0.5 * k)
    counts += 0.5 + 2 * marginal
    stay = float(copy.sum() / (len(gamma) + 1))
    return Gate(cuts, counts / counts.sum(axis=1, keepdims=True), stay)


def directional(ordinary, gamma, counts):
    """Shrink the directed component of transition counts towards copy or redraw."""
    k = counts.shape[0]
    totals = counts.sum(1, keepdims=True)
    marginal = (gamma.sum(0) + 0.5) / (len(gamma) + k * 0.5)
    # Match excess self-transitions above independent draws, with one
    # pseudo-exit. A strict copy gate cannot represent a negative contrast.
    expected = totals[:, 0] @ marginal
    stay = float(max(0, np.trace(counts) - expected) / (counts.sum() + 1 - expected))
    base = stay * np.eye(k) + (1 - stay) * marginal
    directed = (counts + 0.5) / (totals + 0.5 * k)
    # Penalize the extra k(k-1)-k parameters. At least one direction
    # is available even at k=2, where the copy rate can hit its boundary.
    gain = 2 * np.sum(counts * np.log(directed / base))
    cost = max(1, k * (k - 2)) * np.log(len(gamma))
    if gain <= cost:
        return ordinary if ordinary is not None else Gate((), marginal[None], stay)
    matrix = base + (1 - cost / gain) * (directed - base)
    return Gate((), marginal[None], stay, matrix)


def expectation(gate, index, errors, scales):
    return gate.infer(gate.table[index], _log_density(errors, scales), smooth=True)


@dataclass(frozen=True)
class Model:
    """One gating process and one LightGBM mean per state."""

    trees: tuple
    scales: np.ndarray
    gate: Gate
    trend: np.ndarray | None = None
    noise: tuple = ()
    innovation: np.ndarray | None = None
    response: tuple[tuple[int, ...], np.ndarray] | None = None
    # Observed input range of each expert, or None. Slopes are not extended beyond it.
    bounds: tuple = ()

    def __post_init__(self):
        a = self.innovation
        if a is not None and (
            a.shape != (self.size, 2) or not np.isfinite(a).all() or (abs(a[:, 0]) > 1).any() or (a[:, 1] <= 0).any()
        ):
            raise ValueError("Invalid autoregressive parameters")

    @property
    def size(self):
        return len(self.trees)

    @property
    def width(self):
        return self.trees[0].num_feature() if self.trend is None else len(self.trend) - 1

    def lengths(self):
        return [0 if b is None else b.current_iteration() for b in self.trees]

    def means(self, x):
        if not len(x):
            return np.empty((0, self.size))
        # A pruned component can consist of just its affine leaf.
        result = np.zeros((len(x), self.size))
        shared = {}
        for limits in self.bounds:
            if limits is not None and id(limits) not in shared:
                shared[id(limits)] = np.clip(x, *limits)
        inputs = [shared.get(id(limits), x) for limits in self.bounds] or [x] * self.size
        if self.trend is not None:
            result[:] = affine(x, self.trend)
            for j, z in enumerate(inputs):
                if z is not x:
                    result[:, j] = affine(z, self.trend[:, j : j + 1])[:, 0]
        for j, tree in enumerate(self.trees):
            if tree is not None:
                result[:, j] += tree.predict(inputs[j], num_threads=1)
        if self.response is not None:
            cols, beta = self.response
            levels = x[:, cols]
            result += (levels[:, :1] - result) * beta[:, 0]
            result -= np.einsum("ij,kj->ik", np.diff(levels, axis=1), beta[:, 1:])
        return result

    def sigma(self, x):
        return conditional(x, self.scales, self.noise)

    def forecast(self, x, y=None, *, previous=None):
        """Apply each state's lag only to rows with an observed predecessor."""
        means, sigma = self.means(x), self.sigma(x)
        if self.innovation is None or not len(x):
            return means, sigma, previous
        # Lag the *unadjusted* standardized residual in expert order.
        # Only the first forecast has such a lag in an unlabelled batch.
        sigma = np.broadcast_to(sigma, means.shape).astype(float)
        stop = 1 if y is None else len(x)
        history = np.zeros_like(means[:stop])
        if previous is not None:
            history[0] = previous
        if y is not None:
            raw = np.clip((y[:, None] - means) / sigma, -4, 4)
            history[1:] = raw[:-1]
            last = raw[-1].copy()
        else:
            last = previous
        active = np.isfinite(x[:stop, -1])
        if previous is None:
            active[0] = False
        rows = np.flatnonzero(active)
        means[rows] += sigma[rows] * self.innovation[:, 0] * history[rows]
        sigma[rows] *= self.innovation[:, 1]
        return means, sigma, last

    def errors(self, x, y):
        mean, sigma, _ = self.forecast(x, y)
        return y[:, None] - mean, sigma

    def posterior(self, x, y):
        return self.gate.infer(self.gate.sequence(x)[0], _log_density(*self.errors(x, y)), smooth=True)[0]


def affine(x, coefficients):
    """Keep the same reduction order for one-row updates and batched replay."""
    return coefficients[0] + np.einsum("ij,jk->ik", np.nan_to_num(x), coefficients[1:])
