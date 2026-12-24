"""One conditional Markov gate. Smoothing is confined to labelled training data."""

from dataclasses import dataclass

import numpy as np

from ._regime_filter import _scan
from ._switching import _log_density


@dataclass(frozen=True)
class Gate:
    """Draw from the current input cell, or copy the preceding state with probability stay."""

    cuts: tuple
    table: np.ndarray
    stay: float

    def probabilities(self, x):
        return self.table[cells(self.cuts, x)]

    def predict(self, q, previous=None):
        if not self.stay or not len(q):
            return q
        start = q[0] if previous is None else previous * self.stay + q[0] * (1 - self.stay)
        return _scan(start, self._transition(q[1:]), normalize=False)

    def _transition(self, q):
        return self.stay * np.eye(q.shape[1]) + (1 - self.stay) * q[:, None, :]

    def infer(self, q, emissions, *, previous=None, smooth=False):
        """Filter, and optionally return smoothed state and latent copy-event probabilities."""
        offset = emissions.max(axis=1)
        if not np.isfinite(offset).all():
            raise ValueError("No component has a finite log density")
        likelihood = np.exp(emissions - offset[:, None])
        if self.stay and len(q):
            start = q[0] if previous is None else previous * self.stay + q[0] * (1 - self.stay)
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
        if not self.stay or len(q) < 2:
            return filtered, copy
        reverse = filtered[:-1, None, :] * transition.transpose(0, 2, 1) / prior[1:, :, None]
        gamma = _scan(filtered[-1], reverse[::-1], normalize=False)[::-1]
        gamma /= gamma.sum(axis=1, keepdims=True)
        # Only redraws supply evidence for the conditional input gate.
        copy[1:] = gamma[1:] * (self.stay * filtered[:-1] / prior[1:])
        return gamma, copy


def cells(cuts, x):
    index = np.zeros(len(x), dtype=int)
    for bit, (axis, cut) in enumerate(cuts):
        index += (x[:, axis] > cut).astype(int) << bit
    return index


def maximize(cuts, index, gamma, copy):
    """Estimate redraw probabilities with half counts and weak pooling for sparse cells."""
    redraw = np.maximum(0, gamma - copy)
    k = gamma.shape[1]
    counts = np.column_stack([np.bincount(index, weights=w, minlength=1 << len(cuts)) for w in redraw.T])
    marginal = (redraw.sum(axis=0) + 0.5) / (redraw.sum() + 0.5 * k)
    counts += 0.5 + 2 * marginal
    stay = float(copy.sum() / (len(gamma) + 1))
    return Gate(cuts, counts / counts.sum(axis=1, keepdims=True), stay)


def expectation(gate, index, errors, scales):
    return gate.infer(gate.table[index], _log_density(errors, scales), smooth=True)


@dataclass(frozen=True)
class Model:
    """One gating process and one LightGBM mean per state."""

    trees: tuple
    scales: np.ndarray
    gate: Gate
    trend: np.ndarray | None = None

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
        if self.trend is not None:
            result[:] = affine(x, self.trend)
        for j, tree in enumerate(self.trees):
            if tree is not None:
                result[:, j] += tree.predict(x, num_threads=1)
        return result

    def posterior(self, x, y):
        return expectation(self.gate, cells(self.gate.cuts, x), y[:, None] - self.means(x), self.scales)[0]


def affine(x, coefficients):
    """Keep the same reduction order for one-row updates and batched replay."""
    return coefficients[0] + np.einsum("ij,jk->ik", np.nan_to_num(x), coefficients[1:])
