"""Causal forecast recalibration for series whose errors concentrate in shocks."""

from typing import NamedTuple

import numpy as np
from scipy.special import expit, ndtri

from ._switching import PredictiveDistribution


class _Scale(NamedTuple):
    center: float
    spread: float
    error: float

    @classmethod
    def estimate(cls, forecast, y):
        residual = y - forecast.mean
        error = np.sqrt(np.mean(residual**2))
        spread = np.std(y)
        if min(error, spread) <= 0 or np.mean((residual / error) ** 4) <= 9:
            return None
        # Switching variances alone can give very heavy marginal tails.
        # Only try recalibration if the *conditional* forecasts also look
        # miscalibrated. Normal PIT scores have second moment 1 (variance
        # of their squares 2). This is a screen, not an independence test.
        z = ndtri(np.clip(forecast.cdf(y), 1e-10, 1 - 1e-10))
        if abs(np.mean(z**2) - 1) <= 3 * np.sqrt(2 / len(y)):
            return None
        return cls(float(np.mean(y)), float(spread), float(error))

    @classmethod
    def restore(cls, values):
        if (
            not isinstance(values, list)
            or len(values) != 3
            or any(type(v) not in (float, int) or not np.isfinite(v) for v in values)
            or min(values[1:]) <= 0
        ):
            raise ValueError("Invalid calibration scale")
        return cls(*values)


class _State(NamedTuple):
    gram: np.ndarray
    rhs: np.ndarray
    odds: float  # log odds of the corrected distribution

    @classmethod
    def start(cls):
        # Ridge prior on the intercept, slope and static forecast adjustment.
        return cls(np.eye(3) * 64, np.zeros(3), 0.0)

    @classmethod
    def restore(cls, values):
        if not isinstance(values, list) or len(values) != 3:
            raise ValueError("Invalid calibration state")
        gram, rhs = (np.asarray(v, dtype=float) for v in values[:2])
        odds = values[-1]
        if (
            gram.shape != (3, 3)
            or rhs.shape != (3,)
            or type(odds) not in (float, int)
            or not np.isfinite(odds)
            or not np.isfinite(rhs).all()
            or not np.isfinite(gram).all()
            or not np.array_equal(gram, gram.T)
            or np.linalg.eigvalsh(gram).min() < 64 - 1e-6
        ):
            raise ValueError("Invalid calibration state")
        return cls(gram, rhs, odds)

    def forecast(self, scale, d, static, y=None):
        if not len(d.mean):
            return d, self
        design = np.column_stack(
            [np.ones(len(static)), (d.mean - scale.center) / scale.spread, (static - d.mean) / scale.error]
        )
        design = np.clip(design, -5, 5)
        if y is None:
            # No hypothetical target or update between unobserved rows.
            beta = np.linalg.solve(self.gram, self.rhs)
            shift = (design * beta).sum(1)
            odds = np.full(len(shift), self.odds)
            state = self
        else:
            # Prefixes include the saved state *before* adding each row.
            gram = _prefix(self.gram, design[:, :, None] * design[:, None, :])
            rhs = _prefix(self.rhs, (y - d.mean)[:, None] * design)
            beta = np.linalg.solve(gram[:-1], rhs[:-1, :, None])[..., 0]
            shift = (design * beta).sum(1)
            # The two forecasters have equal prior odds. Each density is
            # issued before this target, even though both can now learn it.
            odds = _prefix(self.odds, d.logpdf(y - shift) - d.logpdf(y))
            if not np.isfinite(odds).all() or not np.isfinite(rhs).all():
                raise ValueError("Invalid calibration update")
            state = _State(gram[-1].copy(), rhs[-1].copy(), float(odds[-1]))
            odds = odds[:-1]
        # Keep the minority distribution when the larger weight rounds to one.
        weight = expit(odds)
        probabilities = np.stack([d.probabilities * expit(-odds[:, None]), d.probabilities * weight[:, None]], axis=2)
        means = np.stack([d.component_means, d.component_means + shift[:, None]], axis=2)
        shape = (len(shift), -1)
        result = PredictiveDistribution(
            d.mean + weight * shift, probabilities.reshape(shape), np.repeat(d.scales, 2), means.reshape(shape)
        )
        return result, state


def _prefix(initial, increments):
    """Sum in observation order, including when callers split a batch."""
    return np.cumsum(np.concatenate([np.asarray(initial)[None], increments]), axis=0)
