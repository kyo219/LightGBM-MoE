"""Causal attenuation of fitted residual corrections from observed outcomes."""

import json
from pathlib import Path

import numpy as np

from .residual import ExpertRegressor

_DECAY = 15 / 16
_FORMAT = "residual-expert-monitor-v1"


def _weights(energy, score, squares):
    # The least-squares multiplier is 1 + score / energy. Give the original
    # model the benefit of one root-sum-square of the discounted score terms.
    adjustment = np.minimum(score + np.sqrt(squares), 0)
    np.maximum(adjustment, -energy, out=adjustment)
    np.divide(adjustment, energy, where=energy > 0, out=adjustment)
    return 1 + adjustment


def _path(parts, y, state):
    """Return multipliers after 0..n observations and a new state, without mutating the input."""
    y = np.asarray(y, dtype=float)
    if y.shape != (len(parts),) or not np.isfinite(y).all():
        raise ValueError("Expected one finite target per row, in observation order")
    result = np.empty((len(parts) + 1, parts.shape[1] - 1))
    result[0] = _weights(*state)
    updated = state.copy()
    # Always score the frozen prediction, even for experts currently turned off.
    with np.errstate(over="ignore", invalid="ignore"):
        error = y - parts.sum(axis=1)
        for j, effect in enumerate(parts[:, 1:].T):
            active = effect != 0
            if not active.any():
                result[1:, j] = result[0, j]
                continue

            from scipy.signal import lfilter  # noqa: PLC0415

            # An abstention neither supplies evidence nor ages past observations.
            delta = effect[active]
            term = delta * error[active]
            series = []
            for i, values in enumerate((delta**2, term, term**2)):
                decay = _DECAY**2 if i == 2 else _DECAY
                path, _ = lfilter([1.0], [1.0, -decay], values, zi=[decay * state[i, j]])
                updated[i, j] = path[-1]
                series.append(path)
            result[1:, j] = np.r_[result[0, j], _weights(*series)][active.cumsum()]
    if not np.isfinite(updated).all() or not np.isfinite(result).all():
        raise ValueError("Non-finite feedback statistics")
    return result, updated


class ExpertMonitor:
    """Adapt a fixed ExpertRegressor to one ordered stream of labels.

    Predictions are read-only. Call observe once for each labeled batch in
    arrival order, using the original features. Start a new monitor for each
    independent stream. No features, outcomes or pending requests are stored.
    """

    def __init__(self, model: ExpertRegressor):
        self._model = model
        self._state = np.zeros((3, len(model.gates)))

    @property
    def weights(self):
        """Return the current multiplier for each expert, excluding the shared prediction."""
        return _weights(*self._state)

    def contributions(self, x):
        """Return the shared prediction and the currently attenuated corrections."""
        parts = self._model.contributions(x)
        parts[:, 1:] *= self.weights
        return parts

    def predict(self, x):
        """Predict the whole batch with the current multipliers, without updating them."""
        return self.contributions(x).sum(axis=1)

    def observe(self, x, y):
        """Apply newly available outcomes in arrival order. This does not refit any trees."""
        _, self._state = _path(self._model.contributions(x), y, self._state)

    def predict_then_observe(self, x, y):
        """Replay immediate feedback, predicting each row before observing its own label.

        This advances the monitor. For delayed feedback use predict and observe separately.
        """
        parts = self._model.contributions(x)
        weights, state = _path(parts, y, self._state)
        parts[:, 1:] *= weights[:-1]
        self._state = state
        return parts.sum(axis=1)

    def save_model(self, filename):
        """Save the fitted model and this stream's feedback statistics together."""
        obj = {"format": _FORMAT, "model": self._model._record(), "state": self._state.tolist()}
        Path(filename).write_text(json.dumps(obj, allow_nan=False), encoding="utf-8")

    @classmethod
    def load_model(cls, filename):
        """Resume a trusted monitor checkpoint, including its fitted model."""
        obj = json.loads(Path(filename).read_text(encoding="utf-8"))
        if obj.get("format") != _FORMAT:
            raise ValueError("Unsupported expert monitor format")
        monitor = cls(ExpertRegressor._restore(obj["model"]))
        monitor._state = _restore_state(obj.get("state"), len(monitor._model.gates))
        return monitor


def _restore_state(values, count):
    state = np.asarray(values, dtype=float)
    if state.shape != (3, count) or not np.isfinite(state).all() or (state[[0, 2]] < 0).any():
        raise ValueError("Invalid expert monitor state")
    return state
