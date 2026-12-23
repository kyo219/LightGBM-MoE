"""Prediction and stream checkpoints for selected adaptive regimes."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ._regime_filter import forecast, forward
from ._switching import PredictiveDistribution, SwitchingRegressor, _log_density, _read, _targets
from .basic import Booster
from .local_growth import pred

_FORMAT = "adaptive-regimes-v1"
_FILTER_FORMAT = "adaptive-regime-filter-v1"


def _probabilities(values, shape):
    if (
        values.shape != shape
        or not np.isfinite(values).all()
        or (values < 0).any()
        or not np.allclose(values.sum(axis=-1), 1, rtol=0, atol=1e-10)
    ):
        raise ValueError("Invalid regime probabilities")


@dataclass(frozen=True)
class _Intervals:
    """A piecewise constant gate on one feature in left-to-right order."""

    axis: int
    cuts: np.ndarray
    columns: np.ndarray

    def probabilities(self, x):
        k = len(self.columns)
        label = self.columns[np.searchsorted(self.cuts, x[:, self.axis])]
        return np.clip(np.eye(k)[label], 1e-6, 1 - 1e-6)


@dataclass(frozen=True)
class _Mixture:
    center: np.ndarray
    scale: np.ndarray
    beta: np.ndarray
    forests: tuple
    scales: np.ndarray
    initial: np.ndarray
    transition: np.ndarray | None = None
    gate: tuple | None = None
    intervals: _Intervals | None = None

    def __post_init__(self):
        width, count = self.center.size, self.scales.size
        if (
            not width
            or not count
            or self.center.shape != (width,)
            or self.scale.shape != (width,)
            or self.beta.shape != (width + 1, count)
            or self.scales.shape != (count,)
            or not all(np.isfinite(a).all() for a in (self.center, self.scale, self.beta, self.scales))
            or (self.scale <= 0).any()
            or (self.scales <= 0).any()
            or (np.diff(self.scales) < 0).any()
            or len(self.forests) != count
        ):
            raise ValueError("Invalid regime experts or scales")
        _probabilities(self.initial, (count,))
        if self.transition is not None:
            _probabilities(self.transition, (count, count))
        if self.gate is not None and (self.transition is not None or len(self.gate) != count or None in self.gate):
            raise ValueError("Invalid regime gate")
        if self.intervals is not None:
            g = self.intervals
            if (
                self.gate is not None
                or self.transition is not None
                or not isinstance(g.axis, int)
                or not 0 <= g.axis < width
                or g.cuts.shape != (count - 1,)
                or not np.isfinite(g.cuts).all()
                or (np.diff(g.cuts) <= 0).any()
                or g.columns.dtype.kind not in "iu"
                or not np.array_equal(np.sort(g.columns), np.arange(count))
            ):
                raise ValueError("Invalid interval gate")
        for tree in self.forests + (self.gate or ()):
            if tree is not None and (tree.num_feature() != width or tree.num_model_per_iteration() != 1):
                raise ValueError("Invalid regime tree width or output")

    def means(self, x):
        means = self.beta[0] + ((x - self.center) / self.scale) @ self.beta[1:]
        if len(x):
            for k, tree in enumerate(self.forests):
                if tree is not None:
                    means[:, k] += tree.predict(x, raw_score=True, num_threads=1)
        return means

    def distribution(self, x, y=None, previous=None):
        x = np.asarray(x, dtype=float)
        if x.ndim != 2 or x.shape[1] != len(self.center) or not np.isfinite(x).all():
            raise ValueError("Expected finite features in training column order")
        if y is not None:
            y = _targets(y, len(x))
        means = self.means(x)
        if self.transition is not None:
            if y is None or not len(x):
                prob = forecast(self.initial, self.transition, len(x), previous=previous)
            else:
                emission = _log_density(y[:, None] - means, self.scales)
                prob, posterior, _ = forward(self.initial, self.transition, emission, previous=previous)
                previous = posterior[-1].copy()
        elif self.intervals is not None:
            prob = self.intervals.probabilities(x)
            prob /= prob.sum(axis=1, keepdims=True)
        elif self.gate is not None and len(x):
            prob = np.clip(np.column_stack([pred(tree, x) for tree in self.gate]), 1e-6, 1 - 1e-6)
            prob /= prob.sum(axis=1, keepdims=True)
        else:
            prob = np.broadcast_to(self.initial, means.shape).copy()
        return PredictiveDistribution((prob * means).sum(axis=1), prob, self.scales.copy(), means), previous

    def _record(self):
        return {
            "center": self.center.tolist(),
            "scale": self.scale.tolist(),
            "beta": self.beta.tolist(),
            "forests": [None if tree is None else tree.model_to_string() for tree in self.forests],
            "scales": self.scales.tolist(),
            "initial": self.initial.tolist(),
            "transition": None if self.transition is None else self.transition.tolist(),
            "intervals": None
            if self.intervals is None
            else {
                "axis": self.intervals.axis,
                "cuts": self.intervals.cuts.tolist(),
                "columns": self.intervals.columns.tolist(),
            },
            "gate": None if self.gate is None else [tree.model_to_string() for tree in self.gate],
        }

    @classmethod
    def _restore(cls, obj):
        forests = tuple(None if s is None else Booster(model_str=s) for s in obj["forests"])
        g = obj.get("intervals")
        gate = obj["gate"]
        if gate is not None:
            if not all(isinstance(s, str) and s for s in gate):
                raise ValueError("Invalid regime gate")
            gate = tuple(Booster(model_str=s) for s in gate)
        return cls(
            np.asarray(obj["center"], dtype=float),
            np.asarray(obj["scale"], dtype=float),
            np.asarray(obj["beta"], dtype=float),
            forests,
            np.asarray(obj["scales"], dtype=float),
            np.asarray(obj["initial"], dtype=float),
            None if obj["transition"] is None else np.asarray(obj["transition"], dtype=float),
            gate,
            None if g is None else _Intervals(g["axis"], np.asarray(g["cuts"], float), np.asarray(g["columns"])),
        )


@dataclass(frozen=True)
class _Branch:
    source: str
    model: _Mixture | SwitchingRegressor
    lag: float = 0.0
    ordered: bool = False

    def __post_init__(self):
        if not isinstance(self.source, str) or not isinstance(self.ordered, bool):
            raise ValueError("Invalid regime branch")
        if isinstance(self.model, _Mixture) and self.ordered:
            raise ValueError("Only switching branches have an ordered law")
        if not isinstance(self.lag, (int, float)) or not -1 < self.lag < 1:
            raise ValueError("Invalid residual lag")
        if self.lag and (self.ordered or self.count != 1 or self.kind == "markov"):
            raise ValueError("Invalid residual lag")

    @property
    def width(self):
        return len(self.model.center if isinstance(self.model, _Mixture) else self.model._model.center)

    @property
    def law(self):
        return self.model._ordered if self.ordered else self.model._static

    @property
    def count(self):
        if isinstance(self.model, _Mixture):
            return len(self.model.scales)
        return 1 if self.law.experts is None else 2

    @property
    def kind(self):
        if isinstance(self.model, SwitchingRegressor):
            return self.law.kind
        if self.model.transition is not None:
            return "markov"
        if self.model.intervals is not None:
            return "intervals"
        return "mixture" if self.model.gate is None else "tree"

    def distribution(self, x, y=None, previous=None):
        if not self.lag:
            if isinstance(self.model, _Mixture):
                return self.model.distribution(x, y, previous)
            return self.model._forecast(self.law, x, target=y, previous=previous)

        base = self.model.distribution(x)[0] if isinstance(self.model, _Mixture) else self.model.predict_distribution(x)
        n = len(base.mean)
        last = 0.0 if previous is None else previous
        if y is None:
            shift = last * self.lag ** np.arange(1, n + 1)
        else:
            residual = _targets(y, n) - base.mean
            if not np.isfinite(residual).all():
                raise ValueError("Expected finite residuals")
            shift = self.lag * np.r_[last, residual][:n]
            if n:
                previous = float(residual[-1])
        return PredictiveDistribution(base.mean + shift, base.probabilities, base.scales), previous

    def _record(self):
        return {
            "source": self.source,
            "mixture": isinstance(self.model, _Mixture),
            "model": self.model._record(),
            "lag": self.lag,
            "ordered": self.ordered,
        }

    @classmethod
    def _restore(cls, obj):
        if not isinstance(obj["mixture"], bool):
            raise ValueError("Invalid regime branch")
        model = _Mixture if obj["mixture"] else SwitchingRegressor
        return cls(obj["source"], model._restore(obj["model"]), obj["lag"], obj["ordered"])


class AdaptiveRegimeRegressor:
    """Independent predictions and an optional ordered model for each new sequence."""

    def __init__(self, static: _Branch, ordered: _Branch, history):
        if static.width != ordered.width or static.ordered or static.lag or static.kind == "markov":
            raise ValueError("Inconsistent regime width or static branch")
        if not isinstance(history, list) or not all(isinstance(row, dict) for row in history):
            raise ValueError("Invalid regime history")
        self._static = static
        self._ordered = ordered
        self.history = history

    @property
    def selection(self):
        """Return the selected sources, gate kinds, mean expert counts and residual lag."""
        return {
            "static": self._static.kind,
            "ordered": self._ordered.kind,
            "static_count": self._static.count,
            "ordered_count": self._ordered.count,
            "static_source": self._static.source,
            "ordered_source": self._ordered.source,
            "lag": self._ordered.lag,
        }

    def predict_distribution(self, x):
        """Predict independent rows without using past observations."""
        return self._static.distribution(x)[0]

    def predict(self, x):
        """Return independent predictive means."""
        return self.predict_distribution(x).mean

    def filter(self):
        """Start a separate sequence with no previous observations."""
        return AdaptiveRegimeFilter(self)

    def _record(self):
        return {
            "format": _FORMAT,
            "static": self._static._record(),
            "ordered": None if self._ordered is self._static else self._ordered._record(),
            "history": self.history,
        }

    def save_model(self, filename):
        """Save both branches and their selection history."""
        Path(filename).write_text(json.dumps(self._record(), allow_nan=False), encoding="utf-8")

    @classmethod
    def _restore(cls, obj):
        if obj.get("format") != _FORMAT:
            raise ValueError("Unsupported adaptive regime format")
        static = _Branch._restore(obj["static"])
        ordered = static if obj["ordered"] is None else _Branch._restore(obj["ordered"])
        return cls(static, ordered, obj["history"])

    @classmethod
    def load_model(cls, filename):
        """Load a trusted adaptive regime model."""
        return cls._restore(_read(filename, (_FORMAT,)))


class AdaptiveRegimeFilter:
    """One ordered stream. Only observations advance the state."""

    def __init__(self, model: AdaptiveRegimeRegressor):
        self._model = model
        self._previous = None

    def predict_distribution(self, x):
        """Forecast without updating. AR intervals use one-step innovation scales at every horizon."""
        return self._model._ordered.distribution(x, previous=self._previous)[0]

    def predict(self, x):
        """Return forecast means without advancing the stream."""
        return self.predict_distribution(x).mean

    def predict_then_observe(self, x, y):
        """Predict each row before conditioning on its target."""
        result, self._previous = self._model._ordered.distribution(x, np.asarray(y, dtype=float), self._previous)
        return result

    def observe(self, x, y):
        """Condition on a contiguous sequence of labeled rows."""
        self.predict_then_observe(x, y)

    def save_model(self, filename):
        """Save the selected model and current posterior or last residual."""
        previous = self._previous
        if isinstance(previous, np.ndarray):
            previous = previous.tolist()
        record = {"format": _FILTER_FORMAT, "model": self._model._record(), "previous": previous}
        Path(filename).write_text(json.dumps(record, allow_nan=False), encoding="utf-8")

    @classmethod
    def load_model(cls, filename):
        """Resume a trusted filter checkpoint."""
        obj = _read(filename, (_FILTER_FORMAT,))
        result = cls(AdaptiveRegimeRegressor._restore(obj["model"]))
        branch = result._model._ordered
        previous = obj["previous"]
        if previous is not None:
            if branch.kind == "markov":
                previous = np.asarray(previous, dtype=float)
                _probabilities(previous, (branch.count,))
            elif not isinstance(previous, (float, int)) or not np.isfinite(previous):
                raise ValueError("Invalid regime filter state")
            elif not branch.lag and (
                isinstance(branch.model, _Mixture) or not branch.law.persistence or not 0 <= previous <= 1
            ):
                raise ValueError("Invalid regime filter probability")
        result._previous = previous
        return result
