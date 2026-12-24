"""A single growing LightGBM mixture. No ensemble selection or external tuning."""

import json
from pathlib import Path

import numpy as np

from ._additive import _prepare
from ._growing_chain import Gate, Model
from ._growing_train import LIMIT, WINDOW, discover, revise
from ._switching import PredictiveDistribution, _log_density, _targets
from .basic import Booster


def _features(x, width):
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[1] != width or not np.isfinite(x).all():
        raise ValueError(f"Expected a finite matrix with {width} columns")
    return x


def _distribution(mean, prob, scales):
    order = scales.argsort(kind="stable")
    return PredictiveDistribution((mean * prob).sum(1), prob[:, order], scales[order], mean[:, order])


def _join(chunks):
    if len(chunks) == 1:
        return chunks[0]
    # Each revision can change every scale. Give each version its own
    # columns; components from inactive versions have zero probability.
    # Consecutive blocks normally share scales. Limit the output width
    # to the sum over distinct versions, independent of sequence length.
    offsets = {}
    widths = []
    width = 0
    for d in chunks:
        key = d.scales.tobytes()
        if key not in offsets:
            offsets[key] = width
            widths.append(d.scales)
            width += len(d.scales)
    scales = np.concatenate(widths)
    n = sum(len(d.mean) for d in chunks)
    probabilities = np.zeros((n, width))
    means = np.zeros_like(probabilities)
    row = 0
    for d in chunks:
        col = offsets[d.scales.tobytes()]
        block = np.s_[row : row + len(d.mean), col : col + len(d.scales)]
        probabilities[block], means[block] = d.probabilities, d.component_means
        row += len(d.mean)
    return _distribution(means, probabilities, scales)


class GrowingMoE:
    """One fitted conditional mixture. Expert indices are stable within a model version."""

    def __init__(self, model, history):
        self._model = model
        self.history = tuple(history)
        self._width = model.trees[0].num_feature()

    @property
    def n_experts(self):
        """Return the number of active components."""
        return self._model.size

    @property
    def persistence(self):
        """Probability of retaining the last latent state instead of drawing again."""
        return self._model.gate.stay

    @property
    def scales(self):
        """Return component noise scales in expert order."""
        return self._model.scales.copy()

    def predict_experts(self, x):
        """Return the individual tree-ensemble means in expert order."""
        return self._model.means(_features(x, self._width))

    def predict_proba(self, x):
        """Return independent state probabilities before observing any outcomes."""
        return self._model.gate.probabilities(_features(x, self._width))

    def responsibilities(self, x, y):
        """Smoothed probabilities given all outcomes. For retrospective diagnostics only."""
        x = _features(x, self._width)
        return self._model.posterior(x, _targets(y, len(x)))

    def predict_distribution(self, x):
        """Return the independent forecast, with components sorted by scale."""
        return _distribution(self.predict_experts(x), self.predict_proba(x), self.scales)

    def predict(self, x):
        """Predict independent rows."""
        return self.predict_distribution(x).mean

    def filter(self):
        """Start a new sequence. Observing outcomes changes only this sequence."""
        return GrowingFilter(self)

    def _record(self):
        gate = self._model.gate
        return {
            "format": "growing-moe-v1",
            "trees": [b.model_to_string(num_iteration=-1) for b in self._model.trees],
            "scales": self.scales.tolist(),
            "cuts": gate.cuts,
            "table": gate.table.tolist(),
            "stay": gate.stay,
            "history": self.history,
        }

    @classmethod
    def _restore(cls, data):
        if not isinstance(data, dict) or data.get("format") != "growing-moe-v1":
            raise ValueError("Invalid growing model format")
        try:
            trees = tuple(Booster(model_str=s) for s in data["trees"])
            width = trees[0].num_feature()
            scales = np.asarray(data["scales"], dtype=float)
            cuts = tuple((j, v) for j, v in data["cuts"])
            table = np.asarray(data["table"], dtype=float)
            stay = float(data["stay"])
            history = data["history"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError("Malformed growing model") from exc
        if (
            not 1 <= len(trees) <= LIMIT
            or not 0 <= stay < 1
            or any(b.num_feature() != width or b.num_model_per_iteration() != 1 for b in trees)
            or scales.shape != (len(trees),)
            or not np.isfinite(scales).all()
            or np.any(scales <= 0)
            or len(cuts) >= LIMIT
            or any(type(j) is not int or not 0 <= j < width or not np.isfinite(v) for j, v in cuts)
            or table.shape != (1 << len(cuts), len(trees))
            or not np.isfinite(table).all()
            or np.any(table <= 0)
            or not np.allclose(table.sum(axis=1), 1, rtol=0, atol=1e-12)
            or not isinstance(history, list)
            or not all(isinstance(r, dict) for r in history)
        ):
            raise ValueError("Invalid growing model")
        return cls(Model(trees, scales, Gate(cuts, table, stay)), history)

    def save_model(self, filename):
        """Save the learned trees, gate and training trace, without observation history."""
        Path(filename).write_text(json.dumps(self._record(), allow_nan=False), encoding="utf-8")

    @classmethod
    def load_model(cls, filename):
        """Restore a trusted model saved by save_model."""
        return cls._restore(json.loads(Path(filename).read_text(encoding="utf-8")))


class GrowingFilter:
    """Causal predictions. Review a completed block only after issuing all its forecasts."""

    def __init__(self, model):
        self.model = model
        self._previous = None
        self._x = np.empty((0, model._width))
        self._y = np.empty(0)
        self.observed = 0
        self.history = []

    def predict_distribution(self, x):
        """Forecast without advancing the sequence."""
        m = self.model
        q = m.predict_proba(x)
        return _distribution(m.predict_experts(x), m._model.gate.predict(q, self._previous), m.scales)

    def predict(self, x):
        """Forecast a sequence without observing outcomes."""
        return self.predict_distribution(x).mean

    def predict_then_observe(self, x, y):
        """Predict each row before revealing its label. Independent of batch boundaries."""
        x = _features(x, self.model._width)
        y = _targets(y, len(x))
        if not len(x):
            return self.predict_distribution(x)
        offset = 0
        chunks = []
        while offset < len(x):
            stop = min(len(x), offset + WINDOW - len(self._y))
            z, t = x[offset:stop], y[offset:stop]
            m = self.model
            means = m.predict_experts(z)
            prior, posterior, _ = m._model.gate.infer(
                m.predict_proba(z), _log_density(t[:, None] - means, m.scales), previous=self._previous
            )
            chunks.append(_distribution(means, prior, m.scales))
            self._previous = posterior[-1].copy()
            self._x = np.concatenate([self._x, z])
            self._y = np.concatenate([self._y, t])
            self.observed += len(t)
            offset = stop
            if len(self._y) == WINDOW:
                updated, event = revise(m._model, self._x, self._y)
                self.history.append(dict(event, observed=self.observed))
                if updated is not None:
                    self.model = GrowingMoE(updated, m.history)
                    self._previous = updated.posterior(self._x, self._y)[-1].copy()
                self._x, self._y = np.empty((0, m._width)), np.empty(0)
        return _join(chunks)

    def observe(self, x, y):
        """Advance through labelled rows without returning the issued forecasts."""
        self.predict_then_observe(x, y)

    def save_model(self, filename):
        """Save the sequence, including the unfinished block of labelled observations."""
        data = {
            "format": "growing-filter-v1",
            "model": self.model._record(),
            "observed": self.observed,
            "x": self._x.tolist(),
            "y": self._y.tolist(),
            "history": self.history,
            "posterior": None if self._previous is None else self._previous.tolist(),
        }
        Path(filename).write_text(json.dumps(data, allow_nan=False), encoding="utf-8")

    @classmethod
    def load_model(cls, filename):
        """Restore a trusted stream checkpoint, including pending observations."""
        data = json.loads(Path(filename).read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("format") != "growing-filter-v1":
            raise ValueError("Invalid growing filter format")
        try:
            stream = cls(GrowingMoE._restore(data["model"]))
            n = data["observed"]
            x = data["x"]
            stream._x = _features(x, stream.model._width) if x != [] else stream._x
            stream._y = _targets(data["y"], len(stream._x))
            stream.history = data["history"]
            p = data["posterior"]
            if p is not None:
                p = np.asarray(p, dtype=float)
                if (
                    p.shape != (stream.model.n_experts,)
                    or np.any(p < 0)
                    or not np.isclose(p.sum(), 1, rtol=0, atol=1e-12)
                ):
                    raise ValueError("Invalid posterior")
            if (
                type(n) is not int
                or n < 0
                or len(stream._y) != n % WINDOW
                or (p is None) != (n == 0)
                or not isinstance(stream.history, list)
                or len(stream.history) != n // WINDOW
            ):
                raise ValueError("Invalid sequence state")
            stream.observed, stream._previous = n, p
        except (KeyError, TypeError) as exc:
            raise ValueError("Malformed sequence state") from exc
        return stream


def fit(x, y, *, validation, calibration) -> GrowingMoE:
    """Grow a single mixture from one ordinary LightGBM. Supply three disjoint blocks in row order."""
    data = _prepare(x, y, validation, calibration)
    model, history = discover(data.x, data.y, data.validation, data.calibration)
    return GrowingMoE(model, history)
