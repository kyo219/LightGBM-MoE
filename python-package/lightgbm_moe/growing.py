"""A single growing LightGBM mixture. No ensemble selection or external tuning."""

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from ._additive import _prepare
from ._growing_chain import Gate, Model
from ._growing_duration import Duration
from ._growing_memory import design, linked, original, prepare
from ._growing_online import CHECKPOINTS, mature, revise
from ._growing_path import LogVariance, Scores
from ._growing_train import LIMIT, WINDOW, discover
from ._growing_variance import VarianceTree
from ._switching import PredictiveDistribution, _log_density, _targets
from .basic import Booster


def _features(x, width):
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[1] != width or not np.isfinite(x).all():
        raise ValueError(f"Expected a finite matrix with {width} columns")
    return x


def _distribution(mean, prob, scales):
    if scales.ndim == 1:
        order = scales.argsort(kind="stable")
        return PredictiveDistribution((mean * prob).sum(1), prob[:, order], scales[order], mean[:, order])
    order = scales.argsort(axis=1, kind="stable")
    return PredictiveDistribution(
        (mean * prob).sum(1), *(np.take_along_axis(a, order, axis=1) for a in (prob, scales, mean))
    )


def _join(chunks):
    if len(chunks) == 1:
        return chunks[0]
    # Slots are local to each row. Adding or replacing a regime never
    # makes a long stream wider than the maximum number of active states.
    first = chunks[0].scales
    if first.ndim == 1 and all(np.array_equal(first, d.scales) for d in chunks):
        return PredictiveDistribution(
            np.concatenate([d.mean for d in chunks]),
            np.vstack([d.probabilities for d in chunks]),
            first,
            np.vstack([d.component_means for d in chunks]),
        )
    width = max(d.probabilities.shape[1] for d in chunks)
    n = sum(len(d.mean) for d in chunks)
    probabilities = np.zeros((n, width))
    means = np.zeros_like(probabilities)
    scales = np.empty_like(probabilities)
    row = 0
    for d in chunks:
        end = row + len(d.mean)
        size = d.probabilities.shape[1]
        block = np.s_[row:end, :size]
        probabilities[block], means[block], scales[block] = d.probabilities, d.component_means, d.scales
        scales[row:end, size:] = scales[row:end, size - 1 : size]
        row = end
    return PredictiveDistribution(np.concatenate([d.mean for d in chunks]), probabilities, scales, means)


class GrowingMoE:
    """One fitted conditional mixture. Expert indices are stable within a model version."""

    def __init__(self, model, history, lag=None):
        self._model = model
        self.history = tuple(history)
        self._lag = lag
        self._width = model.width if lag is None else original(model.width)

    @property
    def n_experts(self):
        """Return the number of active components."""
        return self._model.size

    @property
    def persistence(self):
        """Reference copy probability before any directed transition correction."""
        return self._model.gate.stay

    @property
    def transition_matrix(self):
        """Return a learned directed transition correction, or None for the copy/redraw gate."""
        matrix = self._model.gate.matrix
        return None if matrix is None else matrix.copy()

    @property
    def scales(self):
        """Return pooled noise scales in expert order. See predict_scales for conditional values."""
        return self._model.scales.copy()

    def predict_scales(self, x):
        """Return one conditional noise standard deviation per row and expert."""
        features = design(_features(x, self._width), self._lag)
        return np.broadcast_to(self._model.sigma(features), (len(features), self.n_experts)).copy()

    @property
    def innovation_parameters(self):
        """Per-expert residual coefficient and innovation scale ratio, or None for no correction."""
        law = self._model.innovation
        return None if law is None else law.copy()

    @property
    def response_parameters(self):
        """Lag column indices and one row of response coefficients per state, or None."""
        if self._model.response is None:
            return None
        cols, beta = self._model.response
        return cols, beta.copy()

    def predict_experts(self, x):
        """Return the individual tree-ensemble means in expert order."""
        return self._model.means(design(_features(x, self._width), self._lag))

    def predict_proba(self, x):
        """Return independent state probabilities before observing any outcomes."""
        return self._model.gate.probabilities(_features(x, self._width))

    def responsibilities(self, x, y):
        """Smoothed probabilities given all outcomes. For retrospective diagnostics only."""
        x = _features(x, self._width)
        y = _targets(y, len(x))
        return self._model.posterior(design(x, self._lag, y=y), y)

    def predict_distribution(self, x):
        """Return the independent forecast, with components sorted by scale."""
        return _distribution(
            self.predict_experts(x), self.predict_proba(x), self.predict_scales(x) if self._model.noise else self.scales
        )

    def predict(self, x):
        """Predict independent rows."""
        return self.predict_distribution(x).mean

    def filter(self):
        """Start a new sequence. Observing outcomes changes only this sequence."""
        return GrowingFilter(self)

    def _record(self):
        gate = self._model.gate
        version = 3
        if gate.scores is not None or any(isinstance(tree, LogVariance) for tree in self._model.noise):
            version = 7
        elif gate.duration is not None:
            version = 6
        elif self._model.response is not None:
            version = 5
        elif self._model.innovation is not None:
            version = 4
        return {
            "duration": asdict(gate.duration) if gate.duration else None,
            "format": f"growing-moe-v{version}",
            "response": None
            if self._model.response is None
            else [self._model.response[0], self._model.response[1].tolist()],
            "innovation": None if self._model.innovation is None else self._model.innovation.tolist(),
            "noise": [None if tree is None else tree.record() for tree in self._model.noise],
            "lag": self._lag,
            "trend": None if self._model.trend is None else self._model.trend.tolist(),
            "trees": [None if b is None else b.model_to_string(num_iteration=-1) for b in self._model.trees],
            "scales": self.scales.tolist(),
            "cuts": gate.cuts,
            "table": gate.table.tolist(),
            "stay": gate.stay,
            "matrix": None if gate.matrix is None else gate.matrix.tolist(),
            "history": self.history,
            **({"bounds": [None if b is None else b.tolist() for b in self._model.bounds]} if version == 7 else {}),
            **({} if gate.scores is None else {"scores": gate.scores.record()}),
        }

    @classmethod
    def _restore(cls, data):
        if not isinstance(data, dict) or data.get("format") not in (
            "growing-moe-v1",
            "growing-moe-v2",
            "growing-moe-v3",
            "growing-moe-v4",
            "growing-moe-v5",
            "growing-moe-v6",
            "growing-moe-v7",
        ):
            raise ValueError("Invalid growing model format")
        try:
            trees = tuple(None if s is None else Booster(model_str=s) for s in data["trees"])
            trend = None if data.get("trend") is None else np.asarray(data["trend"], dtype=float)
            if trend is None and any(b is None for b in trees):
                raise ValueError("Missing affine leaf")
            width = trees[0].num_feature() if trend is None else len(trend) - 1
            lag = data.get("lag")
            if lag is not None and (type(lag) is not int or not 0 <= lag < original(width)):
                raise ValueError("Invalid lag column")
            inputs = width if lag is None else original(width)
            duration = None
            if data["format"] == "growing-moe-v6":
                timer = data["duration"]
                duration = Duration(timer["column"], timer["component"], tuple(timer["bounds"]), tuple(timer["rates"]))
                if (
                    duration.column != lag
                    or not 0 <= duration.component < len(trees)
                    or data.get("innovation") is not None
                    or data.get("response") is not None
                ):
                    raise ValueError("Invalid duration component")
            noise = ()
            innovation = (
                np.asarray(data["innovation"], dtype=float)
                if data["format"] == "growing-moe-v4"
                or (data["format"] == "growing-moe-v5" and data["innovation"] is not None)
                else None
            )
            response = None
            if data["format"] == "growing-moe-v5":
                cols, beta = data["response"]
                beta = np.asarray(beta, dtype=float)
                if (
                    not 1 <= len(cols) <= 3
                    or any(type(j) is not int or not 0 <= j < inputs for j in cols)
                    or len(set(cols)) != len(cols)
                    or beta.shape != (len(trees), len(cols))
                    or not np.isfinite(beta).all()
                    or (abs(beta) > 1).any()
                ):
                    raise ValueError("Invalid response")
                response = (tuple(cols), beta)
            scores, bounds = None, ()
            if data["format"] == "growing-moe-v7":
                bounds = tuple(None if b is None else np.asarray(b, dtype=float) for b in data["bounds"])
                if len(bounds) != len(trees) or any(
                    b.shape != (2, width) or not np.isfinite(b).all() or (b[0] > b[1]).any()
                    for b in bounds
                    if b is not None
                ):
                    raise ValueError("Invalid input ranges")
                if lag is not None:
                    raise ValueError("Boosted gates do not use history")
                if data.get("scores") is not None:
                    scores = Scores.restore(data["scores"], width, len(trees))
            if data["format"] in (
                "growing-moe-v3",
                "growing-moe-v4",
                "growing-moe-v5",
                "growing-moe-v6",
                "growing-moe-v7",
            ):
                noise = tuple(
                    None
                    if r is None
                    else VarianceTree.restore(r, inputs)
                    if "rules" in r
                    else LogVariance.restore(r, inputs)
                    for r in data["noise"]
                )
            scales = np.asarray(data["scales"], dtype=float)
            cuts = tuple((j, v) for j, v in data["cuts"])
            table = np.asarray(data["table"], dtype=float)
            stay = float(data["stay"])
            matrix = None if data.get("matrix") is None else np.asarray(data["matrix"], dtype=float)
            history = data["history"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError("Malformed growing model") from exc
        if (
            not 1 <= len(trees) <= LIMIT
            or len(noise) not in (0, len(trees))
            or not 0 <= stay < 1
            or width <= 0
            or (trend is not None and (trend.shape != (width + 1, len(trees)) or not np.isfinite(trend).all()))
            or any(b.num_feature() != width or b.num_model_per_iteration() != 1 for b in trees if b is not None)
            or scales.shape != (len(trees),)
            or not np.isfinite(scales).all()
            or np.any(scales <= 0)
            or len(cuts) >= LIMIT
            or any(type(j) is not int or not 0 <= j < inputs or not np.isfinite(v) for j, v in cuts)
            or table.shape != (1 << len(cuts), len(trees))
            or not np.isfinite(table).all()
            or np.any(table <= 0)
            or not np.allclose(table.sum(axis=1), 1, rtol=0, atol=1e-12)
            or not isinstance(history, list)
            or not all(isinstance(r, dict) for r in history)
        ):
            raise ValueError("Invalid growing model")
        return cls(
            Model(
                trees,
                scales,
                Gate(cuts, table, stay, matrix, duration, scores),
                trend,
                noise,
                innovation,
                response,
                bounds,
            ),
            history,
            lag,
        )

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
        self._residual = None
        self._usage = np.zeros(model.n_experts)
        self._elapsed = -1
        self._window = WINDOW
        self._past = np.empty((0, model._width + 1))
        self._tail = self._past
        self._recent = None
        self._x = np.empty((0, model._width))
        self._y = np.empty(0)
        self.observed = 0
        self.history = []

    def predict_distribution(self, x):
        """Forecast without advancing the sequence."""
        m = self.model
        z = _features(x, m._width)
        q, _ = m._model.gate.sequence(z, self._elapsed)
        features = design(z, m._lag, past=self._past)
        means, sigma, _ = m._model.forecast(features, previous=self._residual)
        return _distribution(means, m._model.gate.predict(q, self._previous), sigma)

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
            stop = min(len(x), offset + self._window - len(self._y))
            z, t = x[offset:stop], y[offset:stop]
            m = self.model
            features = design(z, m._lag, y=t, past=self._past)
            means, sigma, residual = m._model.forecast(features, t, previous=self._residual)
            q, self._elapsed = m._model.gate.sequence(z, self._elapsed)
            prior, posterior, _ = m._model.gate.infer(
                q, _log_density(t[:, None] - means, sigma), previous=self._previous
            )
            chunks.append(_distribution(means, prior, sigma))
            self._previous = posterior[-1].copy()
            self._residual = residual
            self._x = np.concatenate([self._x, z])
            self._y = np.concatenate([self._y, t])
            self.observed += len(t)
            offset = stop
            if m._lag is not None:
                self._past = np.vstack([self._past, np.column_stack([z, t])])[-2:].copy()
            if len(self._y) == self._window:
                block = np.column_stack([self._x, self._y])
                records = np.vstack([self._tail, block])
                outcomes = records[:, -1]
                review = design(records[:, :-1], m._lag, y=outcomes)
                # Evaluate the complete block independently of the caller's
                # chunking. Recent posterior occupancy protects returning states.
                mass = m._model.posterior(review, outcomes)[-self._window :].mean(0)
                # Candidate retirement may only use completed *earlier*
                # blocks. The two current confirmation tails are held out.
                updated, event = revise(m._model, review, outcomes, self._usage)
                self._usage = self._usage * np.exp(-self._window / CHECKPOINTS[-1]) + mass
                if updated is not None:
                    if "retired" in event:
                        self._usage = np.delete(self._usage, event["retired"])
                    self._usage = np.r_[self._usage, 1.0]
                self._tail = block if updated is None and self._window == WINDOW else self._tail[:0]
                if updated is not None and self._window == WINDOW:
                    self._recent = block[:0].copy()
                elif self._recent is not None:
                    self._recent = np.vstack([self._recent, block])
                    count = len(self._recent)
                    if count in CHECKPOINTS:
                        truth = self._recent[:, -1]
                        expanded = design(self._recent[:, :-1], m._lag, y=truth)
                        updated = mature(m._model, expanded, truth)
                        event.update(revisit=count, refitted=updated is not None)
                    if count == CHECKPOINTS[-1]:
                        self._recent = None
                self.history.append(dict(event, observed=self.observed))
                if updated is not None:
                    self.model = GrowingMoE(updated, m.history, m._lag)
                    if updated.gate.duration is None:
                        self._elapsed = -1
                    self._previous = updated.posterior(review, outcomes)[-1].copy()
                    if updated.innovation is not None:
                        _, _, self._residual = updated.forecast(review[-1:], outcomes[-1:])
                self._x, self._y = np.empty((0, m._width)), np.empty(0)
        return _join(chunks)

    def observe(self, x, y):
        """Advance through labelled rows without returning the issued forecasts."""
        self.predict_then_observe(x, y)

    def save_model(self, filename):
        """Save the sequence, including the unfinished block of labelled observations."""
        version = 4 if self.model._model.innovation is not None else 3
        if self.model._model.gate.duration is not None:
            version = 5
        data = {
            "elapsed": self._elapsed,
            "format": f"growing-filter-v{version}",
            "residual": None if self._residual is None else self._residual.tolist(),
            "window": self._window,
            "usage": self._usage.tolist(),
            "past": self._past.tolist(),
            "tail": self._tail.tolist(),
            "recent": None if self._recent is None else self._recent.tolist(),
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
        if not isinstance(data, dict) or data.get("format") not in (
            "growing-filter-v1",
            "growing-filter-v2",
            "growing-filter-v3",
            "growing-filter-v4",
            "growing-filter-v5",
        ):
            raise ValueError("Invalid growing filter format")
        try:
            stream = cls(GrowingMoE._restore(data["model"]))
            n = data["observed"]
            timer = stream.model._model.gate.duration
            if (data["format"] == "growing-filter-v5") != (timer is not None):
                raise ValueError("Inconsistent duration model")
            if timer is not None:
                age = data["elapsed"]
                if type(age) is not int or not -1 <= age <= min(n, len(timer.rates)) or (not n and age != -1):
                    raise ValueError("Invalid duration counter")
                stream._elapsed = age
            if (data["format"] == "growing-filter-v4") != (stream.model._model.innovation is not None):
                raise ValueError("Inconsistent residual model")
            if data["format"] == "growing-filter-v4":
                residual = data["residual"]
                if residual is not None:
                    residual = np.asarray(residual, dtype=float)
                    if (
                        residual.shape != stream._usage.shape
                        or not np.isfinite(residual).all()
                        or (abs(residual) > 4).any()
                    ):
                        raise ValueError("Invalid residual history")
                if (residual is None) != (n == 0):
                    raise ValueError("Missing residual history")
                stream._residual = residual
            if data["format"] in ("growing-filter-v3", "growing-filter-v4", "growing-filter-v5"):
                usage = np.asarray(data["usage"], dtype=float)
                if usage.shape != stream._usage.shape or not np.isfinite(usage).all() or (usage < 0).any():
                    raise ValueError("Invalid state usage")
                stream._usage = usage
            legacy = data["format"] == "growing-filter-v1"
            stream._window = 384 if legacy else data["window"]
            recent = None if legacy else data["recent"]
            if recent is not None:
                stream._recent = _features(recent, stream.model._width + 1) if recent else stream._past.copy()
                count = len(stream._recent)
                if count >= CHECKPOINTS[-1] or count % WINDOW or stream.model._model.trend is None:
                    raise ValueError("Invalid adaptation buffer")
            tail = [] if legacy else data["tail"]
            if tail != []:
                stream._tail = _features(tail, stream.model._width + 1)
            past = [] if legacy else data["past"]
            if past != []:
                stream._past = _features(past, stream.model._width + 1)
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
                or type(stream._window) is not int
                or stream._window not in (384, WINDOW)
                or len(stream._past) != (0 if stream.model._lag is None else min(n, 2))
                or len(stream._y) != n % stream._window
                or (p is None) != (n == 0)
                or not isinstance(stream.history, list)
                or len(stream.history) != n // stream._window
                or not all(isinstance(item, dict) for item in stream.history)
                or len(stream._tail)
                != (WINDOW if stream._window == WINDOW and stream.history and not stream.history[-1]["accepted"] else 0)
            ):
                raise ValueError("Invalid sequence state")
            if stream._window == WINDOW:
                age = next((i * WINDOW for i, h in enumerate(reversed(stream.history)) if h["accepted"]), None)
                expected = age if age is not None and age < CHECKPOINTS[-1] else None
                if (None if stream._recent is None else len(stream._recent)) != expected:
                    raise ValueError("Inconsistent adaptation history")
            stream.observed, stream._previous = n, p
        except (KeyError, TypeError) as exc:
            raise ValueError("Malformed sequence state") from exc
        return stream


def fit(x, y, *, validation, calibration) -> GrowingMoE:
    """Grow a single mixture from one ordinary LightGBM. Supply three disjoint blocks in row order."""
    data = _prepare(x, y, validation, calibration)
    lag = linked(data.x, data.y)
    model, history = discover(*prepare(data.x, data.y, data.validation, data.calibration, lag))
    return GrowingMoE(model, history, lag)
