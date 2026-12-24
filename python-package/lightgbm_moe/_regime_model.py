"""Prediction and stream checkpoints for selected adaptive regimes."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import _regime_birth as birth
from . import _regime_calibration as calibration
from . import _regime_discovery as discovery
from ._local import pred
from ._regime_filter import forecast, forward, project
from ._regime_weights import current_weights, update_weights, validate_state
from ._switching import PredictiveDistribution, _log_density, _targets, _TwoState
from .basic import Booster

_V3 = "adaptive-regimes-v3"
_FILTER_V7 = "adaptive-regime-filter-v7"
_FORMAT = "adaptive-regimes-v2"
_V1 = "adaptive-regimes-v1"
_FILTER_FORMAT = "adaptive-regime-filter-v6"
_FILTER_V5 = "adaptive-regime-filter-v5"
_FILTER_V4 = "adaptive-regime-filter-v4"
_FILTER_V3 = "adaptive-regime-filter-v3"
_FILTER_V2 = "adaptive-regime-filter-v2"
_FILTER_V1 = "adaptive-regime-filter-v1"


def _read(filename, expected):
    record = json.loads(Path(filename).read_text(encoding="utf-8"))
    if not isinstance(record, dict) or record.get("format") not in expected:
        raise ValueError(f"Unsupported MoE checkpoint format. Expected one of {expected}")
    return record


def _probabilities(values, shape):
    if (
        values.shape != shape
        or not np.isfinite(values).all()
        or (values < 0).any()
        or not np.allclose(values.sum(axis=-1), 1, rtol=0, atol=1e-10)
    ):
        raise ValueError("Invalid regime probabilities")


def _features(x, width):
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[1] != width or not np.isfinite(x).all():
        raise ValueError("Expected finite features in training column order")
    return x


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
            if tree is None:
                continue
            # A binary native mixture stores two experts and one gate, yet
            # returns a scalar. Keep multi-output GBDTs out of this path.
            if tree.num_feature() != width or (
                tree.num_model_per_iteration() != 1 and not (tree.is_mixture() and tree.num_model_per_iteration() == 3)
            ):
                raise ValueError("Invalid regime tree width or output")

    def means(self, x):
        means = self.beta[0] + project((x - self.center) / self.scale, self.beta[1:])
        if len(x):
            for k, tree in enumerate(self.forests):
                if tree is not None:
                    means[:, k] += tree.predict(x, raw_score=True, num_threads=1)
        return means

    def distribution(self, x, y=None, previous=None):
        x = _features(x, len(self.center))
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
    model: _Mixture | _TwoState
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
        if isinstance(self.model, _TwoState):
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
        model = _Mixture if obj["mixture"] else _TwoState
        return cls(obj["source"], model._restore(obj["model"]), obj["lag"], obj["ordered"])


@dataclass(frozen=True)
class _Dynamic:
    """Regression on current and lagged features and the last centered target."""

    source: str
    model: _Mixture
    center_y: float
    ordered = True
    lag = 0.0

    def __post_init__(self):
        if (
            not isinstance(self.source, str)
            or not isinstance(self.center_y, (int, float))
            or not np.isfinite(self.center_y)
            or not self.width
            or len(self.model.center) != 2 * self.width + 1
            or self.model.intervals is not None
            or self.model.gate is not None
            or (self.count > 1 and self.model.transition is None)
        ):
            raise ValueError("Invalid dynamic regime model")

    @property
    def width(self):
        return (len(self.model.center) - 1) // 2

    @property
    def count(self):
        return len(self.model.scales)

    @property
    def kind(self):
        if self.count > 1:
            return "ar_markov"
        # Older linear branches may also have residual trees. Preserve
        # their reported kind when loading an existing checkpoint.
        return "ar_tree" if self.source == "lag_tree" else "ar_linear"

    def _state(self, previous):
        if not isinstance(previous, (tuple, list)) or len(previous) != 3:
            raise ValueError("Invalid dynamic regime state")
        last_x, last_y, posterior = previous
        last_x = np.asarray(last_x, dtype=float)
        if (
            last_x.shape != (self.width,)
            or not np.isfinite(last_x).all()
            or not isinstance(last_y, (float, int))
            or not np.isfinite(last_y)
        ):
            raise ValueError("Invalid lagged features or target")
        if self.model.transition is not None:
            posterior = np.asarray(posterior, dtype=float)
            _probabilities(posterior, (self.count,))
        elif posterior is not None:
            raise ValueError("Unexpected dynamic regime posterior")
        return last_x, last_y, posterior

    def distribution(self, x, y=None, previous=None):
        x = _features(x, self.width)
        if y is not None:
            y = _targets(y, len(x))
        if previous is not None:
            previous = self._state(previous)
        design = np.empty((len(x), 2 * self.width + 1))
        if not len(x):
            return self.model.distribution(design)[0], previous
        last_x, last_y, posterior = (x[0], self.center_y, None) if previous is None else previous
        design[:, : self.width] = x
        design[0, self.width : -1] = last_x
        design[1:, self.width : -1] = x[:-1]
        design[0, -1] = last_y - self.center_y
        if y is None and len(x) == 1:
            return self.model.distribution(design, previous=posterior)[0], previous
        if y is None:
            return self._forecast(design, posterior), previous
        design[1:, -1] = y[:-1] - self.center_y
        result, posterior = self.model.distribution(design, y, posterior)
        return result, (x[-1].copy(), float(y[-1]), posterior)

    def _forecast(self, design, posterior):
        model = self.model
        transition = model.transition
        prob = (
            np.ones((len(design), 1))
            if transition is None
            else forecast(model.initial, transition, len(design), previous=posterior)
        )
        # Conditional on the next state, average the previous state's first
        # moment using its joint probability with that destination state.
        design[1:, -1] = 0
        means = model.beta[0] + project((design - model.center) / model.scale, model.beta[1:])
        slope = model.beta[-1] / model.scale[-1]
        trees = [(k, tree) for k, tree in enumerate(model.forests) if tree is not None]
        lag = np.full(self.count, design[0, -1])
        for t, row in enumerate(means):
            if t:
                lag = means[t - 1] - self.center_y
                if transition is not None:
                    joint = (prob[t - 1] * lag) @ transition
                    lag = np.divide(joint, prob[t], out=np.zeros_like(joint), where=prob[t] > 0)
                row += slope * lag
            # Trees use a plug-in lag, which is exact for trees ignoring that input.
            for k, tree in trees:
                design[t, -1] = lag[k]
                row[k] += tree.predict(design[t : t + 1], raw_score=True, num_threads=1)[0]
        return PredictiveDistribution((prob * means).sum(axis=1), prob, model.scales.copy(), means)

    def _record(self):
        return {"type": "dynamic", "source": self.source, "model": self.model._record(), "center_y": self.center_y}

    @classmethod
    def _restore(cls, obj):
        return cls(obj["source"], _Mixture._restore(obj["model"]), obj["center_y"])


def _independent(branch):
    return not branch.ordered and not branch.lag and branch.kind != "markov"


@dataclass(frozen=True)
class _Portfolio:
    """Mix complete predictive distributions, retaining every component."""

    branches: tuple
    weights: np.ndarray
    online: bool
    scale: float
    loss_floor: float = 0.0

    def __post_init__(self):
        if (
            not self.branches
            or not isinstance(self.online, bool)
            or not isinstance(self.loss_floor, (float, int))
            or not np.isfinite(self.loss_floor)
            or self.loss_floor < 0
            or not isinstance(self.scale, (float, int))
            or not np.isfinite(self.scale)
            or self.scale <= 0
            or any(not isinstance(b, (_Branch, _Dynamic)) or b.width != self.width for b in self.branches)
            or (not self.online and not all(_independent(b) for b in self.branches))
        ):
            raise ValueError("Invalid regime portfolio")
        _probabilities(self.weights, (len(self.branches),))
        if self.online:
            validate_state(self.weights, None)

    @property
    def width(self):
        return self.branches[0].width

    @property
    def ordered(self):
        return self.online

    @property
    def leader(self):
        return self.branches[self.weights.argmax()]

    @property
    def count(self):
        return self.leader.count

    @property
    def source(self):
        return self.leader.source

    @property
    def lag(self):
        return self.leader.lag

    @property
    def kind(self):
        return self.leader.kind

    def distribution(self, x, y=None, previous=None):
        x = _features(x, self.width)
        if y is not None:
            y = _targets(y, len(x))
        if previous is not None and not self.online:
            raise ValueError("Unexpected state for a static portfolio")
        children, state = ([None] * len(self.branches), None) if previous is None else previous
        results = [b.distribution(x, y, p) for b, p in zip(self.branches, children, strict=True)]
        distributions, children = zip(*results, strict=True)
        if self.online and y is not None and len(x):
            predictions = np.column_stack([d.mean for d in distributions])
            weights, state = update_weights(self.weights, self.scale, predictions, y, state, loss_floor=self.loss_floor)
            previous = (list(children), state)
        else:
            w = current_weights(self.weights, state) if self.online else self.weights
            weights = np.broadcast_to(w, (len(x), len(w)))
        scales = np.concatenate([d.scales for d in distributions])
        order = np.argsort(scales, kind="stable")
        means = np.column_stack([d.component_means for d in distributions])[:, order]
        prob = np.column_stack([d.probabilities * weights[:, i, None] for i, d in enumerate(distributions)])[:, order]
        return PredictiveDistribution((prob * means).sum(axis=1), prob, scales[order], means), previous

    def _record(self):
        return {
            "type": "portfolio",
            "branches": [b._record() for b in self.branches],
            "weights": self.weights.tolist(),
            "online": self.online,
            "scale": self.scale,
            "loss_floor": self.loss_floor,
        }

    @classmethod
    def _restore(cls, obj):
        members = tuple(_restore_branch(b, member=True) for b in obj["branches"])
        return cls(
            members, np.asarray(obj["weights"], dtype=float), obj["online"], obj["scale"], obj.get("loss_floor", 0.0)
        )


def _restore_branch(obj, *, member=False):
    kind = obj.get("type", "branch")
    if kind == "branch":
        return _Branch._restore(obj)
    if kind == "dynamic":
        return _Dynamic._restore(obj)
    if kind == "portfolio" and not member:
        return _Portfolio._restore(obj)
    raise ValueError("Invalid regime branch type")


def _restore_state(branch, value, *, observed=False):
    if value is None:
        if observed and (
            isinstance(branch, _Dynamic)
            or branch.kind == "markov"
            or branch.lag
            or (isinstance(branch.model, _TwoState) and branch.law.persistence)
        ):
            raise ValueError("Missing portfolio member state")
        return None
    if isinstance(branch, _Portfolio):
        if (
            not branch.online
            or not isinstance(value, list)
            or len(value) != 2
            or not isinstance(value[0], list)
            or len(value[0]) != len(branch.branches)
            or value[1] is None
        ):
            raise ValueError("Invalid portfolio state")
        children, state = value
        state = np.asarray(state, dtype=float)
        validate_state(branch.weights, state)
        return [_restore_state(b, p, observed=True) for b, p in zip(branch.branches, children, strict=True)], state
    if isinstance(branch, _Dynamic):
        return branch._state(value)
    if branch.kind == "markov":
        value = np.asarray(value, dtype=float)
        _probabilities(value, (branch.count,))
    elif not isinstance(value, (float, int)) or not np.isfinite(value):
        raise ValueError("Invalid regime filter state")
    elif not branch.lag and (isinstance(branch.model, _Mixture) or not branch.law.persistence or not 0 <= value <= 1):
        raise ValueError("Invalid regime filter probability")
    return value


def _members(branch):
    branches, weights = (branch.branches, branch.weights) if isinstance(branch, _Portfolio) else ((branch,), (1.0,))
    return [{"source": b.source, "count": b.count, "weight": float(w)} for b, w in zip(branches, weights, strict=True)]


class MoERegressor:
    """Fitted mixture for independent predictions and sequences. Create it with fit_moe()."""

    def __init__(self, static: _Branch | _Portfolio, ordered: _Branch | _Dynamic | _Portfolio, history):
        if static.width != ordered.width or not _independent(static):
            raise ValueError("Inconsistent regime width or static branch")
        if not isinstance(history, list) or not all(isinstance(row, dict) for row in history):
            raise ValueError("Invalid regime history")
        self._static = static
        self._ordered = ordered
        self.history = history
        self._opening: _Branch | None = None
        self._calibration: calibration._Scale | None = None

    @property
    def _extended(self):
        return self._opening is not None or self._calibration is not None

    @property
    def selection(self):
        """Return members and initial weights. Counts, kinds and sources describe the largest initial member."""
        first = self._opening or self._ordered
        members = _members(self._ordered)
        if self._opening:
            members = [*_members(first), *(dict(m, weight=0.0) for m in members)]
        return {
            "static": self._static.kind,
            "ordered": first.kind,
            "static_count": self._static.count,
            "ordered_count": first.count,
            "static_source": self._static.source,
            "ordered_source": first.source,
            "static_members": _members(self._static),
            "ordered_members": members,
            "lag": first.lag,
        }

    def predict_distribution(self, x) -> PredictiveDistribution:
        """Predict independent rows without using past observations."""
        return self._static.distribution(x)[0]

    def predict(self, x) -> np.ndarray:
        """Return independent predictive means."""
        return self.predict_distribution(x).mean

    def filter(self) -> "MoEFilter":
        """Start a separate sequence with no previous observations."""
        return MoEFilter(self)

    def _record(self):
        return {
            "format": _V3 if self._extended else _FORMAT,
            **({"calibration": self._calibration} if self._calibration else {}),
            **({"opening": self._opening.model._record()} if self._opening else {}),
            "static": self._static._record(),
            "ordered": None if self._ordered is self._static else self._ordered._record(),
            "history": self.history,
        }

    def save_model(self, filename):
        """Save both branches and their selection history."""
        Path(filename).write_text(json.dumps(self._record(), allow_nan=False), encoding="utf-8")

    @classmethod
    def _restore(cls, obj):
        if obj.get("format") not in (_V3, _FORMAT, _V1) or len({"opening", "calibration"}.intersection(obj)) != int(
            obj.get("format") == _V3
        ):
            raise ValueError("Unsupported adaptive regime format")
        static = _restore_branch(obj["static"])
        ordered = static if obj["ordered"] is None else _restore_branch(obj["ordered"])
        result = cls(static, ordered, obj["history"])
        if "calibration" in obj:
            result._calibration = calibration._Scale.restore(obj["calibration"])
        if "opening" in obj:
            m = _Mixture._restore(obj["opening"])
            if (
                len(m.center) != ordered.width
                or m.gate is not None
                or m.intervals is not None
                or any(tree is not None for tree in m.forests)
            ):
                raise ValueError("Invalid compact model")
            result._opening = _Branch("compact", m)
        return result

    @classmethod
    def load_model(cls, filename):
        """Load a trusted model saved by MoERegressor or its adaptive predecessor."""
        return cls._restore(_read(filename, (_V3, _FORMAT, _V1)))


def _handoff(first, second, stop):
    """Use separate zero-mass columns on either side of a causal handoff."""
    if stop == len(second.mean):
        return first
    scales = np.r_[first.scales, second.scales]
    order = scales.argsort(kind="stable")
    p = np.zeros((len(second.mean), len(scales)))
    columns = len(first.scales)
    p[:stop, :columns] = first.probabilities[:stop]
    p[stop:, columns:] = second.probabilities[stop:]
    means = np.column_stack([first.component_means, second.component_means])
    return PredictiveDistribution(
        np.r_[first.mean[:stop], second.mean[stop:]], p[:, order], scales[order], means[:, order]
    )


def _opening_forecast(branch, state, x, y, result, *, first_change, changed):
    previous, evidence = state
    d, posterior = branch.distribution(x, y, previous)
    # A one-sided likelihood ratio for doubled noise. Cap the contribution
    # of any one observation so isolated spikes do not end the opening.
    wider = PredictiveDistribution(d.mean, d.probabilities, d.scales * 2, d.component_means)
    gains = np.clip(wider.logpdf(y) - d.logpdf(y), -4, 4)
    stop = first_change
    for i, gain in enumerate(gains[:stop]):
        evidence = max(0.0, evidence + gain)
        if evidence >= 12:
            stop = i + 1
            changed = True
            break
    return _handoff(d, result, stop), None if changed else (posterior, evidence)


class MoEFilter:
    """One ordered stream. Only observations advance the state."""

    def __init__(self, model: MoERegressor):
        self._model = model
        self._previous = None
        self._discovery = discovery._Discovery()
        self._tracker = birth._Tracker()
        self._opening = (None, 0.0) if model._opening else None
        self._calibration = calibration._State.start() if model._calibration else None

    @property
    def states(self):
        """Return the added latent states in order of admission."""
        return tuple(
            dict(
                law.info(),
                kind=law.kind,
                posterior=float(self._tracker.previous[i]),
            )
            for i, law in enumerate(self._tracker.laws, 1)
        )

    @property
    def state_updates(self):
        """Return cumulative counts of accepted edits to previously added states."""
        return self._tracker.updates._asdict()

    @property
    def discoveries(self):
        """Number of online additions, including replacements."""
        return self._discovery.discoveries

    @property
    def experts(self):
        """Return metadata for current online corrections, in creation order."""
        return tuple(expert.info() for expert in self._discovery.experts)

    @property
    def weights(self):
        """Return the next forecast's weights in ordered_members order."""
        branch = self._model._ordered
        if isinstance(branch, _Portfolio):
            w = current_weights(branch.weights, None if self._previous is None else self._previous[1]).copy()
        else:
            w = np.ones(1)
        if not self._model._opening:
            return w
        return np.r_[0.0, w] if self._opening is None else np.r_[1.0, np.zeros_like(w)]

    def predict_distribution(self, x) -> PredictiveDistribution:
        """Forecast without updating. AR intervals use one-step innovation scales at every horizon."""
        branch = self._model._ordered
        x = _features(x, branch.width)
        if self._opening is not None:
            return self._model._opening.distribution(x, previous=self._opening[0])[0]
        base = branch.distribution(x, previous=self._previous)[0]
        result = self._tracker.predict(x, discovery.shifted(base, self._discovery.shift(x)))
        if self._calibration:
            return self._calibration.forecast(self._model._calibration, result, self._model.predict(x))[0]
        return result

    def predict(self, x) -> np.ndarray:
        """Return forecast means without advancing the stream."""
        return self.predict_distribution(x).mean

    def predict_then_observe(self, x, y) -> PredictiveDistribution:
        """Predict each row before conditioning on its target."""
        branch = self._model._ordered
        x = _features(x, branch.width)
        y = _targets(y, len(x))
        base, previous, updated, changes = discovery.advance(branch, x, y, self._previous, self._discovery)
        result, tracker, first_change = self._tracker.advance(x, y, base, self._discovery.seen, changes)
        if self._opening is not None:
            result, self._opening = _opening_forecast(
                self._model._opening,
                self._opening,
                x,
                y,
                result,
                first_change=first_change,
                changed=bool(changes or tracker.laws),
            )
        elif self._calibration:
            result, self._calibration = self._calibration.forecast(
                self._model._calibration, result, self._model.predict(x), y
            )
        self._previous, self._discovery, self._tracker = previous, updated, tracker
        return result

    def observe(self, x, y):
        """Condition on a contiguous sequence of labeled rows."""
        self.predict_then_observe(x, y)

    def save_model(self, filename):
        """Save the model and filter, including up to 191 recent inputs and targets. Treat as observation data."""
        record = {
            **({"opening": self._opening} if self._model._opening else {}),
            **({"calibration": self._calibration} if self._calibration else {}),
            "format": _FILTER_V7
            if self._model._extended
            else _FILTER_FORMAT
            if self._tracker.revised
            else _FILTER_V5
            if any(law.tree is not None for law in self._tracker.laws)
            else _FILTER_V4,
            "model": self._model._record(),
            "previous": self._previous,
            "discovery": self._discovery.record(),
            "tracker": self._tracker.record(),
        }
        Path(filename).write_text(json.dumps(record, allow_nan=False, default=np.ndarray.tolist), encoding="utf-8")

    @classmethod
    def load_model(cls, filename):
        """Resume a trusted filter checkpoint."""
        obj = _read(filename, (_FILTER_V7, _FILTER_FORMAT, _FILTER_V5, _FILTER_V4, _FILTER_V3, _FILTER_V2, _FILTER_V1))
        result = cls(MoERegressor._restore(obj["model"]))
        result._previous = _restore_state(result._model._ordered, obj["previous"])
        if obj["format"] in (_FILTER_V7, _FILTER_FORMAT, _FILTER_V5, _FILTER_V4, _FILTER_V3):
            result._discovery = discovery.restore(obj.get("discovery"), result._model._ordered)
        if obj["format"] in (_FILTER_V7, _FILTER_FORMAT, _FILTER_V5, _FILTER_V4):
            result._tracker = birth.restore(
                obj.get("tracker"),
                result._model._ordered.width,
                result._discovery.seen,
                trees=None if obj["format"] == _FILTER_V7 else obj["format"] == _FILTER_V5,
                revised=obj["format"] == _FILTER_FORMAT
                or (
                    obj["format"] == _FILTER_V7 and isinstance(obj.get("tracker"), dict) and "updates" in obj["tracker"]
                ),
            )
        if (
            (obj["format"] == _FILTER_V7) != result._model._extended
            or ("opening" in obj) != bool(result._model._opening)
            or ("calibration" in obj) != bool(result._model._calibration)
        ):
            raise ValueError("Inconsistent filter format")
        if result._model._calibration:
            result._calibration = calibration._State.restore(obj["calibration"])
            if result._calibration.gram[0, 0] != 64 + result._discovery.seen:
                raise ValueError("Inconsistent calibration observation count")
        if result._model._opening:
            state = obj["opening"]
            seen = result._discovery.seen
            if state is None:
                if not seen:
                    raise ValueError("Missing compact filter state")
                result._opening = None
            else:
                if (
                    not isinstance(state, list)
                    or len(state) != 2
                    or type(state[1]) not in (float, int)
                    or not 0 <= state[1] < 12
                    or result._tracker.laws
                    or result._discovery.discoveries
                    or (not seen and state != [None, 0])
                ):
                    raise ValueError("Invalid compact filter state")
                posterior = _restore_state(result._model._opening, state[0], observed=bool(seen))
                result._opening = (posterior, state[1])
        return result
