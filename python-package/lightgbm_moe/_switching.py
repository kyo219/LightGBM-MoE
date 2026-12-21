"""Predict residual distributions with input-dependent and persistent scale regimes."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, ndtr, ndtri

from .basic import Booster, Dataset
from .engine import train
from .local_growth import pred
from .residual import ExpertRegressor, _rows

_FORMAT = "switching-residuals-v1"
_FILTER_FORMAT = "switching-filter-v1"


def _log_density(error, scales):
    with np.errstate(over="ignore"):
        return -0.5 * ((error[:, None] / scales) ** 2 + np.log(2 * np.pi)) - np.log(scales)


def _targets(y, n):
    y = np.asarray(y, dtype=float)
    if y.shape != (n,) or not np.isfinite(y).all():
        raise ValueError("Expected one finite target per prediction")
    return y


@dataclass(frozen=True)
class PredictiveDistribution:
    """A batch of Gaussian scale mixtures, ordered from lower to higher residual scale."""

    mean: np.ndarray
    probabilities: np.ndarray
    scales: np.ndarray

    def __post_init__(self):
        mean, prob, scales = (np.asarray(a, dtype=float) for a in (self.mean, self.probabilities, self.scales))
        if (
            mean.ndim != 1
            or scales.ndim != 1
            or not scales.size
            or prob.shape != (mean.size, scales.size)
            or not all(np.isfinite(a).all() for a in (mean, prob, scales))
            or np.any(scales <= 0)
            or np.any(np.diff(scales) < 0)
            or np.any(prob < 0)
            or not np.allclose(prob.sum(axis=1), 1, rtol=0, atol=1e-10)
        ):
            raise ValueError("Invalid Gaussian scale mixture")
        object.__setattr__(self, "mean", mean)
        object.__setattr__(self, "probabilities", prob)
        object.__setattr__(self, "scales", scales)

    @property
    def variance(self):
        """Return the conditional variance of each mixture around its common mean."""
        return self.probabilities @ (self.scales**2)

    @property
    def std(self):
        """Return one predictive standard deviation per row."""
        return np.sqrt(self.variance)

    def logpdf(self, y):
        """Return the natural log predictive density for each target."""
        error = _targets(y, len(self.mean)) - self.mean
        return logsumexp(_log_density(error, self.scales), b=self.probabilities, axis=1)

    def cdf(self, y):
        """Return the predictive cumulative probability at each target."""
        error = _targets(y, len(self.mean)) - self.mean
        return (self.probabilities * ndtr(error[:, None] / self.scales)).sum(axis=1)

    def interval(self, coverage=0.9):
        """Return lower and upper equal-tail predictive bounds at the requested coverage."""
        if not 0 < coverage < 1:
            raise ValueError("Expected coverage strictly between 0 and 1")
        tail = (1 - coverage) / 2
        z = -ndtri(tail)
        lo = np.full_like(self.mean, z * self.scales[0])
        hi = np.full_like(self.mean, z * self.scales[-1])
        if len(self.scales) > 1:
            for _ in range(48):
                mid = 0.5 * (lo + hi)
                below = (self.probabilities * ndtr(-mid[:, None] / self.scales)).sum(axis=1) > tail
                lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
        return self.mean - hi, self.mean + hi


def _forward(gate, likelihood, persistence, previous):
    """Predict before observing, then use Bayes' rule to update the high-scale probability."""
    prior = np.empty(len(gate))
    for i, g in enumerate(gate):
        p = g if previous is None else (1 - persistence) * g + persistence * previous
        prior[i] = p
        if likelihood is None:
            previous = p
        else:
            high = p * likelihood[i, 1]
            previous = high / (high + (1 - p) * likelihood[i, 0])
    return prior, previous


def _likelihood(error, scales):
    logp = _log_density(error, scales)
    if not np.isfinite(logp[:, -1]).all():
        raise ValueError("Residuals too large for switching update")
    # A shared per-row factor cancels in the posterior. Keep both terms positive.
    return np.exp(np.maximum(logp - logp.max(axis=1, keepdims=True), -700))


@dataclass(frozen=True)
class _Law:
    kind: str
    scales: np.ndarray
    gate: float | tuple | Booster | None = None
    persistence: float = 0.0

    def high(self, x):
        if self.kind == "mixture":
            return np.full(len(x), self.gate)
        if self.kind == "split":
            axis, cut, right = self.gate
            return np.where((x[:, axis] > cut) == right, 1 - 1e-6, 1e-6)
        return np.clip(pred(self.gate, x), 1e-6, 1 - 1e-6) if len(x) else np.empty(0)

    def forecast(self, x, mean, *, error=None, previous=None):
        if self.kind == "normal":
            prob = np.ones((len(x), 1))
        else:
            p = self.high(x)
            if self.persistence:
                likelihood = None if error is None else _likelihood(error, self.scales)
                p, previous = _forward(p, likelihood, self.persistence, previous)
            prob = np.column_stack([1 - p, p])
        return PredictiveDistribution(mean, prob, self.scales.copy()), previous

    def record(self):
        gate = self.gate.model_to_string() if self.kind == "tree" else self.gate
        return {"kind": self.kind, "scales": self.scales.tolist(), "gate": gate, "persistence": self.persistence}


def _rms(error):
    peak = np.max(np.abs(error))
    return max(peak * np.sqrt(np.mean((error / peak) ** 2)), 1e-12) if peak else 1e-12


def _split(x, squared):
    """Choose a hard two-scale partition by Gaussian log likelihood at the fixed mean."""
    n = len(x)
    best, split = np.inf, None
    for j in range(x.shape[1]):
        order = np.argsort(x[:, j], kind="stable")
        values = x[order, j]
        cuts = np.flatnonzero(values[1:] > values[:-1]) + 1
        cuts = cuts[(cuts >= 32) & (cuts <= n - 32)]
        if not len(cuts):
            continue
        sums = np.cumsum(squared[order])
        a = np.maximum(sums[cuts - 1] / cuts, 1e-6)
        b = np.maximum((sums[-1] - sums[cuts - 1]) / (n - cuts), 1e-6)
        loss = cuts * np.log(a) + (n - cuts) * np.log(b)
        i = loss.argmin()
        if loss[i] < best:
            best = loss[i]
            low, high = values[cuts[i] - 1], values[cuts[i]]
            cut = low / 2 + high / 2
            split = (j, float(cut if cut < high else low), bool(b[i] > a[i])), np.sort([a[i], b[i]])
    return split


def _gate(x, responsibility):
    params = {
        "objective": "cross_entropy",
        "num_threads": 1,
        "force_col_wise": True,
        "num_leaves": 6,
        "min_data_in_leaf": 32,
        "learning_rate": 0.2,
        "lambda_l2": 0.5,
        "verbosity": -1,
    }
    return train(params, Dataset(x, label=responsibility), num_boost_round=32)


def _fit_law(x, error, kind):
    scale = _rms(error)
    normal = _Law("normal", np.array([scale]))
    if kind == "normal" or not np.ptp(np.abs(error)):
        return normal
    z = error / scale
    if kind == "split":
        split = _split(x, z**2)
        return normal if split is None else _Law(kind, scale * np.sqrt(split[1]), split[0])

    # Keep the conditional mean fixed. Only scale and membership participate in EM.
    scales = np.array([0.3, 1.5])
    p = np.full(len(x), 0.5)
    squared = z**2
    for step in range(28):
        likelihood = _likelihood(z, scales)
        high = p * likelihood[:, 1]
        r = high / (high + (1 - p) * likelihood[:, 0])
        mass = np.array([len(r) - r.sum(), r.sum()])
        if mass.min() < 8:
            return normal
        scales = np.sqrt(np.maximum(np.array([(1 - r) @ squared, r @ squared]) / mass, 1e-6))
        if scales[0] > scales[1]:
            r, scales = 1 - r, scales[::-1]
        if kind == "tree" and step >= 22:
            gate = _gate(x, r)
            p = np.clip(pred(gate, x), 1e-6, 1 - 1e-6)
        else:
            gate = float(r.mean())
            p.fill(gate)
    return _Law(kind, scale * scales, gate)


def _persistent(law, x, error):
    """Fit the probability of retaining the last state, conditional on the fitted gate."""
    if law.kind not in ("tree", "mixture"):
        return law
    gate = law.high(x)
    likelihood = _likelihood(error, law.scales)

    def objective(rho):
        p, _ = _forward(gate, likelihood, rho, None)
        return -np.log((1 - p) * likelihood[:, 0] + p * likelihood[:, 1]).sum()

    fit = minimize_scalar(objective, bounds=(0, 0.9999), method="bounded", options={"xatol": 1e-4})
    return _Law(law.kind, law.scales, law.gate, float(fit.x))


def _better(incumbent, challenger):
    gain = challenger - incumbent
    return gain.sum() > max(np.log(len(gain)), gain.max(), 2 * np.sqrt(len(gain)) * gain.std(ddof=1))


def _select(x, error):
    if len(error) < 192 or np.ptp(np.abs(error)) == 0:
        return "normal", None
    # Score both static and causal candidates on the last third before refitting.
    split = 2 * len(error) // 3
    a, b = slice(0, split), slice(split, None)
    scores = {}
    for kind in ("normal", "mixture", "split", "tree"):
        law = _fit_law(x[a], error[a], kind)
        for candidate in (law, _persistent(law, x[a], error[a])):
            key = candidate.kind, bool(candidate.persistence)
            if key in scores:
                continue
            dist, _ = candidate.forecast(x[b], np.zeros(len(error[b])), error=error[b])
            scores[key] = dist.logpdf(error[b])
    static = ("normal", False)
    for key, score in scores.items():
        if not key[1] and _better(scores[static], score):
            static = key
    ordered = static
    for key, score in scores.items():
        if key[1] and _better(scores[ordered], score):
            ordered = key
    return static[0], ordered[0] if ordered != static else None


def _restore_law(obj, width):
    kind = obj["kind"]
    scales = np.asarray(obj["scales"], dtype=float)
    rho = float(obj["persistence"])
    gate = obj["gate"]
    if (
        scales.shape != (1 if kind == "normal" else 2,)
        or not np.isfinite(scales).all()
        or (scales <= 0).any()
        or (np.diff(scales) < 0).any()
        or not 0 <= rho < 1
    ):
        raise ValueError("Invalid switching scales or persistence")
    if kind == "tree":
        gate = Booster(model_str=gate)
        if gate.num_feature() != width:
            raise ValueError("Invalid switching tree width")
    elif kind == "mixture":
        if not 0 < gate < 1:
            raise ValueError("Invalid mixture probability")
    elif kind == "split":
        j, cut, right = gate
        if not isinstance(j, int) or not 0 <= j < width or not np.isfinite(cut) or not isinstance(right, bool) or rho:
            raise ValueError("Invalid switching split")
        gate = tuple(gate)
    elif kind != "normal" or gate is not None or rho:
        raise ValueError("Invalid switching gate")
    return _Law(kind, scales, gate, rho)


def _read(filename, expected):
    record = json.loads(Path(filename).read_text(encoding="utf-8"))
    if record.get("format") != expected:
        raise ValueError("Unsupported switching model format")
    return record


class SwitchingRegressor:
    """A frozen ExpertRegressor with one or two Gaussian residual scales.

    Use predict_distribution for independent rows. Create a separate filter
    per ordered sequence when past outcomes are available.
    """

    def __init__(self, model: ExpertRegressor, x, y):
        x, y = _rows(x, y, 4, len(model.center))
        error = y - model.predict(x)
        if not np.isfinite(error).all():
            raise ValueError("Expected finite residuals")
        self._model = model
        static, ordered = _select(x, error)
        self._static = _fit_law(x, error, static)
        if ordered is None:
            self._ordered = self._static
        else:
            law = self._static if static == ordered else _fit_law(x, error, ordered)
            self._ordered = _persistent(law, x, error)

    @property
    def selection(self):
        """Return the selected independent and sequential scale models."""
        return {"static": self._static.kind, "ordered": self._ordered.kind, "persistence": self._ordered.persistence}

    def predict(self, x):
        """Return the unchanged conditional mean."""
        return self._model.predict(x)

    def predict_distribution(self, x):
        """Return independent predictive distributions without conditioning on past labels."""
        x = self._model._features(x)
        return self._static.forecast(x, self.predict(x))[0]

    def filter(self):
        """Start a new sequence with no previous observations."""
        return SwitchingFilter(self)

    def _record(self):
        return {
            "format": _FORMAT,
            "model": self._model._record(),
            "static": self._static.record(),
            "ordered": None if self._ordered is self._static else self._ordered.record(),
        }

    def save_model(self, filename):
        """Save the mean model and both selected scale models."""
        Path(filename).write_text(json.dumps(self._record(), allow_nan=False), encoding="utf-8")

    @classmethod
    def _restore(cls, obj):
        if obj.get("format") != _FORMAT:
            raise ValueError("Unsupported switching model format")
        result = cls.__new__(cls)
        result._model = ExpertRegressor._restore(obj["model"])
        width = len(result._model.center)
        result._static = _restore_law(obj["static"], width)
        if result._static.persistence:
            raise ValueError("Static scale model cannot have persistence")
        result._ordered = result._static if obj["ordered"] is None else _restore_law(obj["ordered"], width)
        return result

    @classmethod
    def load_model(cls, filename):
        """Load a trusted switching model."""
        return cls._restore(_read(filename, _FORMAT))


class SwitchingFilter:
    """One sequence of observations. Predictions use only earlier labels."""

    def __init__(self, model: SwitchingRegressor):
        self._switching = model
        self._previous = None

    def predict_distribution(self, x):
        """Forecast consecutive rows without observing outcomes or advancing the filter."""
        x = self._switching._model._features(x)
        return self._switching._ordered.forecast(x, self._switching.predict(x), previous=self._previous)[0]

    def predict_then_observe(self, x, y):
        """Predict each row before using its observed outcome to update the state."""
        x = self._switching._model._features(x)
        mean = self._switching.predict(x)
        error = _targets(y, len(x)) - mean
        if not np.isfinite(error).all():
            raise ValueError("Expected finite residuals")
        result, self._previous = self._switching._ordered.forecast(x, mean, error=error, previous=self._previous)
        return result

    def observe(self, x, y):
        """Condition on a contiguous batch of labeled observations in chronological order."""
        self.predict_then_observe(x, y)

    def save_model(self, filename):
        """Save the switching model and the current filtered state."""
        obj = {"format": _FILTER_FORMAT, "switching": self._switching._record(), "previous": self._previous}
        Path(filename).write_text(json.dumps(obj, allow_nan=False), encoding="utf-8")

    @classmethod
    def load_model(cls, filename):
        """Resume a trusted filter checkpoint."""
        obj = _read(filename, _FILTER_FORMAT)
        result = cls(SwitchingRegressor._restore(obj["switching"]))
        p = obj["previous"]
        if p is not None and not 0 <= p <= 1:
            raise ValueError("Invalid switching filter probability")
        result._previous = p
        return result
