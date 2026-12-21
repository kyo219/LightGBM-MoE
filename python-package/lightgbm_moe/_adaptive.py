"""Discover corrections on past feedback and promote them only after a later check."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ._agreement import _evidence, _learn
from ._monitor import _path, _restore_state, _weights
from ._sparse import _directions
from .basic import Booster
from .local_growth import pred
from .residual import ExpertRegressor, _design

_BLOCK = 128
_WINDOW = 3 * _BLOCK
_CAPACITY = 4
_FORMAT = "adaptive-expert-stream-v1"


@dataclass(frozen=True)
class _Expert:
    created_at: int
    rule: tuple | Booster

    def info(self):
        result = {"created_at": self.created_at, "kind": "tree"}
        if isinstance(self.rule, tuple):
            axis, cut, right, feature, beta, low, high = self.rule
            result.update(kind="slope", axis=axis, cut=cut, right=right, feature=feature, beta=beta, low=low, high=high)
        return result

    def predict(self, x, model):
        if isinstance(self.rule, Booster):
            return pred(self.rule, x)
        axis, cut, right, feature, beta, low, high = self.rule
        z = (x[:, feature] - model.center[feature]) / model.scale[feature]
        return ((x[:, axis] > cut) == right) * (beta * np.clip(z, low, high))


def _candidates(model, x, error, seen):
    """Learn at most one gated slope and one small nonlinear predictor."""
    z = _design(x, model.center, model.scale)
    best, rule = 0.0, None
    for (axis, cut, _), feature in _directions(x, z, error, set()):
        for right in (True, False):
            mask = (x[:, axis] > cut) == right
            values = z[mask, feature]
            dot = values @ error[mask]
            beta = dot / (values @ values + 0.5)
            if beta * dot > best:
                best = beta * dot
                # Limit extrapolation to the support on the chosen side of the split.
                rule = (axis, cut, right, feature, float(beta), float(values.min()), float(values.max()))
    if rule is not None:
        yield _Expert(seen, rule)
    yield _Expert(seen, _learn(x, error))


def _center(x):
    return x - x.mean()


def _qualifies(error, correction):
    """Check incremental savings, including after removing the best constant offset."""
    if _evidence(error, correction) != "accepted":
        return False
    a, b = _center(error), _center(correction)
    if _evidence(a, b) != "accepted":
        return False
    # Search repeats over time. Charge for the split, slope and direction,
    # and require improvement in both halves of the later block.
    if (2 * a - b) @ b <= 3 * np.log(len(a)) * np.mean(a**2):
        return False
    for e, d in zip(np.split(error, 2), np.split(correction, 2), strict=True):
        change = _center(d)
        if (2 * _center(e) - change) @ change <= 0:
            return False
    return True


def _select(model, rows, seen):
    width = len(model.center)
    x, errors, contributions = rows[:, :width], rows[:, width], rows[:, width + 1 :]
    train, test = slice(None, -_BLOCK), slice(-_BLOCK, None)
    if np.ptp(errors[test]) == 0:
        return None
    # If full, compare against the actual incumbent with one slot replaced.
    # Only online experts can be replaced. All original gates stay intact.
    count = contributions.shape[1]
    positions = range(count) if count == _CAPACITY else (count,)
    best, selected = 0.0, None
    # A newly learned correction can go stale. Removing it competes
    # directly with adding another expert to cancel its mistakes.
    for j, d in enumerate(-contributions[test].T):
        gain = (2 * errors[test] - d) @ d
        if gain > best and _evidence(errors[test], d) == "accepted":
            best, selected = gain, (j, None)
    if np.ptp(errors[train]) == 0:
        return selected
    for candidate in _candidates(model, x[train], errors[train], seen):
        effect = candidate.predict(x[test], model)
        for j in positions:
            change = effect if j == count else effect - contributions[test, j]
            gain = (2 * errors[test] - change) @ change
            if gain > best and _qualifies(errors[test], change):
                best, selected = gain, (j, candidate)
    return selected


def _effects(experts, x, model):
    if not len(x) or not experts:
        return np.empty((len(x), len(experts)))
    return np.column_stack([expert.predict(x, model) for expert in experts])


class AdaptiveStream:
    """Discover additional residual experts from one ordered stream of outcomes.

    This opt-in stream retains up to 383 labeled feature rows with residuals
    and applied online contributions. Checkpoints include that data. Keep
    pending requests separately and supply each outcome once in arrival order.
    """

    def __init__(self, model: ExpertRegressor):
        self._model = model
        self._base = np.zeros((3, len(model.gates)))
        self._state = np.zeros((3, 0))
        self._experts = ()
        self._rows = np.empty((0, len(model.center) + 1))
        self._seen = self._discoveries = self._changed = 0

    @property
    def experts(self):
        """Return metadata for current online experts, in contribution order."""
        return tuple(expert.info() for expert in self._experts)

    @property
    def discoveries(self):
        """Return the cumulative number of additions including replacements."""
        return self._discoveries

    @property
    def weights(self):
        """Return current multipliers for original experts followed by online experts."""
        return np.r_[_weights(*self._base), _weights(*self._state)]

    def contributions(self, x):
        """Return shared, original and online contributions at the current snapshot."""
        x = self._model._features(x)
        parts = np.column_stack([self._model.contributions(x), _effects(self._experts, x, self._model)])
        parts[:, 1:] *= self.weights
        return parts

    def predict(self, x):
        """Predict an entire batch without changing the stream."""
        return self.contributions(x).sum(axis=1)

    def observe(self, x, y):
        """Learn from newly labeled rows, in arrival order, for subsequent predictions."""
        self.predict_then_observe(x, y)

    def predict_then_observe(self, x, y):
        """Replay immediate feedback, issuing each prediction before its label arrives."""
        x = self._model._features(x)
        y = np.asarray(y, dtype=float)
        parts = self._model.contributions(x)
        weights, base = _path(parts, y, self._base)
        parts[:, 1:] *= weights[:-1]
        baseline = parts.sum(axis=1)
        # Work on new arrays and publish only after the entire batch succeeds.
        state, rows, changed = self._state, self._rows, self._changed
        experts, discoveries = list(self._experts), self._discoveries
        result = np.empty(len(x))
        start = 0
        while start < len(x):
            end = min(len(x), start + _WINDOW - len(rows))
            block = slice(start, end)
            effects = _effects(experts, x[block], self._model)
            local, state = _path(np.column_stack([baseline[block], effects]), y[block], state)
            effects *= local[:-1]
            result[block] = np.column_stack([parts[block], effects]).sum(axis=1)
            incoming = np.column_stack([x[block], y[block] - result[block], effects])
            if not np.isfinite(incoming).all():
                raise ValueError("Non-finite feedback statistics")
            rows = np.vstack([rows, incoming])
            start = end
            if len(rows) < _WINDOW:
                break
            selected = _select(self._model, rows, self._seen + end)
            if selected is None:
                rows = rows[_BLOCK:].copy()
                continue
            position, candidate = selected
            changed = self._seen + end
            if candidate is None:
                experts.pop(position)
                state = np.delete(state, position, axis=1)
            elif position == len(experts):
                experts.append(candidate)
                state = np.column_stack([state, np.zeros(3)])
            else:
                experts[position] = candidate
                state[:, position] = 0
            discoveries += int(candidate is not None)
            # Start a fresh check. Earlier errors describe a different roster.
            rows = np.empty((0, x.shape[1] + 1 + len(experts)))
        self._base, self._state, self._rows = base, state, rows
        self._experts, self._discoveries = tuple(experts), discoveries
        self._changed = changed
        self._seen += len(x)
        return result

    def save_model(self, filename):
        """Save the model, experts, running statistics and recent feedback window."""
        obj = {
            "format": _FORMAT,
            "model": self._model._record(),
            "base": self._base.tolist(),
            "state": self._state.tolist(),
            "seen": self._seen,
            "changed": self._changed,
            "discoveries": self._discoveries,
            "experts": [
                {
                    "created_at": e.created_at,
                    "rule": e.rule.model_to_string() if isinstance(e.rule, Booster) else e.rule,
                }
                for e in self._experts
            ],
            "rows": self._rows.tolist(),
        }
        Path(filename).write_text(json.dumps(obj, allow_nan=False), encoding="utf-8")

    @classmethod
    def load_model(cls, filename):
        """Resume a trusted adaptive stream checkpoint."""
        obj = json.loads(Path(filename).read_text(encoding="utf-8"))
        if obj.get("format") != _FORMAT:
            raise ValueError("Unsupported adaptive stream format")
        stream = cls(ExpertRegressor._restore(obj["model"]))
        width = len(stream._model.center)
        seen, discoveries, changed = obj["seen"], obj["discoveries"], obj["changed"]
        count = len(obj["experts"])
        if (
            not isinstance(seen, int)
            or not isinstance(discoveries, int)
            or not 0 <= discoveries <= seen // _WINDOW
            or not isinstance(changed, int)
            or not discoveries * _WINDOW <= changed <= seen
            or (changed != 0 and discoveries == 0)
            or changed % _BLOCK
            or count > min(discoveries, _CAPACITY)
        ):
            raise ValueError("Invalid adaptive stream counts")
        experts = []
        for item in obj["experts"]:
            rule = item["rule"]
            created = item["created_at"]
            if not isinstance(created, int) or not _WINDOW <= created <= changed or created % _BLOCK:
                raise ValueError("Invalid adaptive expert age")
            if isinstance(rule, str):
                rule = Booster(model_str=rule)
                if rule.num_feature() != width:
                    raise ValueError("Invalid adaptive tree width")
            else:
                axis, cut, right, feature, beta, low, high = rule
                if (
                    not all(isinstance(i, int) and 0 <= i < width for i in (axis, feature))
                    or not isinstance(right, bool)
                    or not np.isfinite([cut, beta, low, high]).all()
                    or low > high
                ):
                    raise ValueError("Invalid adaptive slope")
                rule = tuple(rule)
            experts.append(_Expert(created, rule))
        since = seen - changed
        expected = since if since < _WINDOW else _WINDOW - _BLOCK + since % _BLOCK
        rows = np.asarray(obj["rows"], dtype=float)
        if rows.shape == (0,):
            rows = np.empty((0, width + count + 1))
        if rows.shape != (expected, width + count + 1) or not np.isfinite(rows).all():
            raise ValueError("Invalid adaptive feedback window")
        stream._base = _restore_state(obj["base"], len(stream._model.gates))
        stream._state = _restore_state(obj["state"], count)
        stream._experts, stream._rows = tuple(experts), rows
        stream._seen, stream._discoveries, stream._changed = seen, discoveries, changed
        return stream
