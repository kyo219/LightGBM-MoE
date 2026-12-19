"""Residual experts for numeric regression with explicit model selection rows."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, nnls
from scipy.special import expit

from .basic import Booster, Dataset
from .engine import train
from .local_growth import _learn_gates, linear, pred, regions

__all__ = ["ExpertRegressor", "fit_experts"]


def _design(x, center, scale):
    return np.column_stack([(x - center) / scale, np.ones(len(x))])


def _cross(z):
    # Do not multiply the intercept back into every column.
    i, j = np.triu_indices(z.shape[1] - 1, 1)
    return np.column_stack([z, z[:, i] * z[:, j]])


def _ridge(x, y):
    gram = x.T @ x
    gram.flat[:: len(gram) + 1] += 0.5
    return np.linalg.solve(gram, x.T @ y)


def _project(z, features, design, y, residual):
    """Learn a soft gate, solving for all linear effects at every trial point."""
    moment = features.T @ (z * residual[:, None])
    moment[z.shape[1] - 1] = 0.0
    initial = np.linalg.svd(moment, full_matrices=False)[0][:, 0] * 3

    def objective(direction):
        p = expit(features @ direction)
        joint = np.column_stack([design, z * p[:, None]])
        beta = _ridge(joint, y)
        error = joint @ beta - y
        # The coefficient gradient vanishes at the conditional ridge optimum.
        effect = z @ beta[-z.shape[1] :]
        gradient = features.T @ (error * effect * p * (1 - p))
        loss = error @ error + 0.5 * (beta @ beta) + 1e-4 * (direction @ direction)
        return 0.5 * loss, gradient + 1e-4 * direction

    return minimize(objective, initial, method="L-BFGS-B", jac=True, options={"maxiter": 50}).x


@dataclass
class _Gate:
    kind: str
    rule: tuple | Booster | np.ndarray

    def weight(self, x, z):
        if self.kind == "axis":
            j, cut = self.rule
            return x[:, j] > cut
        if self.kind == "tree":
            return np.clip(pred(self.rule, x), 0.0, 1.0)
        return expit((_cross(z) if self.kind == "interaction" else z) @ self.rule)

    def record(self):
        if self.kind == "tree":
            rule = self.rule.model_to_string()
        elif self.kind == "axis":
            rule = list(self.rule)
        else:
            rule = self.rule.tolist()
        return {"kind": self.kind, "rule": rule}

    @classmethod
    def restore(cls, record):
        kind, rule = record["kind"], record["rule"]
        if kind == "tree":
            return cls(kind, Booster(model_str=rule))
        if kind == "axis":
            return cls(kind, tuple(rule))
        if kind in ("projection", "interaction"):
            return cls(kind, np.asarray(rule, dtype=float))
        raise ValueError("Unknown gate type")


def _propose(x, z, design, y, residual, *, stage):
    seeds = list(regions(x, residual))
    # With a shared intercept and slopes, only one side of a split is needed.
    for seed in seeds[::2]:
        yield _Gate("axis", (seed.axis, float(seed.cut)))
    for expert in _learn_gates(x, residual, seeds):
        yield _Gate("tree", expert.gate)
    # Bound the size of the interaction design and the nonlinear search.
    if stage < 2 and x.size < 120_000:
        yield _Gate("projection", _project(z, z, design, y, residual))
        if 1 < x.shape[1] <= 32:
            yield _Gate("interaction", _project(z, _cross(z), design, y, residual))


def _joint(x, y, z, valid, labels, *, zv, growth_rows):
    """Discover on the current residual. Refit the entire basis after each addition."""
    offset = y.mean()
    scale = max(y.std(), 1e-8)
    normalized = (y - offset) / scale
    design, check = z, zv
    beta = _ridge(design, normalized)
    gates, path = [], []
    history = []

    def score(beta, matrix):
        error = offset + scale * (matrix @ beta) - labels
        return np.mean(error[:growth_rows] ** 2), np.mean(error**2)

    loss, total = score(beta, check)
    path.append((total, beta))
    for stage in range(4):
        residual = normalized - design @ beta
        best = None
        for gate in _propose(x, z, design, normalized, residual, stage=stage):
            a = np.column_stack([design, z * gate.weight(x, z)[:, None]])
            b = np.column_stack([check, zv * gate.weight(valid, zv)[:, None]])
            coef = _ridge(a, normalized)
            mse, full = score(coef, b)
            if mse < 0.995 * loss and (best is None or mse < best[0]):
                best = mse, full, gate, a, b, coef
        if best is None:
            break
        loss, total, gate, design, check, beta = best
        gates.append(gate)
        path.append((total, beta))
        history.append({"gate": gate.kind, "growth_rmse": float(np.sqrt(loss))})
    end = min(range(len(path)), key=lambda i: path[i][0])
    if end:
        # A few large gains during growth may not survive the next window.
        # Compare paired losses with the ungated basis on that window.
        target = labels[growth_rows:]
        ungated = offset + scale * (zv[growth_rows:] @ path[0][1])
        chosen = offset + scale * (check[growth_rows:, : len(path[end][1])] @ path[end][1])
        delta = (target - ungated) ** 2 - (target - chosen) ** 2
        if delta.mean() <= delta.std(ddof=1) / np.sqrt(len(delta)):
            end = 0
    coefficients = scale * path[end][1].reshape(end + 1, -1)
    coefficients[0, -1] += offset
    return gates[:end], coefficients, history


def _stack(predictions, labels, *, gated_index=None):
    """Simplex least squares with an L2 penalty scaled by the best component MSE."""
    error = predictions - labels
    # Bound the influence of a surprise shared by most candidates. Give
    # small selection sets a higher floor so a few rows cannot disappear.
    surprise = np.abs(np.median(predictions, axis=0) - labels)
    cutoff = 2.5 * np.median(surprise) / 0.67449
    if cutoff > 0:
        influence = cutoff / np.maximum(surprise, cutoff)
        error *= np.sqrt(np.clip(influence, 30.0 / len(labels), 1.0))
    cov = error @ error.T / len(labels)
    diagonal = np.diag(cov)
    if not np.isfinite(cov).all():
        raise ValueError("Non-finite selection loss, check feature and target scales")
    # Near an exact fit the ridge term can round away next to a much
    # worse, duplicated candidate. Do not factor a rank-deficient matrix.
    if diagonal.min() <= 100 * np.finfo(float).eps * diagonal.max():
        best = diagonal == diagonal.min()
        return best / best.sum()
    penalty = 0.05 * diagonal.min()
    cov.flat[:: len(cov) + 1] += penalty
    if gated_index is not None:
        # The local path searched both gate shapes and prefixes on these
        # rows. Charge a second penalty for the extra selection step.
        cov[gated_index, gated_index] += penalty
    # Minimize w' C w - 2 sum(w) on the nonnegative orthant. Normalizing the
    # solution gives the minimizer of w' C w subject to sum(w) = 1.
    lower = np.linalg.cholesky(cov)
    weights, _ = nnls(lower.T, np.linalg.solve(lower, np.ones(len(cov))))
    return weights / weights.sum()


# Total leaf limits include up to four 24 x 5 gates. Linear coefficients are extra.
_TREES = {
    "linear_leaves": (512, 8, 0.1, 30, 1.0, 1.0),
    "subsampled": (512, 16, 0.15, 2, 0.7, 0.8),
    "random_splits": (512, 24, 0.12, 5, 1.0, 1.0),
    "deep": (2048, 48, 0.25, 5, 0.9, 1.0),
}


def _shared_trees(x, y, valid, labels):
    for name, (limit, leaves, rate, minimum, bag, feature) in _TREES.items():
        params = {
            "objective": "regression",
            "num_threads": 1,
            "num_leaves": leaves,
            "learning_rate": rate,
            "min_data_in_leaf": minimum,
            "seed": 917,
            "verbosity": -1,
            "force_col_wise": True,
            "lambda_l2": 0.1,
            "feature_fraction": feature,
            "bagging_fraction": bag,
            "bagging_freq": 1,
            "linear_tree": name == "linear_leaves",
            "linear_lambda": 3.0,
            "extra_trees": name == "random_splits",
        }
        model = train(params, Dataset(x, label=y), num_boost_round=limit // leaves)
        rounds = [n // leaves for n in (128, 256, 512, 1024, 2048) if n <= limit]

        def mse(n, model=model):
            p = model.predict(valid, num_iteration=n, num_threads=1)
            return np.mean((p - labels) ** 2)

        best = min(rounds, key=mse)
        yield name, Booster(model_str=model.model_to_string(num_iteration=best))


def _shallow(x, y):
    for extra in (False, True):
        for leaves in (2, 4, 8):
            params = {
                "objective": "regression",
                "num_threads": 1,
                "num_leaves": leaves,
                "learning_rate": 0.1,
                "extra_trees": extra,
                "min_data_in_leaf": 8,
                "seed": 917,
                "verbosity": -1,
            }
            name = ("random" if extra else "ordinary") + str(leaves)
            yield name, train(params, Dataset(x, label=y), num_boost_round=16)


@dataclass
class ExpertRegressor:
    """Shared trees and jointly fitted residual experts for numeric regression."""

    center: np.ndarray
    scale: np.ndarray
    coefficients: np.ndarray
    gates: list[_Gate]
    trees: dict[str, Booster]
    history: list[dict]
    weights: dict[str, float]

    def _features(self, x):
        x = np.asarray(x, dtype=float)
        if x.ndim != 2 or x.shape[1] != len(self.center) or not np.isfinite(x).all():
            raise ValueError("Expected finite features in training column order")
        return x

    def gate_weights(self, x):
        """Return one column per retained gate. Gates may overlap."""
        x = self._features(x)
        if not len(x) or not self.gates:
            return np.empty((len(x), len(self.gates)))
        z = _design(x, self.center, self.scale)
        return np.column_stack([gate.weight(x, z) for gate in self.gates])

    def contributions(self, x):
        """Return the shared prediction followed by each weighted local correction."""
        x = self._features(x)
        z = _design(x, self.center, self.scale)
        result = np.empty((len(x), len(self.gates) + 1))
        if not len(x):
            return result
        result[:, 0] = z @ self.coefficients[0]
        for name, model in self.trees.items():
            result[:, 0] += self.weights[name] * pred(model, x)
        for i, gate in enumerate(self.gates, 1):
            result[:, i] = gate.weight(x, z) * (z @ self.coefficients[i])
        return result

    def predict(self, x):
        """Predict the conditional mean with the selected shared and local terms."""
        return self.contributions(x).sum(axis=1)

    def save_model(self, filename):
        """Write the fitted coefficients, gates and LightGBM models to JSON."""
        obj = {
            "format": "residual-experts-v1",
            "center": self.center.tolist(),
            "scale": self.scale.tolist(),
            "coefficients": self.coefficients.tolist(),
            "gates": [gate.record() for gate in self.gates],
            "trees": {k: b.model_to_string() for k, b in self.trees.items()},
            "history": self.history,
            "weights": self.weights,
        }
        Path(filename).write_text(json.dumps(obj, allow_nan=False), encoding="utf-8")

    @classmethod
    def load_model(cls, filename):
        """Read a trusted model saved with save_model."""
        obj = json.loads(Path(filename).read_text(encoding="utf-8"))
        if obj.get("format") != "residual-experts-v1":
            raise ValueError("Unsupported residual expert format")
        return cls(
            np.asarray(obj["center"]),
            np.asarray(obj["scale"]),
            np.asarray(obj["coefficients"]),
            [_Gate.restore(gate) for gate in obj["gates"]],
            {name: Booster(model_str=text) for name, text in obj["trees"].items()},
            obj["history"],
            obj["weights"],
        )


def _rows(x, y, minimum, columns=None):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if (
        x.ndim != 2
        or not x.shape[1]
        or len(x) < minimum
        or y.shape != (len(x),)
        or (columns is not None and x.shape[1] != columns)
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError(f"Expected at least {minimum} finite numeric rows and matching 1D targets")
    return x, y


def fit_experts(x, y, *, validation, calibration, local=True):
    """Fit a residual expert regressor on three disjoint sets of rows.

    Pass two (features, targets) pairs. Validation controls discovery. Both
    pairs select prefix lengths and fit blend weights. Keep test data separate.
    For time series, use consecutive partitions in chronological order.
    Set local=False for the same shared regressors without local proposals.
    """
    if not all(isinstance(pair, (tuple, list)) and len(pair) == 2 for pair in (validation, calibration)):
        raise ValueError("Expected validation and calibration (features, targets) pairs")
    for a, b, c in ((x, validation[0], calibration[0]), (y, validation[1], calibration[1])):
        if np.shares_memory(a, b) or np.shares_memory(b, c) or np.shares_memory(a, c):
            raise ValueError("Training, validation and calibration must be disjoint")
    x, y = _rows(x, y, 16)
    first, first_y = _rows(*validation, 4, x.shape[1])
    last, last_y = _rows(*calibration, 4, x.shape[1])
    valid, labels = np.vstack([first, last]), np.concatenate([first_y, last_y])
    center, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale < 1e-8] = 1.0
    if np.ptp(y) == 0:
        constant = np.zeros((1, x.shape[1] + 1))
        constant[0, -1] = y[0]
        return ExpertRegressor(center, scale, constant, [], {}, [], {"constant": 1.0})
    if len(valid) < 10 * (len(_TREES) + 2):
        trees = dict(_shallow(x, y))
        return ExpertRegressor(
            center, scale, np.zeros((1, x.shape[1] + 1)), [], trees, [], dict.fromkeys(trees, 1.0 / len(trees))
        )
    z = _design(x, center, scale)
    zv = _design(valid, center, scale)
    shared = linear(x, y)
    base = shared.coef.copy()
    base[:-1] *= scale / shared.scale
    choices = {"ridge": zv @ base}
    gates, coefficients, history = [], np.zeros_like(base)[None, :], []
    if local:
        gates, coefficients, history = _joint(x, y, z, valid, labels, zv=zv, growth_rows=len(first))
        joint = zv @ coefficients[0]
        for gate, effect in zip(gates, coefficients[1:], strict=True):
            joint += gate.weight(valid, zv) * (zv @ effect)
        choices["joint"] = joint
    trees = dict(_shared_trees(x, y, valid, labels))
    choices.update((name, pred(model, valid)) for name, model in trees.items())
    gated_index = list(choices).index("joint") if gates else None
    blend = _stack(np.stack(list(choices.values())), labels, gated_index=gated_index)
    weights = dict(zip(choices, blend.tolist(), strict=True))
    coefficients *= weights.get("joint", 0)
    coefficients[0] += weights["ridge"] * base
    if weights.get("joint", 0) == 0:
        gates, coefficients = [], coefficients[:1]
    for i, entry in enumerate(history):
        entry["retained"] = i < len(gates)
    trees = {name: model for name, model in trees.items() if weights[name] > 0}
    return ExpertRegressor(center, scale, coefficients, gates, trees, history, weights)
