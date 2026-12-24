"""Small LightGBM emissions for online Markov states."""

from typing import NamedTuple

import numpy as np

from ._regime_discovery import _slope
from .basic import Booster, Dataset, LightGBMError
from .engine import train
from .local_growth import pred


def _augment(x, split):
    if split is None:
        return x
    axis, cut, feature, center = split
    value = x[:, feature] - center
    return np.column_stack([x, np.where(x[:, axis] > cut, value, -value)])


class _Tree(NamedTuple):
    model: Booster
    split: tuple | None

    def predict(self, x):
        return pred(self.model, _augment(x, self.split)) if len(x) else np.empty(0)

    def record(self):
        return {"model": self.model.model_to_string(), "split": self.split}

    @classmethod
    def restore(cls, obj, width):
        if not isinstance(obj, dict) or set(obj) != {"model", "split"} or not isinstance(obj["model"], str):
            raise ValueError("Invalid online state tree")
        split = obj["split"]
        if split is not None:
            if (
                not isinstance(split, list)
                or len(split) != 4
                or any(type(split[k]) is not int or not 0 <= split[k] < width for k in (0, 2))
                or split[0] == split[2]
                or any(type(split[k]) not in (int, float) or not np.isfinite(split[k]) for k in (1, 3))
            ):
                raise ValueError("Invalid online tree split")
            split = tuple(split)
        try:
            model = Booster(model_str=obj["model"])
        except LightGBMError as exc:
            raise ValueError("Invalid online state tree") from exc
        if model.num_feature() != width + int(split is not None) or model.num_model_per_iteration() != 1:
            raise ValueError("Invalid online state tree shape")
        return cls(model, split)


def _interaction(x, y, w):
    """Opposite slopes can cancel the first greedy split. Try one signed feature."""
    active = w > 0.5
    if active.sum() < 24:
        return None
    z, response = x[active], y[active]
    response = response - response.mean()
    slope = _slope(z, response)
    if slope is None or slope.axis == slope.feature:
        return None
    trial = (slope.axis, slope.cut, slope.feature, float(z[:, slope.feature].mean()))
    projection = _augment(z, trial)[:, -1]
    if (projection @ response) ** 2 > 0.3 * (projection @ projection) * (response @ response):
        return trial
    return None


def _grow(x, y, w):
    """Fit an independent conditional mean on latent-state memberships."""
    params = {
        "objective": "regression",
        "num_threads": 1,
        "force_col_wise": True,
        "min_data_in_leaf": 5,
        "min_sum_hessian_in_leaf": 3,
        "lambda_l2": 0.5,
        "max_bin": 63,
        "num_leaves": 7,
        "learning_rate": 0.15,
        "verbosity": -1,
    }
    split = _interaction(x, y, w)
    model = train(params, Dataset(_augment(x, split), label=y, weight=w), num_boost_round=28)
    return _Tree(model, split)


def _predictive_scale(x, y, w, *, limit):
    """Cross-fit the tree and its feature search conditional on the current memberships."""
    loss = 0.0
    for i in range(3):
        check = np.arange(len(x)) % 3 == i
        if w[~check].sum() < 8:
            return None
        tree = _grow(x[~check], y[~check], w[~check])
        error = tree.predict(x[check]) - y[check]
        loss += w[check] @ error**2
        if loss >= limit:
            return None
    return float(np.sqrt(loss / w.sum()))
