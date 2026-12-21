"""Look for reproducible nonlinear errors on the two selection sets."""

import numpy as np

from ._sparse import _transfer
from .basic import Dataset
from .engine import train
from .local_growth import pred
from .residual import _Gate


def _learn(x, error):
    params = {
        "objective": "regression",
        "num_threads": 1,
        "force_col_wise": True,
        "min_data_in_leaf": 32,
        "lambda_l2": 5,
        "max_bin": 63,
        "num_leaves": 16,
        "learning_rate": 0.2,
        "verbosity": -1,
    }
    return train(params, Dataset(x, label=error), num_boost_round=16)


def _evidence(error, prediction):
    """Screen a correction fitted on the other set, before applying the agreement gate."""
    after = error - prediction
    gain = _transfer(error, after)
    if not gain:
        return "insufficient_gain"
    # A constant shift does not justify a local expert. Compare with the
    # best offset even if we could use this set's own mean at prediction time.
    if np.ptp(prediction) == 0 or gain <= error.mean() ** 2:
        return "offset"
    savings = error**2 - after**2
    if gain <= 2 * savings.std(ddof=1) / np.sqrt(len(error)):
        return "unstable"
    return "accepted"


def _leaves(model):
    return sum(tree["num_leaves"] for tree in model.dump_model()["tree_info"])


def _correct(data, model):
    """Add one local residual expert only if both directions transfer."""
    if model.selection["path"] == "fallback" or min(data.split, len(data.labels) - data.split) < 64:
        model.selection["agreement"] = "insufficient_data"
        return model

    errors = data.labels - model.predict(data.valid)
    a, b = errors[: data.split], errors[data.split :]
    valid, cal = data.validation[0], data.calibration[0]
    first = _learn(valid, a)
    second = _learn(cal, b)
    left, right = pred(second, valid), pred(first, cal)
    checks = {"validation": _evidence(a, left), "calibration": _evidence(b, right)}
    model.selection["agreement_checks"] = checks
    if set(checks.values()) != {"accepted"}:
        model.selection["agreement"] = "rejected"
        return model

    trees = [*model.trees.values(), *(g.rule for g in model.gates if g.kind == "tree")]
    if sum(map(_leaves, [*trees, first, second])) > 4096:
        model.selection["agreement"] = "leaf_budget"
        return model

    model.selection["agreement"] = "accepted"
    model.gates.append(_Gate("agreement", (first, second)))
    # Keep coefficient rows aligned with gates. This expert uses the
    # two residual forests for its effect and has no linear coefficients.
    model.coefficients = np.vstack([model.coefficients, np.zeros_like(model.coefficients[0])])
    index = len(model.history)
    model.history.append({"gate": "agreement", "retained": True})
    count = len(model.gates)
    stop = model.evolution.pop()
    model.evolution.append(
        {
            "action": "agreement",
            "added": index,
            "count": count,
            "previous_stop": stop["reason"],
            "validation_mse_gain": float(np.mean(a**2 - (a - left) ** 2)),
            "calibration_mse_gain": float(np.mean(b**2 - (b - right) ** 2)),
        }
    )
    model.evolution.append({"action": "stop", "reason": "agreement_complete", "count": count})
    return model
