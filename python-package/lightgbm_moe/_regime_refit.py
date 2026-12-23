"""Use recent labelled rows for point estimates after choosing a structure."""

from dataclasses import replace

import numpy as np

from ._regime_model import _Branch, _Dynamic, _Mixture, _Portfolio
from ._regimes import _regress
from ._switching import _log_density, _rms
from .basic import Booster, Dataset
from .engine import train
from .local_growth import pred


def _forest(x, y, rounds, **options):
    params = {
        "objective": "regression",
        "learning_rate": 0.09,
        "min_data_in_leaf": 16,
        "num_leaves": 16,
        "num_threads": 1,
        "verbosity": -1,
        "seed": 917,
        "force_col_wise": True,
    }
    return train({**params, **options}, Dataset(x, label=y), num_boost_round=rounds)


def _native(x, y, screen, target):
    """Snapshot a two-expert EM ensemble using only the screening rows."""
    offset = float(y.mean())
    steps = (6, 12, 25, 51, 102, 204)
    params = {
        "boosting": "mixture",
        "mixture_num_experts": 2,
        "mixture_gate_num_leaves": 4,
        "objective": "regression",
        "num_threads": 1,
        "verbosity": -1,
        "seed": 917,
        "learning_rate": 0.1,
        "num_leaves": 8,
        "min_data_in_leaf": 20,
        "num_iterations": steps[-1],
        "force_col_wise": True,
    }
    booster = Booster(params, Dataset(x, label=y - offset))
    winner, best = None, np.inf
    for step in range(1, steps[-1] + 1):
        done = booster.update()
        if done or step in steps:
            risk = _rms(target - (offset + pred(booster, screen)))
            if risk < best:
                best, winner = risk, booster.model_to_string()
        if done:
            break
    if winner is None:
        return None
    # This candidate exposes the unconditional mean of the two native
    # experts as one forecast. Estimate its noise on out-of-time rows.
    width = x.shape[1]
    model = _Mixture(
        np.zeros(width),
        np.ones(width),
        np.r_[offset, np.zeros(width)][:, None],
        (Booster(model_str=winner),),
        np.array([best]),
        np.ones(1),
    )
    return _Branch("native", model)


def extend_persistent(x, y, search, static, ordered):
    # Highly correlated observations give fewer independent opportunities
    # to distinguish regressions. Only spend the extra fit on predictable
    # series where a fixed pair of tree estimators is a plausible fallback.
    centered = y - y.mean()
    if centered[1:] @ centered[:-1] <= 0.5 * (centered @ centered):
        return
    tree = next(b for b in static if b.source == "randomized")
    if tree.model.scales[0] >= search.normalizer:
        return
    native = _native(x, y, search.c, search.target)
    if native is not None:
        static.append(native)

    # The ordered counterpart can use the last input and the observed
    # response. Withhold a full block for estimating one-step noise.
    cut = len(search.c) // 2
    branch = _lag_tree(x, y, search.c[:cut], search.target[:cut], 1.0)
    errors = search.target[cut:] - branch.distribution(search.c[cut:], search.target[cut:])[0].mean
    ordered.append(replace(branch, model=replace(branch.model, scales=np.array([_rms(errors)]))))


def _lag_tree(x, y, c, target, scale):
    center = float(y.mean())

    def design(x, y):
        return np.column_stack([x[1:], x[:-1], y[:-1] - center])

    features = np.vstack([design(x, y), design(c, target)])
    fitted = _tree("recent", features, np.r_[y[1:], target[1:]], scale)
    return _Dynamic("lag_tree", fitted.model, center)


def _tree(source, x, y, scale):
    if source == "robust":
        forest = _forest(x, y, 180, objective="regression_l1", learning_rate=0.065, lambda_l2=0.5)
    else:
        forest = _forest(x, y, 260, extra_trees=True, max_bin=511, lambda_l2=0.2)
    width = x.shape[1]
    model = _Mixture(
        np.zeros(width), np.ones(width), np.zeros((width + 1, 1)), (forest,), np.array([scale]), np.ones(1)
    )
    return _Branch(source, model)


def _cuts(model, x, y):
    """Update boundaries by comparing adjacent states' conditional likelihoods."""
    gate = model.intervals
    axis = gate.axis
    order = np.argsort(x[:, axis], kind="stable")
    values = x[order, axis]
    ll = _log_density(y[:, None] - model.means(x), model.scales)
    # Cap the odds of a single outlier moving the whole boundary.
    gain = -np.diff(ll[order][:, gate.columns], axis=1)
    cumulative = np.clip(gain, -10, 10).cumsum(0)[:-1]
    cumulative[values[:-1] == values[1:]] = -np.inf
    ix = cumulative.argmax(0)
    if (np.diff(np.r_[-1, ix, len(x) - 1]) < max(48, x.shape[1] + 3)).any():
        return gate
    a, b = values[ix], values[ix + 1]
    return replace(gate, cuts=np.where(0.5 * a + 0.5 * b < b, 0.5 * a + 0.5 * b, a))


def _smooth(model, x, y):
    """Refit an interval gate and additive nonlinearities within each state."""
    gate = _cuts(model, x, y)
    group = gate.columns[np.searchsorted(gate.cuts, x[:, gate.axis])]
    z = np.column_stack([np.ones(len(y)), (x - model.center) / model.scale])
    beta, forests = [], []
    for j, original in enumerate(model.forests):
        rows = group == j
        if rows.sum() < max(28, z.shape[1] + 2):
            return model
        b = _regress(z[rows], y[rows], np.ones(rows.sum()))
        beta.append(b)
        tree = None
        if original is not None:
            # Interactions are already modelled by the state split.
            # Each residual tree can only refine one feature at a time.
            tree = _forest(
                x[rows],
                y[rows] - z[rows] @ b,
                100,
                num_leaves=6,
                min_data_in_leaf=20,
                learning_rate=0.11,
                lambda_l2=1.0,
                interaction_constraints=[[k] for k in range(x.shape[1])],
            )
        forests.append(tree)
    return replace(model, intervals=gate, beta=np.column_stack(beta), forests=tuple(forests))


def candidates(x, y, search, static):
    """Fit challengers on the training and screening rows only."""
    for branch in static:
        if branch.source != "input":
            continue
        model = branch.model
        if model.intervals is not None and any(m is not None for m in model.forests):
            yield _Branch("smooth", _smooth(model, np.vstack([search.x, search.c]), np.r_[search.y, search.target]))
    # Use the last part of the screening rows to estimate out-of-time noise.
    cut = len(search.c) // 2
    tx = np.vstack((x, search.c[:cut]))
    ty = np.r_[y, search.target[:cut]]
    for source in ("recent", "robust"):
        branch = _tree(source, tx, ty, 1.0)
        errors = search.target[cut:] - pred(branch.model.forests[0], search.c[cut:])
        yield replace(branch, model=replace(branch.model, scales=np.array([_rms(errors)])))


def finish(model, x, y, calibration, confirmation):
    """Keep chosen weights and out-of-sample scales. Share refits across both modes."""
    cache = {}

    def refit(branch):
        if isinstance(branch, _Portfolio):
            return replace(branch, branches=tuple(refit(b) for b in branch.branches))
        if branch.source not in ("smooth", "recent", "robust", "lag_tree"):
            return branch
        if branch.source not in cache:
            if branch.source == "smooth":
                fitted = replace(branch, model=_smooth(branch.model, x, y))
            else:
                # Both portions were unseen by this candidate. A quiet
                # screening window alone can severely understate uncertainty.
                error = y[-confirmation:] - branch.distribution(x[-confirmation:], y[-confirmation:])[0].mean
                scale = np.hypot(branch.model.scales[0], _rms(error)) / np.sqrt(2)
                if branch.source == "lag_tree":
                    fitted = _lag_tree(x[:-calibration], y[:-calibration], x[-calibration:], y[-calibration:], scale)
                else:
                    fitted = _tree(branch.source, x, y, scale)
            cache[branch.source] = fitted
        return cache[branch.source]

    return type(model)(refit(model._static), refit(model._ordered), model.history)
