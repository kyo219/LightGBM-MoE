"""Experimental two-expert residual discovery. See docs/moe/discovery.ja.md."""

import ctypes

import lightgbm_moe as lgb
import numpy as np
from lightgbm_moe.basic import _LIB, _safe_call


def probe(x, residual):
    """Can a binary partition learned from other columns explain a residual slope?"""
    n, dim = x.shape
    best = (0.0, None, None)
    if n < 400 or dim < 2:
        return best
    folds = np.random.default_rng(417).permutation(n) % 2
    for j in range(dim):
        z = x[:, j] - x[:, j].mean()
        if z.std() < 1e-10:
            continue
        z = np.clip(z / z.std(), -4, 4)
        features = np.delete(x, j, axis=1)
        assignment = np.zeros(n, dtype=bool)
        gains = []
        for side in (0, 1):
            train = folds == side
            test = ~train
            u, r = z[train], residual[train]
            slope = u @ r / max(u @ u, 1e-10)
            # Fit a varying coefficient to the part not explained by a common slope.
            weight = u**2 + 0.10
            label = u * (r - slope * u) / weight
            params = {
                "objective": "regression",
                "num_leaves": 5,
                "learning_rate": 0.35,
                "min_data_in_leaf": 30,
                "num_threads": 1,
                "verbosity": -1,
                "force_col_wise": True,
                "boost_from_average": False,
            }
            m = lgb.train(
                params,
                lgb.Dataset(features[train], label=label, weight=weight),
                num_boost_round=6,
            )
            group = m.predict(features, num_threads=1) > 0
            assignment[test] = group[test]
            v = z[test]
            err = residual[test] - slope * v
            adjusted = err.copy()
            for k in (False, True):
                a = group[train] == k
                b = group[test] == k
                coef = u[a] @ r[a] / max(u[a] @ u[a], 1e-10)
                adjusted[b] -= (coef - slope) * v[b]
            gains.append(
                (err @ err - adjusted @ adjusted)
                / max(residual[test] @ residual[test], 1e-12)
            )
        gain = min(gains)
        if gain > best[0] and 0.05 <= assignment.mean() <= 0.95:
            best = (gain, j, assignment)
    return best


def propose(model, p, strength):
    p = np.ascontiguousarray(p, dtype=np.float64)
    if p.ndim != 1 or not p.size:
        raise ValueError("Expected one proposal probability per training row")
    _safe_call(
        _LIB.LGBM_ExperimentalProposal(
            model._handle,
            ctypes.c_void_p(p.ctypes.data),
            ctypes.c_int(len(p)),
            ctypes.c_double(strength),
        )
    )


def grow(model, x, y, rounds, start=None, checks=(16, 40, 80), raw=False):
    """Keep all existing trees. Inject a temporary target before each M-step."""
    if not hasattr(_LIB, "LGBM_ExperimentalProposal"):
        raise RuntimeError(
            "Build the isolated discovery prototype first. See docs/moe/discovery.ja.md"
        )
    if (
        not model.is_mixture()
        or model.num_experts() != 2
        or model.current_iteration() != 0
    ):
        raise ValueError("Expected a fresh two-expert mixture")
    if (
        x.ndim != 2
        or y.shape != (len(x),)
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("Expected finite numeric training data")
    if start is not None and np.shape(start) != (len(x),):
        raise ValueError("Expected one starting probability per training row")
    history = []
    until = 0
    for t in range(rounds):
        if t < 5 and start is not None:
            propose(model, start, 1.0)
        if t in checks and t >= until:
            gain, j, group = probe(
                x, y - y.mean() if raw else y - model.predict(x, num_threads=1)
            )
            accepted = False
            if gain > 0.10:
                r = model.get_responsibilities()[:, 1]
                if np.mean((2 * r - 1) * (2.0 * group - 1)) < 0:
                    group = ~group
                if np.mean(abs(group.astype(float) - r)) > 0.15:
                    target = group
                    until = t + 10
                    accepted = True
            history.append((t, gain, j, accepted))
        if t < until:
            propose(model, target, min(1.0, (until - t) / 4))
        model.update()
    return history
