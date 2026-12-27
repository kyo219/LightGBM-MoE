"""Baselines for independent rows. Every method returns the same record for held-out rows."""

from contextlib import contextmanager, nullcontext
from functools import partial
from unittest.mock import patch

import benchmark_single as grid
import lightgbm as upstream
import numpy as np
from benchmark_early_split import branch, data, rejection
from benchmark_field import single_forecast
from benchmark_inherit import learn, transform
from benchmark_split_cost import proposal
from scipy.special import logsumexp, ndtr

import lightgbm_moe as moe
from lightgbm_moe import _growing_path as steps
from lightgbm_moe import _growing_train as tr
from lightgbm_moe import growing
from lightgbm_moe._growing_chain import expectation, maximize
from lightgbm_moe._switching import _log_density, _rms


def crps(y, prob, means, scales):
    """Exact CRPS of a Gaussian mixture. Unlike NLL, it cannot be gamed by a spike on a repeated target."""

    def spread(m, s):
        z = m / s
        return m * (2 * ndtr(z) - 1) + 2 * s * np.exp(-0.5 * z * z) / np.sqrt(2 * np.pi)

    first = (prob * spread(y[:, None] - means, scales)).sum(1)
    pair = spread(means[:, :, None] - means[:, None], np.sqrt(scales[:, :, None] ** 2 + scales[:, None] ** 2))
    return np.mean(first - 0.5 * np.einsum("ni,nij,nj->n", prob, pair, prob))


def record(y, mean, density, *, prob=None, means=None, state=None):
    row = {
        "n": len(y),
        "rmse": np.sqrt(np.mean((mean - y) ** 2)),
        "nll": -np.mean(density),
        "experts": 1 if prob is None else prob.shape[1],
    }
    if prob is not None and state is not None:
        # Mean pairwise total variation between the priors issued to true states.
        groups = [prob[state == s].mean(0) for s in np.unique(state)]
        pairs = [(p, q) for i, p in enumerate(groups) for q in groups[i + 1 :]]
        row["gap"] = np.mean([abs(p - q).sum() / 2 for p, q in pairs])
    if means is not None and means.shape[1] > 1:
        row["disagreement"] = np.sqrt((prob * (means - (prob * means).sum(1)[:, None]) ** 2).sum(1).mean())
    return row


def score(d, y):
    scales = np.broadcast_to(d.scales, d.probabilities.shape)
    return crps(y, d.probabilities, d.component_means, scales)


def gaussian(y, mean, scale):
    return _log_density((y - mean)[:, None], np.broadcast_to(np.asarray(scale), (len(y),))[:, None])[:, 0]


def normal(y, mean, scale):
    wide = np.broadcast_to(np.asarray(scale), (len(y),))[:, None]
    row = record(y, mean, gaussian(y, mean, scale))
    return {**row, "crps": crps(y, np.ones((len(y), 1)), mean[:, None], wide)}


def distributed(model, x, y, state=None):
    d = model.predict_distribution(x)
    k = getattr(model, "n_experts", None)
    if k is None:
        return {**record(y, d.mean, d.logpdf(y)), "experts": None, "crps": score(d, y)}
    row = record(y, d.mean, d.logpdf(y), prob=model.predict_proba(x), means=model.predict_experts(x), state=state)
    return {**row, "crps": score(d, y)}


def blocks(x, y, parts):
    a, b, c, _ = parts
    return (x[a], y[a]), (x[b], y[b]), (x[c], y[c])


def single(x, y, parts, state):
    ix, d = np.concatenate(parts), parts[3]
    mean, scale, _ = single_forecast(x[ix], y[ix], np.cumsum([len(p) for p in parts])[:3])
    return normal(y[d], mean, scale)


def single_variance(x, y, parts, state):
    """The same mean as single, with a boosted log variance fitted to its out-of-fold residuals."""
    a, b, c, d = parts
    z = np.concatenate((a, b, c))
    choice = grid.select(x[np.r_[a, b]], y[np.r_[a, b]], len(a))
    mean = grid.train_single(x[z], y[z], choice).predict(x[d], num_threads=1)
    fold = np.random.default_rng(0).permutation(len(z)) % 5
    r2 = np.empty(len(z))
    for f in range(5):
        fit, held = z[fold != f], z[fold == f]
        r2[fold == f] = (y[held] - grid.train_single(x[fit], y[fit], choice).predict(x[held], num_threads=1)) ** 2

    def objective(pred, dataset):
        ratio = dataset.get_label() * np.exp(-pred)
        return 0.5 * (1 - ratio), np.full(len(pred), 0.5)

    def loss(pred, dataset):
        return "nll", 0.5 * np.mean(pred + dataset.get_label() * np.exp(-pred)), False

    start = np.log(r2.mean())
    params = {"objective": objective, "num_leaves": 7, "learning_rate": 0.05, "min_data_in_leaf": 20, "lambda_l2": 1.0}
    params.update(num_threads=1, verbosity=-1, metric="none")

    def make(rows):
        return upstream.Dataset(x[z[rows]], label=r2[rows], init_score=np.full(rows.sum(), start))

    early = upstream.train(
        params,
        make(fold != 0),
        400,
        valid_sets=[make(fold == 0)],
        feval=loss,
        callbacks=[upstream.early_stopping(30, verbose=False)],
    )
    level = np.full(len(d), start)
    if early.best_score["valid_0"]["nll"] < 0.5 * np.mean(start + r2[fold == 0] * np.exp(-start)):
        level = level + upstream.train(params, make(fold >= 0), early.best_iteration).predict(x[d], num_threads=1)
    return normal(y[d], mean, np.exp(level / 2))


def native(x, y, parts, state):
    """The original C++ EM mixture with two experts, noise scales calibrated on held-out rows."""
    (xa, ya), (xb, yb), (xc, yc) = blocks(x, y, parts)
    d = parts[3]
    train = moe.Dataset(xa, label=ya)
    params = {"boosting": "mixture", "mixture_num_experts": 2, "objective": "regression", "metric": "rmse"}
    params.update(verbosity=-1, num_threads=1, seed=0)
    model = moe.train(
        params,
        train,
        num_boost_round=400,
        valid_sets=[moe.Dataset(xb, label=yb, reference=train)],
        callbacks=[moe.early_stopping(35, verbose=False)],
    )

    def parts_of(v):
        return model.predict_regime_proba(v), model.predict_expert_pred(v)

    q, m = parts_of(xc)
    scale = np.full(2, _rms(yc - (q * m).sum(1)))
    for _ in range(20):
        post = np.exp(_log_density(yc[:, None] - m, scale) + np.log(np.maximum(q, 1e-300)))
        post /= np.maximum(post.sum(1, keepdims=True), 1e-300)
        scale = np.sqrt(((post * (yc[:, None] - m) ** 2).sum(0) + scale**2) / (post.sum(0) + 1))
    q, m = parts_of(x[d])
    lp = logsumexp(_log_density(y[d][:, None] - m, scale) + np.log(np.maximum(q, 1e-300)), axis=1)
    row = record(y[d], (q * m).sum(1), lp, prob=q, means=m, state=None if state is None else state[d])
    return {**row, "crps": crps(y[d], q, m, np.broadcast_to(scale, m.shape))}


def portfolio(x, y, parts, state):
    a, b, c = blocks(x, y, parts)
    return distributed(moe.fit_moe(*a, validation=b, calibration=c), x[parts[3]], y[parts[3]])


def shipped(x, y, parts, state):
    """growing.fit as released, including its own decision about row order."""
    a, b, c = blocks(x, y, parts)
    d = parts[3]
    return distributed(growing.fit(*a, validation=b, calibration=c), x[d], y[d], None if state is None else state[d])


def current(x, y, parts, state):
    """The growing model before this study: independent rows stay on the structural search."""
    with patch.object(tr, "_independent", lambda *_, **__: False):
        return shipped(x, y, parts, state)


def root(x, y, parts, state):
    a, b, _, d = parts
    model = tr._root(x[a], y[a], x[b], y[b])
    z = np.concatenate(parts[:3])
    model, _ = tr._finalize(model, x[z], y[z], train_size=len(a), length=model.lengths()[0])
    return distributed(growing.GrowingMoE(model, []), x[d], y[d])


def breakpoints(x, y, parts, state):
    """The previous research proposal, which passes only the parent's breakpoints on."""
    a, b, _, d = parts
    z = np.concatenate(parts[:3])
    trunk = tr._root(x[a], y[a], x[b], y[b])
    ref = _rms(y[a] - y[a].mean())
    terms, target = learn(x[a], y[a], local=True)
    seed = proposal(x[a], target)
    u = transform(x, terms)
    one = tr._rebuild(tr.Gate((), np.ones((1, 1)), 0.0), np.ones((len(a), 1)), u[a], y[a], (u[b], y[b]), reference=ref)[
        0
    ]
    child, status, _ = branch(seed, trunk, u, y, parts, root_x=x)
    model, features = trunk, x
    if status == "accepted" and not rejection(one, u, child, u, y, parts, ref):
        model, features = child, u
    elif terms and one is not None and not rejection(trunk, x, one, u, y, parts, ref):
        model, features = one, u
    model, _ = tr._finalize(model, features[z], y[z], train_size=len(a), length=trunk.lengths()[0])
    return distributed(growing.GrowingMoE(model, []), features[d], y[d], None if state is None else state[d])


def path(x, y, parts, state, *, change=None):
    """The proposal on its own, optionally with one ingredient taken away."""
    a, b, c = blocks(x, y, parts)
    d = parts[3]
    options = tr._params(sum(len(p) for p in parts[:3]))
    with change() if change else nullcontext():
        model, history = steps.fit(*a, b, c, root=options)
    model = growing.GrowingMoE(model, history)
    row = distributed(model, x[d], y[d], None if state is None else state[d])
    split = [event for event in history if event["action"] == "split"]
    row.update(moved=history[-1]["moved"], tried=len(split), grown=max(history[-1]["trees"]))
    return row


@contextmanager
def alone():
    """One expert with the same shared trees and its own boosted variance."""
    with patch.object(steps, "LIMIT", 1):
        yield


@contextmanager
def settled():
    """Responsibilities stay where the affine stage left them. Trees still grow."""
    grow = steps._grow

    def frozen(state, **options):
        state.expect = lambda: 0.0
        return grow(state, **options)

    with patch.object(steps, "_grow", frozen):
        yield


@contextmanager
def scratch():
    """No shared structure at all: independent experts, no main effects, no shared trees."""
    effects, boost = steps._effects, steps._State.attempt

    def none(problem):
        with patch.object(steps._State, "boost", lambda *_: None):
            return effects(problem)

    def attempt(self, kind, k, before):
        if kind == "shared" and self.size > 1:
            return before, False
        return boost(self, kind, k, before)

    with patch.object(steps, "_effects", none), patch.object(steps._State, "attempt", attempt):
        yield


@contextmanager
def cloned():
    """Inherit the parent's complete trees instead of its main effects."""

    def full(problem):
        state = problem.state(np.ones((len(problem.y), 1)))
        state.fit_lines()
        state.recalibrate()
        best = state.likelihood().sum(), 0, len(state.tape), state.mean, state.noise, state.level
        for n in range(1, 401):
            state.boost("shared")
            state.recalibrate()
            value = state.likelihood().sum()
            if value > best[0]:
                best = value, n, len(state.tape), state.mean, state.noise, state.level
            elif n - best[1] >= 20:
                break
        _, _, stop, mean, noise, level = best
        # Zero main effects: the inherited trees stay as they are during the affine stage.
        return 0, state.tape[:stop], mean, noise, level

    with patch.object(steps, "_effects", full):
        yield


METHODS = {
    "single": single,
    "single_variance": single_variance,
    "native": native,
    "portfolio": portfolio,
    "current": current,
    "shipped": shipped,
    "root": root,
    "breakpoints": breakpoints,
    "path": path,
    "path_one": partial(path, change=alone),
    "path_settled": partial(path, change=settled),
    "path_scratch": partial(path, change=scratch),
    "path_clone": partial(path, change=cloned),
}
__all__ = ["METHODS", "blocks", "data", "distributed", "expectation", "maximize", "record"]
