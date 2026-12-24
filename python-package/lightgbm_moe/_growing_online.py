"""Detect changes from labelled prefixes, then mature only the newest child."""

import numpy as np

from ._growing_chain import Gate, Model
from ._growing_train import LIMIT, WINDOW, _evaluate, _gain, _rebuild
from ._switching import _log_density, _rms

CHECKPOINTS = (128, 256, 512, 1024)


def _grow(x, y, validation, *, rounds=None):
    return _rebuild(
        Gate((), np.ones((1, 1)), 0.0),
        np.ones((len(y), 1)),
        x,
        y,
        validation,
        reference=_rms(y - y.mean()),
        rounds=rounds,
    )


def _child(model, parent, scale, trend):
    return Model((model.trees[parent],), np.array([scale]), Gate((), np.ones((1, 1)), 0.0), trend[:, [parent]])


def revise(model, x, y):
    """Try a persistent child on a sustained sequence of surprising forecasts."""
    gate = model.gate
    error = y[:, None] - model.means(x)
    surprise = np.min(np.abs(error / model.scales), axis=1)
    event = {"action": "review", "accepted": False, "count": model.size}
    if model.size == LIMIT:
        return None, event
    # Only the prefix grows trees, the last two consecutive blocks must
    # independently support the change in one-step predictive quality.
    hold = min(len(x), WINDOW) // 5
    cut = len(x) - 2 * hold
    # Estimate the change point from the fitting prefix only. A steady
    # sequence has negative expected increments. Never date a change by
    # inspecting either confirmation block.
    loss = np.minimum(surprise[:cut], 4) ** 2
    onset = int(np.argmin(np.r_[0.0, np.cumsum(loss - 1.8)]))
    if cut - onset < 32 or min(np.mean(b) for b in np.array_split(loss[onset:], 2)) < 1.8:
        return None, event
    a = slice(onset, cut)
    scale = _rms(y[a] - y[a].mean())
    screen = slice(cut, cut + hold)
    child, _, motion = _grow(x[a], y[a], (x[screen], y[screen]))
    if child is None:
        return None, event
    event["support"] = cut - onset
    trend = np.zeros((model.width + 1, model.size)) if model.trend is None else model.trend
    # When only volatility changes, copying the familiar mean is safer
    # than estimating a full new regression from a few noisy responses.
    parent = int(np.argmin((error[a] ** 2).sum(0)))
    gain = error[screen, parent] ** 2 - (y[screen] - child.means(x[screen])[:, 0]) ** 2
    shared = bool(gain.sum() <= np.sqrt(hold) * gain.std())
    if shared:
        child = _child(model, parent, _rms(error[a, parent]), trend)
        motion = []
    event.update(shared=shared, parent=parent)
    table = np.column_stack([0.92 * gate.table, np.full(len(gate.table), 0.08)])
    trial = Model(
        model.trees + child.trees,
        np.r_[model.scales, child.scales],
        Gate(gate.cuts, table, 0.97),
        np.column_stack([trend, child.trend]),
    )
    diff = _evaluate(trial, x[cut:], y[cut:], scale, ordered=True) - _evaluate(
        model, x[cut:], y[cut:], scale, ordered=True
    )
    event.update(
        action="split",
        seed="online",
        rounds=len(motion),
        gain=float(diff.sum()),
        accepted=bool(min(_gain(block) for block in np.split(diff, 2)) > 3),
    )
    if not event["accepted"]:
        return None, event
    # The two checks are complete. Refit the admitted child at its fixed
    # tree budget using all post-change labels, including the confirmation tail.
    if shared:
        scales = trial.scales.copy()
        scales[-1] = _rms(error[onset:, parent])
        return Model(trial.trees, scales, trial.gate, trial.trend), event
    refreshed, _, _ = _grow(x[onset:], y[onset:], (x[:0], y[:0]), rounds=len(motion))
    if refreshed is not None:
        trial = Model(
            model.trees + refreshed.trees, trial.scales, trial.gate, np.column_stack([trend, refreshed.trend])
        )
    return trial, event


def _replace_last(model, child, scale):
    return Model(
        model.trees[:-1] + child.trees,
        np.r_[model.scales[:-1], scale],
        model.gate,
        np.column_stack([model.trend[:, :-1], child.trend]),
    )


def mature(model, x, y):
    """Relearn the most recent state on doubling samples, without updating earlier states."""
    # Only select rows with the already deployed model. The final quarter
    # never participates in fitting the proposal or stopping the trees.
    n = len(y)
    cut, stop = n // 2, 3 * n // 4
    gate = model.gate
    err = y[:, None] - model.means(x)
    prior, posterior, _ = gate.infer(gate.probabilities(x), _log_density(err, model.scales))
    live = posterior[:stop, -1] >= 0.5
    train = np.flatnonzero(live[:cut])
    screen = cut + np.flatnonzero(live[cut:])
    if len(train) < cut * 0.75 or len(screen) < (stop - cut) * 0.75:
        return None
    child, _, motion = _grow(x[train], y[train], (x[screen], y[screen]))
    if child is None:
        return None
    trial = _replace_last(model, child, child.scales[0])
    new_error = y[:, None] - trial.means(x)
    q, _, _ = gate.infer(gate.probabilities(x), _log_density(new_error, trial.scales))
    gain = (prior * err).sum(1) ** 2 - (q * new_error).sum(1) ** 2
    if _gain(gain[stop:]) <= 0:
        return None
    active = posterior[:, -1] >= 0.5
    updated, _, _ = _grow(x[active], y[active], (x[:0], y[:0]), rounds=len(motion))
    if updated is None:
        return None
    return _replace_last(model, updated, child.scales[0])
