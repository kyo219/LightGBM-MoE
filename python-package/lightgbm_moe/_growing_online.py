"""Causal birth, retirement and local re-estimation of one regime at a time."""

from dataclasses import replace

import numpy as np
from scipy.special import ndtr, ndtri

from ._growing_chain import Gate, Model
from ._growing_scores import _gain
from ._growing_train import LIMIT, WINDOW, _evaluate, _rebuild
from ._growing_variance import estimate, grow, partitions
from ._switching import _log_density, _rms

CHECKPOINTS = (128, 256, 512, 1024)


def _grow(model, gate, keep, x, y, *, validation, rounds=None):
    """Update the child with soft membership, holding established regressions fixed."""
    q = gate.sequence(x)[0]
    incumbent = _log_density(*model.errors(x, y))[:, keep]

    def compete(error, scale):
        emission = np.column_stack([incumbent, _log_density(error, scale)])
        gamma, _ = gate.infer(q, emission, smooth=True)
        return gamma[:, -1:]

    return _rebuild(
        Gate((), np.ones((1, 1)), 0.0),
        np.ones((len(y), 1)),
        x,
        y,
        validation,
        reference=_rms(y - y.mean()),
        rounds=rounds,
        compete=compete,
    )


def _attach(model, gate, keep, child):
    trend = np.zeros((model.width + 1, model.size)) if model.trend is None else model.trend
    noise = model.noise or (None,) * model.size
    retained = tuple(noise[j] for j in keep) + (child.noise or (None,))
    response = None
    if model.response is not None:
        cols, beta = model.response
        last = child.response[1] if child.response else np.zeros_like(beta[:1])
        response = (cols, np.vstack([beta[keep], last]))
    return Model(
        tuple(model.trees[j] for j in keep) + child.trees,
        np.r_[model.scales[keep], child.scales],
        gate,
        np.column_stack([trend[:, keep], child.trend]),
        retained if any(retained) else (),
        None if model.innovation is None else np.vstack([model.innovation[keep], [0, 1]]),
        response,
        bounds=(*(model.bounds[j] for j in keep), None) if model.bounds else (),
    )


def _surprise(model, x, error, sigma):
    """Transform forecast CDF values to squared normal scores. A diffuse expert cannot veto a change by itself."""
    gate = model.gate
    prior, _, _ = gate.infer(gate.sequence(x)[0], _log_density(error, sigma))
    pit = (prior * ndtr(error / sigma)).sum(1)
    return ndtri(np.clip(pit, ndtr(-4), ndtr(4))) ** 2


def _admit(gate, keep, support):
    """Preserve directed odds among incumbents. Allow one exit per observed run."""
    table = gate.table[:, keep]
    table = table / table.sum(1, keepdims=True)
    table = np.column_stack([0.92 * table, np.full(len(table), 0.08)])
    stay = support / (1 + support)
    scores = None if gate.scores is None else gate.scores.admit(keep, 0.08)
    timer = gate.duration
    if timer is not None:
        pos = np.flatnonzero(keep == timer.component)
        timer = replace(timer, component=int(pos[0])) if len(pos) else None
    if gate.matrix is None:
        return Gate(gate.cuts, table, stay, duration=timer, scores=scores)
    transition = gate.matrix[np.ix_(keep, keep)]
    transition /= transition.sum(1, keepdims=True)
    matrix = np.tile((1 - stay) * table, (len(keep) + 1, 1))
    matrix[:-1, :-1] += stay * transition
    matrix[-1, -1] += stay
    return Gate((), table, stay, matrix, timer)


def _change(loss):
    """Date a sustained expansion or contraction on the fitting prefix alone."""
    # Log likelihood ratios for a doubled or halved normal scale on the
    # probability integral transform. Ignore a lone extreme observation.
    shifts = (0.375 * loss - np.log(2), np.log(2) - 1.5 * loss)
    best, start = 0.0, None
    for ratio in shifts:
        i = int(np.argmin(np.r_[0.0, ratio.cumsum()]))
        if len(loss) - i >= 32 and min(b.sum() for b in np.array_split(ratio[i:], 2)) > 0:
            evidence = ratio[i:].sum()
            if evidence > best:
                best, start = evidence, i
    return start


def revise(model, x, y, usage):
    """Propose a new regime. At capacity it must justify retiring a little-used state."""
    event = {"action": "review", "accepted": False, "count": model.size}
    hold = min(len(x), WINDOW) // 5
    cut = len(x) - 2 * hold
    loss = _surprise(model, x[:cut], *model.errors(x[:cut], y[:cut]))
    onset = _change(loss)
    if onset is None:
        return None, event

    # Shared children inherit the parent's unconditional mean and start
    # with no residual lag. Compare those raw errors on the screen.
    error = y[:, None] - model.means(x)
    a, screen = slice(onset, cut), slice(cut, cut + hold)
    scale = _rms(y[a] - y[a].mean())
    keep = np.arange(model.size)
    if model.size == LIMIT:
        retired = int(np.argmin(usage))
        keep = np.delete(keep, retired)
        event.update(retired=retired, usage=usage.tolist())
    gate = _admit(model.gate, keep, cut - onset)
    child, _, motion = _grow(model, gate, keep, x[a], y[a], validation=(x[screen], y[screen]))
    if child is None:
        return None, event
    event["support"] = cut - onset
    parent = int(np.argmin((error[a] ** 2).sum(0)))
    gain = error[screen, parent] ** 2 - (y[screen] - child.means(x[screen])[:, 0]) ** 2
    shared = bool(gain.sum() <= np.sqrt(hold) * gain.std())
    if shared:
        trend = np.zeros((model.width + 1, 1)) if model.trend is None else model.trend[:, [parent]]
        child = replace(child, trees=(model.trees[parent],), scales=np.array([_rms(error[a, parent])]), trend=trend)
        if model.response is not None:
            cols, beta = model.response
            child = replace(child, response=(cols, beta[[parent]]))
        motion = []
    event.update(shared=shared, parent=parent)
    trial = _attach(model, gate, keep, child)
    diff = _evaluate(trial, x[cut:], y[cut:], scale, ordered=True) - _evaluate(
        model, x[cut:], y[cut:], scale, ordered=True
    )
    event.update(
        action="replace" if model.size == LIMIT else "split",
        seed="online",
        rounds=len(motion),
        movement=motion,
        gain=float(diff.sum()),
        accepted=bool(min(_gain(block) for block in np.split(diff, 2)) > 3),
    )
    if not event["accepted"]:
        return None, event
    if shared:
        child = replace(child, scales=np.array([_rms(error[onset:, parent])]))
    else:
        refreshed, _, _ = _grow(model, gate, keep, x[onset:], y[onset:], validation=(x[:0], y[:0]), rounds=len(motion))
        if refreshed is not None:
            child = replace(refreshed, scales=child.scales)
    return _attach(model, gate, keep, child), event


def mature(model, x, y):
    """Relearn the newest state on doubling samples without revising older ones."""
    n = len(y)
    cut, stop = n // 2, 3 * n // 4
    gate = model.gate
    err, sigma = model.errors(x, y)
    prior, posterior, before = gate.infer(gate.sequence(x)[0], _log_density(err, sigma))
    if min(posterior[:cut, -1].mean(), posterior[cut:stop, -1].mean()) < 0.75:
        return None
    keep = np.arange(model.size - 1)
    child, _, motion = _grow(model, gate, keep, x[:cut], y[:cut], validation=(x[cut:stop], y[cut:stop]))
    if child is None:
        return None
    # An initially short-lived regime may now support its own variance
    # partition. Use only its posterior mass and preserve all other leaves.
    trial = _attach(model, gate, keep, child)
    gamma = trial.posterior(x[:cut], y[:cut])[:, -1:]
    residual = y[:stop, None] - child.means(x[:stop])
    floor = 0.015 * _rms(y[:cut] - y[:cut].mean())
    leaves = grow(x[:cut], residual[:cut], gamma, floor)
    if leaves:
        anchor = estimate(residual[:cut], gamma, floor, leaves)
        val = partitions(x[cut:stop], anchor[1])
        held = trial.posterior(x[cut:stop], y[cut:stop])[:, -1:]
        scales, noise = estimate(residual[cut:], held, floor, val, prior=anchor)
        child = replace(child, scales=scales, noise=noise)
        trial = _attach(model, gate, keep, child)
    new_error, sigma = trial.errors(x, y)
    q, _, after = gate.infer(gate.sequence(x)[0], _log_density(new_error, sigma))
    gain = (prior * err).sum(1) ** 2 - (q * new_error).sum(1) ** 2
    if _gain(gain[stop:]) <= 0 and (not leaves or _gain((after - before)[stop:]) <= 0 or _gain(-gain[stop:]) > 0):
        return None
    updated, _, _ = _grow(model, gate, keep, x, y, validation=(x[:0], y[:0]), rounds=len(motion))
    if updated is None:
        return None
    return _attach(model, gate, keep, replace(updated, scales=child.scales, noise=child.noise))
