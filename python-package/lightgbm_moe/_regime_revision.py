"""Revise, split, merge or replace existing online emissions on new evidence."""

from dataclasses import replace
from typing import NamedTuple

import numpy as np

from ._regime_birth import (
    _BLOCK,
    _MAX,
    _WINDOW,
    _contrasting_spans,
    _emissions,
    _fit,
    _iterate,
    _Law,
    _upgrade,
    _Window,
)
from ._regime_filter import forward, smooth
from ._switching import _log_density


class _Candidate(NamedTuple):
    action: str
    retained: tuple | None
    roster: tuple
    transition: np.ndarray
    posterior: np.ndarray
    score: np.ndarray


def _confirmed(gain):
    return gain.sum() > 4 * np.log(_BLOCK) and min(gain.reshape(2, -1).sum(1)) > 0


def _edits(laws, transition, train, seen):
    """Propose local edits, freezing every state outside the selected slots."""
    x, window = _Window.unpack(train)
    y, m, logp = window[:3]
    means, emission = _emissions(laws, x, y, m, logp)
    prior, post, _ = forward(np.full(len(transition), 1 / len(transition)), transition, emission)
    gamma, _ = smooth(prior, post, transition)
    weights = gamma[:, 1:] * np.column_stack([law.active(x) for law in laws])
    mass = weights.sum(0)
    order = np.argsort(mass, kind="stable")
    top = order[-1]
    reg = _Law(seen, 1.0, beta=np.zeros(x.shape[1] + 1))

    def keep(*slots):
        return tuple(law for i, law in enumerate(laws) if i not in slots)

    # Pool the responsibilities only for a joint refit. For a split start
    # the children on time spans with different conditional means.
    least = order[0]
    if len(laws) == _MAX and mass[least] < 8:
        least = np.flatnonzero(mass < 8)[0]
    if len(order) > 1 and mass[order[-2]] >= 12:
        other = order[-2]
        distance = np.mean((means[:, top + 1] - means[:, other + 1]) ** 2)
        if distance < laws[top].scale ** 2 + laws[other].scale ** 2:
            yield "merge", keep(top, other), ((reg, weights[:, top] + weights[:, other]),)
    if mass[top] >= 32 and laws[top].kind != "scale":
        yield "refit", keep(top), ((reg, weights[:, top]),)
    # A diffuse noise state may hide an unlearned relation. Try retiring
    # it before evicting a useful mean that can still return.
    diffuse = next((i for i in order if laws[i].kind == "scale" and laws[i].gate is None), least)
    for slot in dict.fromkeys([diffuse, least]):
        yield "replace", keep(slot), ((reg, np.ones(len(y))),)
    if mass[top] >= 16:
        retained = keep(top, least) if len(laws) == _MAX else keep(top)
        first, second = _contrasting_spans(x, y, m)
        yield "split", retained, ((reg, first), (reg, second))


def _rescale(laws, transition, rows, seen):
    """Change only the dominant state's noise. Keep its mean and transition dynamics."""
    x, window = _Window.unpack(rows)
    y, m, lp, _, issued, old = window
    means, emission = _emissions(laws, x, y, m, lp)
    start = np.full(len(transition), 1 / len(transition))
    train = slice(None, -_BLOCK)
    check = slice(-_BLOCK, None)
    prior, post, _ = forward(start, transition, emission[train])
    gamma, _ = smooth(prior, post, transition)
    mass = gamma[:, 1:].sum(0)
    index = int(mass.argmax())
    law = laws[index]
    if law.kind == "scale" or mass[index] < len(gamma) / 2:
        return None
    err = y - means[:, index + 1]
    # The old narrow scale downweights the very rows that reveal a
    # variance shift. Refresh the assignments while holding the mean fixed.
    for _ in range(8):
        scale = float(np.sqrt(np.average(err[train] ** 2, weights=gamma[:, index + 1])))
        if scale < 1.5 * law.scale:
            return None
        emission[:, index + 1] = _log_density(err, np.array([scale]))[:, 0]
        prior, post, _ = forward(start, transition, emission[train])
        gamma, _ = smooth(prior, post, transition)
    prior, post, score = forward(start, transition, emission)
    gain = np.clip(score[check] - old[check], -4, 4)
    loss = (y[check] - (prior[check] * means[check]).sum(1)) ** 2
    if not _confirmed(gain) or loss.sum() > np.sum((y[check] - issued[check]) ** 2):
        return None
    # Move the revised version to the end in both axes and in the posterior.
    order = [i for i in range(len(start)) if i != index + 1] + [index + 1]
    roster = (*laws[:index], *laws[index + 1 :], replace(law, created_at=seen, scale=scale))
    return _Candidate("refit", None, roster, transition[np.ix_(order, order)], post[-1, order], score[check])


def _essential(emission, trans, score, added, *, fixed, post, old_residuals):
    """Remove each proposed emission and replay before accepting a larger model."""
    for j, law in enumerate(added, len(trans) - len(added)):
        # Each updated law must earn its own support against even the
        # strongest single old emission on the rows it explains.
        w = post[-_BLOCK:, j]
        gain = np.clip(emission[-_BLOCK:, j, None] - fixed[-_BLOCK:], -4, 4)
        if min(w @ gain) < 2 * np.log(_BLOCK):
            return False
        if old_residuals is not None:
            # At the proposed variance, the new mean must still improve on
            # retaining the old function. Do not count scale gains twice.
            same_scale = _log_density(old_residuals, np.array([law.scale]))[:, 0]
            if w @ np.clip(emission[-_BLOCK:, j] - same_scale, -4, 4) < 2 * np.log(_BLOCK):
                return False
        keep = np.arange(len(trans)) != j
        reduced = trans[np.ix_(keep, keep)]
        reduced /= reduced.sum(axis=1, keepdims=True)
        _, _, without = forward(np.full(len(reduced), 1 / len(reduced)), reduced, emission[:, keep])
        if np.clip((score - without)[-_BLOCK:], -4, 4).sum() < 2 * np.log(_BLOCK):
            return False
    return True


def _score(laws, action, retained, proposal, rows, *, fixed, recalibrated, best, old_residuals):
    x, window = _Window.unpack(rows)
    y, m, lp, _, issued, old = window
    roster, trans = proposal
    means, emission = _emissions(roster, x, y, m, lp)
    prior, post, score = forward(np.full(len(trans), 1 / len(trans)), trans, emission)
    check = slice(-_BLOCK, None)
    if action == "refit":
        # Large changes in shape have to compete as replacements instead.
        source = next(law for law in laws if law not in retained)
        before = source.mean(x, m)[check]
        if np.mean((means[check, -1] - before) ** 2) > np.var(before):
            return best
    density = score[check]
    if not _confirmed(np.clip(density - old[check], -4, 4)):
        return best
    original = (y[check] - issued[check]) ** 2
    saving = original - (y[check] - (means[check] * prior[check]).sum(1)) ** 2
    if saving.sum() - saving.max() <= 0.25 * original.sum() or min(saving.reshape(2, -1).sum(1)) <= 0:
        return best
    if best is not None:
        # Within the same edit compare linear and tree variants directly.
        # A different set of retired states must buy a distinct gain.
        margin = 0 if best.action == action and best.retained == retained else 2 * np.log(_BLOCK)
        if np.clip(density - best.score, -4, 4).sum() <= margin:
            return best
    if np.clip(density - recalibrated[check], -4, 4).sum() <= 3 * np.log(_BLOCK) or not _essential(
        emission, trans, score, roster[len(retained) :], fixed=fixed, post=post, old_residuals=old_residuals
    ):
        return best
    return _Candidate(action, retained, roster, trans, post[-1].copy(), density)


def revise(laws, transition, rows, seen):
    """Fit on the first two blocks and compare issued forecasts on the third."""
    # With spare slots, give ordinary growth two full windows to succeed.
    if len(laws) < _MAX and (seen - laws[-1].created_at < 2 * _WINDOW or all(law.kind == "scale" for law in laws)):
        return None
    x, window = _Window.unpack(rows)
    y, m, lp, std, issued, _ = window
    noise = np.minimum(((y - issued) / std) ** 2, 16)
    if min(noise[:-_BLOCK].mean(), noise[-_BLOCK:].mean()) < 2:
        return None
    train = rows[:-_BLOCK]
    # Also challenge a transition-only refit of the old roster.
    _, baseline = _iterate(laws, [], train)
    _, fixed = _emissions(laws, x, y, m, lp)
    _, _, recalibrated = forward(np.full(len(baseline), 1 / len(baseline)), baseline, fixed)
    best = _rescale(laws, transition, rows, seen) if len(laws) == _MAX else None
    old_residuals = None
    if best is not None:
        old_residuals = y[-_BLOCK:] - best.roster[-1].mean(x[-_BLOCK:], m[-_BLOCK:])
    for action, retained, seeds in _edits(laws, transition, train, seen):
        proposal = _fit(retained, seeds, train)
        if proposal is not None:
            for candidate in (proposal, _upgrade(retained, proposal, train)):
                if candidate is not None:
                    best = _score(
                        laws,
                        action,
                        retained,
                        candidate,
                        rows,
                        fixed=fixed,
                        recalibrated=recalibrated,
                        best=best,
                        old_residuals=old_residuals,
                    )
    if best is None:
        return None
    action, retained, roster, trans, previous, _ = best
    if retained is not None:
        final = _iterate(retained, list(roster[len(retained) :]), rows)
        if final is not None:
            roster, trans = final
            _, emission = _emissions(roster, x, y, m, lp)
            _, post, _ = forward(np.full(len(trans), 1 / len(trans)), trans, emission)
            previous = post[-1].copy()
    return action, roster, trans, previous
