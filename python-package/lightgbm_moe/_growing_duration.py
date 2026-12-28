"""Propose one transition whose arrival time is predictable from observed run length."""

from dataclasses import dataclass, replace

import numpy as np

from ._growing_memory import has_history, lag_column, original
from ._growing_scores import _gain
from ._switching import _log_density


@dataclass(frozen=True)
class Duration:
    """Probability of entering one expert by observed run length. Index zero is the fallback."""

    column: int
    component: int
    bounds: tuple
    rates: tuple

    def __post_init__(self):
        if (
            type(self.column) is not int
            or type(self.component) is not int
            or len(self.bounds) != 2
            or not np.isfinite(self.bounds).all()
            or self.bounds[0] >= self.bounds[1]
            or len(self.rates) < 2
            or not np.isfinite(self.rates).all()
            or min(self.rates) <= 0
            or max(self.rates) >= 1
        ):
            raise ValueError("Invalid duration gate")

    def apply(self, x, q, elapsed):
        # The initial run is left-censored. It has no known age until we
        # observe a boundary. Count only supplied observations, never future y.
        if not len(x):
            return q, elapsed
        lo, hi = self.bounds
        level = x[:, self.column]
        inside = (level > lo) & (level <= hi)
        tick = np.arange(1, len(level) + 1)
        last = np.maximum.accumulate(np.where(inside, -1, tick))
        age = np.where(last < 0, np.where(elapsed < 0, -1, elapsed + tick), tick - last)
        rates = np.asarray(self.rates)
        p = rates[np.where((age > 0) & (age < len(rates)), age, 0)]
        return reroute(q, self.component, p), min(int(age[-1]), len(rates))


def reroute(q, k, mass):
    """Allocate mass to state k and preserve the odds between all other states."""
    out = q.copy()
    out[..., k] = 0
    out *= ((1 - mass) / out.sum(axis=-1))[..., None]
    out[..., k] = mass
    return out


def _modes(y):
    # Quantize the response to find repeated dwell intervals. The bins
    # are proposals only. Their boundaries use the training portion only.
    centers = np.linspace(y.min(), y.max(), 3)
    for _ in range(32):
        cut = (centers[1:] + centers[:-1]) / 2
        group = np.searchsorted(cut, y)
        counts = np.bincount(group, minlength=3)
        if counts.min() < 20:
            return None
        updated = np.bincount(group, weights=y) / counts
        if np.allclose(updated, centers, rtol=1.0e-8, atol=1.0e-12):
            break
        centers = updated
    if np.mean((y - centers[group]) ** 2) > 0.05 * np.var(y):
        return None
    return cut, group


def _proposal(x, y, col):
    modes = _modes(y)
    if modes is None:
        return None
    cuts, groups = modes
    prev = np.searchsorted(cuts, x[:, col])
    rows = np.arange(len(prev))
    change = np.r_[False, (prev[1:] != prev[:-1]) & (x[1:, col] == y[:-1])]
    last = np.maximum.accumulate(np.where(change, rows, -1))
    age = np.where(last >= 0, 1 + rows - last, 0)
    best = None
    for s in range(3):
        here = (prev == s) & (age > 0)
        count = np.bincount(age[here])
        for dest in range(3):
            event = here & (groups == dest)
            if s == dest or event.sum() < 8:
                continue
            hits = np.bincount(age[event], minlength=len(count))
            # Only time repeated arrivals. Avoid memorising singletons.
            support = hits >= 2
            total = hits[support].sum()
            if total < 8:
                continue
            lift = hits[support] @ np.log((hits[support] / (count[support] + 1)) / (event.sum() / here.sum()))
            score = lift - support.sum() * np.log(len(y))
            if score <= 0 or (best is not None and score <= best[0]):
                continue
            hazard = hits / (count + 1)
            hazard[~support] = 0
            edges = np.r_[np.finfo(float).min, cuts, np.finfo(float).max]
            best = score, tuple(edges[s : s + 2]), hazard[: np.flatnonzero(support)[-1] + 1], event, age * here
    return best


def attach(model, spec):
    if spec is None:
        return model
    duration, mean, scale = spec
    g = model.gate
    table = np.column_stack([g.table * (1 - 1e-12), np.full(len(g.table), 1e-12)])
    matrix = None
    if g.matrix is not None:
        matrix = np.vstack([np.column_stack([g.matrix * (1 - 1e-12), np.full(model.size, 1e-12)]), table[0]])
    gate = replace(g, table=table, matrix=matrix, duration=duration)
    trend = np.zeros((model.width + 1, model.size + 1))
    if model.trend is not None:
        trend[:, :-1] = model.trend
    trend[0, -1] = mean
    return replace(
        model,
        trees=model.trees + (None,),
        scales=np.r_[model.scales, scale],
        gate=gate,
        trend=trend,
        noise=model.noise + (None,) if model.noise else (),
    )


def duration_split(model, x, y, validation, calibration, *, history, limit):
    if (
        model.size >= limit
        or model.innovation is not None
        or model.response is not None
        or not has_history(x)
        or min(len(validation[1]), len(calibration[1])) < 40
    ):
        return None
    col = lag_column(x[:, : original(x.shape[1])], y, 1)
    if col is None or not np.array_equal(x[1:, col], y[:-1]):
        return None
    proposal = _proposal(x, y, col)
    if proposal is None:
        return None
    _, bounds, rates, event, age = proposal
    sigma_floor = 0.015 * y.std()
    mean = y[event].mean()
    sigma = max(sigma_floor, y[event].std())
    idx = np.where(age < len(rates), age, 0)
    counts = np.bincount(idx, minlength=len(rates))
    support = rates > 0

    def make():
        timer = Duration(col, model.size, bounds, tuple(np.maximum(rates, 1.0e-12)))
        return timer, float(mean), float(sigma)

    # Freeze the incumbent emissions. Update only the arrival probabilities
    # and the new Gaussian leaf using the smoothed posterior of the new state.
    movement = []
    previous = event.astype(float)
    for _ in range(4):
        trial = attach(model, make())
        weights = trial.posterior(x, y)[:, -1]
        if weights.sum() < 4:
            return None
        movement.append(float(np.mean(abs(weights - previous))))
        previous = weights
        mean = np.average(y, weights=weights)
        sigma = max(sigma_floor, np.sqrt(np.average((y - mean) ** 2, weights=weights)))
        rates[support] = np.bincount(idx, weights=weights, minlength=len(rates))[support] / (counts[support] + 1)
    trial = attach(model, make())
    reassigned = float(np.mean((trial.posterior(x, y).argmax(1) == model.size) != event))

    def losses(m, z, t):
        err, sc = m.errors(z, t)
        p, _, lp = m.gate.infer(m.gate.sequence(z)[0], _log_density(err, sc))
        return (p * err).sum(1) ** 2, lp

    differences = []
    active = True
    for z, t in (validation, calibration):
        # Without a supported age, roundoff at the fallback mass is not evidence.
        active &= bool((trial.gate.sequence(z)[0][:, -1] > 1e-12).any())
        old, before = losses(model, z, t)
        new, after = losses(trial, z, t)
        differences.append((old - new, after - before))
    err, density = (np.concatenate(parts) for parts in zip(*differences, strict=True))
    gain, reduction = _gain(density), _gain(err)
    accepted = bool(active and gain > 0 and reduction > 0 and all(d.sum() > 0 for pair in differences for d in pair))
    history.append(
        {
            "action": "split",
            "seed": "duration",
            "rounds": 0,
            "duration_movement": movement,
            "reassigned": reassigned,
            "accepted": accepted,
            "gain": gain,
            "reduction": reduction,
        }
    )
    return make() if accepted else None
