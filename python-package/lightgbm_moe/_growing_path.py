"""Grow a mixture along a path of increasing complexity, for rows without temporal dependence.

Flexible experts can explain almost any assignment of rows, so EM started from
fully grown trees keeps whatever assignment it is given. Here responsibilities
are settled while experts are still affine, and only then are trees added.

1. Shared main effects. Single-feature trees cannot encode an interaction, so
   they remove common structure without absorbing a population contrast.
2. Affine experts with a boosted gate. Split, run EM, keep a split if it helps.
3. Trees. A shared tree, one tree per expert, one per log variance and one per
   gate score are proposed in every round, followed by an E-step.

The three labelled blocks serve as folds. Copy b never trains on block b and is
the only one to predict it, so no row's own residual shrinks before its
responsibility is computed. Held-out likelihood accepts or rejects every tree.
Whether to have several experts at all is decided first, on rows kept out of
both candidates, because those hundreds of decisions reuse the same folds.
The accepted steps are recorded and replayed once on all rows to give one model.
"""

from dataclasses import dataclass, replace

import numpy as np

from ._growing_chain import Gate, Model
from ._growing_scores import _gain
from .basic import Booster, Dataset
from .engine import train

LIMIT = 5
STARTS = 3
# As many trees as the early stopping of the ordinary root waits for.
PATIENCE = 35
# Parts of the rows that take turns to judge whether experts are needed.
RESERVES = 5
LOOKAHEAD = ("shared", "mean")
_COMMON = {"verbosity": -1, "num_threads": 1, "force_col_wise": True}


def _text(booster):
    return booster.model_to_string(num_iteration=-1)


def merge(boosters):
    """Concatenate additive ensembles into one ordinary booster."""
    boosters = [b for b in boosters if b is not None and b.num_trees()]
    if not boosters:
        return None
    trees, frame = [], None
    for booster in boosters:
        head, rest = _text(booster).split("\nTree=0\n", 1)
        body, tail = rest.split("end of trees", 1)
        frame = frame or (head, tail)
        blocks = ("Tree=0\n" + body).split("Tree=")[1:]
        trees += [block.split("\n", 1)[1] for block in blocks]
    trees = [f"Tree={i}\n{tree}" for i, tree in enumerate(trees)]
    sizes = "tree_sizes=" + " ".join(str(len(tree.encode())) for tree in trees)
    head = "\n".join(sizes if line.startswith("tree_sizes=") else line for line in frame[0].split("\n"))
    return Booster(model_str=head + "\n" + "".join(trees) + "end of trees" + frame[1])


def _raw(booster, x):
    return np.zeros(len(x)) if booster is None else booster.predict(x, num_threads=1)


@dataclass(frozen=True)
class LogVariance:
    """An expert's conditional noise, with an additive model for log(sigma**2)."""

    base: float
    tree: Booster | None
    floor: float

    @property
    def rules(self):
        return () if self.tree is None else range(self.tree.num_trees())

    def values(self, x):
        return np.exp(np.maximum(self.base + _raw(self.tree, x), self.floor) / 2)

    def record(self):
        return {"base": self.base, "floor": self.floor, "tree": None if self.tree is None else _text(self.tree)}

    @classmethod
    def restore(cls, data, width):
        tree = None if data["tree"] is None else Booster(model_str=data["tree"])
        base, floor = float(data["base"]), float(data["floor"])
        if not np.isfinite([base, floor]).all() or (tree is not None and tree.num_feature() != width):
            raise ValueError("Invalid log variance")
        return cls(base, tree, floor)


@dataclass(frozen=True)
class Scores:
    """Boosted gate scores. mixing maps learned states to the active ones after online revisions."""

    base: np.ndarray
    trees: tuple
    mixing: np.ndarray

    def probabilities(self, x):
        logits = self.base + np.column_stack([_raw(b, x) for b in self.trees])
        p = np.maximum(softmax(logits), np.finfo(float).tiny) @ self.mixing
        return p / p.sum(1, keepdims=True)

    def admit(self, keep, share):
        """Keep the odds among incumbents and reserve a fixed share for a new state."""
        kept = self.mixing[:, keep]
        return replace(self, mixing=np.column_stack([kept, kept.sum(1) * share / (1 - share)]))

    def record(self):
        return {
            "base": self.base.tolist(),
            "mixing": self.mixing.tolist(),
            "trees": [None if b is None else _text(b) for b in self.trees],
        }

    @classmethod
    def restore(cls, data, width, size):
        base, mixing = (np.asarray(data[k], dtype=float) for k in ("base", "mixing"))
        trees = tuple(None if s is None else Booster(model_str=s) for s in data["trees"])
        if (
            base.shape != (len(trees),)
            or mixing.shape != (len(trees), size)
            or not np.isfinite(base).all()
            or not np.isfinite(mixing).all()
            or (mixing < 0).any()
            or any(b.num_feature() != width for b in trees if b is not None)
        ):
            raise ValueError("Invalid gate scores")
        return cls(base, trees, mixing)


def logsumexp(a, *, b=None):
    """Over the last axis, for a matrix with a finite maximum in every row."""
    top = a.max(axis=1, keepdims=True)
    e = np.exp(a - top)
    return np.log((e if b is None else b * e).sum(axis=1)) + top[:, 0]


def softmax(a):
    e = np.exp(a - a.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


class _Additive:
    """Boost on caller-supplied gradients. The caller owns predictions and may take back the latest trees.

    With every, a dataset of the rows of x binned like the training rows, LightGBM keeps the
    scores of all rows up to date itself. That is several times faster than predicting from raw inputs.
    """

    def __init__(self, data, x, params, every=None):
        self.data, self.x, self.params, self.every = data, x, params, every
        self.booster = None
        data.construct()
        # LightGBM refuses to grow a tree when every column is constant or too rare to split.
        self.usable = any(data.feature_num_bin(j) > 1 for j in range(x.shape[1]))

    def step(self, gradient, hessian):
        def objective(*_):
            return gradient, hessian

        if not self.usable:
            return None
        start = 0
        if self.booster is None:
            params = dict(self.params, objective=objective)
            self.booster = train(params, self.data, num_boost_round=1, keep_training_booster=True)
            if "\nnum_leaves=1\n" in _text(self.booster):
                # LightGBM keeps a first tree without splits and cannot roll it back.
                self.booster = None
                return None
            if self.every is not None:
                self.booster.add_valid(self.every, "every")
                return self._scores()
        else:
            start = self.booster.current_iteration()
            before = None if self.every is None else self._scores()
            self.booster.update(fobj=objective)
            if self.every is not None and self.booster.current_iteration() > start:
                return self._scores() - before
        if self.booster.current_iteration() == start:
            return None
        return self.booster.predict(self.x, start_iteration=start, num_iteration=1, num_threads=1)

    def _scores(self):
        return self.booster._Booster__inner_predict(data_idx=1).copy()

    @property
    def length(self):
        return 0 if self.booster is None else self.booster.current_iteration()

    def shorten(self, length):
        while self.length > length:
            before = self.length
            self.booster.rollback_one_iter()
            if self.length == before:
                # A first tree without splits predicts zero and cannot be rolled back.
                break


def _parameters(n, width, root):
    small = dict(_COMMON, min_data_in_leaf=min(20, max(4, n // 100)), lambda_l2=1.0)
    return {
        "effect": dict(small, num_leaves=8, learning_rate=0.15, interaction_constraints=[[j] for j in range(width)]),
        "shared": root,
        "mean": dict(small, num_leaves=8, learning_rate=0.1),
        "noise": dict(small, num_leaves=4, learning_rate=0.1, min_sum_hessian_in_leaf=5.0),
        "gate": dict(small, num_leaves=4, learning_rate=0.3, min_sum_hessian_in_leaf=1.0),
    }


class _State:
    """Means, log variances and gate scores of every copy, on every row.

    Arrays have shape (copies, rows, experts). fits[c] lists the rows copy c may
    train on. Copy block[i] issues the held-out prediction for row i.
    """

    def __init__(self, x, y, block, *, gamma, params, fits):
        self.x, self.y, self.block, self.gamma, self.params, self.fits = x, y, block, gamma, params, fits
        self.rows = np.arange(len(y))
        self.size = gamma.shape[1]
        shape = (len(fits), len(y), self.size)
        width = x.shape[1] if x.shape[1] <= len(y) // 8 else 0
        self.center, self.scale = x.mean(0), x.std(0)
        self.scale[self.scale < 1e-10] = 1
        # No copy extends a slope beyond the inputs it was fitted to.
        self.bounds = [np.array([x[rows].min(0), x[rows].max(0)]) for rows in fits]
        self.inputs = [np.clip(x, *limits) for limits in self.bounds]
        self.z = [((z - self.center) / self.scale)[:, :width] for z in self.inputs]
        total = np.log(max(y.var(), 1e-300))
        # Neither a near-perfect fit nor the rounding of the target identifies a smaller noise level.
        gap = np.median(np.diff(np.unique(y))) if np.ptp(y) else 0.0
        self.floor = np.log(max(0.015**2 * np.exp(total), gap**2 / 12))
        self.mean, self.line = np.zeros(shape), np.zeros(shape)
        self.level = np.full(self.size, total)
        self.noise = np.full(shape, total)
        self.base = np.log(gamma.mean(0))
        self.score = np.broadcast_to(self.base, shape).copy()
        self.coef = np.zeros((x.shape[1] + 1, self.size))
        self.alive = list(range(self.size))
        self.functions = [{} for _ in fits]
        self.data = [{} for _ in fits]
        self.tape = []

    def _function(self, c, kind, k):
        if (kind, k) not in self.functions[c]:
            params = self.params[kind]
            key = bool(params.get("linear_tree"))
            if key not in self.data[c]:
                rows = self.fits[c]
                options = dict(params, feature_pre_filter=False)
                data = Dataset(self.x[rows], label=self.y[rows], params=options)
                # Bins end where the training rows do, which clips the inputs. Linear leaves need the raw ones.
                every = None if key else Dataset(self.x, label=self.y, reference=data, params=options)
                self.data[c][key] = data, every
            data, every = self.data[c][key]
            self.functions[c][kind, k] = _Additive(data, self.inputs[c], params, every)
        return self.functions[c][kind, k]

    def held(self, values):
        return values[self.block, self.rows]

    def joint(self):
        noise = self.held(self.noise)
        error = self.y[:, None] - self.held(self.mean)
        score = self.held(self.score)
        density = -0.5 * (np.log(2 * np.pi) + noise + error**2 * np.exp(-noise))
        return density + score - logsumexp(score)[:, None]

    def likelihood(self):
        return logsumexp(self.joint())

    def squares(self):
        """Held-out squared errors of the issued mean."""
        prior = softmax(self.held(self.score))
        return ((prior * self.held(self.mean)).sum(1) - self.y) ** 2

    def expect(self):
        previous = self.gamma
        self.gamma = softmax(self.joint())
        return float(np.abs(self.gamma - previous).sum() / (2 * len(self.y)))

    def _precision(self, c, k=slice(None)):
        """Weights of the training rows of one copy, for all experts or for one."""
        rows = self.fits[c]
        gamma = self.gamma[rows, k]
        weight = gamma * np.exp(-self.noise[c, rows, k])
        # Rescale to keep each expert's mass in units of rows, as regularization expects.
        return weight * (gamma.sum(0) / np.maximum(weight.sum(0), 1e-300)), weight

    def fit_lines(self, *, slopes=True):
        """Replace every affine leaf by its weighted ridge solution given all trees so far."""
        self.tape.append(("lines", self.gamma, slopes))
        for c in range(len(self.fits)):
            rows, weight = self.fits[c], self._precision(c)[0]
            self.mean[c] -= self.line[c]
            z = self.z[c][:, : self.z[c].shape[1] if slopes else 0]
            every, z = z, z[rows]
            across = z.T.copy()
            for k in self.alive:
                w = weight[:, k]
                target = self.y[rows] - self.mean[c, rows, k]
                total = max(w.sum(), 1e-300)
                origin, middle = w @ z / total, w @ target / total
                rhs = across * w
                gram = rhs @ z - total * np.outer(origin, origin)
                gram.flat[:: len(gram) + 1] += 1.0
                slope = np.linalg.solve(gram, rhs @ (target - middle)) if len(gram) else np.empty(0)
                start = middle - origin @ slope
                self.line[c, :, k] = start + every @ slope
                # Only the last copy is read back, after a replay on all rows.
                raw = np.zeros(self.x.shape[1])
                raw[: len(slope)] = slope / self.scale[: len(slope)]
                self.coef[:, k] = np.r_[start - self.center @ raw, raw]
            self.mean[c] += self.line[c]

    def recalibrate(self, shift=None):
        """Match each expert's noise level to its held-out errors. Replay passes the recorded shift."""
        if shift is None:
            error = self.y[:, None] - self.held(self.mean)
            ratio = (self.gamma * error**2 * np.exp(-self.held(self.noise))).sum(0)
            shift = np.log((ratio + 2) / (self.gamma.sum(0) + 2))
        self.tape.append(("level", None, shift))
        self.level = self.level + shift
        self.noise = np.maximum(self.noise + shift, self.floor)

    def boost(self, kind, k=0):
        """Add one tree of the given kind to every copy."""
        self.tape.append((kind, self.gamma, k))
        change = np.zeros(self.mean.shape[:2])
        grown = False
        for c in range(len(self.fits)):
            rows = self.fits[c]
            if kind in ("effect", "shared"):
                raw = self._precision(c)[1]
                scale = len(rows) / raw.sum()
                error = self.y[rows, None] - self.mean[c, rows]
                gradient, hessian = -scale * (raw * error).sum(1), scale * raw.sum(1)
            elif kind == "mean":
                hessian = self._precision(c, k)[0]
                gradient = -hessian * (self.y[rows] - self.mean[c, rows, k])
            elif kind == "noise":
                hessian = 0.5 * self.gamma[rows, k]
                ratio = (self.y[rows] - self.mean[c, rows, k]) ** 2 * np.exp(-self.noise[c, rows, k])
                # One shock must not dictate a leaf.
                gradient = hessian * (1 - np.minimum(ratio, 25))
            else:
                p = softmax(self.score[c, rows])[:, k]
                gradient, hessian = p - self.gamma[rows, k], p * (1 - p) + 1e-6
            step = self._function(c, kind, k).step(gradient, hessian)
            if step is not None:
                change[c], grown = step, True
        if kind in ("effect", "shared"):
            self.mean = self.mean + change[:, :, None]
            return grown
        name = {"mean": "mean", "noise": "noise", "gate": "score"}[kind]
        values = getattr(self, name).copy()
        values[:, :, k] += change
        if kind == "noise":
            values = np.maximum(values, self.floor)
        setattr(self, name, values)
        return grown

    def attempt(self, kind, k, before):
        """Add trees until held-out likelihood improves. Take all of them back if it does not.

        A repeated proposal for the same residuals is the same tree, so patience means looking
        past a tree that does not pay off on its own rather than proposing it again.
        """
        saved = self.mean, self.noise, self.score
        lengths = [functions[kind, k].length if (kind, k) in functions else 0 for functions in self.functions]
        steps = len(self.tape)
        for _ in range(PATIENCE if kind in LOOKAHEAD else 1):
            if not self.boost(kind, k):
                break
            after = self.likelihood()
            if after.sum() > before.sum():
                return after, True
        self.mean, self.noise, self.score = saved
        del self.tape[steps:]
        for functions, length in zip(self.functions, lengths, strict=True):
            functions[kind, k].shorten(length)
        return before, False

    def gates(self):
        """Two states need one score. The softmax otherwise uses one per state."""
        if len(self.alive) == 1:
            return []
        return self.alive[1:] if len(self.alive) == 2 else self.alive

    def drop(self, k):
        self.tape.append(("drop", None, k))
        self.alive = [j for j in self.alive if j != k]
        self.score = self.score.copy()
        self.score[:, :, k] = -np.inf


@dataclass(frozen=True)
class _Problem:
    """Labelled rows, the block of each row and the settings of the ordinary root."""

    x: np.ndarray
    y: np.ndarray
    block: np.ndarray
    root: dict

    def state(self, gamma, *, final=False):
        n = len(self.y)
        fits = [np.arange(n)] if final else [np.flatnonzero(self.block != b) for b in range(3)]
        params = _parameters(n, self.x.shape[1], self.root)
        return _State(self.x, self.y, self.block, gamma=gamma, params=params, fits=fits)


def _effects(problem):
    """Shared main effects of one expert, stopped by held-out likelihood."""
    state = problem.state(np.ones((len(problem.y), 1)))
    state.fit_lines()
    state.recalibrate()
    best = state.likelihood().sum(), 0, len(state.tape), state.mean, state.noise, state.level
    for n in range(1, 301):
        state.boost("effect")
        state.recalibrate()
        value = state.likelihood().sum()
        if value > best[0]:
            best = value, n, len(state.tape), state.mean, state.noise, state.level
        elif n - best[1] >= PATIENCE:
            break
    _, n, stop, mean, noise, level = best
    return n, state.tape[:stop], mean, noise, level


def _begin(problem, trunk, gamma):
    n, tape, mean, noise, level = trunk
    state = problem.state(gamma)
    state.effects, state.tape = n, list(tape)
    state.mean = np.repeat(mean, state.size, axis=2)
    state.noise = np.repeat(noise, state.size, axis=2)
    state.level = np.repeat(level, state.size)
    return state


def _settle(state, steps):
    """EM while experts are affine. The shared effects follow the current assignment."""
    for _ in range(steps):
        state.fit_lines()
        state.recalibrate()
        for k in state.gates():
            state.boost("gate", k)
        state.expect()
        if state.effects:
            state.boost("effect")
            state.recalibrate()
        if state.gamma.sum(0).min() < 20:
            return None
    return state.likelihood()


def _converge(state):
    """Continue EM until ten steps no longer add appreciable held-out likelihood."""
    score = state.likelihood()
    for _ in range(30):
        value = _settle(state, 10)
        if value is None or value.sum() < score.sum() + 2:
            return value
        score = value
    return score


def _discover(problem, trunk, history):
    """Add affine experts one at a time, from assignments drawn at random within a parent."""
    n = len(problem.y)
    rng = np.random.default_rng(0)
    current = _begin(problem, trunk, np.ones((n, 1)))
    current.fit_lines()
    current.recalibrate()
    score = current.likelihood()
    while current.size < LIMIT:
        best = None
        for parent in [0] * STARTS if current.size == 1 else range(current.size):
            child = current.gamma[:, parent] * rng.random(n)
            gamma = np.column_stack([current.gamma, child])
            gamma[:, parent] -= child
            trial = _begin(problem, trunk, gamma)
            value = _settle(trial, 15)
            if value is not None and (best is None or value.sum() > best[0]):
                best = value.sum(), parent, gamma, trial
        if best is None:
            break
        _, parent, seed, trial = best
        value = _converge(trial)
        if value is None:
            break
        gain = _gain(value - score)
        keep = gain > 2 * np.log(n)
        event = {"action": "split", "seed": "affine", "parent": parent, "count": current.size, "gain": gain}
        event["reassigned"] = float((trial.gamma.argmax(1) != seed.argmax(1)).mean())
        history.append(dict(event, accepted=bool(keep), rounds=0, mass=trial.gamma.sum(0).tolist()))
        if not keep:
            break
        current, score = trial, value
    return current


def _grow(state, *, rounds=300):
    """Extend every component once per round. One that fails twice in a row, across an E-step, stops."""
    kinds = [("shared", 0)]
    if state.size > 1:
        kinds += [("mean", k) for k in range(state.size)]
    kinds += [("noise", k) for k in range(state.size)] + [("gate", k) for k in state.gates()]
    misses = dict.fromkeys(kinds, 0)
    score = state.likelihood()
    start, movement = state.gamma, []
    for _ in range(rounds):
        active = [item for item in kinds if misses[item] < 2]
        if not active:
            break
        for item in active:
            score, kept = state.attempt(*item, score)
            misses[item] = 0 if kept else misses[item] + 1
        movement.append(state.expect())
    return score, movement, float(np.abs(state.gamma - start).sum() / (2 * len(start)))


def _supported(value, squares, score, simpler):
    """Compare the log densities and squared errors of a richer and a simpler model on the same rows.

    A sharper density can hide a worse mean, so squared error must not rise beyond its variation across rows.
    """
    gain = _gain(value - score)
    return gain, bool(gain > 0 and _gain(squares - simpler) <= 0)


def _alone(problem, trunk, history):
    """One expert, either an ordinary LightGBM from its mean or one that starts from the main effects.

    Slopes and main effects are what experts can be told apart by, but a poor foundation when the
    rows to predict differ from the rows at hand. The better of the two is what a mixture has to beat.
    """
    ones = np.ones((len(problem.y), 1))
    plain = problem.state(ones)
    plain.fit_lines(slopes=False)
    plain.recalibrate()
    main = _begin(problem, trunk, ones)
    main.fit_lines()
    main.recalibrate()
    results = [(state, *_grow(state)) for state in (plain, main)]
    gain, keep = _supported(results[1][1], main.squares(), results[0][1], plain.squares())
    history.append({"action": "main", "count": 1, "gain": gain, "accepted": keep})
    return results[int(keep)]


def _prune(state, score, history):
    """Remove an expert whose absence costs less than the evidence required to add it."""
    while len(state.alive) > 1:
        losses = {}
        joint = state.joint()
        for k in state.alive:
            prior = state.held(state.score)
            prior = np.exp(prior[:, k] - logsumexp(prior))
            rest = [j for j in state.alive if j != k]
            losses[k] = logsumexp(joint[:, rest]) - np.log(np.maximum(1 - prior, 1e-300)) - score
        k = max(losses, key=lambda j: losses[j].sum())
        if losses[k].sum() < -2 * np.log(len(score)):
            break
        state.drop(k)
        score = score + losses[k]
        state.expect()
        history.append(
            {"action": "delete", "seed": "prune", "parent": k, "gain": float(losses[k].sum()), "accepted": True}
        )
    return score


def _replay(problem, tape, size):
    """Repeat the accepted steps on all rows with the recorded held-out responsibilities."""
    first = next(gamma for _, gamma, _ in tape if gamma is not None and gamma.shape[1] == size)
    state = problem.state(first, final=True)
    state.block = np.zeros(len(problem.y), dtype=int)
    for kind, gamma, value in tape:
        if gamma is not None:
            # Shared main effects were first grown for one expert.
            state.gamma = np.repeat(gamma, size, axis=1) / size if gamma.shape[1] < size else gamma
        if kind == "lines":
            state.fit_lines(slopes=value)
        elif kind == "level":
            state.recalibrate(np.broadcast_to(value, (size,)))
        elif kind == "drop":
            state.drop(value)
        else:
            state.boost(kind, value)
    return state


def _freeze(state):
    functions = {key: f.booster for key, f in state.functions[0].items()}
    shared = [functions.get((kind, 0)) for kind in ("effect", "shared")]
    alive = state.alive
    trees = tuple(merge([*shared, functions.get(("mean", k))]) for k in alive)
    noise = tuple(LogVariance(float(state.level[k]), merge([functions.get(("noise", k))]), state.floor) for k in alive)
    marginal = state.gamma[:, alive].mean(0)
    scales = np.sqrt((state.gamma[:, alive] * np.exp(state.noise[0][:, alive])).mean(0) / marginal)
    scores = None
    if len(alive) > 1:
        scores = Scores(
            state.base[alive], tuple(merge([functions.get(("gate", k))]) for k in alive), np.eye(len(alive))
        )
    gate = Gate((), marginal[None] / marginal.sum(), 0.0, scores=scores)
    return Model(trees, scales, gate, state.coef[:, alive].copy(), noise, bounds=(state.bounds[0],) * len(alive))


def _mixture(problem, trunk, history):
    """Grow a mixture without comparing it with one expert. None if no split survives."""
    state = _discover(problem, trunk, history)
    if state.size == 1:
        return None
    score, movement, moved = _grow(state)
    _prune(state, score, history)
    return (state, score, movement, moved) if len(state.alive) > 1 else None


def _density(model, x, y):
    """Log density and squared error of a finished model on rows it never saw."""
    prior, means, sigma = model.gate.probabilities(x), model.means(x), model.sigma(x)
    density = -0.5 * np.log(2 * np.pi) - np.log(sigma) - 0.5 * ((y[:, None] - means) / sigma) ** 2
    return logsumexp(density, b=prior), ((prior * means).sum(1) - y) ** 2


def _trial(problem, history):
    """Let each part of the rows score a mixture and one expert grown on the rest, one part at a time."""
    n = len(problem.y)
    part = np.random.default_rng(1).permutation(n) * RESERVES // n
    for r in range(RESERVES):
        out = part == r
        rest = replace(problem, x=problem.x[~out], y=problem.y[~out], block=problem.block[~out])
        trunk = _effects(rest)
        found = _mixture(rest, trunk, history)
        if found is None:
            yield np.zeros((2, out.sum())), 1
            continue
        one = _alone(rest, trunk, history)[0]
        rich, simple = (
            _density(_freeze(_replay(rest, state.tape, state.size)), problem.x[out], problem.y[out])
            for state in (found[0], one)
        )
        yield np.subtract(rich, simple), len(found[0].alive)


def _verdict(gain, harm, seen):
    """Return True or False once the parts seen so far settle the question, else None.

    The evidence demanded of an early look is that of the last one, scaled up by the square root
    of the share still missing (O'Brien and Fleming). It is hopeless if even a trend 1.5
    standard errors better than the observed one would not reach the last threshold.
    """
    n = len(gain)
    error = 1.5 * np.sqrt(n) * gain.std()
    ahead = np.sqrt(RESERVES / seen)
    if gain.sum() > max(0.0, gain.max(), ahead * error) and _gain(harm) <= 0:
        return True
    if seen == RESERVES or (error > 0 and (gain.sum() + error) * ahead < error):
        return False
    return None


def _divide(problem, history):
    """Decide on rows kept out of every step whether experts are worth their cost.

    Growth keeps whatever raises the held-out likelihood, hundreds of times over on the same
    rows. That value is optimistic, and more so for a mixture, which has more to choose from.
    Rows take turns as judges until the answer is clear, so a small table does not depend on
    a handful of them and a large one does not pay for certainty it already has.
    """
    scores, counts, keep = [], [], None
    for score, count in _trial(problem, history):
        scores.append(score)
        counts.append(count)
        gain, harm = np.concatenate(scores, axis=1)
        keep = _verdict(gain, harm, len(scores))
        if keep is not None:
            break
    history.append(
        {"action": "confirm", "count": max(counts), "gain": _gain(gain), "parts": len(scores), "accepted": keep}
    )
    return keep


def fit(x, y, validation, calibration, *, root):
    """Return one mixture and its training record. Row order within a block carries no information."""
    v, t = validation
    c, target = calibration
    block = np.repeat(np.arange(3), [len(y), len(t), len(target)])
    problem = _Problem(np.vstack([x, v, c]), np.concatenate([y, t, target]), block, root)
    history = []
    divide = _divide(problem, history)
    # The verdict is final. Its rows then join the others, and one model is grown on all of them.
    trunk = _effects(problem)
    history.append({"action": "effects", "trees": trunk[0], "accepted": True})
    grown = _mixture(problem, trunk, history) if divide else None
    selected, _, movement, moved = grown or _alone(problem, trunk, history)
    final = _replay(problem, selected.tape, selected.size)
    model = _freeze(final)
    history.append(
        {
            "action": "refit",
            "count": model.size,
            "accepted": True,
            "movement": movement,
            "moved": moved,
            "trees": model.lengths(),
            "variance_splits": [len(noise.rules) for noise in model.noise],
        }
    )
    return model, history
