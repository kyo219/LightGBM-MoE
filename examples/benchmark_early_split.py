"""Compare the first stable split seen during boosting with a final-residual split."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
from unittest.mock import patch

import accuracy_tasks as tasks
import benchmark_tasks as tab
import numpy as np
import pandas as pd
from benchmark_field import single_forecast
from benchmark_gate_replay import EXTRA, GROUPED, regroup
from benchmark_paired_gate import sample
from lightgbm_moe import _growing_train as tr
from lightgbm_moe import growing
from lightgbm_moe._switching import _log_density


def detect(x, r):
    """Choose one residual partition on training rows, ignoring row order."""
    w = np.ones(len(x))
    first = next(tr._seeds(x, r, w, allow_cut=True), None)
    proposals = []
    if first is not None and first[0] == "input":
        proposals.append(((first[2],), first[1]))
    joint = tr._paired_cut(x, r)
    if joint is not None:
        proposals.append(joint)
    if not proposals:
        return None
    _, z, center, scale = tr._basis(x, history=False)

    def loss(item):
        membership = tr._split(w[:, None], 0, item[1])
        trend = tr._trend(z, r, membership, center, scale)
        errors = r[:, None] - tr.affine(x, trend)
        return (membership * errors**2).sum()

    return min(proposals, key=loss)


class Watch:
    order = 20
    before_iteration = False

    def __init__(self, x, y):
        self.x, self.y = x, y
        self.previous = self.candidate = None
        self.at = 0
        self.checks = 0
        self.seconds = 0.0

    def __call__(self, env):
        n = env.iteration + 1
        if (
            self.candidate is not None
            or n & (n - 1)
            or len(self.y) < 100
            or env.model.current_iteration() != n
        ):
            return
        start = perf_counter()
        error = self.y - env.model.predict(self.x, num_iteration=n, num_threads=1)
        proposal = detect(self.x, error)
        if proposal is not None and self.previous is not None:
            cuts, side = proposal
            old, prev = self.previous
            disagreement = np.count_nonzero(side != prev)
            if tuple(j for j, _ in cuts) == tuple(
                j for j, _ in old
            ) and disagreement <= np.sqrt(len(side)):
                self.candidate, self.at = proposal, n
        self.previous = proposal
        self.checks += 1
        self.seconds += perf_counter() - start


def grow(x, y, v, t):
    watch = Watch(x, y)
    original = tr.train

    def fit(*args, **kwargs):
        kwargs["callbacks"] = [*kwargs["callbacks"], watch]
        return original(*args, **kwargs)

    with patch.object(tr, "train", fit):
        root = tr._root(x, y, v, t)
    return root, watch


def mse(model, x, y):
    return np.mean(((model.means(x) * model.gate.probabilities(x)).sum(1) - y) ** 2)


def rejection(parent, px, child, cx, y, parts, ref):
    """Test a structural change on the same rows, with the parent's own inputs."""
    for label, ix in zip(("validation", "confirmation"), parts[1:3], strict=True):
        delta = tr._evaluate(child, cx[ix], y[ix], ref) - tr._evaluate(
            parent, px[ix], y[ix], ref
        )
        penalty = 2 * np.log1p(len(ix)) if label == "validation" else 0.0
        if tr._gain(delta) <= penalty or mse(child, cx[ix], y[ix]) > mse(
            parent, px[ix], y[ix]
        ):
            return label
    return None


def branch(proposal, root, x, y, parts, *, root_x=None):
    if root_x is None:
        root_x = x
    a, b, _, _ = parts
    if proposal is None:
        return root, "absent", 0
    cuts, side = proposal
    gamma = tr._split(np.ones((len(a), 1)), 0, side)
    gate = tr.maximize(cuts, tr.cells(cuts, x[a]), gamma, np.zeros_like(gamma))
    ref = tr._rms(y[a] - y[a].mean())
    model, _, movement = tr._rebuild(
        gate, gamma, x[a], y[a], (x[b], y[b]), reference=ref
    )
    if model is None:
        return root, "collapsed", 0
    reason = rejection(root, root_x, model, x, y, parts, ref)
    if reason:
        return root, reason, len(movement)
    return model, "accepted", len(movement)


def data(name, i, suite):
    if suite == "synthetic":
        x, y, state = sample(name, i)
        return x, y, np.split(np.arange(len(y)), [3000, 3800, 4800]), state
    if suite == "repeat":
        x, y, parts = regroup(name, i, 23041)
    else:
        x, y, parts, _ = tasks.sample(("grouped", name, i))
    return x, y, parts, None


def trial(job):
    name, i, _ = job
    x, y, parts, state = data(*job)
    a, b, c, d = parts
    start = perf_counter()
    root, watch = grow(x[a], y[a], x[b], y[b])
    root_time = perf_counter() - start - watch.seconds
    length = root.lengths()[0]
    early = watch.candidate if watch.at < length else None
    start = perf_counter()
    late = detect(x[a], y[a] - root.means(x[a])[:, 0]) if len(a) >= 100 else None
    late_time = perf_counter() - start
    z = np.concatenate(parts[:3])
    rows = []

    def record(method, mean, nll, seconds, **extra):
        rows.append(
            {
                "task": name,
                "fold": i,
                "method": method,
                "n": len(d),
                "sse": np.sum((mean - y[d]) ** 2),
                "nll_sum": nll.sum(),
                "root_trees": length,
                "seconds": seconds,
                **extra,
            }
        )

    def measure(method, model, seconds, **extra):
        p = model.predict_distribution(x[d])
        gap = None
        if state is not None and name != "homogeneous":
            q = model.predict_proba(x[d])
            group = state[d]
            gap = abs(q[group].mean(0) - q[~group].mean(0)).sum() / 2
        record(
            method,
            p.mean,
            -p.logpdf(y[d]),
            seconds,
            experts=model.n_experts,
            gap=gap,
            **extra,
        )

    for method, proposal, elapsed in (
        ("root", None, 0.0),
        ("early", early, watch.seconds),
        ("late", late, late_time),
    ):
        start = perf_counter()
        selected, status, rounds = branch(proposal, root, x, y, parts)
        model, _ = tr._finalize(selected, x[z], y[z], train_size=len(a), length=length)
        measure(
            method,
            growing.GrowingMoE(model, []),
            root_time + elapsed + perf_counter() - start,
            status=status,
            at=(watch.at if method == "early" else length) if proposal else None,
            axes=" ".join(str(j) for j, _ in proposal[0]) if proposal else "",
            rounds=rounds,
        )
    start = perf_counter()
    current = growing.fit(x[a], y[a], validation=(x[b], y[b]), calibration=(x[c], y[c]))
    assert current.history[0]["trees"] == length
    measure("current", current, perf_counter() - start)
    start = perf_counter()
    ix = np.concatenate(parts)
    mean, scale, _ = single_forecast(x[ix], y[ix], np.cumsum(list(map(len, parts)))[:3])
    record("single", mean, -_log_density(y[d] - mean, scale), perf_counter() - start)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    parser.add_argument(
        "--suite", choices=["dev", "extra", "repeat", "synthetic"], required=True
    )
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if args.suite == "synthetic":
        names = ("axis", "xor", "shift", "scale", "homogeneous")
        folds = range(17101, 17105)
    else:
        names = {"dev": GROUPED, "extra": EXTRA, "repeat": GROUPED + EXTRA}[args.suite]
        folds = range(5)
        if args.download:
            for name in names:
                tab.archive(
                    name, True, sources=tasks.EXTRA if name in tasks.EXTRA else None
                ).close()
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = [
            row
            for batch in pool.map(
                trial, [(n, i, args.suite) for n in names for i in folds]
            )
            for row in batch
        ]
    pd.DataFrame(rows).to_csv(args.output, index=False)
