"""Pass the parent's learned breakpoints to independent child regressions."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter

import numpy as np
import pandas as pd
from benchmark_early_split import branch, rejection
from benchmark_split_cost import (
    EXTRA,
    GROUPED,
    data,
    growing,
    jump,
    proposal,
    sample,
    tr,
)


def transform(x, terms):
    if not terms:
        return x
    return np.column_stack(
        [x]
        + [
            (x[:, j] > t) if kind == "step" else np.maximum(x[:, j] - t, 0)
            for kind, j, t in terms
        ]
    )


def abrupt(col, r, k, t, width):
    """Compare the two local linear extrapolations at each candidate cut."""

    def sums(a):
        return np.r_[0.0, np.cumsum(a)]

    moments = np.column_stack([sums(v) for v in (col, r, col * col, col * r, r * r)])

    def estimate(lo, hi):
        x, y, xx, xy, yy = ((moments[hi] - moments[lo]) / width).T
        var = np.maximum(xx - x * x, 0.0)
        slope = np.divide(xy - x * y, var, out=np.zeros_like(var), where=var > 1e-12)
        error = np.maximum(yy - y * y - slope * (xy - x * y), 0.0)
        leverage = np.divide(
            (t - x) ** 2, var, out=np.zeros_like(var), where=var > 1e-12
        )
        return y + slope * (t - x), error * (1 + leverage) / (width - 2)

    left, lv = estimate(k - width, k)
    right, rv = estimate(k, k + width)
    return (left - right) ** 2 > 2 * np.log(len(r)) * (lv + rv)


def learn(x, y, *, local=False):
    """Forward selection by partial ridge gain, refitting after each new term."""
    n, p = x.shape
    _, base, _, _ = tr._basis(x, history=False)
    if n < 100 or not base.shape[1]:
        return [], y
    v = y - y.mean()
    scans = []
    for j in range(p):
        order = np.argsort(x[:, j], kind="stable")
        col = x[order, j]
        k = np.flatnonzero(col[1:] > col[:-1]) + 1
        k = k[(k >= 40) & (n - k >= 40)]
        if len(k):
            t = col[k - 1] * 0.5 + col[k] * 0.5
            t = np.where(t >= col[k], col[k - 1], t)
            scans.append((j, order, k, t))
    terms = []
    limit = min(int(np.log2(n)), 64 - p, n // 2 - p)
    while True:
        u = transform(x, terms)
        _, z, _, _ = tr._basis(u, history=False)
        inv = np.linalg.solve(z.T @ z + np.eye(z.shape[1]), np.eye(z.shape[1]))
        beta = inv @ (z.T @ v)
        residual = v - z @ beta
        if len(terms) >= limit:
            break
        best = 0.0
        choice = None
        for j, order, k, t in scans:
            # Suffix moments for the indicator and the positive part of x-t.
            col = base[order, j]
            threshold = (col[k] + col[k - 1]) * 0.5

            def suffix(values, k=k):
                return np.cumsum(values[::-1], axis=0)[::-1][k]

            moment = suffix(z[order])
            rhs = suffix(residual[order])
            count = n - k
            total = suffix(col)
            for kind in ("step", "hinge"):
                if kind == "step":
                    var = count * k / n
                    b = rhs
                    g = moment
                else:
                    mass = total - count * threshold
                    var = (
                        suffix(col**2)
                        - 2 * threshold * total
                        + count * threshold**2
                        - mass**2 / n
                    )
                    b = suffix(col * residual[order]) - threshold * rhs
                    g = suffix(col[:, None] * z[order]) - threshold[:, None] * moment
                denom = var * (1 + 1 / n) - ((g @ inv) * g).sum(1)
                gain = np.divide(
                    b * b, denom, out=np.zeros_like(b), where=denom > 1e-10
                )
                if local and kind == "step":
                    width = min(40, int(np.sqrt(n)))
                    gain[~abrupt(col, residual[order], k, threshold, width)] = 0.0
                for old, axis, cut in terms:
                    if axis == j and old == kind:
                        gain[t == cut] = 0.0
                i = int(np.argmax(gain))
                if gain[i] > best:
                    best = gain[i]
                    choice = (kind, j, t[i])
        if choice is None or best * n <= 2 * np.log(2 * n * p) * (v @ residual):
            break
        terms.append(choice)
    # Remove the fitted nonlinear deviation relative to the original affine fit.
    baseline = base @ np.linalg.solve(base.T @ base + np.eye(p), base.T @ v)
    return terms, residual + baseline


def synthetic(name, i):
    x, y, parts, state = sample("homogeneous" if name == "uniform" else "same", i)
    y -= 8 * np.where(x[:, 4 if name == "uniform" else 0] > 0.7, 1, -1)
    if name in ("steps", "mixed"):
        y += np.where(x[:, 0] > 0.7, 8, -8) + np.where(x[:, 4] > -0.4, -5, 5)
    if name != "steps":
        y += 6 * np.sin(2 * x[:, 2])
    if name == "mixed":
        noise = np.random.default_rng(i + 100).normal(size=len(x))
        y += np.where(
            state, 2 * np.sin(2 * x[:, 3]), 2 * np.sin(2 * x[:, 4]) - 0.6 * noise
        )
    return x, y, parts, state


def trial(job):
    name, i, real, local = job
    x, y, parts, state = data(name, i, "dev") if real else synthetic(name, i)
    a, b, c, d = parts
    z = np.concatenate((a, b, c))
    root = tr._root(x[a], y[a], x[b], y[b])
    ref = tr._rms(y[a] - y[a].mean())
    rows = []

    def score(method, m, u, status, terms=(), seed=None, reason="", seconds=None):
        if isinstance(m, growing.GrowingMoE):
            predictor = m
            rounds = None
        else:
            fitted, _ = tr._finalize(
                m, u[z], y[z], train_size=len(a), length=root.lengths()[0]
            )
            predictor = growing.GrowingMoE(fitted, [])
            rounds = max(m.lengths())
        p = predictor.predict_distribution(u[d])
        gap = None
        if state is not None:
            q = predictor.predict_proba(u[d])
            group = state[d]
            gap = abs(q[group].mean(0) - q[~group].mean(0)).sum() / 2
        rows.append(
            {
                "task": name,
                "fold": i,
                "method": method,
                "n": len(d),
                "status": status,
                "reason": reason,
                "experts": predictor.n_experts,
                "rounds": rounds,
                "terms": " ".join(f"{kind}:{j}={t:.7g}" for kind, j, t in terms),
                "gate": " ".join(f"{j}={t:.7g}" for j, t in seed[0]) if seed else "",
                "gap": gap,
                "rmse": np.sqrt(np.mean((p.mean - y[d]) ** 2)),
                "nll": -p.logpdf(y[d]).mean(),
                "discovery_s": seconds,
            }
        )

    score("root", root, x, "reference")
    if not real:
        score(
            "current",
            growing.fit(x[a], y[a], validation=(x[b], y[b]), calibration=(x[c], y[c])),
            x,
            "reference",
        )
    for method in ["inherit"] if real else ["single_step", "inherit"]:
        start = perf_counter()
        if method == "single_step":
            cut = jump(x[a], y[a])
            terms = [] if cut is None else [("step", *cut[:2])]
            target = y[a] if cut is None else y[a] - cut[2] * (x[a, cut[0]] > cut[1])
        else:
            terms, target = learn(x[a], y[a], local=local)
        seed = proposal(x[a], target)
        seconds = perf_counter() - start
        u = transform(x, terms)
        one = tr._rebuild(
            tr.Gate((), np.ones((1, 1)), 0.0),
            np.ones((len(a), 1)),
            u[a],
            y[a],
            (u[b], y[b]),
            reference=ref,
        )[0]
        child, status, _ = branch(seed, root, u, y, parts, root_x=x)
        why = status
        if status == "accepted":
            failed = rejection(one, u, child, u, y, parts, ref)
            why = "parent_" + failed if failed else ""
        if not why:
            chosen, features, label = child, u, "split"
        elif terms and not rejection(root, x, one, u, y, parts, ref):
            chosen, features, label = one, u, "parent"
        else:
            chosen, features, label = root, x, "root"
        score(method, chosen, features, label, terms, seed, why, seconds)
        if method == "inherit":
            score("parent", one, u, "reference")
            stripped, decision, _ = branch(seed, root, x, y, parts)
            score("discard", stripped, x, decision, seed=seed)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--repeat", action="store_true")
    parser.add_argument("--real", action="store_true")
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    names = GROUPED + EXTRA if args.real else ("steps", "smooth", "mixed", "uniform")
    seeds = (
        range(5)
        if args.real
        else range(18001, 18009)
        if args.repeat
        else range(17901, 17909)
    )
    with ProcessPoolExecutor(args.jobs) as pool:
        jobs = [(name, i, args.real, args.local) for name in names for i in seeds]
        pd.DataFrame([row for batch in pool.map(trial, jobs) for row in batch]).to_csv(
            args.output, index=False
        )
