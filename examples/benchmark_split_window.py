"""Find one persistent change of slope before the root finishes boosting."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter

import numpy as np
import pandas as pd
from benchmark_early_split import EXTRA, GROUPED, branch, data, growing, tr


def proposals(x, r):
    seed = next(tr._seeds(x, r, np.ones(len(r)), allow_cut=True), None)
    if seed is not None and seed[0] == "input":
        yield (seed[2],), seed[1]
    pair = tr._paired_cut(x, r)
    if pair is not None:
        yield pair


def slope_gain(z, errors, side):
    """Compare common and separate ridge slopes with free group intercepts."""
    grams, rhs = [], []
    total = np.zeros(errors.shape[1])
    for mask in (side, ~side):
        x, r = z[mask], errors[mask]
        x = x - x.mean(0)
        r = r - r.mean(0)
        grams.append(x.T @ x)
        rhs.append(x.T @ r)
        total += (r * r).sum(0)

    def explained(g, b):
        return (b * np.linalg.solve(g + np.eye(len(g)), b)).sum(0)

    shared = explained(sum(grams), sum(rhs))
    separate = sum(explained(g, b) for g, b in zip(grams, rhs, strict=True))
    return (separate - shared) / np.maximum(total - shared, 1e-24)


def cross_cut(z, r):
    """Find a split where the response to a different coordinate changes."""
    n, width = z.shape
    if width < 2:
        return None
    scores = z * (r - r.mean())[:, None]
    scores -= scores.mean(0)
    size = np.arange(1, n + 1)
    best = 0.0
    result = None
    for j in range(width):
        order = np.argsort(z[:, j], kind="stable")
        v = z[order, j]
        legal = (size >= 40) & (n - size >= 40) & (v < np.roll(v, -1))
        if not legal.any():
            continue
        sums = np.cumsum(scores[order], axis=0)
        sums[:, j] = 0
        strength = np.max(sums**2, axis=1) / np.maximum(size * (n - size), 1)
        i = np.argmax(strength * legal)
        if strength[i] > best and legal[i]:
            best = strength[i]
            result = j, order[i]
    return result


def candidates(x, z, r, cross):
    yield from proposals(x, r)
    if cross and z.shape[1]:
        cut = cross_cut(z, r)
        if cut is not None:
            j, i = cut
            yield ((j, x[i, j]),), x[:, j] > x[i, j]


def discover(x, y, root, *, cross=False):
    length = root.lengths()[0]
    best = {}
    if len(x) < 100:
        return best
    _, z, _, _ = tr._basis(x, history=False)
    if not z.shape[1]:
        return best
    previous = None
    for n in [0, *(1 << i for i in range((length - 1).bit_length())), length]:
        r = y - (
            root.trees[0].predict(x, num_iteration=n, num_threads=1) if n else y.mean()
        )
        label = "zero" if not n else "late" if n == length else "window"
        errors = np.column_stack((previous, r)) if label == "window" else r[:, None]
        for cuts, side in candidates(x, z, r, cross):
            basis = np.delete(z, [j for j, _ in cuts], axis=1) if cross else z
            if not basis.shape[1]:
                continue
            gain = slope_gain(basis, errors, side).min()
            if gain > best.get(label, (0,))[0]:
                best[label] = gain, n, (cuts, side)
        previous = r
    return best


def sample(name, seed):
    x, _, parts, state = data("xor" if name == "xor" else "axis", seed, "synthetic")
    noise = np.random.default_rng(seed + 100).normal(size=len(x))
    slope = 2.5 if name == "homogeneous" else np.where(state, -2.5, 2.5)
    y = x[:, 3] + slope * x[:, 1] + noise
    if name != "plain":
        y += 8 * np.where(x[:, 0 if name == "same" else 4] > 0.7, 1, -1)
    return x, y, parts, state if name != "homogeneous" else None


def trial(job):
    name, seed, real, cross = job
    x, y, parts, state = data(name, seed, "dev") if real else sample(name, seed)
    a, b, c, d = parts
    z = np.concatenate(parts[:3])
    start = perf_counter()
    root = tr._root(x[a], y[a], x[b], y[b])
    elapsed = perf_counter() - start
    start = perf_counter()
    best = discover(x[a], y[a], root, cross=cross)
    search = perf_counter() - start
    rows = []
    methods = ["zero", "window", "late", "root"]
    if not real:
        methods.append("current")
    for method in methods:
        gain, n, proposal = best.get(method, (0, None, None))
        if method == "current":
            status = "reference"
            m = growing.fit(
                x[a], y[a], validation=(x[b], y[b]), calibration=(x[c], y[c])
            )
        else:
            model, status, _ = branch(proposal, root, x, y, parts)
            fitted, _ = tr._finalize(
                model, x[z], y[z], train_size=len(a), length=root.lengths()[0]
            )
            m = growing.GrowingMoE(fitted, [])
        pred = m.predict_distribution(x[d])
        gap = purity = None
        if state is not None:
            q = m.predict_proba(x[d])
            group = state[d]
            gap = abs(q[group].mean(0) - q[~group].mean(0)).sum() / 2
            purity = abs(2 * np.mean(proposal[1] == state[a]) - 1) if proposal else None
        rows.append(
            {
                "task": name,
                "fold": seed,
                "method": method,
                "n": len(d),
                "length": root.lengths()[0],
                "at": n,
                "gain": gain,
                "cuts": " ".join(f"{j}={t:.6g}" for j, t in proposal[0])
                if proposal
                else "",
                "status": status,
                "alignment": purity,
                "gap": gap,
                "rmse": np.sqrt(np.mean((y[d] - pred.mean) ** 2)),
                "nll": -pred.logpdf(y[d]).mean(),
                "root_s": elapsed,
                "search_s": search,
            }
        )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    parser.add_argument("--cross", action="store_true")
    parser.add_argument(
        "--repeat",
        action="store_true",
        help="Use independent synthetic seeds 17501–17508",
    )
    parser.add_argument("--real", action="store_true")
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    names = (
        GROUPED + EXTRA
        if args.real
        else ("axis", "same", "homogeneous", "xor", "plain")
    )
    seeds = (
        range(5)
        if args.real
        else range(17501, 17509)
        if args.repeat
        else range(17401, 17409)
    )
    with ProcessPoolExecutor(args.jobs) as pool:
        jobs = [(name, i, args.real, args.cross) for name in names for i in seeds]
        pd.DataFrame([r for batch in pool.map(trial, jobs) for r in batch]).to_csv(
            args.output, index=False
        )
