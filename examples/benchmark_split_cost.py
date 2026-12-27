"""Fit a single discontinuity jointly with an affine trend before discovering slopes."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np
import pandas as pd
from audit_split_cost import replay
from benchmark_early_split import branch, rejection
from benchmark_split_window import (
    EXTRA,
    GROUPED,
    candidates,
    data,
    growing,
    sample,
    slope_gain,
    tr,
)


def jump(x, y):
    """Profile out the intercept and ridge slopes for every possible step."""
    n, p = x.shape
    _, z, _, _ = tr._basis(x, history=False)
    if n < 100 or not z.shape[1]:
        return None
    v = y - y.mean()
    inv = np.linalg.solve(z.T @ z + np.eye(p), np.eye(p))
    residual = v - z @ (inv @ (z.T @ v))
    loss = v @ residual
    best = 0.0
    cut = None
    for j in range(p):
        order = np.argsort(x[:, j], kind="stable")
        col = x[order, j]
        k = np.flatnonzero(col[1:] > col[:-1]) + 1
        k = k[(k >= 40) & (n - k >= 40)]
        if not len(k):
            continue
        rhs = -np.cumsum(residual[order])[k - 1]
        moment = np.cumsum(z[order], axis=0)[k - 1]
        denom = k * (n - k) / n + 1.0 - ((moment @ inv) * moment).sum(1)
        gains = rhs**2 / denom
        i = np.argmax(gains)
        if gains[i] > best:
            best = gains[i]
            t = k[i]
            threshold = col[t - 1] * 0.5 + col[t] * 0.5
            if threshold >= col[t]:
                threshold = col[t - 1]
            cut = (j, threshold, rhs[i] / denom[i])
    if best * n <= 2 * np.log(n * p) * loss:
        return None
    return cut


def proposal(x, y):
    _, z, _, _ = tr._basis(x, history=False)
    best = 0.0
    choice = None
    if len(x) < 100 or z.shape[1] < 2:
        return None
    for cuts, side in candidates(x, z, y - y.mean(), True):
        basis = np.delete(z, [j for j, _ in cuts], axis=1)
        if basis.shape[1]:
            gain = slope_gain(basis, y[:, None], side)[0]
            if gain > best:
                best = gain
                choice = cuts, side
    return choice


def trial(job):
    name, i, real = job
    if name == "nonlinear" and not real:
        x, y, parts, state = sample("same", i)
        noise = np.random.default_rng(i + 100).normal(size=len(x))
        y += (
            np.where(state, 2 * np.sin(2 * x[:, 2]), 2 * np.sin(2 * x[:, 4]))
            + np.where(state, 0.0, -0.6) * noise
        )
    elif name == "smooth" and not real:
        x, y, parts, state = sample("homogeneous", i)
        y = y - 8 * np.where(x[:, 4] > 0.7, 1, -1) + 8 * np.sin(2 * x[:, 4])
    else:
        x, y, parts, state = data(name, i, "dev") if real else sample(name, i)
    a, b, c, d = parts
    z = np.concatenate((a, b, c))
    root = tr._root(x[a], y[a], x[b], y[b])
    cut = jump(x[a], y[a])
    u = x
    target = y[a]
    if cut is not None:
        j, t, beta = cut
        u = np.column_stack((x, x[:, j] > t))
        target = target - beta * u[a, -1]
    ref = tr._rms(y[a] - y[a].mean())
    rows = []

    def report(method, m, features, status, seed=None, *, fitted_predictor=None):
        if fitted_predictor is None:
            fitted, _ = tr._finalize(
                m, features[z], y[z], train_size=len(a), length=root.lengths()[0]
            )
            predictor = growing.GrowingMoE(fitted, [])
        else:
            predictor = fitted_predictor
        p = predictor.predict_distribution(features[d])
        gap = None
        if state is not None:
            q = predictor.predict_proba(features[d])
            group = state[d]
            gap = abs(q[group].mean(0) - q[~group].mean(0)).sum() / 2
        rows.append(
            {
                "task": name,
                "fold": i,
                "method": method,
                "n": len(d),
                "jump": cut[0] if cut else None,
                "threshold": cut[1] if cut else None,
                "height": cut[2] if cut else None,
                "status": status,
                "cuts": " ".join(f"{j}={t:.6g}" for j, t in seed[0]) if seed else "",
                "gap": gap,
                "rmse": np.sqrt(np.mean((y[d] - p.mean) ** 2)),
                "nll": -p.logpdf(y[d]).mean(),
                "rounds": max(m.lengths()) if m is not None else None,
            }
        )

    report("root", root, x, "reference")
    one = tr._rebuild(
        tr.Gate((), np.ones((1, 1)), 0.0),
        np.ones((len(a), 1)),
        u[a],
        y[a],
        (u[b], y[b]),
        reference=ref,
    )[0]
    report("one", one, u, "reference")

    def split(method, features, seed):
        model, status, _ = branch(seed, root, features, y, parts, root_x=x)
        report(method, model, features if status == "accepted" else x, status, seed)
        return model if status == "accepted" else None

    split("original", x, proposal(x[a], y[a]))
    seed = proposal(x[a], target)
    model = split("step", u, seed)
    if model is not None and not rejection(one, u, model, u, y, parts, ref):
        report("nested", model, u, "split", seed)
        if name == "nonlinear":
            gamma = model.posterior(u[z], y[z])
            for label, updates in (("fixed", 0), ("affine", 6)):
                frozen = replay(
                    u[z], y[z], model.gate, gamma, max(model.lengths()), updates
                )
                # Isolate the final refit's mean and assignment updates.
                frozen = replace(frozen, scales=model.scales)
                report(
                    label,
                    frozen,
                    u,
                    "diagnostic",
                    seed,
                    fitted_predictor=growing.GrowingMoE(frozen, []),
                )
    elif cut is not None and not rejection(root, x, one, u, y, parts, ref):
        report("nested", one, u, "parent")
    else:
        report("nested", root, x, "root")
    if not real and i >= 17701:
        current = growing.fit(
            x[a], y[a], validation=(x[b], y[b]), calibration=(x[c], y[c])
        )
        report("current", None, x, "reference", fitted_predictor=current)
    if name in ("axis", "same") and not real:
        seed = (((0, 0.0),), state[a])
        split("oracle", u, seed)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--real", action="store_true")
    parser.add_argument("--repeat", action="store_true")
    parser.add_argument("--nonlinear", action="store_true")
    args = parser.parse_args()
    synthetic = ("same", "axis", "homogeneous", "plain", "xor")
    if args.repeat:
        synthetic += ("smooth",)
    start = 17701 if args.repeat else 17601
    if args.nonlinear:
        synthetic = ("nonlinear",)
        start = 17801
    jobs = [
        (name, i, args.real)
        for name in (GROUPED + EXTRA if args.real else synthetic)
        for i in (range(5) if args.real else range(start, start + 8))
    ]
    with ProcessPoolExecutor(args.jobs) as pool:
        pd.DataFrame([row for batch in pool.map(trial, jobs) for row in batch]).to_csv(
            args.output, index=False
        )
