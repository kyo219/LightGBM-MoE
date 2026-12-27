"""Estimate a feature prior for two fixed regressions discovered from residuals."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from unittest.mock import patch

import accuracy_tasks as tasks
import benchmark_tasks as tab
import numpy as np
import pandas as pd
from benchmark_field import single_forecast
from benchmark_local_partition import GROUPED
from lightgbm_moe import _growing_train as train
from lightgbm_moe import growing
from lightgbm_moe._growing_chain import cells, expectation, maximize
from lightgbm_moe._switching import _log_density
from scipy.special import logsumexp, xlogy

EXTRA = ("concrete", "plant", "heat", "estate", "auto")


def cut(x, gamma):
    """Find the threshold maximizing the expected complete-data gate likelihood."""
    best = 0.0
    split = None
    for j, col in enumerate(x.T):
        order = np.argsort(col, kind="stable")
        a = col[order]
        ix = np.flatnonzero(a[1:] > a[:-1]) + 1
        ix = ix[(ix >= 40) & (ix <= len(x) - 40)]
        if not len(ix):
            continue
        sums = np.cumsum(gamma[order], axis=0)
        left = sums[ix - 1]
        right = sums[-1] - left
        gain = (
            xlogy(left, left / ix[:, None])
            + xlogy(right, right / (len(x) - ix[:, None]))
            - xlogy(sums[-1], sums[-1] / len(x))
        ).sum(1)
        k = gain.argmax()
        if gain[k] > best:
            best = gain[k]
            i = ix[k]
            split = (j, float(0.5 * a[i - 1] + 0.5 * a[i]))
    return split


def route(model, x, y):
    error, sigma = model.errors(x, y)
    gamma = model.posterior(x, y)
    axis = cut(x, gamma)
    if axis is None:
        return None
    cuts = (axis,)
    index = cells(cuts, x)
    for _ in range(6):
        gate = maximize(cuts, index, gamma, np.zeros_like(gamma))
        gamma, _ = expectation(gate, index, error, sigma)
    return replace(model, gate=gate)


def metrics(m, x, y):
    error, sigma = m.errors(x, y)
    q = m.gate.probabilities(x)
    return ((q * error).sum(1) ** 2).sum(), -logsumexp(
        _log_density(error, sigma) + np.log(q), axis=1
    ).sum()


def trial(job):
    name, i = job
    x, y, parts, _ = tasks.sample(("grouped", name, i))
    ix = np.concatenate(parts)
    a, b, c = np.cumsum(list(map(len, parts)))[:3]
    x, y = x[ix], y[ix]
    rows = []
    proposals = []

    def fit():
        return growing.fit(
            x[:a], y[:a], validation=(x[a:b], y[a:b]), calibration=(x[b:c], y[b:c])
        )

    def record(method, sse, nll, k=1, cuts=0):
        rows.append(
            {
                "task": name,
                "fold": i,
                "method": method,
                "n": len(y) - c,
                "sse": sse,
                "nll_sum": nll,
                "experts": k,
                "cuts": cuts,
            }
        )

    if name in EXTRA:
        mean, sd, _ = single_forecast(x, y, (a, b, c))
        record(
            "single", ((mean - y[c:]) ** 2).sum(), -_log_density(y[c:] - mean, sd).sum()
        )

    def independent(model):
        dist = model.predict_distribution(x[c:])
        return ((dist.mean - y[c:]) ** 2).sum(), -dist.logpdf(y[c:]).sum()

    baseline = fit()
    record(
        "base",
        *independent(baseline),
        baseline.n_experts,
        len(baseline._model.gate.cuts),
    )
    proposal = train._proposal

    def propose(edit, z, t, v, w, *, reference):
        model, score, event = proposal(edit, z, t, v, w, reference=reference)
        if (
            model is None
            or edit.seed not in ("slope", "scale")
            or model.size != 2
            or model.gate.temporal
            or model.gate.cuts
        ):
            return model, score, event
        trial = route(model, z, t)
        if trial is None:
            return model, score, event
        updated = train._evaluate(trial, v, w, reference)
        gain = train._gain(updated - score)
        row = {
            "task": name,
            "fold": i,
            "seed": edit.seed,
            "axis": trial.gate.cuts[0][0],
            "gain": gain,
        }
        for label, block, target in (("valid", v, w), ("confirm", x[b:c], y[b:c])):
            old = metrics(model, block, target)
            new = metrics(trial, block, target)
            row[label + "_mse"] = (new[0] - old[0]) / len(block)
            row[label + "_nll"] = (new[1] - old[1]) / len(block)
        proposals.append((row, event))
        if gain > 0:
            return trial, updated, event
        return model, score, event

    with patch.object(train, "_proposal", propose):
        revised = fit()
    record(
        "gate",
        *independent(revised),
        revised.n_experts,
        len(revised._model.gate.cuts),
    )
    return rows, [
        dict(r, selected=e["accepted"] and r["gain"] > 0) for r, e in proposals
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix")
    parser.add_argument("--extra", action="store_true")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    names = EXTRA if args.extra else GROUPED
    if args.download:
        for name in names:
            tab.archive(
                name, True, sources=tasks.EXTRA if name in tasks.EXTRA else None
            ).close()
    with ProcessPoolExecutor(args.jobs) as pool:
        runs = list(pool.map(trial, [(n, i) for n in names for i in range(5)]))
    for j, suffix in enumerate((".csv", "_proposals.csv")):
        pd.DataFrame([r for result in runs for r in result[j]]).to_csv(
            args.prefix + suffix, index=False
        )
