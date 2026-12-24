"""Post-hoc ARX diagnostics. True states never enter fitting or prediction."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import lightgbm_moe as lgb
import numpy as np
import pandas as pd
from benchmark_growth_regimes import replay, rmse, synthetic
from benchmark_guarded_regimes import ARX, SEEDS, fresh, inputs
from benchmark_regimes import segments
from lightgbm_moe._regime_growth import _DynamicSearch
from lightgbm_moe._regime_model import _Dynamic
from lightgbm_moe._regime_weights import update_weights
from scipy.optimize import linear_sum_assignment
from scipy.special import logsumexp


def export(folder):
    """Pass the same rows to the pre-PR native implementation."""
    folder.mkdir(parents=True)
    for i, job in enumerate(fresh()):
        group, task, fold = job
        x, y, (a, v, c, t), _ = inputs(job)
        np.savez(
            folder / f"{i:03}.npz",
            group=group,
            task=task,
            fold=fold,
            x=x,
            y=y,
            train=np.r_[a, v],
            calibration=c,
            test=t,
        )


def inspect_case(job):
    """Reconstruct selected weights, including every reset between segments."""
    x, y, (a, v, c, t), starts = inputs(job)
    model = lgb.fit_adaptive_regimes(
        x[a], y[a], validation=(x[v], y[v]), calibration=(x[c], y[c])
    )
    dist = replay(model, x[t], y[t], starts[t])
    lower, upper = dist.interval()
    portfolio = model._ordered
    initial = model.filter().weights
    if len(initial) > 1:
        predictions, weights = [], []
        for segment in segments(t, starts):
            means = np.column_stack(
                [
                    b.distribution(x[segment], y[segment])[0].mean
                    for b in portfolio.branches
                ]
            )
            issued, _ = update_weights(
                initial,
                portfolio.scale,
                means,
                y[segment],
                loss_floor=portfolio.loss_floor,
            )
            predictions.append(means)
            weights.append(issued)
        forecasts = np.vstack(predictions)
        w = np.vstack(weights)
    else:
        forecasts = dist.mean[:, None]
        w = np.ones_like(forecasts)
    np.testing.assert_allclose(dist.mean, (forecasts * w).sum(axis=1), atol=1e-10)
    rows = []
    for j, info in enumerate(model.selection["ordered_members"]):
        rows.append(
            {
                "task": job[1],
                "fold": job[2],
                "method": info["source"],
                "initial": initial[j],
                "average": w[:, j].mean(),
                "maximum": w[:, j].max(),
                "alone": rmse(forecasts[:, j] - y[t]),
                "frozen": rmse(forecasts @ initial - y[t]),
                "ordered": rmse(dist.mean - y[t]),
                "nll": -dist.logpdf(y[t]).mean(),
                "average_sd": dist.std.mean(),
                "coverage90": np.mean((y[t] >= lower) & (y[t] <= upper)),
                "max_error": np.max(np.abs(dist.mean - y[t])),
            }
        )
    return rows


def failures(directory, workers):
    cases = [
        ("sensor", "metro_current", 1),
        ("sensor", "metro", 1),
        ("sensor", "office", 0),
        ("sensor", "night_pressure", 2),
        ("air", "PM10", 0),
    ]
    with ProcessPoolExecutor(workers) as pool:
        df = pd.DataFrame(row for rows in pool.map(inspect_case, cases) for row in rows)
    joined = df.merge(
        pd.read_csv(directory / "folds.csv"),
        on=["task", "fold"],
        validate="many_to_one",
        suffixes=("", "_logged"),
    )
    assert len(joined) == len(df)
    for field, logged in [
        ("ordered", "ordered_logged"),
        ("frozen", "frozen_ordered"),
        ("nll", "ordered_nll"),
    ]:
        np.testing.assert_allclose(joined[field], joined[logged], atol=1e-10)
    df.to_csv(directory / "cases.csv", index=False, float_format="%.12g")
    print(df.round(5).to_string(index=False))


def reference(y, means, scales, transition, initial=None):
    """Predict with a serial filter and a uniform prior unless supplied."""
    p = np.full(len(scales), 1 / len(scales)) if initial is None else initial
    prior = np.empty_like(means)
    ll = -np.log(scales) - 0.5 * ((y[:, None] - means) / scales) ** 2
    for i, row in enumerate(ll):
        prior[i] = p
        joint = np.log(p) + row
        p = np.exp(joint - logsumexp(joint)) @ transition
    return prior


class _TraceSearch(_DynamicSearch):
    """Retain the inputs to accepted proposals without changing the search."""

    def _proposal(self, *args, r, **kwargs):
        candidate, event = super()._proposal(*args, r=r, **kwargs)
        if candidate is not None:
            self.proposals.append((event, r, candidate))
        return candidate, event


def refinement(x, y, parts, expected):
    """Condition on the last accepted structure and replay its initial fit."""
    a, v, c, t = parts
    train = np.r_[a, v][-6144:]
    screen = c[: 3 * len(c) // 5]
    search = _TraceSearch(x[train], y[train], x[screen], y[screen])
    search.proposals = []
    branches = list(search.candidates())
    event, initial, fitted = next(
        item for item in reversed(search.proposals) if item[0]["accepted"]
    )
    # One round estimates the regression parameters from the proposed
    # assignments. The following E-step does not change those parameters.
    once = search.fit(initial, "markov", 1)
    outcome = {"action": event["action"], "k": initial.shape[1]}
    for name, model in [
        ("once", once.model),
        ("em", fitted.model),
        ("refit", branches[-1].model),
    ]:
        dist, _ = _Dynamic("arx_markov", model, search.center_y).distribution(
            x[t], y[t]
        )
        outcome[name] = rmse(dist.mean - y[t])
        outcome[name + "_nll"] = -dist.logpdf(y[t]).mean()
    np.testing.assert_allclose(dist.mean, expected, atol=1e-10)
    # A column permutation is free. Match by training memberships alone.
    _, perm = linear_sum_assignment(initial.T @ fitted.membership, maximize=True)
    after = fitted.membership[:, perm]
    outcome["changed"] = np.mean(initial.argmax(1) != after.argmax(1))
    outcome["tv"] = np.abs(initial - after).sum(axis=1).mean() / 2
    return outcome


def trial(job):
    task, seed = job
    x, y, (a, v, c, t), _ = inputs(("synthetic", task, seed))
    model = lgb.fit_adaptive_regimes(
        x[a], y[a], validation=(x[v], y[v]), calibration=(x[c], y[c])
    )
    dist = model.filter().predict_then_observe(x[t], y[t])
    # Confirm the public fit, continuation and prefix invariance with a
    # split that has no relation to a change of state.
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "stream.json"
        stream = model.filter()
        stream.observe(x[t[:523]], y[t[:523]])
        stream.save_model(path)
        resumed = lgb.AdaptiveRegimeFilter.load_model(path)
        forecast = resumed.predict_distribution(x[t[523:524]])
        np.testing.assert_allclose(forecast.mean, dist.mean[523:524], atol=1e-10)
        after = resumed.predict_then_observe(x[t[523:]], y[t[523:]])
        np.testing.assert_allclose(
            after.probabilities, dist.probabilities[523:], atol=1e-10
        )
        np.testing.assert_allclose(
            after.component_means, dist.component_means[523:], atol=1e-10
        )
    # Known parameters only. The first lag is zero at the test boundary.
    k = len(ARX[task])
    _, _, _, (f, state), _ = synthetic("hidden_slopes" + str(k), seed)
    lag = np.array(ARX[task])
    functions = f[t] + np.r_[0, y[t[:-1]]][:, None] * lag
    scales = np.linspace(0.3, 0.9, k)
    transition = np.full((k, k), 0.04 / (k - 1))
    np.fill_diagonal(transition, 0.96)
    p = reference(y[t], functions, scales, transition)
    oracle = (p * functions).sum(1)
    change = np.r_[False, np.diff(state[t]) != 0]
    row = {
        "task": task,
        "fold": seed,
        "k": k,
        "switches": int(change.sum()),
        "selected": model.selection["ordered_source"],
    }
    for name, prediction in [("learned", dist.mean), ("known", oracle)]:
        error = prediction - y[t]
        row[name] = rmse(error)
        row[name + "_switch"] = rmse(error[change])
        row[name + "_steady"] = rmse(error[~change])
    # For models with exactly one selected ARX mixture, verify the
    # predictions directly from coefficients and a serial Bayes update.
    rows = []
    trace = None
    if len(model.selection["ordered_members"]) == 1 and row["selected"] == "arx_markov":
        branch = model._ordered
        m = branch.model
        beta = m.beta[1:] / m.scale[:, None]
        z = np.column_stack(
            [
                x[t],
                np.vstack([x[t[0]], x[t[:-1]]]),
                np.r_[branch.center_y, y[t[:-1]]] - branch.center_y,
            ]
        )
        mu = m.beta[0] + (z - m.center) @ beta
        np.testing.assert_allclose(dist.component_means, mu, atol=1e-10)
        actual = reference(y[t], mu, m.scales, m.transition, m.initial)
        np.testing.assert_allclose(dist.probabilities, actual, atol=1e-10)
        if branch.count == k:
            ix = np.argsort(beta[1])
            slopes = np.array([-3, 0, 3] if k == 3 else [-4, -1.3, 1.3, 4])
            for j, col in enumerate(ix):
                rows.append(
                    {
                        "task": task,
                        "fold": seed,
                        "state": j + 1,
                        "slope": slopes[j],
                        "fit_slope": beta[1, col],
                        "lag": lag[j],
                        "fit_lag": beta[-1, col],
                        "sd": scales[j],
                        "fit_sd": m.scales[col],
                    }
                )
            row["accuracy"] = (dist.probabilities[:, ix].argmax(1) == state[t]).mean()
            if task == "hidden_arx4" and seed == SEEDS.start:
                trace = pd.DataFrame(
                    dist.probabilities[:, ix], columns=["p1", "p2", "p3", "p4"]
                )
                trace.insert(0, "true", state[t] + 1)
    audit = refinement(x, y, (a, v, c, t), dist.mean)
    return row, rows, trace, {"task": task, "fold": seed, **audit}


def run(directory, workers):
    results, parameters, refinements = [], [], []
    with ProcessPoolExecutor(workers) as pool:
        for row, coefs, trace, audit in pool.map(
            trial, [(task, i) for task in ARX for i in SEEDS]
        ):
            results.append(row)
            refinements.append(audit)
            parameters.extend(coefs)
            if trace is not None:
                trace.to_csv(directory / "trace.csv", index=False, float_format="%.12g")
    df = pd.DataFrame(results)
    if (directory / "folds.csv").exists():
        scores = pd.read_csv(directory / "folds.csv")
        joined = df.merge(scores, on=["task", "fold"], validate="one_to_one")
        assert len(joined) == len(df)
        np.testing.assert_allclose(joined.learned, joined.ordered, atol=1e-10)
    df.to_csv(directory / "reference.csv", index=False, float_format="%.12g")
    pd.DataFrame(parameters).to_csv(
        directory / "coefficients.csv", index=False, float_format="%.12g"
    )
    pd.DataFrame(refinements).to_csv(
        directory / "refinement.csv", index=False, float_format="%.12g"
    )
    print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument(
        "--export", type=Path, help="Export rows for audit_growth_regimes.py --original"
    )
    parser.add_argument("--failures", action="store_true")
    args = parser.parse_args()
    if args.export:
        export(args.export)
    elif args.failures:
        failures(args.directory, args.workers)
    else:
        run(args.directory, args.workers)
