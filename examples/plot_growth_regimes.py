"""Recompute the first hidden four-state fit and check its forecasts independently."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import lightgbm_moe as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from benchmark_growth_regimes import SEEDS, rmse, synthetic
from lightgbm_moe import _regime_growth as growth
from matplotlib.colors import ListedColormap
from scipy.optimize import linear_sum_assignment
from scipy.special import logsumexp
from scipy.stats import norm


def verify(model, x, y):
    # Reconstruct all conditional predictions from the saved linear models
    # and Bayes' rule, independently of the parallel forward/smoothing code.
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "model.json"
        model.save_model(path)
        record = json.loads(path.read_text())["ordered"]["model"]
        restored = lgb.AdaptiveRegimeRegressor.load_model(path)
    assert record["forests"] == [None] * 4
    beta, scales = np.array(record["beta"]), np.array(record["scales"])
    z = (x - record["center"]) / record["scale"]
    means = z @ beta[1:] + beta[0]
    p = np.asarray(record["initial"])
    transition = np.asarray(record["transition"])
    density = norm.logpdf(y[:, None], loc=means, scale=scales)
    prior = np.empty_like(means)
    score = np.empty(len(y))
    for i, likelihood in enumerate(density):
        prior[i] = p
        joint = likelihood + np.log(p)
        score[i] = logsumexp(joint)
        p = np.exp(joint - score[i]) @ transition
    mean = (prior * means).sum(1)
    variance = prior @ (scales**2) + (prior * (means - mean[:, None]) ** 2).sum(1)
    dist = restored.filter().predict_then_observe(x, y)
    for a, b in [
        (prior, dist.probabilities),
        (mean, dist.mean),
        (variance, dist.variance),
        (score, dist.logpdf(y)),
    ]:
        np.testing.assert_allclose(a, b, atol=1e-10, rtol=1e-10)
    return dist


def plot(root):
    seed = SEEDS.start
    x, y, (a, v, c, t), (_, state), _ = synthetic("hidden_slopes4", seed)
    changes = []

    class Trace(growth._Search):
        def _proposal(self, *args, r, rounds):
            result, event = super()._proposal(*args, r=r, rounds=rounds)
            if (
                result is not None
                and event["action"] == "split"
                and event["mode"] == "markov"
            ):
                # Match labels to minimize the count of changed assignments.
                # Experts are sorted by their new scales after each fit.
                after = result.membership
                before_label = np.argmax(r, axis=1)
                after_label = np.argmax(after, axis=1)
                k = r.shape[1]
                contingency = np.zeros((k, k), dtype=int)
                np.add.at(contingency, (before_label, after_label), 1)
                _, order = linear_sum_assignment(-contingency)
                changed = len(r) - contingency[np.arange(k), order].sum()
                variation = 0.5 * np.abs(r - after[:, order]).sum(axis=1).mean()
                changes.append(
                    (
                        event,
                        {
                            "states": k,
                            "rows": len(r),
                            "changed": changed,
                            "fraction": changed / len(r),
                            "mean_tv": variation,
                        },
                    )
                )
            return result, event

    with patch.object(growth, "_Search", Trace):
        model = lgb.fit_adaptive_regimes(
            x[a], y[a], validation=(x[v], y[v]), calibration=(x[c], y[c])
        )
    accepted = [stats for event, stats in changes if event["accepted"]]
    pd.DataFrame(accepted).to_csv(
        root / "reassignment.csv", index=False, float_format="%.12g"
    )
    d = verify(model, x[t], y[t])
    print(model.selection, rmse(d.mean - y[t]), -d.logpdf(y[t]).mean())
    if (root / "folds.csv").exists():
        folds = pd.read_csv(root / "folds.csv")
        row = folds[(folds.task == "hidden_slopes4") & (folds.fold == seed)].iloc[0]
        np.testing.assert_allclose(
            [rmse(d.mean - y[t]), -d.logpdf(y[t]).mean()],
            [row.ordered, row.ordered_nll],
        )
    prob = d.probabilities
    records = pd.DataFrame(prob, columns=[f"p{i}" for i in range(4)])
    records.insert(0, "state", state[t])
    records.insert(0, "row", np.arange(len(t)))
    records.to_csv(root / "trace.csv", index=False, float_format="%.10g")

    colors = ["#2260AA", "#0D887D", "#CD7825", "#A63C60"]
    ink, soft = "#172B3F", "#536577"
    fig = plt.figure(figsize=(12, 7.0), facecolor="white")
    fig.text(
        0.06,
        0.935,
        "Four hidden regressions, learned from one expert",
        weight="bold",
        size=21,
        color=ink,
    )
    fig.text(
        0.06,
        0.887,
        "Each panel varies the same input. Other features are fixed at zero. Dashed lines show the true functions.",
        size=11,
        color=soft,
    )
    grid = np.zeros((101, x.shape[1]))
    grid[:, 1] = np.linspace(-2, 2, len(grid))
    curves = model.filter().predict_distribution(grid).component_means
    slopes = (curves[-1] - curves[0]) / 4
    truth = [-4, -1.3, 1.3, 4]
    for j, color in enumerate(colors):
        ax = fig.add_axes([0.063 + j * 0.232, 0.533, 0.199, 0.243])
        ax.set_facecolor("#F4F7FA")
        ax.axhline(0, color="#DFE6EC", lw=1)
        ax.axvline(0, color="#DFE6EC", lw=1)
        ax.plot(grid[:, 1], curves[:, j], lw=4, color=color)
        ax.plot(grid[:, 1], grid[:, 1] * truth[j], color=ink, ls=(0, (3, 3)), lw=1.4)
        ax.set(xlim=(-2, 2), ylim=(-8.5, 8.5), xticks=[-2, 0, 2], yticks=[-8, 0, 8])
        ax.tick_params(length=0, colors=soft, labelsize=9, pad=5)
        ax.spines[:].set_visible(False)
        ax.set_title(
            f"Expert {j + 1}     slope {slopes[j]:+.2f}",
            loc="left",
            color=color,
            weight="bold",
            pad=11,
            fontsize=12,
        )
        fig.text(
            0.063 + j * 0.232,
            0.461,
            f"Noise SD   {d.scales[j]:.2f}   (true {0.3 + 0.2 * j:.1f})",
            size=10,
            color=soft,
        )

    fig.text(
        0.06,
        0.37,
        "Which expert will predict the next observation?",
        size=15,
        color=ink,
        weight="bold",
    )
    n = 360
    truth_ax = fig.add_axes([0.146, 0.285, 0.812, 0.038])
    truth_ax.imshow(
        state[t[:n]][None, :],
        aspect="auto",
        interpolation="nearest",
        cmap=ListedColormap(colors),
        vmin=0,
        vmax=3,
        extent=(0, n, 0, 1),
    )
    truth_ax.set_axis_off()
    fig.text(0.06, 0.297, "True state", size=10, color=ink)
    ax = fig.add_axes([0.146, 0.103, 0.812, 0.163])
    ax.stackplot(
        np.arange(n + 1),
        np.vstack([prob[:n], prob[n - 1]]).T,
        colors=colors,
        step="post",
    )
    ax.set(
        xlim=(0, n),
        ylim=(0, 1),
        yticks=[0, 1],
        yticklabels=["0", "1"],
        xticks=np.arange(0, n + 1, 60),
    )
    ax.tick_params(length=0, colors=soft, pad=5)
    ax.spines[:].set_visible(False)
    fig.text(0.06, 0.177, "Forecast\nprobability", size=10, color=ink)
    fig.text(
        0.146,
        0.024,
        "Test row   /   Probabilities use only earlier outcomes. A change is often visible to the model one or more rows late.",
        size=10,
        color=soft,
    )
    fig.savefig(root / "recovery.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    plot(parser.parse_args().directory)
