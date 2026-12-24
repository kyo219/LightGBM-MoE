"""Can two different regressions and their noise levels be recovered from unlabeled states?"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import lightgbm_moe as lgb
import numpy as np
import pandas as pd
from benchmark import CHECKPOINTS, cost, models, predict
from benchmark_switching_scale import (
    KEY,
    SOURCES,
    archive,
    inputs,
    jobs,
    metrics,
    segments,
    source,
)
from report_expert_value import check, read, validate

SEEDS = range(71000, 71016)
CASES = (
    "hidden",
    "mixed",
    "curves",
    "visible",
    "equal",
    "fast",
    "iid",
    "scale",
    "same",
)


def plan():
    return [("synthetic", k, seed) for k in CASES for seed in SEEDS] + [
        j for j in jobs() if j[0] != "synthetic"
    ]


def synthetic(task, seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(9000, 5))
    h = np.cumsum(rng.random(len(x)) < (0.25 if task == "fast" else 0.04)) % 2 == 1
    left = 2 * x[:, 1] + x[:, 2]
    right = -3 * x[:, 1] + x[:, 2]
    if task in ("mixed", "visible"):
        right = 2.5 * np.sign(x[:, 3]) + 1.4 * np.sin(3 * x[:, 2])
    if task == "visible":
        h = x[:, 0] > 0.1
    if task == "curves":
        left = 3 * np.sin(2 * x[:, 2])
        right = np.where(x[:, 3] > 0.2, 3.0, -3.0)
    if task == "iid":
        h = rng.random(len(x)) < 0.5
    if task in ("scale", "same"):
        right = left
    std = np.where(h, 1.0, 0.25) if task not in ("equal", "same") else 0.5
    y = np.where(h, right, left) + std * rng.normal(size=len(x))
    sets = np.split(np.arange(len(x)), [4000, 5000, 7000])
    return x, y, sets, (np.column_stack([left, right]), h), np.zeros(len(x), dtype=bool)


def dataset(job):
    group, task, i = job
    if group == "synthetic":
        return synthetic(task, i)
    x, y, (a, b, c, d, t), _, starts = inputs(job)
    return x, y, (a, np.r_[b, c], d, t), None, starts


def native(x, y, train, cal, test):
    config = (8, 0.1, 20)
    size = cost("moe", config[0])
    offset = y[train].mean()
    boosters = models(
        "moe", config, x[train], y[train] - offset, CHECKPOINTS[-1] // size
    )
    best = np.inf
    last = 0
    for budget in CHECKPOINTS:
        for _ in range(last, budget // size):
            boosters[0].update()
        last = budget // size
        mse = np.mean((predict(boosters, x[cal]) + offset - y[cal]) ** 2)
        if mse < best:
            best = mse
            prediction = predict(boosters, x[test]) + offset
            selected = last
    return prediction, selected


def replay(model, x, y, starts):
    ds = []
    for group in segments(np.arange(len(y)), starts):
        ds.append(model.filter().predict_then_observe(x[group], y[group]))
    return lgb.PredictiveDistribution(
        np.concatenate([d.mean for d in ds]),
        np.vstack([d.probabilities for d in ds]),
        ds[0].scales,
        np.vstack([d.component_means for d in ds]),
    )


def rmse(e):
    return np.sqrt(np.mean(e**2))


def trial(job):
    x, y, (a, v, c, t), truth, starts = dataset(job)
    train = np.r_[a, v]
    assert np.all(np.diff(np.r_[train, c, t]) > 0)
    model = lgb.fit_regimes(
        x[a], y[a], validation=(x[v], y[v]), calibration=(x[c], y[c])
    )
    base = model._model.fit_switching(x[c], y[c])
    shared = replay(base, x[t], y[t], starts[t])
    static = model.predict_distribution(x[t])
    ordered = replay(model, x[t], y[t], starts[t])
    np.testing.assert_allclose(model.predict(x[t]), static.mean)
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "regime.json"
        model.save_model(path)
        restored = lgb.SwitchingRegressor.load_model(path)
        assert restored.selection == model.selection
        after = replay(restored, x[t], y[t], starts[t])
        np.testing.assert_allclose(
            after.component_means, ordered.component_means, atol=1e-9
        )
        np.testing.assert_allclose(
            after.probabilities, ordered.probabilities, atol=1e-9
        )
        np.testing.assert_allclose(after.logpdf(y[t]), ordered.logpdf(y[t]), atol=1e-8)
    moe, rounds = native(x, y, train, c, t)
    row = dict(zip(KEY, job, strict=True))
    row.update(
        test=len(t),
        train=len(train),
        calibration=len(c),
        native=rmse(moe - y[t]),
        rounds=rounds,
    )
    meta = model.selection
    for mode in ("static", "ordered"):
        row[mode + "_gate"] = meta[mode]
        row[mode + "_experts"] = "+".join(meta.get(mode + "_experts", ["shared"]))
        row[mode + "_start"] = meta.get(mode + "_start", "shared")
        row[mode + "_reassigned"] = meta.get(mode + "_reassigned", np.nan)
    row.update(
        persistence=meta["persistence"],
        small=ordered.scales[0],
        large=ordered.scales[-1],
    )
    for name, d in (("shared", shared), ("static", static), ("ordered", ordered)):
        nll, inside, width = metrics(d, y[t])
        row[name] = rmse(d.mean - y[t])
        row[name + "_nll"] = nll.mean()
        row[name + "_coverage"] = inside.mean()
        row[name + "_width"] = width.mean()
    trace = []
    if truth is not None:
        functions, h = truth
        state = h[t]
        switches = np.r_[False, state[1:] != state[:-1]]
        for key, d in (("shared", shared), ("ordered", ordered)):
            row[key + "_switch"] = rmse((d.mean - y[t])[switches])
            row[key + "_steady"] = rmse((d.mean - y[t])[~switches])
        row["switch_n"] = switches.sum()
        if "ordered_experts" in meta:
            flip = False
            if job[1] == "equal":
                means = model.filter().predict_distribution(x[train]).component_means
                flip = rmse(means[:, ::-1] - functions[train]) < rmse(
                    means - functions[train]
                )
            indices = [1, 0] if flip else [0, 1]
            p = ordered.probabilities[:, indices[1]]
            means = ordered.component_means[:, indices]
            row["accuracy"] = 0.5 * (
                (p[state] > 0.5).mean() + (p[~state] <= 0.5).mean()
            )
            row["left_error"] = rmse(means[:, 0] - functions[t, 0])
            row["right_error"] = rmse(means[:, 1] - functions[t, 1])
            if job[1] == "curves" and job[2] == SEEDS.start:
                trace = [
                    {
                        "i": i,
                        "state": int(state[i]),
                        "p": p[i],
                        "u": x[j, 2],
                        "v": x[j, 3],
                        "left": functions[j, 0],
                        "right": functions[j, 1],
                        "fit0": means[i, 0],
                        "fit1": means[i, 1],
                        "prediction": ordered.mean[i],
                        "target": y[j],
                    }
                    for i, j in enumerate(t[:400])
                ]
    return row, trace


def run(root, workers):
    root.mkdir(parents=True, exist_ok=True)
    rows, trace = [], []
    with ProcessPoolExecutor(workers) as pool:
        for r, curves in pool.map(trial, plan()):
            rows.append(r)
            trace.extend(curves)
            if len(rows) % 10 == 0:
                print(len(rows), flush=True)
    pd.DataFrame(rows).to_csv(root / "folds.csv", index=False, float_format="%.16g")
    pd.DataFrame(trace).to_csv(root / "trace.csv", index=False, float_format="%.12g")


def report(root):
    data = read(root / "folds.csv")
    validate(data, plan)
    summary = []
    for (group, task), d in data.groupby(KEY[:2], sort=False):
        w = d.test.to_numpy()
        row = {"task": task, "folds": len(d), "test": w.sum()}
        for arm in ("shared", "native", "static", "ordered"):
            row[arm] = np.sqrt(np.average(d[arm] ** 2, weights=w))
            if arm != "native":
                for suffix in ("_nll", "_coverage", "_width"):
                    row[arm + suffix] = np.average(d[arm + suffix], weights=w)
        row["delta"] = row["ordered"] / row["shared"] - 1
        for col in ("ordered", "ordered_nll"):
            delta = d[col] - d[col.replace("ordered", "shared")]
            row[col + "_wins"] = (delta < -1e-9).sum()
            row[col + "_losses"] = (delta > 1e-9).sum()
        picked = d.ordered_experts != "shared"
        row["separate"] = picked.sum()
        row["temporal"] = (d.ordered_start == "temporal").sum()
        row["reassigned"] = d.ordered_reassigned.mean()
        if group == "synthetic":
            ix = np.random.default_rng(640).integers(len(d), size=(5000, len(d)))
            ratio = (
                rmse_rows(d.ordered.to_numpy()[ix]) / rmse_rows(d.shared.to_numpy()[ix])
                - 1
            )
            row["lo"], row["hi"] = np.quantile(ratio, [0.025, 0.975])
            row["accuracy"] = d.accuracy.mean()
            for key in ("small", "large"):
                row[key] = d[key].mean()
            for key in ("left_error", "right_error"):
                row[key] = rmse(d.loc[picked, key]) if picked.any() else np.nan
            for arm in ("shared", "ordered"):
                for label, count in (
                    ("switch", d.switch_n),
                    ("steady", d.test - d.switch_n),
                ):
                    name = arm + "_" + label
                    row[name] = np.sqrt(np.average(d[name] ** 2, weights=count))
        summary.append(row)
    table = pd.DataFrame(summary)
    table.to_csv(root / "summary.csv", index=False, float_format="%.12g")
    print(table.round(4).to_string(index=False))


def rmse_rows(errors):
    return np.sqrt(np.mean(errors**2, axis=1))


def plot(root):
    import matplotlib.pyplot as plt

    d = read(root / "trace.csv")
    check(len(d) == 400 and d.i.is_unique, "Expected first 400 curve forecasts")
    fig = plt.figure(figsize=(11, 6.8), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=[1.3, 1])
    axs = [
        fig.add_subplot(grid[0, 0]),
        fig.add_subplot(grid[0, 1]),
        fig.add_subplot(grid[1, :]),
    ]
    fig.suptitle(
        "Two regression functions recovered without state labels",
        fontsize=17,
        fontweight="bold",
        color="#132e48",
    )
    colors = ("#00766b", "#b24a21")
    for i, (feature, fn) in enumerate((("u", "left"), ("v", "right"))):
        ax = axs[i]
        z = np.linspace(-3, 3, 1000)
        ax.plot(
            z,
            3 * np.sin(2 * z) if i == 0 else np.where(z > 0.2, 3.0, -3.0),
            color="#192f48",
            lw=1.6,
            ls="--",
            label="True function",
            zorder=4,
        )
        ax.scatter(
            d[feature],
            d["fit" + str(i)],
            s=12,
            color=colors[i],
            alpha=0.55,
            label="Expert prediction",
        )
        ax.set(xlim=(-3, 3), ylim=(-5, 5), yticks=[-3, 0, 3], xlabel=f"Input x{i + 2}")
        ax.set_title(
            ["State A   /   smooth response", "State B   /   threshold response"][i],
            color=colors[i],
            fontweight="bold",
            loc="left",
        )
        ax.legend(loc="lower center", ncol=2, frameon=False, fontsize=9)
    axs[0].set_ylabel("Conditional mean")
    ax = axs[2]
    ax.set_title(
        "Probability of state B before each outcome arrives",
        fontweight="bold",
        loc="left",
        color="#132e48",
    )
    ax.fill_between(
        d.i.to_numpy(),
        0,
        d.state.to_numpy(),
        step="mid",
        color="#f8d1b7",
        label="True state B",
    )
    ax.plot(d.i, d.p, color="#123f64", lw=1.6, label="Forecast")
    ax.set(
        xlim=(0, 399),
        ylim=(-0.04, 1.3),
        yticks=[0, 0.5, 1],
        xlabel="Test row",
        ylabel="Probability",
    )
    ax.legend(loc="upper right", ncol=2, frameon=False, fontsize=9)
    for ax in axs:
        ax.spines[["top", "right", "bottom", "left"]].set_visible(False)
        ax.tick_params(length=0, pad=6, colors="#3b5369")
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    fig.savefig(root / "curves.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if args.download:
        archive("beijing", download=True, sources=SOURCES).close()
        for name in ("sw-791.zip", "sw-357.zip"):
            source(name, download=True)
    if not args.report_only:
        run(args.directory, args.workers)
    report(args.directory)
    if args.plot:
        plot(args.directory)
