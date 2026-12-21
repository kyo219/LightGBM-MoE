"""Can residual scale switching recover visible and hidden changes at a fixed mean?"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import lightgbm_moe as lgb
import numpy as np
import pandas as pd
from benchmark_agreement import KEY, SOURCES, STATIONS, _station, archive
from report_expert_value import check, read, validate
from scipy.signal import lfilter
from scipy.special import ndtri
from switching_tasks import load, source

SEEDS = range(68000, 68020)
CASES = ("constant", "visible", "joint", "persistent", "iid", "smooth")
ARMS = ("normal", "gamma", "moving", "static", "filter")


def jobs():
    return [
        *(("synthetic", k, i) for k in CASES for i in SEEDS),
        *(("air", "PM2.5", i) for i in range(len(STATIONS) * 4)),
        *(
            ("sensor", k, i)
            for k in ("metro", "metro_current", "office")
            for i in range(3)
        ),
    ]


def synthetic(task, seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(12000, 5))
    noise = rng.normal(size=len(x))
    state = {
        "visible": x[:, 0] > 0,
        "joint": (x[:, 1] > 0.2) & (x[:, 2] < 0.1),
        "persistent": np.cumsum(rng.random(len(x)) < 0.04) % 2 == 1,
        "iid": rng.random(len(x)) < 0.5,
    }.get(task)
    scale = np.ones(len(x))
    if state is not None:
        scale[state] = 50 if task == "visible" else 6
    elif task == "smooth":
        scale = np.exp(0.55 * x[:, 0])
    y = 100 + scale * noise
    parts = np.split(np.arange(len(x)), [4000, 5000, 6000, 9000])
    return x, y, parts, state


def segments(indices, starts):
    return np.split(indices, np.flatnonzero(starts[indices][1:]) + 1)


def inputs(job):
    group, task, i = job
    state = starts = None
    if group == "synthetic":
        x, y, parts, state = synthetic(task, i)
    elif group == "air":
        site, quarter = divmod(i, 4)
        x, y, q = _station(STATIONS[site])
        k = 12 + quarter
        parts = [
            np.flatnonzero(mask)
            for mask in (
                q < k - 4,
                q == k - 4,
                q == k - 3,
                (q >= k - 2) & (q < k),
                q == k,
            )
        ]
    else:
        data = load(task, 0)
        split = data.splits[i]
        (train, c), (_, d) = split.inner
        a, b = np.split(train, [len(train) * 2 // 3])
        x, y, starts = data.x, data.y, data.start
        parts = [a, b, c, max(segments(d, starts), key=len), split.test]
    if starts is None:
        starts = np.zeros(len(y), dtype=bool)
    return x, y, parts, state, starts


def gamma(x, error, test, variance):
    params = {
        "objective": "gamma",
        "num_threads": 1,
        "num_leaves": 6,
        "learning_rate": 0.2,
        "min_data_in_leaf": 32,
        "verbosity": -1,
        "force_col_wise": True,
    }
    target = error**2 / variance + 1e-6
    booster = lgb.train(params, lgb.Dataset(x, label=target), num_boost_round=32)
    return variance * booster.predict(test, num_threads=1)


def gaussian(residual, variance):
    std = np.sqrt(variance)
    nll = 0.5 * (np.log(2 * np.pi * variance) + residual**2 / variance)
    radius = ndtri(0.95) * std
    return nll, np.abs(residual) <= radius, 2 * radius


def metrics(d, y):
    lo, hi = d.interval()
    np.testing.assert_allclose(d.cdf(lo), 0.05, atol=1e-7)
    np.testing.assert_allclose(d.cdf(hi), 0.95, atol=1e-7)
    return -d.logpdf(y), (lo <= y) & (y <= hi), hi - lo


def trial(job):
    x, y, (a, b, c, d, t), state, starts = inputs(job)
    assert (
        a.max() < b.min()
        and b.max() < c.min()
        and c.max() < d.min()
        and d.max() < t.min()
    )
    base = lgb.fit_experts(
        x[a], y[a], validation=(x[b], y[b]), calibration=(x[c], y[c])
    )
    expected = base.predict(x[t])
    e = y[d] - base.predict(x[d])
    model = base.fit_switching(x[d], y[d])
    variance = max(np.mean(e**2), 1e-24)
    residual = y[t] - expected
    static = model.predict_distribution(x[t])
    np.testing.assert_array_equal(static.mean, expected)
    predicted, ewma = [], []
    for ix in segments(np.arange(len(t)), starts[t]):
        stream = model.filter()
        predicted.append(stream.predict_then_observe(x[t[ix]], y[t[ix]]))
        variances, _ = lfilter(
            [1 / 16], [1, -15 / 16], residual[ix] ** 2, zi=[variance * 15 / 16]
        )
        ewma.append(np.maximum(np.r_[variance, variances[:-1]], variance * 1e-6))
    filtered = lgb.PredictiveDistribution(
        np.concatenate([u.mean for u in predicted]),
        np.vstack([u.probabilities for u in predicted]),
        predicted[0].scales,
    )
    np.testing.assert_allclose(filtered.mean, expected, atol=1e-9, rtol=1e-9)
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "switch.json"
        model.save_model(path)
        restored = lgb.SwitchingRegressor.load_model(path)
        np.testing.assert_allclose(
            restored.predict_distribution(x[t]).std, static.std, rtol=1e-9, atol=1e-9
        )
        assert restored.selection == model.selection
    scores = {
        "normal": gaussian(residual, np.full(len(t), variance)),
        "gamma": gaussian(residual, gamma(x[d], e, x[t], variance)),
        "moving": gaussian(residual, np.concatenate(ewma)),
        "static": metrics(static, y[t]),
        "filter": metrics(filtered, y[t]),
    }
    row = dict(zip(KEY, job, strict=True))
    row.update(
        test=len(t),
        scale_rows=len(d),
        rmse=np.sqrt(np.mean(residual**2)),
        independent=model.selection["static"],
        ordered=model.selection["ordered"],
        persistence=model.selection["persistence"],
    )
    if state is not None:
        high = state[t]
        row.update(low_n=int((~high).sum()), high_n=int(high.sum()))
    for arm, (nll, inside, width) in scores.items():
        assert np.isfinite(nll).all() and (width > 0).all()
        row[arm] = nll.mean()
        row[arm + "_coverage"] = inside.mean()
        row[arm + "_width"] = width.mean()
        if state is not None:
            row[arm + "_low"] = inside[~high].mean()
            row[arm + "_high"] = inside[high].mean()
    traces = []
    for arm, dist in (("static", static), ("filter", filtered)):
        row[arm + "_small"] = dist.scales[0]
        row[arm + "_large"] = dist.scales[-1]
        if state is not None:
            p = (
                dist.probabilities[:, -1]
                if len(dist.scales) > 1
                else np.full(len(t), 0.5)
            )
            row[arm + "_accuracy"] = (
                (p[high] > 0.5).mean() + (p[~high] <= 0.5).mean()
            ) / 2
            if job[2] == SEEDS.start and job[1] == "persistent":
                traces.extend(
                    {
                        "arm": arm,
                        "row": i,
                        "state": int(high[i]),
                        "probability": p[i],
                        "error": residual[i],
                        "std": dist.std[i],
                        "width": scores[arm][2][i],
                    }
                    for i in range(300)
                )
    return row, traces


def summarize(root):
    d = read(root / "folds.csv")
    validate(d, jobs)
    rows = []
    for (group, task), v in d.groupby(KEY[:2], sort=False):
        for arm in ARMS:
            delta = v[arm] - v.normal
            row = {
                "group": group,
                "task": task,
                "arm": arm,
                "folds": len(v),
                "test": v.test.sum(),
                "win": (delta < -1e-9).sum(),
                "loss": (delta > 1e-9).sum(),
                "worst": delta.max(),
                "nll": np.average(v[arm], weights=v.test),
                "delta": np.average(delta, weights=v.test),
            }
            for suffix in ("coverage", "width"):
                values = v[arm + "_" + suffix]
                check(
                    (values > 0).all()
                    if suffix == "width"
                    else values.between(0, 1).all(),
                    "Invalid interval",
                )
                row[suffix] = np.average(values, weights=v.test)
            if group == "synthetic":
                ix = np.random.default_rng(917).integers(len(v), size=(5000, len(v)))
                row["lo"], row["hi"] = np.quantile(
                    delta.to_numpy()[ix].mean(1), [0.025, 0.975]
                )
                if v.low_n.notna().all():
                    for level in ("low", "high"):
                        row[level] = np.average(
                            v[arm + "_" + level], weights=v[level + "_n"]
                        )
                    if arm in ("static", "filter"):
                        row["accuracy"] = v[arm + "_accuracy"].mean()
            rows.append(row)
    report = pd.DataFrame(rows)
    report.to_csv(root / "summary.csv", index=False, float_format="%.12g")
    print(report.pivot(index="task", columns="arm", values="delta").round(4))
    measured = d.loc[d.group != "synthetic"]
    for arm in ("normal", "static", "moving"):
        delta = measured["filter"] - measured[arm]
        print(
            f"Measured splits, filter vs {arm}: "
            f"{(delta < -1e-9).sum()} wins, {(delta.abs() <= 1e-9).sum()} ties, "
            f"{(delta > 1e-9).sum()} losses"
        )
    print(
        report.query("arm == 'filter'")[
            ["task", "win", "loss", "coverage", "low", "high", "accuracy", "worst"]
        ]
        .round(4)
        .to_string(index=False)
    )


def plot(root):
    import matplotlib.pyplot as plt

    d = read(root / "trace.csv")
    f = d[d.arm == "filter"]
    baseline = d[d.arm == "static"]
    row = f.row.to_numpy()
    fig, axes = plt.subplots(
        2,
        1,
        figsize=(10, 5.4),
        sharex=True,
        layout="constrained",
        gridspec_kw={"height_ratios": [1.45, 1]},
    )
    a, b = axes
    for ax in axes:
        ax.set_xlim(0, len(row) - 1)
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", color="#b3b5bd", alpha=0.28)
        ax.set_axisbelow(True)
    a.set_title(
        "A. Predictive interval around the same mean",
        loc="left",
        fontsize=11,
        fontweight="bold",
    )
    radius = f.width.to_numpy() / 2
    a.fill_between(
        row, -radius, radius, color="#96d9d2", alpha=0.85, label="Filtered 90% interval"
    )
    a.plot(
        row,
        baseline.width / 2,
        color="#95745c",
        ls="--",
        lw=1.3,
        label="Independent 90% bounds",
    )
    a.plot(row, -baseline.width / 2, color="#95745c", ls="--", lw=1.3)
    a.scatter(row, f.error, color="#103b51", s=8, label="Observed residual")
    a.set(ylabel="Residual", ylim=(-17, 28))
    a.legend(loc="upper left", ncol=3, fontsize=9, frameon=False)
    b.set_title(
        "B. Probability of high variance before each observation",
        loc="left",
        fontsize=11,
        fontweight="bold",
    )
    b.fill_between(
        row,
        0,
        f.state.to_numpy(),
        step="mid",
        color="#f5d9be",
        label="True high-variance state",
    )
    b.plot(
        row, baseline.probability, color="#95745c", ls="--", lw=1.4, label="Independent"
    )
    b.plot(row, f.probability, color="#00665e", lw=1.8, label="Filtered")
    b.set(
        xlabel="Test row",
        ylabel="Probability",
        ylim=(-0.03, 1.33),
        yticks=[0, 0.25, 0.5, 0.75, 1],
    )
    b.legend(loc="upper left", ncol=3, fontsize=9, frameon=False)
    fig.savefig(root / "latent.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    if args.download:
        archive("beijing", download=True, sources=SOURCES).close()
        for name in ("sw-791.zip", "sw-357.zip"):
            source(name, download=True)
    if not args.report_only:
        args.directory.mkdir(parents=True, exist_ok=True)
        results, trace = [], []
        with ProcessPoolExecutor(args.workers) as pool:
            for record, curves in pool.map(trial, jobs()):
                results.append(record)
                trace.extend(curves)
                if len(results) % 10 == 0:
                    print(len(results), flush=True)
        pd.DataFrame(results).to_csv(
            args.directory / "folds.csv", index=False, float_format="%.16g"
        )
        pd.DataFrame(trace).to_csv(
            args.directory / "trace.csv", index=False, float_format="%.12g"
        )
    summarize(args.directory)
    if args.plot:
        plot(args.directory)
