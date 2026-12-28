"""Annual one-step density forecasts of observed daily changes, using local CSVs only.

The Yahoo Finance close series (^GSPC and ^VIX, 2010-01-01 to 2024-12-31
exclusive) use the cache in benchmark_data.py. Every return is forecast once
in 2018–24. Each year uses the prior year for calibration, the two years before
that for validation and all earlier rows for training. No regime labels exist.
The two series share calendar shocks and the annual fits share training data.
"""

import argparse
import hashlib
from copy import copy
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm_moe import _growing_train as training
from lightgbm_moe import growing
from lightgbm_moe._growing_memory import design, prepare
from lightgbm_moe._switching import PredictiveDistribution

CACHE = Path(__file__).resolve().parent / "data_cache"
FILES = {
    "sp500_GSPC": "cc45e062bade6034c5b8914f60c9af9076aad3e9e3b990738abccd2b5d2190de",
    "vix_VIX": "cb841de3663120bc1b3ce404e6cd7ffe2746b34fd10d6f4d81a59180cf30d29e",
}
YEARS = range(2018, 2025)
METHODS = ("filter", "reset", "root")


def features(close):
    """Target 100 Δlog(close), with signed lag one and previous 20-day RMS."""
    r = 100 * np.diff(np.log(close))
    past = np.lib.stride_tricks.sliding_window_view(r[:-1], 20)
    return np.column_stack([past[:, -1], np.sqrt((past**2).mean(1))]), r[20:]


def load(folder, name):
    path = folder / f"{name}.csv"
    if hashlib.sha256(path.read_bytes()).hexdigest() != FILES[name]:
        raise ValueError(f"Changed cache file {path}")
    frame = pd.read_csv(path, parse_dates=["Date"], converters={1: float})
    x, y = features(frame.iloc[:, 1].to_numpy())
    return x, y, frame.Date.dt.year.to_numpy()[21:]


def split(years, year):
    bounds = np.searchsorted(years, [year - 3, year - 1, year, year + 1])
    return np.split(np.arange(bounds[-1]), bounds[:-1])


def replay(model, x, y):
    """Reset only the gate. Keep causal lags, emissions and revisions identical."""
    stream = model.filter()
    filtered, reset = [], []
    for i in range(len(y)):
        row = slice(i, i + 1)
        # The copy only issues a forecast. Both forecasts precede the label.
        independent = copy(stream)
        independent._previous = None
        filtered.append(stream.predict_distribution(x[row]))
        reset.append(independent.predict_distribution(x[row]))
        stream.observe(x[row], y[row])
    return growing._join(filtered), growing._join(reset), stream.history


def trial(x, y, parts):
    a, v, c, t = parts
    valid, cal = (x[v], y[v]), (x[c], y[c])
    model = growing.fit(x[a], y[a], validation=valid, calibration=cal)
    # Refit the same one-state trunk on all available rows at its original
    # early-stop length. Retain its validation noise scale and disable births.
    z, response, (zv, target), (zc, _) = prepare(x[a], y[a], valid, cal, model._lag)
    root = training._root(z, response, zv, target)
    if root.lengths() != [model.history[0]["trees"]]:
        raise ValueError("Root budget changed")
    root, _ = training._finalize(
        root,
        np.vstack([z, zv, zc]),
        y[np.r_[a, v, c]],
        train_size=len(a),
        length=model.history[0]["trees"],
    )
    means = root.means(design(x[t], model._lag, y=y[t]))
    baseline = PredictiveDistribution(means[:, 0], np.ones_like(means), root.scales)
    filtered, reset, history = replay(model, x[t], y[t])
    row = {
        "train": len(a),
        "validation": len(v),
        "calibration": len(c),
        "test": len(t),
        "experts": model.n_experts,
        "stay": model.persistence,
        "refit_rounds": len(model.history[-1]["movement"]),
        "revisions": sum(e["accepted"] for e in history),
    }
    for name, d in zip(METHODS, [filtered, reset, baseline], strict=True):
        pit = d.cdf(y[t])
        row[name + "_nll"] = -d.logpdf(y[t]).mean()
        row[name + "_rmse"] = np.sqrt(np.mean((d.mean - y[t]) ** 2))
        row[name + "_coverage90"] = ((pit >= 0.05) & (pit <= 0.95)).mean()
    return row


def summarize(scores):
    keys = scores.set_index(["series", "year"]).index
    if not keys.is_unique or set(keys) != {(s, y) for s in FILES for y in YEARS}:
        raise ValueError("Expected all annual folds")
    rows = []
    for name, group in scores.groupby("series"):
        if not group.dataset_sha256.eq(FILES[name]).all():
            raise ValueError("Input fingerprint mismatch")
        count = group.test.to_numpy()
        for method in METHODS:
            nll, rmse, coverage = (
                group[f"{method}_{key}"].to_numpy()
                for key in ("nll", "rmse", "coverage90")
            )
            if (
                not np.isfinite([count, nll, rmse, coverage]).all()
                or (count <= 0).any()
                or (rmse < 0).any()
                or ((coverage < 0) | (coverage > 1)).any()
            ):
                raise ValueError("Invalid annual score")
            rows.append(
                {
                    "series": name,
                    "method": method,
                    "test": count.sum(),
                    "nll": np.average(nll, weights=count),
                    "rmse": np.sqrt(np.average(rmse**2, weights=count)),
                    "coverage90": np.average(coverage, weights=count),
                }
            )
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--output", type=Path, default=Path("growing-output"))
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "observed.csv"
    if not args.report:
        rows = []
        for name, digest in FILES.items():
            x, y, years = load(args.cache, name)
            for year in YEARS:
                result = trial(x, y, split(years, year))
                rows.append(
                    dict(series=name, year=year, dataset_sha256=digest, **result)
                )
                print(name, year, flush=True)
        pd.DataFrame(rows).to_csv(path, index=False)
    summary = summarize(pd.read_csv(path))
    summary.to_csv(args.output / "observed_summary.csv", index=False)
    print(summary.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
