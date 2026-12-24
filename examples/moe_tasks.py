"""Shared data, chronological splits and scoring for the published opening study."""

import hashlib
import zipfile
from functools import lru_cache

import numpy as np
import pandas as pd
from switching_tasks import increments, source

KEY = ["group", "task", "fold"]
SIZES = ["train", "validation", "calibration", "test"]


def identity(job, x, y, parts, starts):
    row = dict(zip(KEY, job, strict=True))
    row.update(zip(SIZES, map(len, parts), strict=True))
    digest = hashlib.sha256()
    for ix in parts:
        for values in (ix, x[ix], y[ix], starts[ix]):
            digest.update(np.ascontiguousarray(values))
    row["dataset_sha256"] = digest.hexdigest()
    return row


def synthetic(task, seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(7600, 10))
    a, b, c, d = x.T[:4]
    parts = np.split(np.arange(len(x)), [3000, 3800, 5400])
    common = 0.4 + 1.5 * a - 0.8 * b
    sd = 0.65
    y = common
    if task in ("scale", "persistent"):
        state = np.cumsum(rng.random(len(x)) < 0.045) % 2
        sd = np.where(state, 0.32, 1.25)
        if task == "persistent":
            y = common + np.where(state, 1.7, -2.3) * c
    elif task in ("iid", "iid3"):
        probs = [0.65, 0.35] if task == "iid" else [0.2, 0.35, 0.45]
        state = rng.choice(len(probs), size=len(x), p=probs)
        y = common + np.linspace(-2.1, 2.7, len(probs))[state] * c
        sd = np.linspace(0.35, 1.1, len(probs))[state]
    elif task == "weak":
        y = common + 0.025 * x[:, 2:].sum(axis=1)
    elif task == "curved":
        y = common + 2 * np.sin(2 * d)
    elif task == "late":
        y = common.copy()
        changed = parts[-1][460:]
        y[changed] = 1.5 * c[changed] - 2.6 * d[changed]
    elif task != "single":
        raise ValueError(task)
    y = y + sd * rng.normal(size=len(x))
    return x, y, parts, np.zeros(len(x), bool)


@lru_cache(maxsize=1)
def pressure():
    with zipfile.ZipFile(source("sw-791.zip")) as z:
        frame = pd.read_csv(
            z.open("MetroPT3(AirCompressor).csv"),
            parse_dates=["timestamp"],
            usecols=["timestamp", "TP3", "Motor_current", "DV_eletric"],
        )
    return frame


def sensor(shift, month):
    # Earlier pressure studies used the first 3,000 readings per shift per month.
    f = pressure()
    clock = f.timestamp.dt
    data = f[(clock.hour // 8 == shift) & (clock.month == month)].iloc[12000:20000]
    dt = data.timestamp.diff().dt.total_seconds()
    _, x, y, _, starts = increments(
        data.TP3.to_numpy(),
        data.Motor_current.to_numpy(),
        data.DV_eletric.to_numpy(),
        ~dt.isin([9, 10]).to_numpy(),
    )
    if len(y) < 6800:
        raise ValueError("Short sensor series")
    return x, y, np.split(np.arange(len(x)), [3000, 3800, 5400]), starts


def evaluate(model, x, y, starts, *, chunks=False):
    preds, logp, covered = [], [], []
    max_error = np.zeros(3)
    for ix in np.split(np.arange(len(y)), np.flatnonzero(starts[1:]) + 1):
        d = model.filter().predict_then_observe(x[ix], y[ix])
        preds.append(d.mean)
        lp = d.logpdf(y[ix])
        logp.append(lp)
        pit = d.cdf(y[ix])
        covered.append((pit >= 0.05) & (pit <= 0.95))
        if chunks:
            stream = model.filter()
            offset = 0
            for part in np.array_split(ix, 1 + len(ix) // 47):
                before = stream.predict_distribution(x[part[:1]])
                q = stream.predict_then_observe(x[part], y[part])
                np.testing.assert_allclose(q.mean[0], before.mean[0], atol=1e-10)
                np.testing.assert_allclose(q.std[0], before.std[0], atol=1e-10)
                target = slice(offset, offset + len(part))
                diff = np.column_stack(
                    [
                        q.mean - d.mean[target],
                        q.std - d.std[target],
                        q.logpdf(y[part]) - lp[target],
                    ]
                )
                max_error = np.maximum(max_error, np.abs(diff).max(axis=0))
                offset += len(part)
    if max_error.max() > 1e-8:
        raise ValueError(f"Chunked replay mismatch: {max_error}")
    result = {
        "rmse": np.sqrt(np.mean((np.concatenate(preds) - y) ** 2)),
        "nll": -np.concatenate(logp).mean(),
        "coverage90": np.concatenate(covered).mean(),
    }
    if chunks:
        result.update(
            dict(zip(("max_mean", "max_std", "max_logpdf"), max_error, strict=True))
        )
    return result
