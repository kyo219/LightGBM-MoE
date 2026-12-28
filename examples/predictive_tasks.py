"""One-step comparisons fixed in bench_results/predictive_em/plan.ja.md."""

import zipfile

import benchmark_tasks
import numpy as np
import pandas as pd
import switching_tasks
from field_tasks import Fold, continuous
from scipy.signal import lfilter

POWER = {
    "electric": (
        "235/individual+household+electric+power+consumption",
        "9f84b46ade8a2d8e1286ec4b2b6c2987a45a755c59f263be3b3b3d10dfbda3ff",
    )
}
MOTOR = (175916, 405403, 633462, 849813, 1057433, 1274708, 1486898)
CASES = ("slope", "weak", "swap", "separate", "stationary", "scale", "iid")
SEEDS = range(612810, 612820)


def _fold(task, num, start, ix, features, target, cuts):
    past = target[ix[:, None] - np.arange(1, 4)]
    if not np.isfinite(np.column_stack([features, past, target[ix]])).all():
        raise ValueError("Incomplete observations")
    return Fold(
        task, num, int(start + ix[cuts[2]]), features, target[ix], past, None, cuts
    )


def motor(*, download=False, dev=False):
    with zipfile.ZipFile(
        switching_tasks.source("sw-791.zip", download=download)
    ) as archive:
        data = pd.read_csv(
            archive.open("MetroPT3(AirCompressor).csv"),
            usecols=["timestamp", "TP3", "Motor_current"],
            parse_dates=["timestamp"],
        )
    ts = data.timestamp
    old = [(a, a + 8000) for a, b in continuous(ts)[:3]]
    for number, start in enumerate(MOTOR):
        if (number < 3) != dev:
            continue
        if any(a < start + 5800 and b > start for a, b in old):
            raise ValueError("Overlap with field benchmark")
        part = data.iloc[start : start + 5800]
        if not part.timestamp.diff().dt.total_seconds()[1:].between(1, 30).all():
            raise ValueError("Broken sequence")
        ix = np.arange(100, 5800)
        yield _fold(
            "motor",
            number,
            start,
            ix,
            part.TP3.to_numpy()[ix - 1, None],
            part.Motor_current.to_numpy(),
            (3000, 3700, 4400),
        )


def electric(*, download=False, dev=False):
    with benchmark_tasks.archive(
        "electric", download=download, sources=POWER
    ) as archive:
        data = pd.read_csv(
            archive.open("household_power_consumption.txt"),
            sep=";",
            na_values="?",
            usecols=[
                "Date",
                "Time",
                "Global_active_power",
                "Global_reactive_power",
                "Voltage",
                "Sub_metering_3",
            ],
        )
    ts = pd.date_range("2006-12-16 17:24", periods=len(data), freq="min")
    target = data.Sub_metering_3.to_numpy()
    power = data[["Global_active_power", "Global_reactive_power", "Voltage"]].to_numpy()
    ok = np.isfinite(power).all(1) & np.isfinite(target)
    for number in range(2) if dev else range(2, 8):
        start = ts.searchsorted(
            pd.Timestamp(year=2007 + number // 2, month=1 + 6 * (number % 2), day=1)
        )
        edge = np.diff(np.r_[0, ok[start : start + 90 * 1440], 0])
        runs = zip(np.flatnonzero(edge == 1), np.flatnonzero(edge == -1), strict=True)
        first = next(a for a, b in runs if b - a >= 7403)
        rows = start + first + np.arange(7403)
        observed = pd.to_datetime(
            data.Date.iloc[rows] + " " + data.Time.iloc[rows],
            format="%d/%m/%Y %H:%M:%S",
        )
        if not np.array_equal(observed.to_numpy(), ts[rows].to_numpy()):
            raise ValueError("Unexpected clock")
        ix = rows[3:]
        x = np.column_stack([power[ix - 1], ts.hour[ix], ts.day_of_week[ix]])
        yield _fold("electric", number, 0, ix, x, target, (4000, 4800, 5600))


def simulated(name, seed):
    if name not in CASES:
        raise ValueError(name)
    rng = np.random.default_rng(seed)
    n = 7605
    shock = rng.normal(size=(n, 6))
    x = lfilter([1], [1, -0.92], shock, axis=0) * np.sqrt(1 - 0.92**2)
    state = np.cumsum(rng.random(n) < (0.5 if name == "iid" else 0.03)) % 2
    noise = rng.normal(size=n)
    slope = 0.4 + state
    sigma = 0.5 + 0.1 * state
    z = (shock[:, 0] + 0.6 * shock[:, 1]) / np.sqrt(1.36)
    if name == "weak":
        slope = 0.8 + 0.55 * state
    elif name == "swap":
        z = shock[np.arange(n), state]
        slope = 1.0
    elif name == "separate":
        sigma = 0.15 + 0.75 * (np.cumsum(rng.random(n) < 0.02) % 2)
    elif name == "stationary":
        slope, sigma = 1.0, 0.55
    elif name == "scale":
        slope, sigma = 1.0, 0.25 + 0.7 * state
    y = lfilter([1], [1, -0.85], slope * z + 0.5 * np.tanh(2 * x[:, 2]) + sigma * noise)
    fold = _fold(name, seed, 0, np.arange(5, n), x[5:], y, (3400, 4400, 5600))
    # Held out from inputs and fit. Name the generating slope (or scale for
    # the variance-only control) after fitting, for the recovery diagnostic.
    if name != "stationary":
        fold.state = state[5:]
    return fold


def durations(y, previous):
    """Additional upstream control. Learn centroids on training levels only."""
    centers = np.linspace(y.min(), y.max(), 3)
    for _ in range(100):
        ids = np.searchsorted((centers[1:] + centers[:-1]) / 2, y)
        new = np.array(
            [
                y[ids == i].mean() if (ids == i).any() else old
                for i, old in enumerate(centers)
            ]
        )
        if np.allclose(centers, new, atol=1e-8, rtol=0):
            break
        centers = new
    state = np.searchsorted((centers[1:] + centers[:-1]) / 2, previous)
    t = np.arange(len(state))
    changed = np.r_[True, np.diff(state) != 0]
    age = t + 1 - np.maximum.accumulate(np.where(changed, t, 0))
    since = [
        t - np.maximum.accumulate(np.where(state == i, t, -1))
        for i in range(len(centers))
    ]
    return np.column_stack([state, age, *since])
