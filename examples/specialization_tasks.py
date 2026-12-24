"""Locked one-step tasks. See bench_results/mean_specialization/plan.ja.md."""

import io
import zipfile

import accuracy_tasks
import benchmark_tasks
import field_tasks
import numpy as np
import pandas as pd

FRESH = ("steel", "zone3", "registered", "beijing")
SOURCES = {
    "steel": accuracy_tasks.EXTRA["steel"],
    "zone3": benchmark_tasks.SOURCES["power"],
    "registered": benchmark_tasks.SOURCES["bike"],
    "beijing": (
        "501/beijing+multi+site+air+quality+data",
        "b04da438b2f331ac0ffd45aebdfec0d20d2367feb5f6948c4b1f7ce1191e33c4",
    ),
}


def _period(task, i, end, features, target, *, start=0, replication=False):
    """A forecast uses the current calendar and strictly previous measurements."""
    n, hold = (300, 200) if task == "beijing" else (1344, 800)
    if replication:
        n, hold = (150, 100) if task == "beijing" else (600, 800)
    t = np.arange(max(start + 3, end - n - 2 * hold - 4000), end)
    x, y = np.asarray(features[t], dtype=float), np.asarray(target[t], dtype=float)
    past = target[t[:, None] - np.arange(1, 4)]
    cuts = tuple(len(t) - n - j * hold for j in (2, 1, 0))
    if cuts[0] < 100 or not np.isfinite(np.column_stack([x, y, past])).all():
        raise ValueError(f"Incomplete {task} fold")
    return field_tasks.Fold(task, i, int(end - n), x, y, past, None, cuts)


def _pollution(a, *, replication=False):
    time = pd.to_datetime(a[["year", "month", "day", "hour"]])
    if not time.diff().iloc[1:].eq(pd.Timedelta(hours=1)).all():
        raise ValueError("Irregular Beijing time index")
    x = np.column_stack([time.dt.hour, time.dt.day_of_week])
    y = a["PM2.5"].to_numpy(dtype=float)
    edges = np.diff(np.r_[0, np.isfinite(y), 0])
    runs = zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True)
    first = 3 if replication else 0
    ranked = sorted(runs, key=lambda r: r[0] - r[1])
    for i, (start, end) in enumerate(ranked[first : first + 3]):
        yield _period("beijing", i, end, x, y, start=start, replication=replication)


def _meter(name, z):
    if name == "steel":
        a = pd.read_csv(z.open("Steel_industry_data.csv"))
        t = pd.to_datetime(a.date, format="%d/%m/%Y %H:%M")
        t += pd.to_timedelta(
            (t.dt.hour.eq(0) & t.dt.minute.eq(0)).astype(int), unit="D"
        )
        t -= pd.Timedelta(minutes=15)
        step = 15
        y, weather = a.Usage_kWh, []
    elif name == "zone3":
        a = pd.read_csv(z.open("Tetuan City power consumption.csv"))
        t = pd.to_datetime(a.DateTime, format="%m/%d/%Y %H:%M")
        step = 10
        y, weather = (
            a["Zone 3  Power Consumption"],
            [a.Temperature.shift(), a.Humidity.shift()],
        )
    else:
        a = pd.read_csv(z.open("hour.csv"))
        t = pd.to_datetime(a.dteday) + pd.to_timedelta(a.hr, unit="h")
        if not t.is_monotonic_increasing or t.duplicated().any():
            raise ValueError("Bad bike timestamps")
        x = np.column_stack(
            [t.dt.hour, t.dt.day_of_week, a.workingday, a.temp.shift(), a.hum.shift()]
        )
        return x, a.registered.to_numpy(dtype=float)
    if not t.diff().iloc[1:].eq(pd.Timedelta(minutes=step)).all():
        raise ValueError("Break in the power series")
    x = np.column_stack([t.dt.day_of_week, t.dt.hour, t.dt.minute, *weather])
    return x, y.to_numpy(dtype=float)


def load(task, *, download=False, replication=False):
    if task not in FRESH:
        if replication:
            raise ValueError("No replication block for this task")
        yield from field_tasks.load(task, download=download)
        return
    with benchmark_tasks.archive(task, download=download, sources=SOURCES) as z:
        if task == "beijing":
            with zipfile.ZipFile(
                io.BytesIO(z.read("PRSA2017_Data_20130301-20170228.zip"))
            ) as sites:
                path = "PRSA_Data_20130301-20170228/PRSA_Data_Changping_20130301-20170228.csv"
                yield from _pollution(
                    pd.read_csv(sites.open(path)), replication=replication
                )
            return
        x, y = _meter(task, z)
        for i in range(3):
            end = 7403 - (2 - i) * 600 if replication else len(y) - (2 - i) * 1344
            yield _period(task, i, end, x, y, replication=replication)
