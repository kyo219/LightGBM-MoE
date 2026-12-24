"""One-step UCI tasks. Keep actual operating conditions out of all designs."""

import hashlib
import itertools
import zipfile
from dataclasses import dataclass

import benchmark_tasks
import numpy as np
import pandas as pd
import switching_tasks

ARCHIVES = {
    "hydraulic": (
        "447/condition+monitoring+of+hydraulic+systems",
        "24128aad2ee45eea7e6b63ebbd9992cdf25d0483a2cebefbfc13bc69079af1f2",
    ),
    "home": (
        "374/appliances+energy+prediction",
        "2fccf354445d886e7917620b0195db1f3e3e34d5a067a93b844694a4c561255a",
    ),
    "seoul": (
        "560/seoul+bike+sharing+demand",
        "139e9908f0a3544bb222386855c9ce107e96467306bb8e4ce936aab59e7baac4",
    ),
}
LENGTH = {"hydraulic": 200, "metro": 1800, "office": 1800, "home": 1800, "seoul": 1200}
LABELLED = {"hydraulic", "metro", "office"}


@dataclass
class Fold:
    name: str
    number: int
    origin: int
    x: np.ndarray
    y: np.ndarray
    lag: np.ndarray
    state: np.ndarray | None
    cuts: tuple[int, int, int]

    def fingerprint(self):
        digest = hashlib.sha256()
        for a in (self.cuts, self.x, self.y, self.lag, self.state):
            if a is not None:
                digest.update(np.asarray(a, dtype="<f8").tobytes())
        return digest.hexdigest()


def windows(name, x, y, state=None, *, within_cycle=False, offset=0, segment=None):
    """x is measured at the response timestamp, except for early-cycle readings."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    test = LENGTH[name]
    hold = 300 if name == "hydraulic" else 800
    runs = range(3) if segment is None else [segment]
    for number in runs:
        end = len(y) - (2 - number) * test if segment is None else len(y)
        start = max(3, end - test - 2 * hold - 4000)
        t = np.arange(start, end)
        target = y[t]
        lag = y[t[:, None] - np.arange(1, 4)]
        features = x[t if within_cycle else t - 1]
        cuts = tuple(len(t) - test - i * hold for i in (2, 1, 0))
        labels = None if state is None else np.asarray(state, dtype=float)[t]
        if (
            cuts[0] < 100
            or not np.isfinite(np.column_stack([features, target, lag])).all()
        ):
            raise ValueError(f"Too few observations or invalid data for {name}")
        if (labels is not None) != (name in LABELLED) or (
            labels is not None and not np.isin(labels, [0, 1]).all()
        ):
            raise ValueError("Missing or invalid operating state")
        yield Fold(
            name, number, offset + end - test, features, target, lag, labels, cuts
        )


def continuous(time):
    """Rank continuous segments by length, breaking ties by original index."""
    dt = time.diff().dt.total_seconds().to_numpy()
    edges = np.r_[0, np.flatnonzero((dt <= 0) | (dt > 30)), len(time)]
    return sorted(itertools.pairwise(edges), key=lambda ab: ab[0] - ab[1])


def _meter(source, name, seconds):
    with source.open(f"{name}.txt") as f:
        values = pd.read_csv(
            f, sep="\t", header=None, usecols=range(*seconds)
        ).to_numpy()
    return values.mean(axis=1)


def load(name, *, download=False):
    if name in ARCHIVES:
        archive = benchmark_tasks.archive(name, download=download, sources=ARCHIVES)
    else:
        archive = zipfile.ZipFile(
            switching_tasks.source(switching_tasks.SOURCES[name], download=download)
        )
    with archive as z:
        if name == "hydraulic":
            x = np.column_stack(
                [
                    _meter(z, sensor, (0, 10 * frequency))
                    for sensor, frequency in (
                        ("PS1", 100),
                        ("PS2", 100),
                        ("EPS1", 100),
                        ("TS1", 1),
                        ("VS1", 1),
                    )
                ]
            )
            y = _meter(z, "FS1", (100, 600))
            leakage = pd.read_csv(z.open("profile.txt"), sep="\t", header=None)[2]
            yield from windows(name, x, y, leakage > 0, within_cycle=True)
        elif name == "metro":
            frame = pd.read_csv(
                z.open("MetroPT3(AirCompressor).csv"),
                usecols=[
                    "timestamp",
                    "TP3",
                    "Oil_temperature",
                    "Motor_current",
                    "DV_eletric",
                ],
                parse_dates=["timestamp"],
            )
            for i, (start, end) in enumerate(continuous(frame.timestamp)[:3]):
                if end - start < 8000:
                    raise ValueError("Incomplete compressor segment")
                d = frame.iloc[start : start + 8000]
                yield from windows(
                    name,
                    d[["Oil_temperature", "Motor_current"]],
                    d.TP3,
                    d.DV_eletric,
                    offset=int(start),
                    segment=i,
                )
        elif name == "office":
            d = pd.read_csv(z.open("datatest2.txt"), index_col=0, parse_dates=["date"])
            if not d.date.diff().dt.total_seconds()[1:].between(59, 61).all():
                raise ValueError("Break in the office series")
            yield from windows(
                name, d[["Temperature", "Humidity", "Light"]], d.CO2, d.Occupancy
            )
        elif name == "home":
            d = pd.read_csv(z.open("energydata_complete.csv"), parse_dates=["date"])
            if not d.date.diff().iloc[1:].eq(pd.Timedelta(minutes=10)).all():
                raise ValueError("Break in the household series")
            x = d[["lights", "T1", "RH_1", "T2"]].assign(
                hour=d.date.dt.hour, weekday=d.date.dt.dayofweek
            )
            yield from windows(name, x, d.Appliances)
        else:
            d = pd.read_csv(z.open("SeoulBikeData.csv"), encoding="latin1")
            time = pd.to_datetime(d.Date, format="%d/%m/%Y") + pd.to_timedelta(
                d.Hour, unit="h"
            )
            if not time.diff().iloc[1:].eq(pd.Timedelta(hours=1)).all():
                raise ValueError("Break in the Seoul series")
            x = d[
                [
                    "Temperature(°C)",
                    "Humidity(%)",
                    "Rainfall(mm)",
                    "Snowfall (cm)",
                    "Hour",
                ]
            ].assign(weekday=time.dt.dayofweek)
            yield from windows(name, x, d["Rented Bike Count"])
