"""Chronological forecasting tasks with evaluation-only state annotations."""

import hashlib
import shutil
import tempfile
import urllib.request
import zipfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from benchmark_tasks import Split

CACHE = Path(__file__).parent / "data_cache" / "switching"
FILES = {
    "sw-791.zip": (
        "https://archive.ics.uci.edu/static/public/791/metropt+3+dataset.zip",
        "aab991a970e58210de853bb8078ce0e63abb4d9412fdc5c79792dae3d8e1721a",
    ),
    "sw-357.zip": (
        "https://archive.ics.uci.edu/static/public/357/occupancy+detection.zip",
        "4ae3f46aa98eedff564a9f6924d1635173e2fd2c816004342a9be93076d3a81a",
    ),
    "sw-rgnp.dta": (
        "https://www.stata-press.com/data/r14/rgnp.dta",
        "93d2c2e57c999ab08148962545e4ecfe4fb0bf87cf52f9cab787efe1d93c9cf8",
    ),
}
SOURCES = {"metro": "sw-791.zip", "metro_current": "sw-791.zip", "office": "sw-357.zip", "gnp": "sw-rgnp.dta"}
REAL = tuple(SOURCES)
CONTROL = ("visible", "latent", "constant")


def verify(path, expected):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"Unexpected data at {path}")


def source(name, *, download=False):
    path = CACHE / name
    url, digest = FILES[name]
    if not path.exists():
        if not download:
            raise FileNotFoundError(f"Missing {path}. Run benchmark_switching.py --download")
        CACHE.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=CACHE) as folder:
            tmp = Path(folder) / name
            with urllib.request.urlopen(url, timeout=180) as response, tmp.open("wb") as f:
                shutil.copyfileobj(response, f)
            verify(tmp, digest)
            tmp.replace(path)
    else:
        verify(path, digest)
    return path


@dataclass
class Series:
    x: np.ndarray
    y: np.ndarray
    state: np.ndarray
    start: np.ndarray
    splits: list

    @property
    def switched(self):
        return (~self.start) & (self.state != np.roll(self.state, 1))


def expanding(edges):
    """The latest training target is observed at the next forecast origin."""
    return [
        Split(
            np.arange(edges[j]),
            np.arange(edges[j], edges[j + 1]),
            [(np.arange(edges[i]), np.arange(edges[i], edges[i + 1])) for i in (j - 2, j - 1)],
            np.arange(edges[j + 1] - edges[j]),
        )
        for j in range(len(edges) - 4, len(edges) - 1)
    ]


def increments(values, sensors, state, breaks):
    # Four complete increments up to the origin, plus one to forecast.
    indices = np.arange(4, len(values) - 1)
    segment = np.cumsum(breaks)
    t = indices[segment[indices - 4] == segment[indices + 1]]
    delta = np.diff(values)
    x = np.column_stack((values[t], delta[t[:, None] - np.arange(1, 5)], sensors[t]))
    return t, x, delta[t], state[t], np.r_[True, np.diff(t) != 1]


@lru_cache(maxsize=1)
def metro():
    import pandas as pd

    with zipfile.ZipFile(source("sw-791.zip")) as z:
        frame = pd.read_csv(
            z.open("MetroPT3(AirCompressor).csv"),
            parse_dates=["timestamp"],
            usecols=["timestamp", "TP3", "Motor_current", "DV_eletric"],
        )
    clock = frame.timestamp.dt
    days = frame.loc[clock.hour.between(8, 15) & clock.month.between(2, 8)]
    data = days.groupby(days.timestamp.dt.month).head(3000)
    dt = data.timestamp.diff().dt.total_seconds()
    t, x, y, state, start = increments(
        data.TP3.to_numpy(), data.Motor_current.to_numpy(), data.DV_eletric.to_numpy(), ~dt.isin([9, 10]).to_numpy()
    )
    month = data.timestamp.dt.month.to_numpy()[t]
    edges = np.searchsorted(month, np.arange(3, 10))
    return Series(x, y, state, start, expanding(edges))


def office():
    import pandas as pd

    with zipfile.ZipFile(source("sw-357.zip")) as z:
        frames = [pd.read_csv(z.open(name), index_col=0) for name in sorted(z.namelist()) if name.endswith(".txt")]
    data = pd.concat(frames, ignore_index=True).sort_values("date")
    minute = pd.to_datetime(data.date).dt.round("min")
    segments = minute.diff().ne(pd.Timedelta(minutes=1)).cumsum()
    data = data.loc[data.groupby(segments).cumcount() % 5 == 0]
    breaks = minute.loc[data.index].diff().ne(pd.Timedelta(minutes=5)).to_numpy()
    _, x, y, state, start = increments(
        data.CO2.to_numpy(), data[["Temperature", "Humidity", "Light"]].to_numpy(), data.Occupancy.to_numpy(), breaks
    )
    return Series(x, y, state, start, expanding(np.linspace(0, len(y), 7, dtype=int)))


def gnp():
    import pandas as pd

    frame = pd.read_stata(source("sw-rgnp.dta")).iloc[1:]
    growth = frame.rgnp.to_numpy(dtype=float)
    t = np.arange(3, len(growth) - 1)
    y = growth[t + 1]
    return Series(
        growth[t[:, None] - np.arange(4)],
        y,
        frame.recession.to_numpy()[t],
        t == 3,
        expanding(len(y) - 20 * np.arange(5, -1, -1)),
    )


def synthetic(name, fold):
    rng = np.random.default_rng(7301 + fold)
    n = 5001
    u, v, z, noise, axis = rng.normal(size=(5, n))
    state = np.cumsum(rng.random(n) < 0.05) % 2
    other = np.cumsum(rng.random(n) < 0.05) % 2
    if name == "constant":
        state[:] = 1
    cue = state if name == "visible" else other
    boundary = (2 * cue - 1) * np.abs(axis) + 0.5 * z
    y = 3 * (2 * state - 1) * u + v + 0.5 * noise
    x = np.column_stack([boundary[1:], u[1:], v[1:], z[1:], u[:-1], v[:-1], y[:-1]])
    split = expanding([800, 1600, 2400, 3200, 4000, 5000])[-1]
    return Series(x, y[1:], state[1:], np.arange(n - 1) == 0, [split])


@lru_cache(maxsize=3)
def load(name, fold):
    if name in CONTROL:
        return synthetic(name, fold)
    if name == "metro_current":
        return metro()
    if name == "metro":
        d = metro()
        return Series(d.x[:, :-1], d.y, d.state, d.start, d.splits)
    if name == "office":
        return office()
    if name == "gnp":
        return gnp()
    raise ValueError(name)
