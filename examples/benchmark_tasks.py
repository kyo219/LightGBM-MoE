"""Pinned UCI regression tasks and leakage-aware outer and inner splits."""

import hashlib
import io
import itertools
import urllib.request
import zipfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

CACHE = Path(__file__).parent / "data_cache" / "uci"
SOURCES = {
    "bike": ("275/bike+sharing+dataset", "b70182d0d0508e9abbb79306ce5c0cec34869000f8220175ac83d11dbe845401"),
    "power": (
        "849/power+consumption+of+tetouan+city",
        "3c4bf684161180937043a9fb65701a83d44b740b0d42f0492b6e7aec57ddbbfe",
    ),
    "turbine": (
        "551/gas+turbine+co+and+nox+emission+data+set",
        "55fdb1acc25f05bd9c77aac285c424e9154ffb0dbf1bbadb56b69a1142231295",
    ),
    "concrete": (
        "165/concrete+compressive+strength",
        "dad85d14de8aee4e07479daa774e6b569a313715b71a3b92c95a07cf91c2c9a7",
    ),
    "airfoil": ("291/airfoil+self+noise", "5c7767ba53ad827d3f48ba1eb9434117f4892df8f10bc4c99e118a9e8a7ae07c"),
    "plant": ("294/combined+cycle+power+plant", "cc7b2a4977c0a44e8221c91d9a7e5746b3c68186cff7e5c61c70af6432b98c7a"),
}
# Kept out of the original six-task aggregate and its default CLI.
AUDIT = {
    "abalone": ("1/abalone", "755a6a67c5b266961a3f149ea13be2cfb6e6c727e48cee3c83bc0b4526210ee4"),
    "wine": ("186/wine+quality", "3ed56667f4b828242bd732d7d1dd7f2861e54432239d7fa63877014cbb0304d4"),
    "yacht": ("243/yacht+hydrodynamics", "aa52b68f88c4bb552187a53ef4c5753fa178f6a36035a3771c5bc04e078487ac"),
}
CONTROLS = ("switch", "rare", "smooth", "hidden", "null")
TASKS = (*SOURCES, *CONTROLS)


def archive(name, download=False, *, sources=None):
    catalog = (AUDIT if name in AUDIT else SOURCES) if sources is None else sources
    source, expected = catalog[name]
    path = CACHE / (source.split("/")[0] + ".zip")
    if path.exists():
        data = path.read_bytes()
    elif download:
        with urllib.request.urlopen(f"https://archive.ics.uci.edu/static/public/{source}.zip", timeout=90) as response:
            data = response.read()
    else:
        script = "benchmark.py" if sources is None else "benchmark_single.py"
        raise FileNotFoundError(f"Missing {path}. Run {script} --download first.")
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Unexpected UCI archive for {name}. Check for upstream changes before comparing results.")
    if not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return zipfile.ZipFile(io.BytesIO(data))


@dataclass
class Split:
    train: np.ndarray
    test: np.ndarray
    inner: list
    blocks: np.ndarray


@dataclass
class Task:
    x: np.ndarray
    y: np.ndarray
    splits: list
    naive: dict
    rare: np.ndarray | None = None


def grouped(values, keys):
    _, group = np.unique(keys, axis=0, return_inverse=True)
    group = group.ravel()
    fold = (np.random.default_rng(917).permutation(group.max() + 1) % 5)[group]
    splits = []
    for i in range(5):
        train = np.flatnonzero(fold != i)
        test = np.flatnonzero(fold == i)
        inner = [(train[fold[train] != j], np.flatnonzero(fold == j)) for j in ((i + 1) % 5, (i + 2) % 5)]
        splits.append(Split(train, test, inner, group[test]))
    return Task(values[:, :-1], values[:, -1], splits, {})


def rolling(clock, edges, horizon, validation, block):
    """All boundaries and lead times refer to target timestamps, not row offsets."""
    splits = []
    for start, end in itertools.pairwise(edges):
        train = np.flatnonzero(clock < start - horizon)
        test = np.flatnonzero((clock >= start) & (clock < end))
        inner = []
        for i in (2, 1):
            left = start - horizon - i * validation
            fit = np.flatnonzero(clock < left - horizon)
            valid = np.flatnonzero((clock >= left) & (clock < left + validation))
            inner.append((fit, valid))
        splits.append(Split(train, test, inner, (clock[test] - start) // block))
    return splits


def demand(stamps, counts, bike):
    units = 1 if bike else 6
    steps = (24, 48, 168, 336) if bike else (1, 2, 24, 168)
    clock = ((stamps - stamps[0]) / np.timedelta64(60 // units, "m")).astype(int)
    if not (np.diff(clock) > 0).all():
        raise ValueError("Expected strictly increasing timestamps")
    history = np.full(clock[-1] + 1, np.nan)
    history[clock] = counts
    indices = clock[:, None] - units * np.array(steps)
    keep = (indices >= 0).all(axis=1) & np.isfinite(history[np.maximum(indices, 0)]).all(axis=1)
    lags = history[indices[keep]]
    dates = stamps[keep]
    day = dates.astype("datetime64[D]").astype(int)
    month = dates.astype("datetime64[M]").astype(int) % 12 + 1
    tod = dates.astype("datetime64[m]").astype(int) % 1440
    x = np.column_stack([month, (day + 3) % 7, tod, lags])
    week = 7 * 24 * units
    naive = {"weekly": lags[:, steps.index(168)]}
    if bike:
        bounds = np.array(["2012-01", "2012-04", "2012-07", "2012-10", "2013-01"], dtype="datetime64[M]")
        edges = ((bounds.astype("datetime64[h]") - stamps[0]) / np.timedelta64(1, "h")).astype(int)
    else:
        edges = clock[-1] + 1 - np.arange(4, -1, -1) * 6 * week
        naive["recent"] = lags[:, 0]
    splits = rolling(clock[keep], edges, steps[0] * units, 4 * week, week)
    return Task(x, counts[keep], splits, naive)


def load_grouped(name, z):
    if name == "abalone":
        a = np.loadtxt(z.open("abalone.data"), dtype=str, delimiter=",")
        values = np.column_stack([a[:, 0] == "M", a[:, 0] == "F", a[:, 1:].astype(float)])
        return grouped(values, values[:, :-1])
    if name == "wine":
        batches = []
        for color in ("red", "white"):
            a = np.loadtxt(z.open(f"winequality-{color}.csv"), delimiter=";", skiprows=1)
            batches.append(np.column_stack([np.full(len(a), color == "white"), a]))
        values = np.vstack(batches)
        return grouped(values, values[:, :-1])
    if name == "yacht":
        a = np.loadtxt(z.open("yacht_hydrodynamics.data"))
        return grouped(a, a[:, :5])
    if name == "airfoil":
        a = np.loadtxt(z.open("airfoil_self_noise.dat"))
        return grouped(a, a[:, 1:4])
    if name == "concrete":
        import xlrd

        sheet = xlrd.open_workbook(file_contents=z.read("Concrete_Data.xls")).sheet_by_index(0)
        a = np.array([sheet.row_values(i) for i in range(1, sheet.nrows)], dtype=float)
        return grouped(a, a[:, :7])
    if name == "plant":
        import openpyxl

        book = openpyxl.load_workbook(io.BytesIO(z.read("CCPP/Folds5x2_pp.xlsx")), read_only=True)
        try:
            a = np.array(list(book.worksheets[0].iter_rows(min_row=2, values_only=True)), dtype=float)
        finally:
            book.close()
        return grouped(a, a[:, :-1])
    raise ValueError(name)


EXTRA_TARGETS = {
    "casual": ("bike", 14),
    "registered": ("bike", 15),
    "zone2": ("power", 7),
    "zone3": ("power", 8),
    "co": ("turbine", 9),
}


def load(name):
    # Use only the selected target for past demand, never totals or other zones.
    name, target = EXTRA_TARGETS.get(name, (name, None))
    with archive(name) as z:
        if name == "bike":
            a = np.loadtxt(z.open("hour.csv"), dtype=str, delimiter=",", skiprows=1, usecols=(1, 5, target or 16))
            stamps = a[:, 0].astype("datetime64[D]") + a[:, 1].astype("timedelta64[h]")
            return demand(stamps, a[:, 2].astype(float), True)
        if name == "power":
            a = np.loadtxt(z.open(z.namelist()[0]), dtype=str, delimiter=",", skiprows=1, usecols=(0, target or 6))
            stamps = np.array([datetime.strptime(t, "%m/%d/%Y %H:%M") for t in a[:, 0]], dtype="datetime64[m]")
            return demand(stamps, a[:, 1].astype(float), False)
        if name == "turbine":
            years = [np.loadtxt(z.open(f"gt_{y}.csv"), delimiter=",", skiprows=1) for y in range(2011, 2016)]
            values = np.vstack(years)
            edges = np.cumsum([len(a) for a in years])[1:]
            splits = rolling(np.arange(len(values)), edges, 1, 1500, 168)
            return Task(values[:, :9], values[:, target or 10], splits, {})
        return load_grouped(name, z)


def control(name, seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(5000, 6))
    boundary = x[:, 0] - 0.5 * x[:, 3]
    state = boundary > 0
    if name == "rare":
        state = x[:, 0] > 1.96
    elif name == "hidden":
        state = rng.random(len(x)) < 0.5
    slope = np.where(state, 3.0, -3.0)
    if name == "smooth":
        slope = 3 * np.tanh(boundary)
    elif name == "null":
        slope = 3.0
    y = slope * x[:, 1] + x[:, 2] + rng.normal(scale=0.5, size=len(x))
    splits = rolling(np.arange(len(y)), [4000, 5000], 0, 800, 1)
    return Task(x, y, splits, {}, state if name == "rare" else None)
