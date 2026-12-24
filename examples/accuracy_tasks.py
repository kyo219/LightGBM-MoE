"""Paired data for the public fit_moe vs single LightGBM benchmark."""

import io
import zipfile
from functools import lru_cache

import benchmark_tasks as tab
import moe_tasks
import numpy as np
import pandas as pd
import switching_tasks as series

EXTRA = {
    "mpg": (
        "9/auto+mpg",
        "5fc1507522b73b8050d3aa45df51eefe1b666ae5f428a5f1347b6483339f1003",
    ),
    "heat": (
        "242/energy+efficiency",
        "499441eee27929a4b00417f58fd8c63c9cc14b8a71520cd0dd27fcb626738351",
    ),
    "estate": (
        "477/real+estate+valuation+data+set",
        "aa437bdac3ca23200258a0a58d251c0af90651aeaf7c7a07aaa714f0f9f25e2c",
    ),
    "auto": (
        "10/automobile",
        "0360d2379d2d505540f0c43bfe0ada96244ad2662faf9dada1629824948294ec",
    ),
    "rent": (
        "183/communities+and+crime",
        "f0dcda420cdecc4dcf58939f6e6e637969d14ac8f95da1abde495088714c5038",
    ),
    "naval": (
        "316/condition+based+maintenance+of+naval+propulsion+plants",
        "91a3815da80b5ab7e2d5b82ac82f1c2cbf89182c7a65bcdf240db1e014423cb9",
    ),
    "grade": (
        "320/student+performance",
        "82ae9d66437b9808df42e8c89d2bb179c46e9cfbcf06f38abc1d20b3b747e177",
    ),
    "machines": (
        "29/computer+hardware",
        "5043f19d06e6dbfd4b9640596c92eb26d6fdecabeefab98437fb07a27d748b70",
    ),
    "fires": (
        "162/forest+fires",
        "abd40d6142b5e30fea73ff7292f91dcdd8b64bf3b3f36e20f96c37f5d14f06fb",
    ),
    "steel": (
        "851/steel+industry+energy+consumption",
        "d82d28b33780ff1582507fcf08ae764ff648af459d58234370c551e62aadeaef",
    ),
}

GROUPED = (
    "concrete",
    "airfoil",
    "plant",
    "abalone",
    "wine",
    "yacht",
    *(k for k in EXTRA if k != "steel"),
)
TEMPORAL = {"bike": 4, "power": 4, "turbine": 3}
STREAMS = ("metro_current", "office", "gnp", "steel")
CONTROL = ("single", "weak", "curved", "iid", "iid3", "scale", "persistent", "late")
ADDED = ("visible", "steps", "interaction", "noise", "persistent_tree")
ORDERED = (*STREAMS, "persistent", "scale", "late", "persistent_tree")


def jobs():
    for task in GROUPED:
        for fold in range(5):
            yield "grouped", task, fold
    for task, n in TEMPORAL.items():
        for fold in range(n):
            yield "temporal", task, fold
    for task in STREAMS:
        for fold in range(3):
            yield "stream", task, fold
    for seed in range(271900, 271910):
        for task in (*CONTROL, *ADDED):
            yield "synthetic", task, seed


def download():
    for name in (*GROUPED, *TEMPORAL, "steel"):
        tab.archive(
            name, download=True, sources=EXTRA if name in EXTRA else None
        ).close()
    for name in STREAMS:
        if name != "steel":
            series.source(series.SOURCES[name], download=True)


def _grouped(name, z):
    # Use the grouping keys from the earlier audits. Neither secondary
    # outcomes nor published estimates of the target enter the features.
    if name == "mpg":
        a = np.genfromtxt(z.open("auto-mpg.data"), usecols=range(8))
        a = a[np.isfinite(a).all(axis=1)]
        return tab.grouped(a[:, [1, 2, 3, 4, 5, 6, 7, 0]], a[:, 1:])
    if name == "heat":
        a = pd.read_excel(io.BytesIO(z.read("ENB2012_data.xlsx"))).dropna(how="all")
        return tab.grouped(a.iloc[:, :9].to_numpy(float), a.iloc[:, :5].to_numpy(float))
    if name == "estate":
        a = pd.read_excel(io.BytesIO(z.read("Real estate valuation data set.xlsx")))
        return tab.grouped(
            a.iloc[:, 1:8].to_numpy(float), a.iloc[:, 5:7].to_numpy(float)
        )
    if name == "auto":
        cols = [9, 10, 11, 12, 13, 16, 20, 21, 22, 23, 24, 25]
        a = pd.read_csv(
            z.open("automobile/imports-85.data"), header=None, na_values="?"
        ).dropna(subset=cols)
        return tab.grouped(a[cols].to_numpy(float), a[[2]].to_numpy(str))
    if name == "grade":
        with zipfile.ZipFile(io.BytesIO(z.read("student.zip"))) as inner:
            a = pd.read_csv(inner.open("student-mat.csv"), sep=";")
        v = a[["traveltime", "studytime", "failures", "G1", "G2", "G3"]].to_numpy(float)
        return tab.grouped(v, v[:, :-1])
    if name == "naval":
        a = np.loadtxt(z.open("UCI CBM Dataset/data.txt"))
        return tab.grouped(a[:, :17], a[:, 16:])
    if name == "rent":
        a = pd.read_csv(z.open("communities.data"), header=None, na_values="?")
        return tab.grouped(
            a[[5, 6, 17, *range(69, 84), 88]].to_numpy(float), a[[0]].to_numpy()
        )
    if name == "machines":
        a = pd.read_csv(z.open("machine.data"), header=None)
        return tab.grouped(a.iloc[:, 2:9].to_numpy(float), a[[0]].to_numpy(str))
    if name == "fires":
        a = pd.read_csv(z.open("forestfires.csv"))
        features = pd.get_dummies(a.drop(columns=["area"]), dtype=float)
        return tab.grouped(
            np.column_stack([features, np.log1p(a.area)]), a[["X", "Y"]].to_numpy()
        )
    raise KeyError(name)


def _steel(z):
    a = pd.read_csv(z.open("Steel_industry_data.csv"))
    # The last quarter hour ends at 00:00, recorded with the preceding date.
    t = pd.to_datetime(a.date, format="%d/%m/%Y %H:%M")
    t += pd.to_timedelta((t.dt.hour.eq(0) & t.dt.minute.eq(0)).astype(int), unit="D")
    t -= pd.Timedelta(minutes=15)
    if not t.diff().dropna().eq(pd.Timedelta(minutes=15)).all():
        raise ValueError("Non-contiguous steel series")
    usage = a.Usage_kWh.to_numpy()
    rows = np.arange(7 * 96, len(a))
    clock = np.column_stack([t.dt.dayofweek, t.dt.hour, t.dt.minute])[rows]
    x = np.column_stack([clock, usage[rows[:, None] - [1, 2, 4, 96, 672]]])
    return series.Series(
        x,
        usage[rows],
        None,
        rows == 672,
        series.expanding(np.linspace(0, len(x), 7, dtype=int)),
    )


@lru_cache(maxsize=2)
def _load(name):
    if name in EXTRA:
        with tab.archive(name, sources=EXTRA) as z:
            return _steel(z) if name == "steel" else _grouped(name, z)
    if name in STREAMS:
        return series.load(name, 0)
    return tab.load(name)


def _synthetic(task, seed):
    if task in CONTROL:
        return moe_tasks.synthetic(task, seed)
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(7600, 10))
    a, b, c, d = x.T[:4]
    noise = rng.normal(size=len(x))
    if task == "visible":
        f = np.where(a > 0, 3.0, -2.0) * b + c
    elif task == "steps":
        f = np.where(a > 0, np.where(b < 0.5, 3, -1), np.where(c < -0.5, 2, -3))
    elif task == "interaction":
        f = 2 * np.sin(a * b) + 0.7 * (c - 1) ** 2 - d
    elif task == "noise":
        f = np.zeros(len(x))
    elif task == "persistent_tree":
        state = np.cumsum(rng.random(len(x)) < 0.045) % 2
        f = np.where(state, 2 * np.sin(2 * a) - b, 2.5 * (c > 0) + d**2)
    else:
        raise KeyError(task)
    return (
        x,
        f + 0.65 * noise,
        np.split(np.arange(len(x)), [3000, 3800, 5400]),
        np.zeros(len(x), bool),
    )


def sample(job):
    group, name, fold = job
    if group == "synthetic":
        return _synthetic(name, fold)
    data = _load(name)
    split = data.splits[fold]
    (left, valid), (right, cal) = split.inner
    parts = np.intersect1d(left, right), valid, cal, split.test
    if group == "grouped":
        rng = np.random.default_rng(917 + fold)
        parts = tuple(rng.permutation(ix) for ix in parts)
    return data.x, data.y, parts, getattr(data, "start", np.zeros(len(data.y), bool))
