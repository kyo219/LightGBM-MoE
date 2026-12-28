"""Untouched regression tasks for a one-shot confirmation. No model has been fitted to them.

load(name) -> (x, y, groups)   float matrix without missing values, float target,
                               integer group ids to keep together in a fold, or None.
Choices below were fixed from column meanings, before any model was trained.
Money, wages, biomass and durations are modelled on the log scale.
Missing features become 0 plus an indicator column, so no statistic crosses folds.
Raw files are cached outside the repository and must match the pinned sha256.
"""

import csv
import hashlib
import io
import os
import re
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

CACHE = Path(os.environ.get("FRESH_TASKS", Path.home() / ".cache" / "lightgbm_moe_fresh"))
_ML = "https://openml.org/data/v1/download/{}/x.arff"
_UCI = "https://archive.ics.uci.edu/static/public/{}.zip"
SOURCES = {  # name: (file, url, sha256)
    "miami": ("data.arff", _ML.format(22125253), "987865f813e493f32bcc21a5891b5f4830d632f409487247c74bb7ca40e34096"),
    "ames": ("data.arff", _ML.format(22102974), "1dacca2ea816ad6ce1b69b3e783d1fbba0fc811f711f2f3276431eadc5c93124"),
    "brazil": ("data.arff", _ML.format(22044541), "46d1eb16617d906e0fe89d21cd2147b9db543962d9b920dafb98e3377b055bb2"),
    "gmcars": ("data.arff", _ML.format(22111858), "98a42023fa9701a1266dcea95b0808807f33b1f346d24b5503d89048656ae48c"),
    "fifa": ("data.arff", _ML.format(22111894), "00b905455c0717e88a08e3e2021437889fd6a91d869b936cb1f46fc66f6e8297"),
    "counties": ("data.arff", _ML.format(22111849), "417f4852334046bd927e71fbbe51557071fc3679cb053fe504ec13dfa0ba4291"),
    "fish": ("data.arff", _ML.format(22111834), "29615a6772cd22cfd430183d25e971f8f5f576a757937a8f025c22fc7ab7714b"),
    "auction": ("data.arff", _ML.format(22111822), "f0dcaf7165b3235a6031395f2068bb7833bfbeb32c263713cf8834bd679a4d97"),
    "colleges": ("data.arff", _ML.format(22044759), "bfbc44bcf7518dbc0c54a887dd4120122e4d96b7ed7fd59b5598d564e1f5babf"),
    "forecast": (
        "raw.zip",
        _UCI.format("514/bias+correction+of+numerical+prediction+model+temperature+forecast"),
        "822659f0ed1e778c331a1f0b1db2bd21745ee476153fa93ef9c8e1b720938bb6",
    ),
    "superconductor": (
        "raw.zip",
        _UCI.format("464/superconductivty+data"),
        "87f4490d73390ff94ee01dbf0d7d32abc80b22f2c803d471765cfc46a9f6371e",
    ),
    "trees": (
        "raw.zip",
        "https://github.com/dfalster/baad/releases/download/v1.0.1/baad_data.zip",
        "0375f012475658c039e3dcef398951e8f68cdeb5430eec8cd65548965496cfe2",
    ),
    # Reserve: insurance charges simulated for a textbook, so not evidence about real data.
    "medical": (
        "raw.csv",
        "https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/master/insurance.csv",
        "505c1cbc2e63d0363bac59501563df2530aadf4cdb9cfee226f4ef32f5468281",
    ),
}
RESERVE = ("medical",)
NAMES = tuple(k for k in SOURCES if k not in RESERVE)


def _raw(name):
    file, url, expected = SOURCES[name]
    path = CACHE / name / file
    if path.exists():
        data = path.read_bytes()
    else:
        with urllib.request.urlopen(url, timeout=180) as response:
            data = response.read()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Unexpected bytes for {name}")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return data


def _arff(data):
    head, body = re.split(r"(?im)^@data[^\n]*\n", data.decode("utf-8", "replace"), maxsplit=1)
    pattern = r"(?im)^@attribute\s+('(?:[^'\\]|\\.)*'|\"[^\"]*\"|\S+)"
    names = [m.strip("'\"") for m in re.findall(pattern, head)]
    lines = (s for s in body.splitlines() if s.strip() and not s.startswith("%"))
    # One quote style per file; csv keeps this a pure text parse.
    quote = "'" if body.count("'") >= body.count('"') else '"'
    rows = list(csv.reader(lines, quotechar=quote, escapechar="\\", skipinitialspace=True))
    if any(len(r) != len(names) for r in rows):
        raise ValueError("ARFF row width differs from the header")
    frame = pd.DataFrame([[c.strip() for c in r] for r in rows], columns=names)
    return frame.mask(frame == "?")


def _numbers(frame):
    out = {}
    for c in frame:
        v = pd.to_numeric(frame[c]).astype(float)
        bad = v.isna().to_numpy()
        out[c] = v.fillna(0.0)
        if bad.any():
            out[c + "?"] = bad.astype(float)
    return pd.DataFrame(out)


def _onehot(frame):
    return pd.get_dummies(frame.fillna("unknown"), dtype=float)


def _ids(keys):
    keys = pd.DataFrame(keys).reset_index(drop=True)
    return keys.groupby(list(keys), sort=False, dropna=False).ngroup().to_numpy()


def _done(x, y, groups=None):
    x = x.reset_index(drop=True)
    x = x.loc[:, x.nunique() > 1]
    if groups is None:
        groups = _ids(x)  # identical feature rows never straddle a fold
    v, y = x.to_numpy(float), np.asarray(y, float)
    if not (np.isfinite(v).all() and np.isfinite(y).all() and len(v) == len(y) == len(groups)):
        raise ValueError("Unexpected values")
    return v, y, groups, list(x)


GRADE = {"Poor": 1, "Fair": 2, "Typical": 3, "Good": 4, "Excellent": 5}
OVERALL = {
    k: i + 1
    for i, k in enumerate(
        (
            "Very_Poor",
            "Poor",
            "Fair",
            "Below_Average",
            "Average",
            "Above_Average",
            "Good",
            "Very_Good",
            "Excellent",
            "Very_Excellent",
        )
    )
}


def _frame(name):  # noqa: PLR0911
    data = _raw(name)
    if name == "medical":
        a = pd.read_csv(io.BytesIO(data))
        x = pd.concat([_numbers(a[["age", "bmi", "children"]]), _onehot(a[["sex", "smoker", "region"]])], axis=1)
        return _done(x, np.log(a.charges))
    if name == "forecast":
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            a = pd.read_csv(z.open("Bias_correction_ucl.csv")).dropna().reset_index(drop=True)
        day = pd.to_datetime(a.Date)
        x = a.drop(columns=["station", "Date", "Next_Tmax", "Next_Tmin"]).assign(yearday=day.dt.day_of_year)
        week = day.dt.year * 100 + day.dt.day_of_year // 7  # all stations share the weather of a week
        return _done(x.astype(float), a.Next_Tmax, _ids(week))
    if name == "superconductor":
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            a, u = pd.read_csv(z.open("train.csv")), pd.read_csv(z.open("unique_m.csv"))
        if not np.array_equal(a.critical_temp, u.critical_temp):
            raise ValueError("Formula rows do not align")
        # Repeated measurements of one formula have the same features: average them.
        elements = u.drop(columns=["critical_temp", "material"])
        system = (elements > 0).apply(lambda r: "-".join(elements.columns[r.to_numpy()]), axis=1)
        a = a.assign(material=u.material, system=system).groupby("material", sort=False)
        x = a.first()
        y = a.critical_temp.mean()
        return _done(x.drop(columns=["critical_temp", "system"]), y, _ids(x.system))
    if name == "trees":
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            a = pd.read_csv(z.open("baad_data/baad_data.csv"), low_memory=False)
        a = a[a["m.so"].notna() & a["h.t"].notna() & (a["d.ba"].notna() | a["d.bh"].notna())].reset_index(drop=True)
        num = _numbers(a[["h.t", "d.ba", "d.bh", "latitude"]])
        x = pd.concat([num, _onehot(a[["pft", "growingCondition", "vegetation"]])], axis=1)
        # Component masses and leaf area add up to or proxy the target; study = protocol.
        return _done(x, np.log(a["m.so"]), _ids(a.studyName))
    a = _arff(data)
    if name == "miami":
        x = _numbers(a.drop(columns="SALE_PRC"))
        return _done(x, np.log(a.SALE_PRC.astype(float)), _ids(a[["LATITUDE", "LONGITUDE"]]))
    if name == "ames":
        y = np.log(a.pop("Sale_Price").astype(float))
        place = _ids(a.pop("Neighborhood"))
        for c in ("Overall_Qual", "Overall_Cond"):
            a[c] = a[c].map(OVERALL)
        for c in (
            "Exter_Qual",
            "Exter_Cond",
            "Bsmt_Qual",
            "Bsmt_Cond",
            "Heating_QC",
            "Kitchen_Qual",
            "Fireplace_Qu",
            "Garage_Qual",
            "Garage_Cond",
        ):
            a[c] = a[c].map(lambda v: GRADE.get(v, 0))
        numeric = [c for c in a if pd.to_numeric(a[c], errors="coerce").notna().all()]
        # Sale_Type/Condition describe the transaction being predicted, so they stay out.
        x = pd.concat([_numbers(a[numeric]), _onehot(a[["Bldg_Type", "Central_Air", "Garage_Finish"]])], axis=1)
        return _done(x, y, place)
    if name == "brazil":
        x = _numbers(a[["area", "rooms", "bathroom", "parking_spaces", "floor", "hoa_(BRL)", "property_tax_(BRL)"]])
        x = pd.concat([x, _onehot(a[["city", "animal", "furniture"]])], axis=1)
        # total contains rent, and fire insurance is priced from rent.
        return _done(x, np.log(a["rent_amount_(BRL)"].astype(float)))
    if name == "gmcars":
        x = _numbers(a.drop(columns="Price"))
        return _done(x, np.log(a.Price.astype(float)), _ids(x.drop(columns="Mileage")))
    if name == "fifa":
        return _done(_numbers(a.drop(columns=["wage_eur", "nationality_name"])), np.log(a.wage_eur.astype(float)))
    if name == "counties":
        return _done(_numbers(a.drop(columns="ln_votes_pop")), a.ln_votes_pop.astype(float))
    if name == "fish":
        return _done(_numbers(a.drop(columns="LC50")), a.LC50.astype(float))
    if name == "auction":
        x = _numbers(a.filter(regex="capacity|price"))
        x = pd.concat([x, _onehot(a[["property.product", "property.winner"]])], axis=1)
        # The verification result is known only after the timed run.
        return _done(
            x,
            np.log(a["verification.time"].astype(float)),
            _ids(a.filter(regex="capacity").assign(p=a["property.product"])),
        )
    if name == "colleges":
        a = a[a.percent_pell_grant.notna()].reset_index(drop=True)
        cols = [
            "latitude",
            "longitude",
            "admission_rate",
            "undergrad_size",
            "percent_white",
            "percent_black",
            "percent_hispanic",
            "percent_asian",
            "percent_part_time",
            "tuition_(instate)",
            "tuition_(out_of_state)",
            "spend_per_student",
            "faculty_salary",
        ]
        x = pd.concat([_numbers(a[cols]), _onehot(a[["predominant_degree", "ownership"]])], axis=1)
        # Family income defines Pell eligibility; earnings and completion come later.
        # Campuses of one chain report shared figures: keep the name stem together.
        return _done(
            x, a.percent_pell_grant.astype(float), _ids(a.school_name.str.split("-").str[0].str.strip().str.lower())
        )
    raise KeyError(name)


def load(name):
    return _frame(name)[:3]


def columns(name):
    return _frame(name)[3]


def split(name, fold, *, source=load, seed=26120):
    """Group folds for test rows, then a grouped 60/20/20 division of the rest."""
    x, y, groups = source(name)
    rng = np.random.default_rng([seed, sum(map(ord, name))])
    if len(y) > 6000:  # Keep whole groups until the size limit, so every method stays affordable.
        order = rng.permutation(groups.max() + 1)
        total = np.cumsum(np.bincount(groups)[order])
        keep = np.flatnonzero(np.isin(groups, order[: max(5, np.searchsorted(total, 6000))]))
        x, y, groups = x[keep], y[keep], np.unique(groups[keep], return_inverse=True)[1]

    def deal(groups, shares):
        """Give shuffled groups, largest first, to whichever part is furthest below its share."""
        size = np.bincount(groups)
        order = rng.permutation(len(size))
        order = order[np.argsort(-size[order], kind="stable")]
        filled, part = np.zeros(len(shares)), np.empty(len(size), dtype=int)
        for g in order:
            j = np.argmin(filled / shares)
            part[g] = j
            filled[j] += size[g]
        return part[groups]

    folds = deal(groups, np.ones(5))
    rest = np.flatnonzero(folds != fold)
    inner = deal(np.unique(groups[rest], return_inverse=True)[1], np.array([0.6, 0.2, 0.2]))
    parts = [rng.permutation(rest[inner == j]) for j in range(3)] + [np.flatnonzero(folds == fold)]
    return x, y, parts
