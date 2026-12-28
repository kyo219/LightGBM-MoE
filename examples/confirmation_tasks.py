"""Second set of untouched regression tasks for a one-shot confirmation. No model has been fitted to them.

Same interface and conventions as fresh_tasks: load(name) -> (x, y, groups).
Choices below were fixed from column meanings and data dictionaries, before any model was trained.
"""

import gzip
import hashlib
import io
import os
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from fresh_tasks import _arff, _done, _ids, _numbers, _onehot

CACHE = Path(os.environ.get("FRESH_TASKS", Path.home() / ".cache" / "lightgbm_moe_fresh"))
_ML = "https://openml.org/data/v1/download/{}/x.arff"
_CDC = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/"
SOURCES = {  # name: (file, url, sha256)
    "kingcounty": (
        "data.arff",
        _ML.format(22111853),
        "a7495907f16be2a8ba92f9c7bff134d5d68c44145e0fed62a3492434a2697ed2",
    ),
    "diamonds": (
        "data.arff",
        _ML.format(22111843),
        "16952a142b73f400d79f0d06c11f1e8ff853cdfe5372cb007ecb682ba1ae0b12",
    ),
    "wages": (
        "data.arff",
        _ML.format(22111848),
        "2bbaec07b4fc663edfbe3c3a0ef0b300516043195f36f5d1f69c38a8e9733306",
    ),
    "baseball": (
        "data.arff",
        _ML.format(18626236),
        "1ef7013b57ff2ce89a0b8b25dc643ce7eca4b24d6b93785c2945983b2e8364e2",
    ),
    "transcoding": (
        "data.arff",
        _ML.format(22111838),
        "4842dde3ca6ad962c613e02b7b2627ba70e6cdd078a8be885b52d6ce8e3d49de",
    ),
    "traffic": (
        "raw.zip",
        "https://archive.ics.uci.edu/static/public/492/metro+interstate+traffic+volume.zip",
        "b99aeabcbd6cc86f642da3a79d90883425798f58abd3b3302da2fa19dda73768",
    ),
    "hospital": (
        "raw.zip",
        "https://hbiostat.org/data/repo/support2csv.zip",
        "8ed43980742a18e1847a8dfc5530bc4b30564ad9e4ad1b1b50bbc5d29d8c86fe",
    ),
    "bodyfat": (
        "DXX_J.xpt",
        _CDC + "DXX_J.xpt",
        "de16420ff3f978f72dbcc6a83c64de041440f29ad1f516f5e1cc5476af994ff1",
    ),
    "longevity": (
        "raw.zip",
        "https://genomics.senescence.info/species/dataset.zip",
        "e3ddb66e32e973a79932859ba53013e8f60d957c6ec01c6eb573e3ea3018d630",
    ),
    "solubility": (
        "raw.csv",
        "https://raw.githubusercontent.com/mcsorkun/AqSolDB/master/results/data_curated.csv",
        "363a42a4e4ea8e6039758146d34efdd95cde2da81c665316cacc1869e0a805ed",
    ),
    "homes": (
        "raw.csv",
        "https://www.eia.gov/consumption/residential/data/2015/csv/recs2015_public_v4.csv",
        "12fd2dc4af6218333aa6a3ca16676cfc8b5bdaa1353083776fc4b8046562e05c",
    ),
    "soil": (
        "raw.csv",
        "https://raw.githubusercontent.com/bpbond/srdb/v20250503a/srdb-data.csv",
        "a3319ce6553c1ee8f4a54745674e9f0c631154730d2001c3611a715aa5db0a8d",
    ),
}
EXTRA = {  # further files of one task, joined by respondent
    "bodyfat": (
        (
            "BMX_J.xpt",
            _CDC + "BMX_J.xpt",
            "8d675e42d8826ac98714b2c3dd4c5138a5e353fb4424f7eff5e6db4a01ce838a",
        ),
        (
            "DEMO_J.xpt",
            _CDC + "DEMO_J.xpt",
            "c0b46e0345ea19404928656277c8b0d10b0cca348a9b2fe4fc3c67e8b7ee73ec",
        ),
    ),
}
NAMES = tuple(SOURCES)


def _fetch(name, file, url, expected):
    path = CACHE / name / file
    if path.exists():
        data = path.read_bytes()
    else:
        with urllib.request.urlopen(url, timeout=300) as response:
            data = response.read()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Unexpected bytes for {name}/{file}")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return data


def _member(data, file):
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        return z.read(file)


def _join(*parts):
    return pd.concat([p.reset_index(drop=True) for p in parts], axis=1)


def _linked(a, b):
    """Rows sharing either key, directly or through other rows, form one group."""
    a, b = _ids(a), _ids(b)
    while True:
        low = pd.Series(a).groupby(b).transform("min").to_numpy()
        low = pd.Series(low).groupby(a).transform("min").to_numpy()
        if np.array_equal(low, a):
            return _ids(pd.Series(a, name="g"))
        a = low


def _kingcounty(data):
    a = _arff(data)
    # zipcode is a label of the coordinates; day of month has no meaning for price.
    x = _numbers(a.drop(columns=["price", "zipcode", "date_day"]))
    return _done(x, np.log(a.price.astype(float)), _ids(a[["lat", "long"]]))


def _diamonds(data):
    a = _arff(data)
    size = a[["x", "y", "z"]].astype(float)
    size = size.mask(size == 0)  # a zero length is an unrecorded one
    x = _numbers(_join(a[["carat", "depth", "table"]], size))
    for c, order in (
        ("cut", ("Fair", "Good", "Very Good", "Premium", "Ideal")),
        ("color", tuple("JIHGFED")),
        ("clarity", ("I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF")),
    ):
        x[c] = a[c].map({v: float(i) for i, v in enumerate(order)})
    # One stone is listed again with length and width swapped.
    face = size[["x", "y"]]
    stone = pd.DataFrame({"carat": a.carat, "short": face.min(axis=1), "long": face.max(axis=1), "z": size.z})
    return _done(x, np.log(a.price.astype(float)), _ids(stone))


def _wages(data):
    a = _arff(data)
    x = _join(_numbers(a[["education", "experience"]]), _onehot(a[["ethnicity", "smsa", "region", "parttime"]]))
    return _done(x, np.log(a.wage.astype(float)))


def _baseball(data):
    a = _arff(data)
    # Wins, playoffs and ranks are decided by the runs. Runs scored equal runs allowed over a league season,
    # so seasons stay whole.
    x = _join(_numbers(a[["Year", "RA", "OBP", "SLG", "BA", "G", "OOBP", "OSLG"]]), _onehot(a[["League"]]))
    return _done(x, a.RS.astype(float), _ids(a[["Year"]]))


def _transcoding(data):
    a = _arff(data)
    # Memory is measured in the same run as the time.
    x = _join(_numbers(a.drop(columns=["id", "codec", "o_codec", "umem", "utime"])), _onehot(a[["codec", "o_codec"]]))
    return _done(x, np.log(a.utime.astype(float)), _ids(a[["id"]]))


def _traffic(data):
    a = pd.read_csv(
        io.BytesIO(gzip.decompress(_member(data, "Metro_Interstate_Traffic_Volume.csv.gz"))), keep_default_na=False
    )
    # An hour with several weather labels is repeated: keep its first row.
    a = a.drop_duplicates("date_time").reset_index(drop=True)
    t = pd.to_datetime(a.date_time)
    day = t.dt.normalize()
    num = a[["temp", "rain_1h", "snow_1h", "clouds_all"]].astype(float)
    num["temp"] = num.temp.mask(num.temp < 200)  # 0 K
    num["rain_1h"] = num.rain_1h.mask(num.rain_1h > 500)  # 9831 mm in an hour
    x = _join(_numbers(num), _onehot(a[["weather_main"]]))
    x["hour"], x["weekday"], x["yearday"], x["year"] = t.dt.hour, t.dt.weekday, t.dt.day_of_year, t.dt.year
    # The holiday name is written on the midnight row only.
    x["holiday"] = day.isin(day[a.holiday != "None"]).astype(float)
    week = (day - pd.Timestamp("2012-01-02")).dt.days // 7
    return _done(x.astype(float), a.traffic_volume, _ids(week))


def _hospital(data):
    a = pd.read_csv(io.BytesIO(_member(data, "support2.csv")), low_memory=False)
    a = a[a.charges.notna()].reset_index(drop=True)
    # State up to study day 3 only. Out: survival, length of stay, other costs, later treatment intensity
    # (avtisst), two-month function (sfdm2), do-not-resuscitate orders, imputed function (adlsc), model output (surv*).
    num = (
        "age num.co edu scoma sps aps hday diabetes dementia prg2m prg6m meanbp wblc hrt resp temp pafi alb bili crea "
        "sod ph glucose bun urine adlp adls"
    ).split()
    x = _join(_numbers(a[num]), _onehot(a[["sex", "dzgroup", "income", "race", "ca"]]))
    return _done(x, np.log(a.charges.astype(float)))


def _bodyfat(data):
    parts = [data] + [_fetch("bodyfat", *source) for source in EXTRA["bodyfat"]]
    scan, body, person = (pd.read_sas(io.BytesIO(p), format="xport") for p in parts)
    a = scan[["SEQN", "DXDTOPF"]].dropna().merge(body, on="SEQN").merge(person, on="SEQN")
    x = _numbers(a["RIDAGEYR INDFMPIR DMDHHSIZ BMXWT BMXHT BMXBMI BMXLEG BMXARML BMXARMC BMXWAIST BMXHIP".split()])
    x = _join(x, _onehot(a[["RIAGENDR", "RIDRETH3"]].astype(int).astype(str)))
    return _done(x, a.DXDTOPF)


def _longevity(data):
    a = pd.read_csv(io.BytesIO(_member(data, "anage_data.txt")), sep="\t")
    a = a[(a.Kingdom == "Animalia") & a["Maximum longevity (yrs)"].notna() & a["Adult weight (g)"].notna()]
    a = a.reset_index(drop=True)
    num = [
        "Female maturity (days)",
        "Male maturity (days)",
        "Gestation/Incubation (days)",
        "Weaning (days)",
        "Litter/Clutch size",
        "Litters/Clutches per year",
        "Inter-litter/Interbirth interval",
        "Birth weight (g)",
        "Weaning weight (g)",
        "Adult weight (g)",
        "Growth rate (1/days)",
        "Metabolic rate (W)",
        "Body mass (g)",
        "Temperature (K)",
    ]
    # IMR and MRDT are mortality rates; the quality grade judges the longevity record itself.
    x = _join(_numbers(a[num]), _onehot(a[["Class", "Specimen origin", "Sample size"]]))
    return _done(x, np.log(a["Maximum longevity (yrs)"]), _ids(a[["Class", "Order", "Family"]]))


def _solubility(data):
    a = pd.read_csv(io.BytesIO(data))
    # SD, Occurrences and Group describe the repeated measurements of the target.
    x = _numbers(a.loc[:, "MolWt":"BertzCT"])
    # The first key block is the skeleton: stereoisomers and isotopes stay together, as do equal descriptors.
    return _done(x, a.Solubility, _linked(a.InChIKey.str[:14], x))


def _homes(data):
    a = pd.read_csv(io.BytesIO(data), low_memory=False)
    a = a[a.PERIODEL <= 2].reset_index(drop=True)  # at least 146 days of bills; the others are modelled
    # Building, equipment, habits, occupants and climate. Out: all consumption, cost and fuel-amount columns.
    # -2 means the question does not apply and stays a code of its own.
    num = (
        "CELLAR STORIES SIZEOFGARAGE YEARMADERANGE OCCUPYYRANGE BEDROOMS TOTROOMS WINDOWS TYPEGLASS ADQINSUL DRAFTY "
        "MONPOOL MONTUB SOLAR NUMFRIG NUMFREEZ OVENUSE DWASHUSE WASHLOAD DRYRUSE TVCOLOR TVONWD1 DESKTOP NUMLAPTOP "
        "EQUIPAUX ELWARM ELWATER ELFOOD TEMPHOME NUMBERAC USECENAC USEWWAC TEMPHOMEAC NUMCFAN MOISTURE NOTMOIST "
        "WHEATSIZ LGTINNUM LGTINLED NHSLDMEM NUMCHILD ATHOME HHAGE MONEYPY TOTCSQFT TOTHSQFT TOTSQFT_EN CDD65 HDD65"
    ).split()
    labels = a[["TYPEHUQ", "FUELHEAT", "COOLTYPE", "DRYRFUEL", "UATYP10"]].astype(str)
    return _done(_join(_numbers(a[num]), _onehot(labels)), np.log(a.KWH))


def _soil(data):
    a = pd.read_csv(io.BytesIO(data), low_memory=False)
    # Field plots without treatment; Q10-Q19 mark suspected errors, a Duplicate_record repeats another study.
    # No carbon flux can be logged when it is not positive.
    a = a[
        (a.Rs_annual > 0)
        & a.Latitude.notna()
        & a.Longitude.notna()
        & (a.Manipulation.isna() | (a.Manipulation == "None"))
        & a.Duplicate_record.isna()
        & ~a.Quality_flag.fillna("").str.contains(r"Q1\d")
    ].reset_index(drop=True)
    num = (
        "Study_midyear Latitude Longitude Elevation Age_ecosystem Age_disturbance Soil_BD Soil_CN Soil_sand Soil_silt "
        "Soil_clay MAT MAP Collar_height Collar_depth Chamber_area Meas_interval Annual_coverage"
    ).split()
    labels = a[["Biome", "Ecosystem_type", "Ecosystem_state", "Leaf_habit", "Soil_drainage", "Meas_method"]]
    labels = labels.apply(lambda c: c.str.strip().str.lower())
    place = a[["Latitude", "Longitude"]].round(1)  # other studies of the same site
    return _done(_join(_numbers(a[num]), _onehot(labels)), np.log(a.Rs_annual), _linked(a.Study_number, place))


_BUILD = {
    "kingcounty": _kingcounty,
    "diamonds": _diamonds,
    "wages": _wages,
    "baseball": _baseball,
    "transcoding": _transcoding,
    "traffic": _traffic,
    "hospital": _hospital,
    "bodyfat": _bodyfat,
    "longevity": _longevity,
    "solubility": _solubility,
    "homes": _homes,
    "soil": _soil,
}


def _frame(name):
    return _BUILD[name](_fetch(name, *SOURCES[name]))


def load(name):
    return _frame(name)[:3]


def columns(name):
    return _frame(name)[3]
