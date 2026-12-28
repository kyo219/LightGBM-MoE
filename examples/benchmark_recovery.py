"""One fit per seed, fresh filters for each unseen change and stationary control."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import lightgbm_moe as lgb
import numpy as np
import pandas as pd
from lightgbm_moe import growing

SEEDS = range(415300, 415312)
REPLICATION = range(616500, 616524)
CASES = ("stable", "linear", "nonlinear", "return", "variance")
FIT = 4000


def sample(seed):
    rng = np.random.default_rng(seed)
    onset = int(rng.integers(128, 768))
    x = rng.normal(size=(FIT + 2048, 8))
    a, b, c, d, e = x.T[:5]
    noise = rng.standard_normal(len(x))
    start = FIT + onset
    signal = 0.3 + 1.7 * a - 0.7 * b
    linear = 1.2 * c - 2.1 * d + 0.8 * e
    nonlinear = 2 * np.sin(2 * c) + 1.4 * (d**2 - 1) - e
    y = signal + 0.65 * noise
    cases = {name: y[FIT:].copy() for name in CASES}
    for name, mean, sd in (
        ("linear", linear, 0.65),
        ("nonlinear", nonlinear, 0.65),
        ("return", linear, 0.65),
        ("variance", signal, 1.9),
    ):
        n = 512 if name == "return" else len(x) - start
        region = slice(start, start + n)
        cases[name][onset : onset + n] = mean[region] + sd * noise[region]
    return x, y[:FIT], cases, onset


def trial(job):
    seed, frozen = job
    x, y, cases, onset = sample(seed)
    train = lgb.fit_moe if frozen else growing.fit
    m = train(
        x[:2400],
        y[:2400],
        validation=(x[2400:3000], y[2400:3000]),
        calibration=(x[3000:FIT], y[3000:]),
    )
    rows = []
    for case, label in cases.items():
        stream = m.filter()
        dist = stream.predict_then_observe(x[FIT:], label)
        error = dist.mean - label
        r = {
            "seed": seed,
            "case": case,
            "onset": onset,
            "rmse": np.sqrt(np.mean(error**2)),
            "mae": np.mean(abs(error)),
            "nll": -dist.logpdf(label).mean(),
            "early": np.sqrt(np.mean(error[onset : onset + 256] ** 2)),
        }
        if not frozen:
            times = [event["observed"] for event in stream.history if event["accepted"]]
            after = [t - onset for t in times if t > onset and case != "stable"]
            r.update(
                births=len(times),
                early_births=sum(t <= onset or case == "stable" for t in times),
                delay=min(after, default=None),
            )
        rows.append(r)
    return rows


def summary(frame, *, seeds=SEEDS):
    keys = frame.set_index(["case", "seed"]).index
    if not keys.is_unique or set(keys) != {(case, s) for case in CASES for s in seeds}:
        raise ValueError("Incomplete recovery experiment")
    if not np.isfinite(frame[["rmse", "mae", "nll", "early"]]).all().all():
        raise ValueError("Invalid recovery score")
    if not frame.groupby("seed").onset.nunique().eq(1).all():
        raise ValueError("Unmatched change times")
    rows = []
    for case, block in frame.groupby("case"):
        r = {
            "case": case,
            "rmse": np.sqrt(np.mean(block.rmse**2)),
            "mae": block.mae.mean(),
            "nll": block.nll.mean(),
            "early": np.sqrt(np.mean(block.early**2)),
        }
        if "births" in block:
            lag = block.delay.dropna()
            r.update(
                false_alarms=int(block.early_births.sum()),
                detected=len(lag),
                median_delay=lag.median() if len(lag) else None,
            )
        rows.append(r)
    return pd.DataFrame(rows)


def report(folder):
    """Require identical change times within each paired comparison."""
    records = []
    for trial_set, seeds, names in [
        ("development", SEEDS, ("previous", "frozen", "first", "recovery")),
        (
            "replication",
            REPLICATION,
            ("replication_previous", "replication_frozen", "replication"),
        ),
    ]:
        onset = None
        for name in names:
            frame = pd.read_csv(folder / (name + ".csv"))
            stats = summary(frame, seeds=seeds)
            times = frame.set_index(["seed", "case"]).sort_index().onset
            if onset is not None and not times.equals(onset):
                raise ValueError("Change times differ between methods")
            onset = times
            records.append(stats.assign(experiment=trial_set, method=name))
    return pd.concat(records, ignore_index=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--replication", action="store_true")
    parser.add_argument("--frozen", action="store_true")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.report:
        stats = report(args.output)
        stats.to_csv(args.output / "recovery_summary.csv", index=False)
        print(stats.round(5).to_string(index=False))
        raise SystemExit
    seeds = REPLICATION if args.replication else SEEDS
    with ProcessPoolExecutor(args.workers) as pool:
        frame = pd.DataFrame(
            [
                row
                for chunk in pool.map(trial, [(s, args.frozen) for s in seeds])
                for row in chunk
            ]
        )
    print(summary(frame, seeds=seeds).round(5).to_string(index=False))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, index=False)
