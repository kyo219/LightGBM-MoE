"""Replay post-training changes with exactly the same label availability for every method."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import lightgbm_moe as lgb
import numpy as np
import pandas as pd
from benchmark_agreement import KEY, SOURCES, STATIONS, _station, archive
from benchmark_monitor import DELAYS, apply, rmse
from lightgbm_moe._adaptive import _effects
from lightgbm_moe._agreement import _learn
from lightgbm_moe._monitor import _path
from lightgbm_moe.local_growth import pred
from report_expert_value import check, interval, pooled, read, validate
from scipy.signal import lfilter

SEEDS = range(67000, 67020)
COLUMNS = {"SO2": 2, "CO": 4, "PM10": 1}
CASES = ("slope", "rare", "steps", "both", "flip", "pulse", "stable", "offset", "noise")
ARMS = ("monitor", "adaptive", "bias", "rolling", "direct")
STEP = 128


def jobs():
    return [
        *(("air", k, i) for k in COLUMNS for i in range(len(STATIONS))),
        *(("synthetic", k, i) for i in SEEDS for k in CASES),
    ]


def inputs(job):
    group, task, i = job
    if group == "air":
        features, pm, quarter = _station(STATIONS[i])
        x = features.copy()
        col = COLUMNS[task]
        y = features[:, col].copy()
        x[:, col] = pm
        split = [
            np.flatnonzero(mask)
            for mask in (quarter < 10, quarter == 10, quarter == 11, quarter >= 12)
        ]
        return x, y, split
    rng = np.random.default_rng(i)
    x = rng.normal(size=(10000, 10))
    y = x[:, 7] + np.sin(x[:, 8]) + rng.normal(scale=0.6, size=len(x))
    split = np.split(np.arange(len(x)), [3200, 4200, 5200])
    t = split[-1]
    z, clock = x[t], np.arange(len(t))
    slope = 3 * (z[:, 0] > 0.65) * z[:, 1]
    steps = 1.8 * ((z[:, 2] > 0.4) & (z[:, 3] > 0.3))
    steps -= 1.8 * ((z[:, 4] < -0.4) & (z[:, 5] < -0.2))
    changes = {
        "slope": slope,
        "rare": 4 * (z[:, 0] > 1.3) * z[:, 1],
        "steps": steps,
        "both": slope + (clock >= 2371) * steps,
        "flip": np.where(clock >= 3173, -slope, slope),
        "pulse": slope * (clock < 1127),
        "stable": 0,
        "offset": 2,
        "noise": rng.normal(scale=1.5, size=len(t)),
    }
    y[t] += (clock >= 777) * changes[task]
    return x, y, split


def _baseline(model, x, y):
    parts = model.contributions(x)
    path, _ = _path(parts, y, np.zeros((3, len(model.gates))))
    result = {"fixed": parts.sum(axis=1)}
    for lag in DELAYS:
        k = np.maximum(0, np.arange(len(y)) + 1 - lag)
        monitor = apply(parts, path[k])
        result[f"monitor{lag}"] = monitor
        bias = np.r_[0, lfilter([1 / 16], [1, -15 / 16], y - monitor)]
        result[f"bias{lag}"] = monitor + bias[k]
        for arm in ("adaptive", "rolling", "direct"):
            result[f"{arm}{lag}"] = monitor.copy()
    return result


def replay(model, x, y):
    """Map the state after k observed rows to the forecast for row k + lag - 1."""
    result = _baseline(model, x, y)
    stream = model.adaptive_stream()
    events = []
    for start in range(0, len(y), STEP):
        stop = min(start + STEP, len(y))
        block = slice(start, stop)
        # The roster can only change after the last observation in this block.
        # Compute within-block weights once, then index them by label availability.
        roster = stream.experts
        effects = _effects(stream._experts, x[block], model)
        weights, _ = _path(
            np.column_stack([result["monitor1"][block], effects]),
            y[block],
            stream._state,
        )
        if start >= 2 * STEP:
            fit = slice(start - 2 * STEP, start)
            residual = _learn(x[fit], y[fit] - result["monitor1"][fit])
            direct = _learn(x[fit], y[fit])
        for lag in DELAYS:
            first = start + lag - 1
            last = min(stop + lag - 1, len(y))
            if first >= last:
                continue
            query = slice(first, last)
            online = _effects(stream._experts, x[query], model)
            result[f"adaptive{lag}"][query] += (weights[: last - first] * online).sum(
                axis=1
            )
            if start >= 2 * STEP:
                result[f"rolling{lag}"][query] += pred(residual, x[query])
                result[f"direct{lag}"][query] = pred(direct, x[query])
        issued = stream.predict_then_observe(x[block], y[block])
        np.testing.assert_allclose(issued, result["adaptive1"][block], atol=1e-8)
        if roster != stream.experts:
            new = next((e for e in stream.experts if e["created_at"] == stop), None)
            action = (
                "drop"
                if new is None
                else ("add" if len(roster) < len(stream.experts) else "replace")
            )
            events.append(
                {
                    "observed": stop,
                    "action": action,
                    "active": len(stream.experts),
                    "kind": new["kind"] if new else "none",
                    "axis": new.get("axis") if new else None,
                    "feature": new.get("feature") if new else None,
                }
            )
    assert len(stream.experts) <= 4 and stream.discoveries == sum(
        e["action"] != "drop" for e in events
    )
    return result, events


def trial(job):
    x, y, (a, b, c, t) = inputs(job)
    assert a.max() < b.min() and b.max() < c.min() and c.max() < t.min()
    model = lgb.fit_experts(
        x[a], y[a], validation=(x[b], y[b]), calibration=(x[c], y[c])
    )
    out, events = replay(model, x[t], y[t])
    key = dict(zip(KEY, job, strict=True))
    added = [e for e in events if e["action"] != "drop"]
    row = {
        **key,
        "test": len(t),
        "gates": len(model.gates),
        "created": len(added),
        "first": added[0]["observed"] if added else None,
        "active": events[-1]["active"] if events else 0,
    }
    row.update({k: rmse(y[t] - p) for k, p in out.items()})
    trace = []
    if job[0] == "synthetic":
        for start in range(0, len(t), 100):
            sl = slice(start, start + 100)
            trace.append(
                {
                    **key,
                    "start": start,
                    **{
                        k: rmse(y[t][sl] - out[k][sl]) ** 2
                        for k in ("monitor1", "adaptive1", "rolling1", "adaptive168")
                    },
                }
            )
    return row, [{**key, **e} for e in events], trace


def summarize(root):
    data = read(root / "folds.csv")
    validate(data, jobs)
    events = read(root / "events.csv")
    check(events.active.between(0, 4).all(), "Exceeded online expert capacity")
    check(events.observed.mod(STEP).eq(0).all(), "Invalid decision boundary")
    changes = (
        events[events.action != "drop"].groupby(KEY)["observed"].agg(["min", "size"])
    )
    joined = data.join(changes, on=KEY)
    check(joined["size"].fillna(0).eq(data.created).all(), "Invalid discovery count")
    check(
        joined["min"].fillna(0).eq(data["first"].fillna(0)).all(),
        "Invalid discovery time",
    )
    rows = []
    for (group, task), d in data.groupby(KEY[:2], sort=False):
        for lag in DELAYS:
            key, base = f"adaptive{lag}", f"monitor{lag}"
            gain = d[key] / d[base] - 1
            check(np.isfinite(gain).all(), "Non-finite error")
            check(
                np.allclose(gain[d.created == 0], 0, rtol=0, atol=1e-9),
                "Unexpected change without discovery",
            )
            row = {
                "group": group,
                "task": task,
                "delay": lag,
                "folds": len(d),
                "discovered": (d.created > 0).sum(),
                "created": d.created.sum(),
                "first": d["first"].median() if d.created.any() else None,
                "win": (gain < -1e-9).sum(),
                "loss": (gain > 1e-9).sum(),
                "worst": 100 * gain.max(),
                "fixed": pooled(d, "fixed"),
            }
            for arm in ARMS:
                row[arm] = pooled(d, f"{arm}{lag}")
                row[arm + "_pct"] = 100 * (row[arm] / row["monitor"] - 1)
            if group == "synthetic":
                row["lo"], row["hi"] = interval(d, key, base)
            rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(root / "summary.csv", index=False, float_format="%.12g")
    cols = [
        "task",
        "delay",
        "discovered",
        "first",
        "win",
        "loss",
        "adaptive_pct",
        "bias_pct",
        "rolling_pct",
        "direct_pct",
        "worst",
    ]
    print(summary[cols].round(3).to_string(index=False))


def run(root, workers):
    root.mkdir(exist_ok=True, parents=True)
    events, trace, rows = [], [], []
    with ProcessPoolExecutor(workers) as pool:
        for row, changes, values in pool.map(trial, jobs()):
            rows.append(row)
            events.extend(changes)
            trace.extend(values)
            if len(rows) % 10 == 0:
                print(len(rows), flush=True)
    pd.DataFrame(rows).to_csv(root / "folds.csv", index=False, float_format="%.16g")
    pd.DataFrame(events).to_csv(root / "events.csv", index=False, float_format="%.12g")
    curves = (
        pd.DataFrame(trace)
        .groupby(["task", "start"])[
            ["monitor1", "adaptive1", "rolling1", "adaptive168"]
        ]
        .mean()
        ** 0.5
    )
    curves.to_csv(root / "curves.csv", float_format="%.12g")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if args.download:
        archive("beijing", download=True, sources=SOURCES).close()
    if not args.report_only:
        run(args.directory, args.workers)
    summarize(args.directory)
