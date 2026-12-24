"""Check the default MoE against the pre-consolidation predictions on the same rows."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import lightgbm_moe as lgb
import numpy as np
import pandas as pd
from moe_tasks import SIZES, evaluate, identity, sensor, synthetic

REFERENCE = Path(__file__).resolve().parents[1] / "bench_results" / "regime_opening"


def replay(row):
    job = row["group"], row["task"], row["fold"]
    if job[0] == "sensor":
        sample = sensor(int(job[1].split("_")[1]), job[2])
    else:
        sample = synthetic(*job[1:])
    x, y, (train, valid, cal, test), starts = sample
    current = identity(job, *sample)
    for key in (*SIZES, "dataset_sha256"):
        if current[key] != row[key]:
            raise ValueError(f"Changed {key} for {job}")

    model = lgb.fit_moe(
        x[train],
        y[train],
        validation=(x[valid], y[valid]),
        calibration=(x[cal], y[cal]),
    )
    scores = evaluate(model, x[test], y[test], starts[test])
    if not np.isfinite(list(scores.values())).all():
        raise ValueError(f"Non-finite forecast for {job}")
    return {key: abs(actual - row[key]) for key, actual in scores.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--sensor", action="store_true", help="Also replay cached MetroPT-3 data."
    )
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        suites = ["opening_test", "sensor"] if args.sensor else ["opening_test"]
        for suite in suites:
            ref = pd.read_csv(
                REFERENCE / f"{suite}.csv",
                converters=dict.fromkeys(("rmse", "nll", "coverage90"), float),
            )
            changes = pd.DataFrame(pool.map(replay, ref.to_dict("records")))
            print(f"{suite} ({len(changes)} splits), maximum absolute differences")
            print(changes.max().to_string(), flush=True)


if __name__ == "__main__":
    main()
