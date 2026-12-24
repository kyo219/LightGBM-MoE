"""Post-hoc check starting both filters from identical pre-change checkpoints."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import lightgbm_moe as lgb
import numpy as np
import pandas as pd
from benchmark_online_regimes import load
from benchmark_regime_revision import PRIMARY, jobs
from benchmark_without_em import MATCH, paired, rmse


def replay(args):
    cache, index, keys, save = args
    model, cases = load(cache / "revision_test" / f"{index:03d}.pkl", keys)
    record, prefix_x, prefix_y, _ = cases[0]
    onset = record["onset"]
    checkpoint = cache / "restart" / f"{record['fold']}.json"
    if save:
        stream = model.filter()
        stream.observe(prefix_x[:onset], prefix_y[:onset])
        stream.save_model(checkpoint)
    rows = []
    for row, x, y, _ in cases:
        np.testing.assert_array_equal(x[:onset], prefix_x[:onset])
        np.testing.assert_array_equal(y[:onset], prefix_y[:onset])
        stream = lgb.AdaptiveRegimeFilter.load_model(checkpoint)
        slots = len(stream.states)
        d = stream.predict_then_observe(x[onset:], y[onset:])
        error = rmse(y[onset:] - d.mean)
        nll = -d.logpdf(y[onset:]).mean()
        if save:
            np.testing.assert_allclose(
                [error, nll],
                [row["previous_post"], row["previous_post_nll"]],
                rtol=1e-10,
            )
        else:
            rows.append(
                {
                    **{k: row[k] for k in MATCH},
                    "onset": onset,
                    "slots": slots,
                    "previous_post": row["previous_post"],
                    "previous_post_nll": row["previous_post_nll"],
                    "restart_post": error,
                    "restart_post_nll": nll,
                    **stream.state_updates,
                }
            )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path, help="Trusted local files only")
    parser.add_argument("--workers", type=int, default=5)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--save", action="store_true")
    actions.add_argument(
        "--resume", type=Path, help="Folder containing revision_test.csv"
    )
    args = parser.parse_args()
    if args.save == hasattr(lgb.AdaptiveRegimeFilter, "state_updates"):
        parser.error("Save with 9d5eb210 and resume with the revision build")
    if args.save:
        (args.cache / "restart").mkdir(exist_ok=True)
    tasks = [
        (args.cache, i, keys, args.save) for i, keys in enumerate(jobs("revision_test"))
    ]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = [row for batch in pool.map(replay, tasks) for row in batch]
    if args.save:
        return
    data = pd.DataFrame(rows)
    original = pd.read_csv(args.resume / "revision_test.csv")
    keys = [*MATCH, "onset"]
    scores = ["previous_post", "previous_post_nll"]
    matches = paired(data, original[[*keys, *scores]], keys)
    for col in scores:
        np.testing.assert_allclose(matches[col + "_x"], matches[col + "_y"], rtol=1e-10)
    data.to_csv(args.resume / "restart.csv", index=False, float_format="%.17g")
    for name, group in (("all", data), ("full", data[data.slots == 3])):
        primary = group[group.task.isin(PRIMARY)]
        ratios = []
        for _, part in primary.groupby("task"):
            size = part.test - part.onset
            ratios.append(
                np.sqrt(
                    (size @ part.restart_post.pow(2))
                    / (size @ part.previous_post.pow(2))
                )
            )
        if ratios:
            print(name, len(primary), "mean RMSE ratio", np.mean(ratios))
        for metric in ("post", "post_nll"):
            for part in (primary, group):
                diff = part["restart_" + metric] - part["previous_" + metric]
                print(
                    name,
                    metric,
                    len(part),
                    (diff < -1e-9).sum(),
                    (diff.abs() <= 1e-9).sum(),
                    (diff > 1e-9).sum(),
                )


if __name__ == "__main__":
    main()
