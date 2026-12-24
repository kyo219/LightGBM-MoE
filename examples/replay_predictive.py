"""Compare known development periods with the saved v5.1 gate diagnostics."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from benchmark_predictive import trial
from replicate_specialization import diagnostic_jobs


def score(job):
    group, data = job
    rows = {row["method"]: row for row in trial(data)}
    return {
        "group": group,
        **rows["fixed"],
        "reset_sse": rows["reset"]["sse"],
        "reset_nll": rows["reset"]["nll_sum"],
        "online_sse": rows["online"]["sse"],
        "revisions": rows["online"]["revisions"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    rows = []
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for row in pool.map(score, diagnostic_jobs()):
            print(row["group"], row["task"], row["fold"], flush=True)
            rows.append(row)
    ref = (
        Path(__file__).resolve().parents[1]
        / "bench_results/mean_specialization/gate_means.csv"
    )
    keys = ["group", "task", "fold", "n", "sha256"]
    before = pd.read_csv(ref).set_index(keys).sort_index()
    after = pd.DataFrame(rows).set_index(keys).sort_index()
    pd.testing.assert_index_equal(before.index, after.index)
    np.testing.assert_allclose(
        after.reset_sse - after.sse, 2 * after.alignment - after.energy, atol=1e-8
    )
    after.assign(v51_sse=before.sse, v51_nll=before.nll).to_csv(args.output)


if __name__ == "__main__":
    main()
