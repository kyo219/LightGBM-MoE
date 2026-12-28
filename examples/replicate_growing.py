"""Run the second regime replication with a single installed version, or compare all three."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import benchmark_directed as directed
import benchmark_latent_regimes as latent
import pandas as pd
from report_growing_regimes import paired

LATENT = range(871050, 871066)
DIRECTED = range(975010, 975020)


def run(folder, workers):
    folder.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(workers) as pool:
        jobs = [(s, c) for s in LATENT for c in latent.CASES]
        rows = [r for batch in pool.map(latent.trial, jobs) for r in batch]
        pd.DataFrame(rows).to_csv(folder / "latent.csv", index=False)
        jobs = [(c, s) for s in DIRECTED for c in directed.CASES]
        rows = list(pool.map(directed.trial, *zip(*jobs, strict=True)))
        pd.DataFrame(rows).to_csv(folder / "directed.csv", index=False)


def compare(folder):
    blocks = []
    for name, cases, seeds in [
        ("latent", (*latent.CASES, "turnover"), LATENT),
        ("directed", directed.CASES, DIRECTED),
    ]:
        current = pd.read_csv(folder / f"{name}.csv")
        for version in ("v2", "v3"):
            old = pd.read_csv(folder / version / f"{name}.csv")
            table = pd.DataFrame(paired(old, current, cases, seeds))
            blocks.append(
                table.rename(columns={"v2": "previous", "v3": "current"}).assign(
                    reference=version, suite=name
                )
            )
    return pd.concat(blocks, ignore_index=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    if args.report:
        result = compare(args.folder)
        result.to_csv(args.folder / "comparison.csv", index=False)
        print(result.round(5).to_string(index=False))
    else:
        run(args.folder, args.workers)
