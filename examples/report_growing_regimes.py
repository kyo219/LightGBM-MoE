"""Require every matched case and seed, then compute per-seed paired changes."""

import argparse
from pathlib import Path

import benchmark_directed as directed
import benchmark_latent_regimes as latent
import benchmark_recovery as recovery
import numpy as np
import pandas as pd
from benchmark_observed_regimes import summarize


def paired(old, new, cases, seeds):
    expected = pd.MultiIndex.from_product((cases, seeds), names=("case", "seed"))
    frames = []
    for frame in old, new:
        keyed = frame.set_index(["case", "seed"])
        if not keyed.index.sort_values().equals(expected.sort_values()):
            raise ValueError("Missing or extra regime experiment")
        frames.append(keyed.loc[expected])
    if "onset" in old and not frames[0].onset.equals(frames[1].onset):
        raise ValueError("Different change positions")
    for case in cases:
        metrics = ["rmse", "nll"]
        if case in ("joint", "volatility"):
            metrics += ["balanced", "flat_nll", "reset_nll", "reset_rmse"]
        elif case == "turnover":
            metrics += ["late_rmse", "return_rmse", "replacements", "return_edits"]
        for key in metrics:
            a, b = (frame.loc[case, key].to_numpy(dtype=float) for frame in frames)
            if not np.isfinite([a, b]).all():
                raise ValueError("Nonfinite regime score")
            # All seeds of any one scenario have the same test length.
            if key.endswith("rmse"):
                a, b = a**2, b**2
                points = np.sqrt([a.mean(), b.mean()])
            else:
                points = a.mean(), b.mean()
            yield {
                "case": case,
                "metric": key,
                "seeds": len(a),
                "v2": points[0],
                "v3": points[1],
                "decreased": int((b < a).sum()),
                "equal": int((b == a).sum()),
                "increased": int((b > a).sum()),
            }


def report(folder):
    parts = []
    for name, previous, cases, seeds in [
        ("latent", folder / "v2/latent.csv", (*latent.CASES, "turnover"), latent.FRESH),
        ("directed", folder / "v2/directed.csv", directed.CASES, directed.FRESH),
        (
            "recovery",
            folder.parent / "growing_v2/replication.csv",
            recovery.CASES,
            recovery.REPLICATION,
        ),
    ]:
        old = pd.read_csv(previous)
        new = pd.read_csv(folder / f"{name}.csv")
        parts.append(pd.DataFrame(paired(old, new, cases, seeds)).assign(suite=name))
    for root in folder, folder / "v2":
        scores = summarize(pd.read_csv(root / "observed.csv"))
        scores.to_csv(root / "observed_summary.csv", index=False)
    return pd.concat(parts, ignore_index=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    path = parser.parse_args().folder
    table = report(path)
    table.to_csv(path / "comparison.csv", index=False)
    print(table.round(5).to_string(index=False))
