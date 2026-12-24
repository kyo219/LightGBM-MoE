"""Let the single-state control learn the same conditional variance tree as v5.1."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from lightgbm_moe import _growing_train as train
from lightgbm_moe import growing
from lightgbm_moe._growing_memory import design
from replicate_specialization import diagnostic_jobs, field, fixed_results


def trial(job):
    group, data = job
    x, y = field.inputs(data, True, False)
    a, v, c = data.cuts
    with (
        patch.object(train, "_edits", return_value=()),
        patch.object(train, "_lag_split", return_value=None),
    ):
        fitted = growing.fit(
            x[:a], y[:a], validation=(x[a:v], y[a:v]), calibration=(x[v:c], y[v:c])
        )
    if fitted.n_experts != 1 or "offset_column" not in fitted.history[0]:
        raise ValueError("Expected a single state on the change target")
    test = design(x[c:], fitted._lag, y=y[c:])
    means, scales, prior, _ = field.frozen(fitted._model, test, y[c:])
    dist = growing._distribution(means, prior, scales)
    return dict(
        group=group,
        task=data.name,
        fold=data.number,
        start=data.origin,
        sha256=data.fingerprint(),
        splits=fitted.history[-1]["variance_splits"][0],
        **field.score(y[c:], dist.mean, -dist.logpdf(y[c:])),
    )


def summarize(frame, folder):
    keys = ["group", "task", "fold", "start", "sha256", "n"]
    scores = frame.merge(
        fixed_results(folder),
        how="outer",
        on=keys,
        validate="one_to_one",
        suffixes=("_one", "_multi"),
    )
    metrics = ["sse_one", "sse_multi", "nll_sum_one", "nll_sum_multi"]
    if len(scores) != 39 or not np.isfinite(scores[metrics]).all().all():
        raise ValueError("Missing or unpaired trials")
    g = scores.groupby(["group", "task"])[["n", *metrics]].sum()
    print(
        pd.DataFrame(
            {
                "rmse_one": np.sqrt(g.sse_one / g.n),
                "rmse_multi": np.sqrt(g.sse_multi / g.n),
                "nll_one": g.nll_sum_one / g.n,
                "nll_multi": g.nll_sum_multi / g.n,
            }
        )
        .round(5)
        .to_string()
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    jobs = diagnostic_jobs()
    with ProcessPoolExecutor(4) as pool:
        frame = pd.DataFrame(pool.map(trial, jobs))
    summarize(frame, args.folder)
    frame.to_csv(args.folder / "single_state.csv", index=False)
