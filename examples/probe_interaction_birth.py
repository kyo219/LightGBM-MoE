"""Isolate one proposed birth direction on six-feature simulations. Research only."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from benchmark_latent_regimes import FIT, attribution
from lightgbm_moe import _growing_train as training
from lightgbm_moe import growing
from lightgbm_moe._switching import _log_density

BASE = training._seeds
CASES = ("single", "pair", "smooth", "stable")
SEEDS = range(562900, 562912)


def interaction(x, error, w, *, allow_cut):
    """Propose at most one extra split from persistent pairwise residual scores."""
    yield from BASE(x, error, w, allow_cut=allow_cut)
    if not np.all(w == 1):
        return
    # Search the first half. Require support for that exact pair in the second.
    a, b = np.triu_indices(x.shape[1], 1)
    z = np.sign(x - np.median(x, axis=0))
    r = np.clip(error / np.sqrt(np.mean(error**2) + 1e-12), -4, 4)
    scores = r[:, None] * z[:, a] * z[:, b]
    strengths = []
    for block in np.array_split(scores, 2):
        block = block - block.mean(0)
        cross = block[8:] * sum(block[8 - j : -j] for j in range(1, 9))
        strengths.append(cross.sum(0) / np.sqrt((cross**2).sum(0) + 1e-12))
    j = int(strengths[0].argmax())
    if strengths[0][j] > np.sqrt(2 * np.log(scores.size)) and strengths[1][j] > 3:
        column = scores[:, j : j + 1]
        side = training._groups((column + training._neighbors(column))[:, 0], w)
        if side is not None:
            yield "persistent", side, None


def sample(seed, law):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(FIT + 2000, 6))
    state = np.cumsum(rng.random(len(x)) < 0.035) % 2
    a, b = x.T[:2]
    signal = {
        "single": np.sign(a),
        "pair": np.sign(a) * np.sign(b),
        "smooth": np.tanh(2 * a) * np.tanh(2 * b),
        "stable": np.zeros(len(x)),
    }[law]
    y = (2 * state - 1) * 2 * signal + 0.6 * rng.normal(size=len(x))
    return x, y, state


def trial(job):
    seed, case = job
    x, y, state = sample(seed, case)
    rows = []
    for method, propose in (("v3.1", BASE), ("pair_score", interaction)):
        # Restrict the intervention to proposal generation, inside one worker.
        with patch.object(training, "_seeds", propose):
            m = growing.fit(
                x[:3400],
                y[:3400],
                validation=(x[3400:4400], y[3400:4400]),
                calibration=(x[4400:FIT], y[4400:FIT]),
            )
        test = x[FIT:]
        errors = y[FIT:, None] - m.predict_experts(test)
        q, _, lp = m._model.gate.infer(
            m.predict_proba(test), _log_density(errors, m.predict_scales(test))
        )
        rows.append(
            {
                "seed": seed,
                "case": case,
                "method": method,
                "experts": m.n_experts,
                "balanced": attribution(m, x, y, state, q)
                if case != "stable"
                else None,
                "nll": -lp.mean(),
                "rmse": np.mean((q * errors).sum(1) ** 2) ** 0.5,
            }
        )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    jobs = [(s, c) for s in SEEDS for c in CASES]
    with ProcessPoolExecutor(args.workers) as pool:
        frame = pd.DataFrame([row for rows in pool.map(trial, jobs) for row in rows])
    args.output.parent.mkdir(exist_ok=True, parents=True)
    frame.to_csv(args.output, index=False)
    print(
        frame.groupby(["case", "method"])
        .agg(
            experts=("experts", "mean"),
            balanced=("balanced", "mean"),
            nll=("nll", "mean"),
            rmse=("rmse", lambda z: np.sqrt(np.mean(z**2))),
        )
        .round(5)
        .to_string()
    )
