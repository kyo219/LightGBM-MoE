"""One-step forecasts with latent reversal, directional cycles and four controls.

The training, validation, calibration and test blocks contain 1900, 600, 700
and 1500 consecutive observations. Only the simulator uses the true states.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm_moe import growing

CASES = ("flip", "tricycle", "skew", "persistent", "iid", "scale", "stable")
DEVELOPMENT = range(931460, 931463)
FRESH = range(932900, 932910)


def sample(case, seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(4700, 4))
    noise = rng.normal(size=len(x))
    jumps = rng.uniform(size=len(x))
    s = np.cumsum(
        jumps
        < {
            "flip": 0.94,
            "tricycle": 0.83,
            "persistent": 0.05,
            "iid": 0.5,
            "scale": 0.05,
            "skew": 0.10,
            "stable": 0.5,
        }[case]
    )
    if case in ("tricycle", "skew"):
        s %= 3
        if case == "skew":
            for t in range(1, len(x)):
                last = s[t - 1]
                s[t] = (last + int(jumps[t] < [0.02, 0.09, 0.22][last])) % 3
        y = (
            np.array([-3.0, 0.35, 2.9])[s] * x[:, 1]
            + np.array([-0.6, 1.0, -1.0])[s]
            + 0.65 * noise
        )
    else:
        s %= 2
        y = (
            (2 * s - 1) * 2.65 * x[:, 1] + 0.65 * noise
            if case not in ("scale", "stable")
            else noise * (np.where(s, 0.4, 2.0) if case == "scale" else 0.8)
        )
    return x, y + 1.3 * x[:, 0], s


def trial(case, seed):
    x, y, _ = sample(case, seed)
    m = growing.fit(
        x[:1900],
        y[:1900],
        validation=(x[1900:2500], y[1900:2500]),
        calibration=(x[2500:3200], y[2500:3200]),
    )
    x, y = x[3200:], y[3200:]
    stream = m.filter()
    d = stream.predict_then_observe(x, y)
    return {
        "case": case,
        "seed": seed,
        "k": m.n_experts,
        "stay": m.persistence,
        "transition": int(getattr(m._model.gate, "matrix", None) is not None),
        "nll": -d.logpdf(y).mean(),
        "rmse": np.sqrt(((d.mean - y) ** 2).mean()),
        "changes": sum(e["accepted"] for e in stream.history),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = [
        trial(case, seed)
        for seed in (FRESH if args.fresh else DEVELOPMENT)
        for case in CASES
    ]
    table = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False)
    for case, group in table.groupby("case"):
        print(
            case,
            len(group),
            int(group.transition.sum()),
            np.mean(group.nll),
            np.sqrt(np.mean(group.rmse**2)),
        )
