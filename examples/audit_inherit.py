"""Replay the effect of extending only searches that stopped at the unmodified root."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from benchmark_inherit import EXTRA, GROUPED, data, growing


def history(job):
    name, i = job
    x, y, (a, b, c, d), _ = data(name, i, "dev")
    m = growing.fit(x[a], y[a], validation=(x[b], y[b]), calibration=(x[c], y[c]))
    pred = m.predict_distribution(x[d])
    actions = [
        e["action"]
        for e in m.history
        if e["action"] not in ("root", "refit") and e.get("accepted")
    ]
    confirmed = any(e["action"] == "confirm" for e in m.history)
    return {
        "task": name,
        "fold": i,
        "actions": " ".join(actions),
        "confirmed": confirmed,
        "current_experts": m.n_experts,
        "current_rmse": np.sqrt(np.mean((y[d] - pred.mean) ** 2)),
        "current_nll": -pred.logpdf(y[d]).mean(),
        "eligible": not confirmed and not actions and m.n_experts == 1,
    }


def audit(current, folder):
    keys = ["task", "fold"]
    scores = pd.read_csv(folder / "local_real.csv")

    def rows(method):
        return scores[scores.method == method].set_index(keys).sort_index()

    out = current.set_index(keys).sort_index()
    root = rows("root")
    proposed = rows("inherit")
    previous = pd.read_csv(folder.parent / "split_cost/real.csv")
    out["previous"] = previous[previous.method == "nested"].set_index(keys).status
    out["proposal"] = proposed.status
    out["reason"] = proposed.reason
    # If the split failed confirmation, do not try another change on those rows.
    use = out.eligible & ~out.reason.isin(["confirmation", "parent_confirmation"])
    out["extension"] = out.proposal.where(use, "unchanged")
    for col in ["rmse", "nll"]:
        old = out["current_" + col]
        np.testing.assert_allclose(old[out.eligible], root.loc[out.eligible, col])
        out["extension_" + col] = proposed[col].where(use, old)
    return out.reset_index()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.jobs) as pool:
        current = pd.DataFrame(
            list(
                pool.map(
                    history, [(name, i) for name in GROUPED + EXTRA for i in range(5)]
                )
            )
        )
    audit(current, args.folder).to_csv(args.folder / "audit.csv", index=False)
