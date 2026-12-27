"""Keep the current experts' posterior initialization and vary only their regression basis."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from benchmark_inherit import data, growing, learn, tr, transform


def replay(job):
    name, i = job
    x, y, (a, b, c, d), _ = data(name, i, "dev")
    model, history, local = tr._select(x[a], y[a], (x[b], y[b]), (x[c], y[c]))
    assert local is None and model.size > 1
    init = model.posterior(x[a], y[a])
    terms, _ = learn(x[a], y[a], local=True)
    z = np.concatenate([a, b, c])
    rows = []
    for method, u in (("plain", x), ("inherit", transform(x, terms))):
        fitted, _, movement = tr._rebuild(
            model.gate,
            init.copy(),
            u[a],
            y[a],
            (u[b], y[b]),
            reference=tr._rms(y[a] - y[a].mean()),
        )
        row = {
            "task": name,
            "fold": i,
            "method": method,
            "experts": model.size,
            "cuts": len(model.gate.cuts),
            "terms": u.shape[1] - x.shape[1],
            "rounds": len(movement),
            "collapsed": fitted is None,
        }
        if fitted is not None:
            final, _ = tr._finalize(
                fitted, u[z], y[z], train_size=len(a), length=history[0]["trees"]
            )
            predictor = growing.GrowingMoE(final, [])
            p = predictor.predict_distribution(u[d])
            row.update(
                rmse=np.sqrt(np.mean((y[d] - p.mean) ** 2)), nll=-p.logpdf(y[d]).mean()
            )
        rows.append(row)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    audit = pd.read_csv(args.folder / "audit.csv")
    jobs = [(r.task, r.fold) for r in audit.itertuples() if r.current_experts > 1]
    with ProcessPoolExecutor(args.jobs) as pool:
        pd.DataFrame([r for batch in pool.map(replay, jobs) for r in batch]).to_csv(
            args.folder / "replay.csv", index=False
        )
