"""Post-hoc office diagnosis only. Do not use these test labels for selection."""

import argparse
from itertools import product

import numpy as np
import pandas as pd
from adaptive_data import data
from lightgbm_moe.local_growth import fit


def diagnose():
    x, y, s = data("office", 2)
    a, b = s.inner[-1]
    full = fit(x[a], y[a], x[b], y[b])
    base = fit(x[a], y[a], x[b], y[b], local=False)
    rows = []
    for window, indices in [("selection", b), ("test", s.test)]:
        parts = full.contributions(x[indices])
        ids = [
            i + 1
            for i, q in enumerate(full.history)
            if q["choice"] in ("product", "local_linear")
        ]
        assert len(ids) == 5

        def add(kind, key, pred, window=window, indices=indices):
            rows.append(
                {
                    "window": window,
                    "kind": kind,
                    "key": key,
                    "rmse": np.mean((pred - y[indices]) ** 2) ** 0.5,
                }
            )

        add("separate", "global", base.predict(x[indices]))
        for j, pred in enumerate(parts.cumsum(axis=1).T):
            add("prefix", str(j), pred)
        for flags in product([False, True], repeat=len(ids)):
            weights = np.ones(parts.shape[1])
            weights[ids] = flags
            add("subset", "keep" + "".join(str(int(v)) for v in flags), parts @ weights)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    diagnose().to_csv(ap.parse_args().out, index=False)
