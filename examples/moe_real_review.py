"""Rolling holdouts with equal search counts and per-fit leaf, elapsed time and RSS ceilings.

Run one family per process to isolate peak RSS. The three local CSVs are required.
"""

import argparse
import csv
import resource
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from benchmark_data import generate_fred_gdp_data, generate_sp500_data, generate_vix_data

import lightgbm_moe as lgb

LEAVES = 800
SECONDS = 1.0
MIB = 512
FAMILIES = {
    "single": {},
    "single_lag": {},
    "auto": {},
    "mixed": {"gate_mse_weight": 1},
    "gmm": {"init": "gmm"},
    "gmm_features": {"init": "gmm_features"},
    "markov": {"smoothing_lambda": 0.3},
    "lag": {},
    "both": {"smoothing_lambda": 0.3},
    "soft": {"hard_m_step": False},
    "warm10": {"warmup_iters": 10},
    "sharp": {"gate_temperature_final": 0.5},
}
DATA = {"gdp": generate_fred_gdp_data, "vix": generate_vix_data, "sp500": generate_sp500_data}


def peak_mib():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2 if sys.platform == "darwin" else 1024)


def train(x, y, end, params, rounds, valid=None):
    start = perf_counter()
    train_data = lgb.Dataset(x[:end], label=y[:end])
    history = {}
    options = {}
    if valid is not None:
        options.update(
            valid_sets=[lgb.Dataset(x[valid], label=y[valid], reference=train_data)],
            valid_names=["inner"],
            callbacks=[lgb.record_evaluation(history)],
        )
    model = lgb.train(params, train_data, num_boost_round=rounds, keep_training_booster=True, **options)
    elapsed = perf_counter() - start
    rss = peak_mib()
    if elapsed > SECONDS or rss > MIB:
        raise RuntimeError(f"Fit exceeded budget: {elapsed:.3f}s, peak RSS {rss:.2f} MiB")
    return model, history, elapsed


def evaluate(x, y, family, cut, stop):
    single = family in ("single", "single_lag")
    if family in ("single_lag", "lag", "both"):
        x = np.column_stack([x, np.vstack([x[:1], x[:-1]])])
    end = cut - 1
    split = int(0.8 * end)
    best = None
    search_s = 0
    for rate in (0.03, 0.1, 0.2):
        for leaves in (4, 8):
            params = dict(
                objective="regression",
                metric="rmse",
                verbosity=-1,
                num_threads=1,
                num_leaves=leaves,
                learning_rate=rate,
                min_data_in_leaf=10,
                seed=917,
            )
            cost = leaves
            if not single:
                params["boosting"] = "mixture"
                params.update({"mixture_" + key: value for key, value in FAMILIES[family].items()})
                cost = 2 * (leaves + 4)
            limit = LEAVES // cost
            _, hist, elapsed = train(x, y, split - 1, params, limit, slice(split, end))
            search_s += elapsed
            scores = hist["inner"]["rmse"]
            idx = int(np.argmin(scores))
            if best is None or scores[idx] < best[0]:
                best = (scores[idx], idx + 1, params, limit)
    score, n, params, limit = best
    if "mixture_gate_temperature_final" in params:
        params["mixture_gate_temperature_final"] **= (n - 1) / (limit - 1)
    b, _, fit_s = train(x, y, end, params, n)
    test = x[cut:stop]
    if single:
        leaves = sum(t["num_leaves"] for t in b.dump_model()["tree_info"])
        pred = b.predict(test)
        delta = ""
    else:
        leaves = b._mixture_num_leaves()
        pred = b.predict_markov(test)
        delta = lgb.diagnose_moe(b, test, y[cut:stop], print_report=False)["routing_delta"]
    rmse = np.sqrt(np.mean((y[cut:stop] - pred) ** 2))
    if not np.isfinite(rmse) or leaves > LEAVES or peak_mib() > MIB:
        raise RuntimeError("Invalid holdout result or resource cap exceeded")
    return [
        family,
        cut,
        stop,
        params["num_leaves"],
        params["learning_rate"],
        n,
        leaves,
        score,
        rmse,
        delta,
        search_s,
        fit_s,
        peak_mib(),
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=FAMILIES)
    args = parser.parse_args()
    cache = Path(__file__).parent / "data_cache"
    for name in ("fred_GDPC1.csv", "sp500_GSPC.csv", "vix_VIX.csv"):
        if not (cache / name).is_file():
            raise FileNotFoundError(cache / name)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        "data family start end leaves_per_tree rate rounds leaves valid_rmse rmse routing_delta search_s fit_s peak_mib".split()
    )
    for name, generate in DATA.items():
        x, y, _ = generate()
        for fold in (7, 8, 9):
            writer.writerow([name, *evaluate(x, y, args.family, len(y) * fold // 10, len(y) * (fold + 1) // 10)])
            sys.stdout.flush()
