"""Replay the frozen 228 splits with one growing mixture. No external score affects fitting."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

import accuracy_tasks as tasks
import numpy as np
import pandas as pd
from lightgbm_moe import Dataset, train
from lightgbm_moe._growing_memory import design, linked, paired, prepare
from lightgbm_moe._growing_train import _params
from lightgbm_moe.growing import fit
from moe_tasks import KEY, SIZES, identity
from report_single import counts, pooled, validate

REFERENCE = (
    Path(__file__).resolve().parents[1] / "bench_results" / "single_lgbm" / "folds.csv"
)


def metrics(prediction, y, logpdf):
    residual = prediction - y
    values = {
        "rmse": np.sqrt(np.mean(residual**2)),
        "mae": np.mean(abs(residual)),
        "nll": -np.mean(logpdf),
    }
    if not np.isfinite(list(values.values())).all():
        raise ValueError("Non-finite test score")
    return values


def trial(reference):
    job = tuple(reference[k] for k in KEY)
    x, y, parts, starts = tasks.sample(job)
    row = identity(job, x, y, parts, starts)
    for key in (*SIZES, "dataset_sha256"):
        if row[key] != reference[key]:
            raise ValueError(f"{job} changed {key}")
    a, v, c, t = parts
    before = np.r_[a, v, c]
    start = perf_counter()
    m = fit(x[a], y[a], validation=(x[v], y[v]), calibration=(x[c], y[c]))
    row["fit_s"] = perf_counter() - start
    lag = linked(x[a], y[a])
    row["memory"] = lag is not None
    row["rebuilt"] = any(
        e["action"] == "rebuild" and e["accepted"] for e in m.history
    ) and not any(e["action"] == "confirm" and not e["accepted"] for e in m.history)
    row["experts"] = m.n_experts
    row["stay"] = m.persistence
    row["root_trees"] = m.history[0]["trees"]
    row["max_trees"] = max(m.history[-1]["trees"])
    row["confirmed"] = not any(
        e["action"] == "confirm" and not e["accepted"] for e in m.history
    )
    for action in ("split", "merge", "delete"):
        row[action] = sum(e["action"] == action and e["accepted"] for e in m.history)
    # The same early-stopped tree budget, trained once on all rows available before test.
    z, _, (zv, _), (zc, _) = prepare(x[a], y[a], (x[v], y[v]), (x[c], y[c]), lag)
    features, labels, weights = paired(np.vstack([z, zv, zc]), y[before])
    root = train(
        _params(len(a), memory=lag is not None),
        Dataset(features, label=labels, weight=weights),
        num_boost_round=row["root_trees"],
    )
    p = root.predict(design(x[t], lag), num_threads=1)
    row["root_rmse"] = np.sqrt(np.mean((p - y[t]) ** 2))
    row["root_mae"] = np.mean(abs(p - y[t]))
    dist = m.predict_distribution(x[t])
    for k, value in metrics(dist.mean, y[t], dist.logpdf(y[t])).items():
        row["independent_" + k] = value
    if m.n_experts == 1 and m.history[-1]["trees"] == [row["root_trees"]]:
        np.testing.assert_allclose(p, dist.mean, atol=1e-12, rtol=1e-12)
    if job[1] in tasks.ORDERED:
        preds, logp, raw = [], [], []
        changes = 0
        for segment in np.split(t, np.flatnonzero(starts[t][1:]) + 1):
            raw.append(
                root.predict(design(x[segment], lag, y=y[segment]), num_threads=1)
            )
            s = m.filter()
            d = s.predict_then_observe(x[segment], y[segment])
            changes += sum(e["accepted"] for e in s.history)
            preds.append(d.mean)
            logp.append(d.logpdf(y[segment]))
        row["births"] = changes
        err = np.concatenate(raw) - y[t]
        row["causal_root_rmse"] = np.sqrt(np.mean(err**2))
        row["causal_root_mae"] = np.mean(abs(err))
        for k, value in metrics(
            np.concatenate(preds), y[t], np.concatenate(logp)
        ).items():
            row["sequential_" + k] = value
    return row


def report(frame, reference, root):
    validate(reference)
    data = reference.merge(
        frame,
        on=[*KEY, *SIZES, "dataset_sha256"],
        how="inner",
        validate="one_to_one",
        suffixes=("_old", ""),
    )
    if len(data) != len(reference) or len(frame) != len(reference):
        raise ValueError("Incomplete benchmark or changed input fingerprint")
    for mode in ("independent", "sequential", "root"):
        mask = (
            data.task.isin(tasks.ORDERED)
            if mode == "sequential"
            else np.ones(len(data), bool)
        )
        metrics = ["rmse", "mae"] if mode == "root" else ["rmse", "mae", "nll"]
        values = data[[mode + "_" + k for k in metrics]].to_numpy()
        if (
            not np.isfinite(values[mask]).all()
            or not np.isnan(values[~mask]).all()
            or np.any(values[mask, :2] <= 0)
        ):
            raise ValueError(f"Invalid {mode} scores")
    references = ("frozen", "lightgbm", "root")
    if "memory" in frame:
        # v1 did not have a causal root. Preserve its original report when
        # rebuilding the archive, and compare v2 to v1 by exact split keys.
        previous = pd.read_csv(REFERENCE.parents[1] / "growing" / "folds.csv")
        keys = [*KEY, *SIZES, "dataset_sha256"]
        scores = [
            f"{mode}_{metric}"
            for mode in ("independent", "sequential")
            for metric in ("mae", "rmse")
        ]
        lookup = previous[keys + scores].rename(columns={k: "v1_" + k for k in scores})
        data = data.merge(lookup, on=keys, how="inner", validate="one_to_one")
        if len(data) != len(reference):
            raise ValueError("Unmatched growing baseline")
        references = (*references, "v1")
        if not {"causal_root_rmse", "causal_root_mae"} <= set(data):
            raise ValueError("Missing causal root scores")
    if "causal_root_rmse" in data:
        values = data[["causal_root_rmse", "causal_root_mae"]].to_numpy()
        ordered = data.task.isin(tasks.ORDERED)
        if (
            not np.isfinite(values[ordered]).all()
            or not np.isnan(values[~ordered]).all()
            or np.any(values[ordered] <= 0)
        ):
            raise ValueError("Invalid causal root scores")
    records = []
    for (group, name), block in data.groupby(["group", "task"], sort=False):
        modes = [("independent", "moe", "tuned")]
        if name in tasks.ORDERED:
            modes.append(("sequential", "filter", "ordered"))
        for mode, frozen, baseline in modes:
            r = {
                "group": group,
                "task": name,
                "mode": mode,
                "folds": len(block),
                "test": block.test.sum(),
                "multiple": (block.experts > 1).sum(),
                "births": int(block.births.sum()) if mode == "sequential" else 0,
            }
            for metric in ("rmse", "mae"):
                r[metric] = pooled(block, mode, metric)
                root_name = (
                    "causal_root"
                    if mode == "sequential" and "causal_root_rmse" in block
                    else "root"
                )
                methods = {
                    "frozen": frozen,
                    "lightgbm": baseline,
                    "root": root_name,
                    "v1": "v1_" + mode,
                }
                for label in references:
                    method = methods[label]
                    r[label + "_" + metric] = pooled(block, method, metric)
                    if metric == "rmse":
                        r["vs_" + label] = r[metric] / r[label + "_" + metric]
            r["nll"] = np.average(block[mode + "_nll"], weights=block.test)
            records.append(r)
    results = pd.DataFrame(records)
    results.to_csv(root / "tasks.csv", index=False)
    summary = []
    for (group, mode), block in results.groupby(["group", "mode"], sort=False):
        for label in references:
            ratios = block["vs_" + label]
            wins, ties, losses = counts(ratios)
            summary.append(
                {
                    "group": group,
                    "mode": mode,
                    "reference": label,
                    "wins": wins,
                    "ties": ties,
                    "losses": losses,
                    "rmse_ratio": np.exp(np.log(ratios).mean()),
                    "mae_ratio": np.exp(
                        np.log(block.mae / block[label + "_mae"]).mean()
                    ),
                }
            )
    summary = pd.DataFrame(summary)
    summary.to_csv(root / "summary.csv", index=False)
    print(summary.round(5).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, default=Path("growing-output"))
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    ref = pd.read_csv(REFERENCE)
    validate(ref)
    path = args.output / "folds.csv"
    if not args.report:
        rows = {}
        with ProcessPoolExecutor(args.workers) as pool:
            jobs = {
                pool.submit(trial, r): i for i, r in enumerate(ref.to_dict("records"))
            }
            for f in as_completed(jobs):
                rows[jobs[f]] = f.result()
                print(len(rows), f.result()["task"], f.result()["fold"], flush=True)
        pd.DataFrame([rows[i] for i in range(len(ref))]).to_csv(path, index=False)
    report(pd.read_csv(path), ref, args.output)


if __name__ == "__main__":
    main()
