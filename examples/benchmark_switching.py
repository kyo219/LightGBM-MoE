"""One-step rolling forecasts with and without observable regime cues."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from benchmark import CHECKPOINTS, GRID, MODELS, choose, cost, models, predict, search
from benchmark_report import paired_intervals, pool, write_table
from switching_tasks import CONTROL, REAL, SOURCES, load, source

METHODS = ("markov", *MODELS)
TASKS = (*REAL, *CONTROL)


def trees(method, data, split):
    scores = search(method, data, split)
    candidates = [
        {"max_leaves": cfg[0], "rate": cfg[1], "min_rows": cfg[2], "budget": budget, "rmse": score}
        for cfg, line in zip(GRID, scores, strict=True)
        for score, budget in zip(line, CHECKPOINTS, strict=True)
    ]
    score, budget, cfg = choose(scores, CHECKPOINTS[-1])
    rounds = budget // cost(method, cfg[0])
    train = data.x[split.train]
    boosters = models(method, cfg, train, data.y[split.train], rounds)
    for _ in range(rounds):
        for b in boosters:
            b.update()
    pred = predict(boosters, data.x[split.test])
    prob = None
    if method == "moe":
        leaves = boosters[0]._mixture_num_leaves()
        prob = boosters[0].predict_regime_proba(data.x[: split.test[-1] + 1])[:, 1]
    else:
        leaves = sum(t["num_leaves"] for b in boosters for t in b.dump_model()["tree_info"])
    if leaves > budget:
        raise ValueError("Leaf budget exceeded")
    stats = {
        "inner_rmse": score,
        "rounds": rounds,
        "budget": budget,
        "leaves": leaves,
        "max_leaves": cfg[0],
        "rate": cfg[1],
        "min_rows": cfg[2],
    }
    if method == "moe":
        # Diagnostic only, after freezing the validation-selected model.
        experts = boosters[0].predict_expert_pred(data.x[split.test])
        p = prob[split.test]
        np.testing.assert_allclose(pred, (1 - p) * experts[:, 0] + p * experts[:, 1], atol=1e-9)
        weight = prob[split.train].mean()
        fixed = (1 - weight) * experts[:, 0] + weight * experts[:, 1]
        stats["fixed_rmse"] = np.sqrt(np.mean((fixed - data.y[split.test]) ** 2))
    return pred, prob, stats, candidates


def balanced_accuracy(state, assignment):
    if np.unique(state).size != 2:
        return None
    return np.mean([np.mean(assignment[state == k] == k) for k in (0, 1)])


def routing(state, prob, split):
    # State labels enter only after all predictions have been generated.
    # Align the arbitrary state IDs on training rows only.
    label = prob >= 0.5
    train = balanced_accuracy(state[split.train], label[split.train])
    if train is None:
        return None
    if train < 0.5:
        label = ~label
    return balanced_accuracy(state[split.test], label[split.test])


def evaluate(job):
    name, fold = job
    data = load(name, fold if name in CONTROL else 0)
    split = data.splits[0 if name in CONTROL else fold]
    train, test = split.train, split.test
    if not np.isfinite(data.x).all() or not np.isfinite(data.y).all():
        raise ValueError("Non-finite observations")
    details, curves = [], []
    losses = {}
    for method in METHODS:
        if method == "markov":
            from switching_regression import select

            pred, prob, stats, candidates = select(data, split)
        else:
            pred, prob, stats, candidates = trees(method, data, split)
        common = {"task": name, "fold": fold, "method": method}
        curves.extend([{**common, **c} for c in candidates])
        err = pred - data.y[test]
        if not np.isfinite(err).all():
            raise ValueError("Non-finite prediction")
        losses[method] = err**2
        row = {
            **common,
            "train": len(train),
            "test": len(test),
            "rmse": np.sqrt(np.mean(err**2)),
            "mae": np.mean(abs(err)),
            **stats,
        }
        change = data.switched[test]
        for key, mask in [("switch", change), ("stable", ~change & ~data.start[test])]:
            row[f"{key}_n"] = int(mask.sum())
            row[f"{key}_rmse"] = np.sqrt(np.mean(err[mask] ** 2)) if mask.any() else None
        if prob is not None:
            row["balanced_accuracy"] = routing(data.state, prob, split)
        details.append(row)
    # Descriptive uncertainty only. Preserve time blocks and resample entire synthetic runs.
    width = {"metro": 60, "metro_current": 60, "office": 12, "gnp": 4}.get(name, len(test))
    starts = data.start[test].copy()
    starts[0] = True
    offset = np.arange(len(test))
    block = np.cumsum((offset - np.maximum.accumulate(offset * starts)) % width == 0) - 1
    sums = np.column_stack([np.bincount(block, weights=losses[m]) for m in ("moe", *METHODS[:-1])])
    diagnostic = {"task": name, "fold": fold, "test": len(test), "zero_rmse": np.sqrt(np.mean(data.y[test] ** 2))}
    for state in (0, 1):
        values = data.y[test[data.state[test] == state]]
        diagnostic[f"state{state}_n"] = len(values)
        diagnostic[f"state{state}_mean"] = values.mean() if len(values) else None
    return details, curves, sums, diagnostic


def summarize(rows):
    result = {
        "task": rows[0]["task"],
        "method": rows[0]["method"],
        "folds": len(rows),
        "test": sum(r["test"] for r in rows),
        "rmse": pool(rows, "rmse"),
        "mae": pool(rows, "mae"),
    }
    for key in ("switch", "stable"):
        n = f"{key}_n"
        metric = f"{key}_rmse"
        valid = [r for r in rows if r[n]]
        result[n] = sum(r[n] for r in valid)
        result[metric] = pool(valid, metric, n) if valid else None
    if result["method"] == "moe":
        result["fixed_rmse"] = pool(rows, "fixed_rmse")
    acc = [r["balanced_accuracy"] for r in rows if r.get("balanced_accuracy") is not None]
    result["mean_fold_balanced_accuracy"] = np.mean(acc) if acc else None
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--output", type=Path, default=Path("switching-output"))
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    args = parser.parse_args()
    if args.download:
        for f in dict.fromkeys(SOURCES[t] for t in args.tasks if t in SOURCES):
            print(source(f, download=True))
        return
    tasks = list(dict.fromkeys(args.tasks))
    jobs = [(name, i) for name in tasks for i in range(5 if name in CONTROL else 3)]
    details, curves = [], []
    diagnostics = []
    blocks = defaultdict(list)
    with ProcessPoolExecutor(args.jobs) as pool:
        for j, (rows, grid, sums, diagnostic) in enumerate(pool.map(evaluate, jobs), start=1):
            print(f"{j}/{len(jobs)} {rows[0]['task']}", flush=True)
            details.extend(rows)
            curves.extend(grid)
            diagnostics.append(diagnostic)
            blocks[rows[0]["task"]].append(sums)
    summary = [summarize([r for r in details if r["task"] == t and r["method"] == m]) for t in tasks for m in METHODS]
    for name, parts in blocks.items():
        low, high = paired_intervals([np.vstack(parts)] if name in CONTROL else parts)
        methods = {r["method"]: r for r in summary if r["task"] == name}
        for i, m in enumerate(METHODS[:-1]):
            methods[m].update(
                moe_vs_method_pct=100 * (methods["moe"]["rmse"] / methods[m]["rmse"] - 1), low=low[i], high=high[i]
            )
    args.output.mkdir(parents=True, exist_ok=True)
    write_table(args.output / "diagnostics.csv", diagnostics)
    for filename, records in [("summary", summary), ("folds", details), ("search", curves)]:
        write_table(args.output / f"{filename}.csv", records)


if __name__ == "__main__":
    main()
