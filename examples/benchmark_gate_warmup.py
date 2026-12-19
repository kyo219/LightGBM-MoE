"""Gate diagnostics using v3 choices, or independently tuned schedule comparisons."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from benchmark import CAPS, CHECKPOINTS, FOLDS, GRID, cached, choose, cost, models
from benchmark_report import write_table
from benchmark_tasks import CONTROLS, TASKS, control


def training_curve(mode, config, data, train, valid, *, budgets):
    """Change the gate rate explicitly so every schedule can run on the same build."""
    rate = config[1]
    early, duration = {"warm": (np.sqrt(rate), 5), "first": (1.0, 1), "unit": (1.0, None)}[mode]
    per_round = cost("moe", config[0])
    (b,) = models("moe", config, data.x[train], data.y[train], budgets[-1] // per_round)
    b.reset_parameter({"mixture_gate_learning_rate": early})
    previous = 0
    for budget in budgets:
        for t in range(previous, budget // per_round):
            if t == duration:
                b.reset_parameter({"mixture_gate_learning_rate": rate})
            b.update()
        previous = budget // per_round
        yield b.predict(data.x[valid]) - data.y[valid], b


def search(mode, data, split):
    def scores(config, train, valid):
        return [
            np.sqrt(np.mean(e**2)) for e, _ in training_curve(mode, config, data, train, valid, budgets=CHECKPOINTS)
        ]

    grid = np.array([[scores(config, a, b) for a, b in split.inner] for config in GRID]).mean(axis=1)
    if not np.isfinite(grid).all():
        raise ValueError("Non-finite validation score")
    for cap in CAPS:
        score, budget, config = choose(grid, cap)
        err, b = next(training_curve(mode, config, data, split.train, split.test, budgets=[budget]))
        leaves = b._mixture_num_leaves()
        if leaves > budget or not np.isfinite(err).all():
            raise ValueError("Invalid evaluation")
        yield {
            "method": mode,
            "cap": cap,
            "test": len(err),
            "rmse": np.sqrt(np.mean(err**2)),
            "mae": np.mean(np.abs(err)),
            "leaves": leaves,
            "inner_rmse": score,
            "budget": budget,
            "max_leaves": config[0],
            "rate": config[1],
            "min_rows": config[2],
        }


def diagnose(mode, data, split, row):
    config = int(row["max_leaves"]), float(row["rate"]), int(row["min_rows"])
    rounds = int(row["rounds"])
    x, y = data.x[split.test], data.y[split.test]
    (b,) = models("moe", config, data.x[split.train], data.y[split.train], rounds)
    if mode == "before":
        b.reset_parameter({"mixture_gate_learning_rate": config[1]})
    initial = b.get_responsibilities()
    confidence = change = None
    for t in range(rounds):
        b.update()
        if t == 4:
            confidence = b.predict_regime_proba(x).max(axis=1).mean()
        if t == 5:
            change = np.mean(initial.argmax(axis=1) != b.get_responsibilities().argmax(axis=1))
    f = b.predict_expert_pred(x)
    p = b.predict_regime_proba(x)
    mixed = (p * f).sum(axis=1)
    hard = f[np.arange(len(y)), p.argmax(axis=1)]
    # The closest convex blend uses test labels. It is an error bound only.
    closest = np.clip(y, f.min(axis=1), f.max(axis=1))
    rmse = np.sqrt(np.mean((mixed - y) ** 2))
    if mode == "before":
        np.testing.assert_allclose(rmse, float(row["rmse"]), rtol=1e-6)
    return {
        "method": mode,
        "cap": int(row["cap"]),
        "test": len(y),
        "train": len(split.train),
        "rounds": rounds,
        "warm_confidence": confidence,
        "first_reassignment": change,
        "rmse": rmse,
        "hard_rmse": np.sqrt(np.mean((hard - y) ** 2)),
        "oracle_rmse": np.sqrt(np.mean((closest - y) ** 2)),
        "expert_gap": np.sqrt(np.mean((f[:, 0] - f[:, 1]) ** 2)),
    }


def evaluate(job):
    name, fold, mode, choices = job
    if name in CONTROLS:
        data = control(name, 1801 + fold)
        split = data.splits[0]
    else:
        data = cached(name)
        split = data.splits[fold]
    rows = [diagnose(mode, data, split, row) for row in choices] if choices else search(mode, data, split)
    return [{"task": name, "fold": fold, **r} for r in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--output", type=Path, default=Path("benchmark-output"))
    parser.add_argument("--search", action="store_true", help="Retune each schedule instead of replaying v3 choices")
    args = parser.parse_args()
    choices = {}
    modes = ("warm", "first", "unit")
    if not args.search:
        modes = ("before", "after")
        path = Path(__file__).resolve().parents[1] / "bench_results/regression_v3/raw/folds.csv"
        with path.open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["method"] == "moe":
                    choices.setdefault((r["task"], int(r["fold"])), []).append(r)
    jobs = [
        (name, fold, mode, None if args.search else choices[name, fold])
        for name in TASKS
        for fold in range(FOLDS.get(name, 5))
        for mode in modes
    ]
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = [row for batch in pool.map(evaluate, jobs) for row in batch]
    args.output.mkdir(parents=True, exist_ok=True)
    write_table(args.output / ("schedules.csv" if args.search else "routing.csv"), rows)


if __name__ == "__main__":
    main()
