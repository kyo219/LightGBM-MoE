"""Paired E-step ablations. Requires isolated build with bench_results/em_audit/audit.patch."""

import argparse
import csv
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import lightgbm_moe as lgb
import numpy as np
import pandas as pd
from benchmark import CHECKPOINTS, choose, cost, models, predict, search
from switching_tasks import CONTROL, load

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "bench_results/switching_v1/folds.csv"


def dataset(row):
    synthetic = row["task"] in CONTROL
    fold = int(row["fold"])
    d = load(row["task"], fold if synthetic else 0)
    return d, d.splits[0 if synthetic else fold]


def mode(name, seed=None):
    os.environ["AUDIT_ESTEP"] = name
    if seed is None:
        os.environ.pop("AUDIT_SHUFFLE", None)
    else:
        os.environ["AUDIT_SHUFFLE"] = str(seed)


def check():
    d = load("visible", 0)
    for name in ("fixed", "once", "full"):
        mode(name)
        m = models("moe", (8, 0.15, 5), d.x, d.y, 7)[0]
        prev = m.get_responsibilities()
        for t in range(1, 8):
            m.update()
            r = m.get_responsibilities()
            changed = t >= 6 and (name == "full" or (name == "once" and t == 6))
            if np.array_equal(prev, r) == changed:
                raise RuntimeError("Check native library and audit.patch")
            prev = r


def tune(row):
    d, s = dataset(row)
    mode("fixed")
    val, budget, cfg = choose(search("moe", d, s), CHECKPOINTS[-1])
    rounds = budget // cost("moe", cfg[0])
    b = models("moe", cfg, d.x[s.train], d.y[s.train], rounds)
    for _ in range(rounds):
        b[0].update()
    err = predict(b, d.x[s.test]) - d.y[s.test]
    return [
        {
            "task": row["task"],
            "fold": row["fold"],
            "rounds": rounds,
            "leaves": cfg[0],
            "rate": cfg[1],
            "minimum": cfg[2],
            "inner": val,
            "rmse": np.sqrt(np.mean(err**2)),
            "full": float(row["rmse"]),
        }
    ]


def separate(x, y, test, initial, params):
    # Actual independent LightGBMs, including their own bins and initial means.
    group = (initial > 0.5).astype(int)
    assert np.all((initial == 0) | (initial == 1)) and np.unique(group).size == 2
    experts = []
    for k in range(2):
        mask = group == k
        m = lgb.train(params, lgb.Dataset(x[mask], label=y[mask]))
        experts.append(m.predict(test))
    gate = lgb.train(
        dict(params, objective="binary", num_leaves=4, lambda_l2=1.0),
        lgb.Dataset(x, label=group),
    )
    return gate.predict(test), np.column_stack(experts)


def score(p, experts, y):
    return np.sqrt(np.mean(((1 - p) * experts[:, 0] + p * experts[:, 1] - y) ** 2))


def trace(row):
    d, s = dataset(row)
    x, y, test, target = d.x[s.train], d.y[s.train], d.x[s.test], d.y[s.test]
    rounds = int(row["rounds"])
    cfg = int(row["max_leaves"]), float(row["rate"]), int(row["min_rows"])
    params = models("single", cfg, x, y, rounds)[0].params
    base = {"task": row["task"], "fold": int(row["fold"]), "rounds": rounds}
    results = []
    extra = row.get("extra", False)
    for init in (
        "auto",
        "interaction",
        "projected_interaction",
        "kmeans_features",
        "gmm_features",
        "gmm",
        "shuffle",
    ):
        if extra and init not in ("auto", "interaction", "shuffle", "kmeans_features"):
            continue
        base.pop("separate", None)
        base.pop("separate_hard", None)
        outputs = {}
        variants = ["fixed", "full"]
        if init in ("auto", "interaction"):
            variants = ["fixed", "locked", "once", "stop10", "stop20", "stop40", "full"]
        for name in variants:
            mode(name, 8801 + int(row["fold"]) if init == "shuffle" else None)
            config = dict(
                params,
                boosting="mixture",
                mixture_init="auto" if init == "shuffle" else init,
            )
            model = lgb.Booster(config, lgb.Dataset(x, label=y))
            r0 = model.get_responsibilities()[:, 1]
            if name == "fixed":
                initial = r0
                if np.unique(initial).tolist() == [0.0, 1.0]:
                    pg, ex = separate(x, y, test, initial, params)
                    base["separate"] = score(pg, ex, target)
                    base["separate_hard"] = score(pg > 0.5, ex, target)
            else:
                np.testing.assert_array_equal(r0, initial)
            prev = initial
            flips = np.zeros(len(y), dtype=int)
            for t in range(1, rounds + 1):
                model.update()
                r = model.get_responsibilities()[:, 1]
                changed = (r > 0.5) != (prev > 0.5)
                flips += changed
                if t == 6:
                    first = r
                if name.startswith("stop") and t > int(name[4:]):
                    np.testing.assert_array_equal(r, prev)
                if name == "full" and (
                    (not extra and init == "auto")
                    or (
                        extra
                        and t
                        in (
                            1,
                            5,
                            6,
                            7,
                            8,
                            9,
                            10,
                            12,
                            15,
                            20,
                            30,
                            40,
                            60,
                            80,
                            120,
                            160,
                            204,
                        )
                    )
                ):
                    checkpoint = {}
                    if t in (5, 6, 7, 10, 20, 40, 80, 160, rounds):
                        pt = model.predict_regime_proba(test)[:, 1]
                        if t == 5:
                            warm = pt
                        checkpoint = {
                            "test_rmse": np.sqrt(
                                np.mean((model.predict(test) - target) ** 2)
                            ),
                            "gate_from5": np.mean((pt > 0.5) != (warm > 0.5)),
                        }
                    if extra:
                        agreement = np.mean((r > 0.5) == d.state[s.train])
                        checkpoint["train_acc"] = max(agreement, 1 - agreement)
                    results.append(
                        dict(
                            **base,
                            **checkpoint,
                            init=init,
                            mode="step",
                            t=t,
                            change=changed.mean(),
                            drift=np.mean(abs(r - prev)),
                            moved=np.mean((r > 0.5) != (initial > 0.5)),
                            ever=(flips > 0).mean(),
                            mass=np.mean(abs(r - initial)),
                        )
                    )
                prev = r
            if name == "fixed":
                np.testing.assert_array_equal(initial, r)
            if name == "locked":
                assert not flips.any()
            if name == "once":
                np.testing.assert_array_equal(first, r)
            p = model.predict_regime_proba(test)[:, 1]
            experts = model.predict_expert_pred(test)
            outputs[name] = p, experts
            rmse = score(p, experts, target)
            np.testing.assert_allclose(
                rmse, np.sqrt(np.mean((model.predict(test) - target) ** 2)), atol=1e-10
            )
            if not extra and init == "auto" and name == "full":
                np.testing.assert_allclose(rmse, float(row["rmse"]), rtol=1e-6)
            q, fixed = outputs["fixed"]
            stats = dict(
                **base,
                init=init,
                mode=name,
                t=rounds,
                rmse=rmse,
                moved=np.mean((r > 0.5) != (initial > 0.5)),
                ever=(flips > 0).mean(),
                after6=np.mean((r > 0.5) != (first > 0.5)),
                flips=flips.mean(),
                mass=np.mean(abs(r - initial)),
                gate_flip=np.mean((p > 0.5) != (q > 0.5)),
                gate_shift=np.mean(abs(p - q)),
                gate_only=score(p, fixed, target),
                experts_only=score(q, experts, target),
                ties=np.mean(initial == 0.5),
            )
            if row["task"] in ("visible", "latent"):
                truth = d.state[s.train]
                for label, a in [
                    ("init_acc", initial),
                    ("train_acc", r),
                ]:
                    correct = (a > 0.5) == truth
                    stats[label] = max(correct.mean(), 1 - correct.mean())
                # Orient the test gate using the final training responsibilities only.
                reverse = np.mean((r > 0.5) == truth) < 0.5
                stats["test_acc"] = np.mean(((p > 0.5) ^ reverse) == d.state[s.test])
            results.append(stats)
    return results


def events(row):
    """Compare each switch against both experts immediately BEFORE the update."""
    d, s = dataset(row)
    x = d.x[s.train]
    y = d.y[s.train].astype(np.float32).astype(float)
    truth = d.state[s.train]
    results = []
    for init in ("auto", "interaction", "kmeans_features", "shuffle"):
        mode("full", 8801 + int(row["fold"]) if init == "shuffle" else None)
        params = models("moe", (8, 0.15, 5), x, y, 204)[0].params
        model = lgb.Booster(
            dict(params, mixture_init="auto" if init == "shuffle" else init),
            lgb.Dataset(x, label=y),
        )
        prev = model.get_responsibilities()[:, 1] > 0.5
        reverse = np.mean(prev == truth) < 0.5
        for t in range(1, 205):
            model.update()
            curr = model.get_responsibilities()[:, 1] > 0.5
            idx = np.flatnonzero(curr != prev)
            if idx.size:
                assert t > 5
                pred = model.predict_expert_pred(x[idx], num_iteration=t - 1)
                diff = abs(pred[:, 0] - y[idx]) - abs(pred[:, 1] - y[idx])
                gain = np.where(curr[idx], diff, -diff)
                results.append(
                    {
                        "fold": row["fold"],
                        "init": init,
                        "t": t,
                        "switches": len(idx),
                        "closer": int((gain > 0).sum()),
                        "tied": int((gain == 0).sum()),
                        "corrected": int(((curr[idx] ^ reverse) == truth[idx]).sum()),
                    }
                )
            prev = curr
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("study", choices=["tune", "trace", "extra", "events"])
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", type=Path, default=Path("em-output"))
    args = ap.parse_args()
    check()
    args.out.mkdir(exist_ok=True, parents=True)
    with SOURCE.open() as f:
        rows = [r for r in csv.DictReader(f) if r["method"] == "moe"]
    if args.study in ("extra", "events"):
        rows = [
            {
                "task": "visible",
                "fold": i,
                "max_leaves": 8,
                "min_rows": 5,
                "rate": 0.15,
                "rounds": 204,
                "extra": True,
            }
            for i in range(100, 120)
        ]
    with ProcessPoolExecutor(args.jobs) as pool:
        batches = pool.map(
            {"tune": tune, "events": events}.get(args.study, trace), rows
        )
        df = pd.DataFrame([r for batch in batches for r in batch])
    df.to_csv(args.out / (args.study + ".csv"), index=False, float_format="%.10g")


if __name__ == "__main__":
    main()
