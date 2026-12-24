"""Intervene on the search order without changing the production estimator."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial
from itertools import permutations
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from benchmark_expert_value import KEY, PAIRS, fit, jobs, rows
from lightgbm_moe import residual as m


def copy_gate(gate):
    # Drop calibration fitted on another path. The underlying rule is read-only.
    return m._Gate(gate.kind, gate.rule)


def distance(left, right):
    """An indicator and its complement span the same unpenalized local basis."""
    return np.sqrt(min(np.mean((left - right) ** 2), np.mean((left + right - 1) ** 2)))


def opening(gates, train, valid, *, growth_rows):
    """Rank initial proposals by the same growth loss as the learner."""
    x, z, y = train
    xv, zv, yv = valid
    offset, scale = y.mean(), max(y.std(), 1e-8)
    target = (y - offset) / scale

    def loss(design, check):
        beta = m._ridge(design, target)
        error = offset + scale * (check @ beta) - yv
        return np.mean(error[:growth_rows] ** 2)

    threshold = 0.995 * loss(z, zv)
    qualified = []
    for gate in gates:
        p = gate.weight(x, z).astype(float)
        q = gate.weight(xv, zv)
        score = loss(
            np.column_stack([z, z * p[:, None]]), np.column_stack([zv, zv * q[:, None]])
        )
        if score < threshold:
            qualified.append((score, gate, p))
    qualified.sort(key=lambda item: item[0])
    return qualified


def joint_prediction(gates, train, test):
    """Force all blocks into the design, bypassing the greedy stopping rule."""
    x, z, y = train
    xt, zt = test

    def matrix(data, design):
        return np.column_stack(
            [design, *(design * g.weight(data, design)[:, None] for g in gates)]
        )

    scale = max(y.std(), 1e-8)
    beta = m._ridge(matrix(x, z), (y - y.mean()) / scale)
    return y.mean() + scale * (matrix(xt, zt) @ beta)


def pair_quality(x, model):
    """Best weaker IoU among assignments to two distinct gates, allowing complements."""
    p = model.gate_weights(x) > 0.5

    def overlap(mask, target):
        return (mask & target).sum() / max(1, (mask | target).sum())

    scores = [
        [max(overlap(side, target) for side in (gate, ~gate)) for gate in p.T]
        for target in (x[:, :2] > 0.8).T
    ]
    return max(
        (
            min(scores[0][i], scores[1][j])
            for i, j in permutations(range(p.shape[1]), 2)
        ),
        default=0.0,
    )


def confirmation_jobs():
    return [("pair", task, seed) for task in PAIRS for seed in range(25000, 25040)]


def trial(job, *, confirm=False):
    x, y, parts = rows(job)
    a, b, c, t = parts
    v = np.r_[b, c]
    propose, revisit, forest = m._propose, m._revisit, m._forest
    chain, pools = [], {}

    def trace(*args, stage):
        candidates = list(propose(*args, stage=stage))
        # Reuse the proposals only for bitwise identical inputs to discovery.
        pools[stage] = (args[2], args[4], list(map(copy_gate, candidates)))
        return candidates

    def record(gates, *args):
        chain.extend(map(copy_gate, gates))
        return revisit(gates, *args)

    def reversed_pool(*args, stage):
        if stage in pools:
            design, residual, gates = pools[stage]
            if np.array_equal(design, args[2]) and np.array_equal(residual, args[4]):
                return list(map(copy_gate, reversed(gates)))
        return list(reversed(list(propose(*args, stage=stage))))

    @lru_cache(maxsize=8)
    def shared(name, config):
        return forest(x[a], y[a], name, config)

    def run(proposals):
        with patch.object(m, "_propose", proposals):
            return fit(x, y, parts, "full")

    def rmse(model):
        return np.sqrt(np.mean((model.predict(x[t]) - y[t]) ** 2))

    def selection(model):
        return np.mean((model.predict(x[v]) - y[v]) ** 2)

    def replay(sequence):
        def one(*args, stage):
            return [copy_gate(sequence[stage])] if stage < len(sequence) else []

        return run(one)

    with patch.object(
        m, "_forest", lambda x, y, name, config: shared(name, tuple(config))
    ):
        with patch.object(m, "_revisit", record):
            base = run(trace)
        control = run(reversed_pool)
        row = {
            **dict(zip(KEY, job, strict=True)),
            "test": len(t),
            "full": rmse(base),
            "reverse": rmse(control),
            "reverse_max": np.max(np.abs(base.predict(x[t]) - control.predict(x[t]))),
            "n": len(base.gates),
            "path": "|".join(g.kind for g in base.gates),
            "selection": selection(base),
        }
        z = m._design(x, base.center, base.scale)
        train = (x[a], z[a], y[a])
        initial = pools[0][2] if 0 in pools else []
        candidates = opening(initial, train, (x[v], z[v], y[v]), growth_rows=len(b))
        row["eligible"] = len(candidates)
        assert bool(candidates) == bool(base.history)
        if job[0] == "pair":
            row["pair_iou"] = pair_quality(x[t], base)
        if candidates:
            best, first, p = candidates[0]
            assert first.kind == base.history[0]["gate"]
            np.testing.assert_allclose(
                np.sqrt(best), base.history[0]["growth_rmse"], rtol=1e-9, atol=1e-12
            )
            row["first"] = first.kind
            for rank, (mse, candidate, q) in enumerate(candidates[1:], start=2):
                apart = distance(p, q)
                if apart < 0.05:
                    continue

                def other(*args, stage, gate=candidate):
                    return (
                        [copy_gate(gate)] if stage == 0 else propose(*args, stage=stage)
                    )

                alt = run(other)
                np.testing.assert_allclose(
                    np.sqrt(mse), alt.history[0]["growth_rmse"], rtol=1e-9, atol=1e-12
                )
                row.update(
                    rank=rank,
                    alternative_first=candidate.kind,
                    apart=apart,
                    gap_pct=100 * (np.sqrt(mse / max(best, 1e-30)) - 1),
                    alt_n=len(alt.gates),
                    alt_path="|".join(g.kind for g in alt.gates),
                    alternative=rmse(alt),
                    alt_selection=selection(alt),
                )
                if job[0] == "pair":
                    row["alt_pair_iou"] = pair_quality(x[t], alt)
                    if confirm:
                        for prefix, model in [("", base), ("alt_", alt)]:
                            stages = model.history[:2]
                            row[prefix + "stage1"] = stages[0]["growth_rmse"]
                            row[prefix + "stage2"] = stages[-1]["growth_rmse"]
                break
        if len(base.gates) >= 2:
            assert len(chain) == len(base.gates)
            forward = replay(chain)
            np.testing.assert_allclose(
                forward.predict(x[t]), base.predict(x[t]), rtol=1e-9, atol=1e-9
            )
            swapped = [chain[1], chain[0], *chain[2:]]
            reverse = replay(swapped)
            fixed = joint_prediction(chain, train, (x[t], z[t]))
            permuted = joint_prediction(swapped, train, (x[t], z[t]))
            row.update(
                swap=rmse(reverse),
                swap_grown=len(reverse.history),
                swap_n=len(reverse.gates),
                fixed_max=np.max(np.abs(fixed - permuted)),
            )
        row["selected"] = (
            row["alternative"]
            if row.get("alt_selection", np.inf) < row["selection"]
            else row["full"]
        )
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--confirm", action="store_true")
    args = parser.parse_args()
    tasks = confirmation_jobs() if args.confirm else jobs()
    results = []
    with ProcessPoolExecutor(args.workers) as pool:
        for result in pool.map(partial(trial, confirm=args.confirm), tasks):
            results.append(result)
            if len(results) % 20 == 0:
                print(len(results), "/", len(tasks), flush=True)
    pd.DataFrame(results).to_csv(args.out, index=False, float_format="%.15g")
