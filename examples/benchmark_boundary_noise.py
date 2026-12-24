"""Measure uncertainty in the inputs that decide when an expert applies."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import process_time
from unittest.mock import patch

import numpy as np
import pandas as pd
from audit_blend_retest import block
from benchmark_blend_selection import KEY, WINDOWS, compressor, data, leaf_count, parts
from lightgbm_moe import residual as m
from scipy.special import ndtr

LEVELS = {"clean": 0, "small": 0.005, "jitter": 0.02, "medium": 0.05, "large": 0.1}
SHIFTS = ("shifted", "laplace", "additive", "rotated", "single")
CONTROLS = ("gap", "offset", "crossing", "opposing")
MODES = {
    "growth": (True, False),
    "adaptive": (True, True),
    "blend": ("blend", False),
    "full": ("blend", True),
}
CASES = [("development", "jitter", i) for i in (35000, 35007, 35011)]


def original_rules():
    """Replay studies conducted before requiring complete transitions."""
    return patch.object(m, "_supported_rule", lambda *_: True)


def jobs():
    return [
        *(
            ("noise", k, 37000 + 100 * j + i)
            for j, k in enumerate(LEVELS)
            for i in range(50 if k == "jitter" else 20)
        ),
        *(
            ("transfer", k, 38000 + 100 * j + i)
            for j, k in enumerate(SHIFTS)
            for i in range(16)
        ),
        *(
            ("control", k, 39000 + 100 * j + i)
            for j, k in enumerate(CONTROLS)
            for i in range(10)
        ),
        *(("window", k, i) for k in WINDOWS for i in range(6)),
    ]


def synthetic(task, seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(35000, 10))
    cut = np.array([1.3, 1.6, 1.4, 1.7]) if task == "shifted" else np.full(4, 1.8)
    switch = x[:, :4]
    if task == "rotated":
        rot = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
        switch = (switch.reshape(-1, 2) @ rot).reshape(-1, 4)
    on = switch > cut
    strong = on[:, :2].any(axis=1)
    weak = on[:, 2:].any(axis=1)
    if task == "additive":
        strong = on[:, :2].sum(axis=1)
        weak = on[:, 2:].sum(axis=1)
    if task == "single":
        strong, weak = on[:, 0], 0
    base = 3 * x[:, 4] + x[:, 5]
    first = 6 * x[:, 4:].sum(axis=1)
    second = 3 * (x[:, 4:] @ np.tile([1, -1], 3))
    y = base + rng.normal(scale=0.5, size=len(x)) + strong * first + weak * second
    sd = LEVELS.get(task, 0.02)
    if task == "laplace":
        x[:, :4] += rng.laplace(scale=sd / np.sqrt(2), size=switch.shape)
    else:
        x[:, :4] += rng.normal(scale=sd, size=switch.shape)
    idx = np.split(np.arange(len(x)), [4000, 4500, 5000])
    t = idx[-1]
    near = oracle = None
    if task in LEVELS:
        near = np.min(np.abs(x[t, :4] - cut), axis=1) <= 0.06
        # Evaluation only. For Z ~ N(0, 1) observed as X = Z + sd * N(0, 1),
        # Z|X has mean X/(1+sd²) and variance sd²/(1+sd²).
        if sd:
            v = 1 / (1 + sd**2)
            below = ndtr((cut - v * x[t, :4]) / (sd * np.sqrt(v)))
            strong = 1 - below[:, :2].prod(axis=1)
            weak = 1 - below[:, 2:].prod(axis=1)
        else:
            strong, weak = strong[t], weak[t]
        oracle = base[t] + strong * first[t] + weak * second[t]
    return x, y, idx, near, oracle


def inputs(job):
    group, k, i = job
    if group == "window":
        x, y, splits = compressor(0, 42000 + 3000 * (i // 3))
        return (
            (x[:, :-1] if k == "pressure" else x),
            y,
            parts(splits[i % 3]),
            None,
            None,
        )
    if group == "control":
        return *data(("boundary", k, i)), None, None
    if group == "development":
        x, y, (a, b, c, _) = data(("boundary", k, i))
        blocks = [block("boundary", k, i, j) for j in range(36000, 36030)]
        xx, yy = (np.concatenate(v) for v in zip(*blocks, strict=True))
        t = len(y) + np.arange(len(yy))
        return np.vstack([x, xx]), np.r_[y, yy], (a, b, c, t), None, None
    return synthetic(k, i)


def sharp_center(*args):
    """Keep estimated centers, but omit width and refit the step functions."""
    candidate = _original(*args)
    if candidate is None:
        return None
    rules, _, evidence = candidate
    _, x, z, y = args
    for i in evidence:
        gate = rules[i]
        conditions, invert = gate.conditions()
        updated = []
        for (j, cut, right), curve in zip(conditions, gate.curves, strict=True):
            if curve is not None:
                cut = np.interp(0.5, curve[1], curve[0])
            updated.append((j, cut, right))
        rules[i] = m._Gate("region", (tuple(updated), invert))
    design = np.column_stack([z, *(z * g.weight(x, z)[:, None] for g in rules)])
    return rules, m._robust_fit(design, y), evidence


_original = m._noisy_fit


@original_rules()
def trial(job):
    x, y, (a, b, c, t), near, oracle = inputs(job)
    assert len(np.unique(np.r_[a, b, c, t])) == len(a) + len(b) + len(c) + len(t)
    row = {**dict(zip(KEY, job, strict=True)), "test": len(t)}
    if oracle is not None:
        row["near"] = near.sum()
        row["oracle"] = np.sqrt(np.mean((y[t] - oracle) ** 2))
    modes = MODES.copy()
    if job[:2] == ("noise", "jitter"):
        modes["sharp"] = ("blend", True)
    for name in np.random.default_rng(job[2] + 67).permutation(list(modes)):
        lookahead, noise = modes[name]
        with patch.object(
            m, "_noisy_fit", sharp_center if name == "sharp" else _original
        ):
            start = process_time()
            model = m._fit_experts(
                x[a],
                y[a],
                validation=(x[b], y[b]),
                calibration=(x[c], y[c]),
                lookahead=lookahead,
                boundary_noise=noise,
            )
            row[name + "_cpu"] = process_time() - start
        pred = model.predict(x[t])
        loss = (pred - y[t]) ** 2
        n = (len(t) + 99) // 100
        row[name] = np.sqrt(loss.mean())
        row[name + "_tail"] = np.sqrt(np.partition(loss, -n)[-n:].mean())
        if oracle is not None:
            row[name + "_near"] = np.sqrt(loss[near].mean())
            row[name + "_far"] = np.sqrt(loss[~near].mean())
            row[name + "_excess"] = np.mean((pred - oracle) ** 2)
        row[name + "_leaves"] = leaf_count(model)
        row[name + "_gates"] = len(model.gates)
        row[name + "_adjusted"] = sum(
            "boundary_noise" in h and h["retained"] for h in model.history
        )
        assert row[name + "_leaves"] <= 4096
        if name in ("adaptive", "full"):
            with TemporaryDirectory() as tmp:
                dest = Path(tmp) / "model.json"
                model.save_model(dest)
                restored = m.ExpertRegressor.load_model(dest)
                assert restored.history == model.history
                np.testing.assert_allclose(
                    restored.contributions(x[t]),
                    model.contributions(x[t]),
                    rtol=1e-9,
                    atol=1e-9,
                )
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    args.directory.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(args.workers) as pool:
        for label, tasks in [("cases", CASES), ("folds", jobs())]:
            rows = []
            for i, row in enumerate(pool.map(trial, tasks), 1):
                rows.append(row)
                if i % 20 == 0 or i == len(tasks):
                    print(label, i, "/", len(tasks), flush=True)
            pd.DataFrame(rows).to_csv(
                args.directory / f"{label}.csv", index=False, float_format="%.16g"
            )
