"""Regression tests for the experimental additive corrections."""

import json
import subprocess
import sys

import numpy as np
import pytest
from lightgbm_moe import local_growth
from lightgbm_moe.local_growth import (
    Expert,
    GatedLinear,
    Linear,
    LocalModel,
    fit,
    fit_adaptive,
    stable_gain,
)


def dataset(kind):
    rng = np.random.default_rng(9201)
    x = rng.normal(size=(6000, 7))
    active = x[:, 0] > 1.5
    y = 3 * x[:, 1] + x[:, 2] + 0.5 * rng.normal(size=len(x))
    if kind == "local":
        y[active] += 3 * x[active, 1:].sum(1)
    if kind == "xor":
        y += 5 * (x[:, 0] * x[:, 4] < 0) * x[:, 5]
    return x, y


@pytest.mark.parametrize(("kind", "expert"), [("local", Linear), ("xor", Expert)])
def test_grows_and_reloads(kind, expert, tmp_path):
    x, y = dataset(kind)
    args = x[:4000], y[:4000], x[4000:5000], y[4000:5000]
    m = fit(*args, stages=5)
    baseline = fit(*args, stages=5, local=False)
    assert not baseline.experts
    assert any(isinstance(e, expert) for e in m.experts)
    test = x[5000:]
    pred = m.predict(test)
    assert np.mean((pred - y[5000:]) ** 2) < np.mean(
        (baseline.predict(test) - y[5000:]) ** 2
    )
    np.testing.assert_allclose(pred, m.contributions(test).sum(axis=1), atol=1e-12)
    for e in m.experts:
        w = e.weight(test)
        assert np.all((0 <= w) & (w <= 1))
        assert np.all(e.predict(test)[w == 0] == 0)
    path = tmp_path / "model.json"
    m.save_model(path)
    restored = LocalModel.load_model(path)
    assert restored.history == m.history
    np.testing.assert_allclose(
        restored.contributions(test), m.contributions(test), atol=1e-12
    )


def test_zero_residual_and_invalid_shapes():
    x, y = dataset("null")
    model = fit(x[:200], np.ones(200), x[200:300], np.ones(100))
    assert not model.experts
    assert model.history[0]["choice"] == "stop"
    np.testing.assert_allclose(model.predict(x[:3]), 1)
    with pytest.raises(ValueError):
        model.predict(x[:3, :2])
    with pytest.raises(ValueError):
        fit(x[:200], y[:200, None], x[200:300], y[200:300])
    with pytest.raises(ValueError):
        fit(x[:200], y[:200], x[200:300], y[200:300], stages=-1)


def test_rejects_concentrated_gain():
    weights = np.tile([0.0, 1.0], 120)
    reference = np.ones(240)
    assert stable_gain(reference, reference * (1 - weights), weights)
    assert not stable_gain(reference, reference * (1 - weights), np.ones(240))
    candidate = reference.copy()
    candidate[:20] = 0
    assert not stable_gain(reference, candidate, weights)


def test_prune_only_local_corrections_and_preserve_history(tmp_path):
    x, y = dataset("local")
    model = fit(x[:4000], y[:4000], x[4000:5000], y[4000:5000], stages=5)
    assert model.experts
    test = x[5000:]
    before = model.predict(test)
    keep = model.prune(test, before, tolerance=0.0)
    assert len(keep.experts) == len(model.experts)
    np.testing.assert_allclose(keep.predict(test), before)
    # Give the model a calibration set where the local terms are redundant.
    target = before - sum(e.predict(test) for e in model.experts)
    reduced = model.prune(test, target)
    assert not reduced.experts
    assert len(model.blocks) - len(reduced.blocks) == len(model.experts)
    assert not any(h.get("removed") for h in model.history)
    assert sum(h.get("removed", False) for h in reduced.history) == len(model.experts)
    np.testing.assert_allclose(reduced.predict(test), target, atol=1e-12)
    path = tmp_path / "pruned.json"
    reduced.save_model(path)
    reloaded = LocalModel.load_model(path).prune(test, target)
    np.testing.assert_allclose(reloaded.predict(test), target, atol=1e-12)
    with pytest.raises(ValueError):
        model.prune(test, target, tolerance=-0.1)
    with pytest.raises(ValueError):
        model.prune(test[:2], target[:2])


def test_prune_respects_cumulative_and_half_window_limits():
    x = np.ones((100, 2))
    initial = fit(x, np.zeros(100), x, np.zeros(100), stages=0).initial

    def constant_region(bias):
        return Linear(0, 0.0, True, np.zeros(2), np.ones(2), np.array([0.0, 0.0, bias]))

    expert = constant_region(0.06)
    m = LocalModel(
        initial,
        [expert, expert],
        [{"choice": "local_linear", "stage": i} for i in (1, 2)],
    )
    # A single deletion increases MSE by 0.36%, two by 1.44%.
    y = m.predict(x) + np.tile([-1.0, 1.0], 50)
    assert len(m.prune(x, y).experts) == 1
    # A near-zero total change may conceal a large loss in the second half.
    y = m.predict(x) + np.repeat([-1.0, 1.0], 50)
    assert len(m.prune(x, y).experts) == 2


def test_checkpoint_can_undo_ordinary_trees_after_expert(tmp_path):
    x, y = dataset("local")
    m = fit(x[:4000], y[:4000], x[4000:5000], y[4000:5000], stages=5)
    test = x[5000:]
    assert m.history[0]["choice"] == "local_linear"
    assert any(h["choice"] == "trees" for h in m.history[1:])
    target = m.contributions(test)[:, :2].sum(axis=1)
    kept = m.checkpoint(test, target)
    assert len(kept.blocks) == len(kept.experts) == 1
    assert len(m.blocks) > 1
    np.testing.assert_allclose(kept.predict(test), target)
    assert not any(h.get("removed") for h in m.history)
    path = tmp_path / "prefix.json"
    kept.save_model(path)
    restored = LocalModel.load_model(path)
    only_shared = restored.checkpoint(test, restored.contributions(test)[:, 0])
    assert len(only_shared.blocks) == 0
    assert not only_shared.prune(test, target).experts


def test_adaptive_gate_and_fresh_process_inference(tmp_path):
    rng = np.random.default_rng(19)
    x = rng.normal(size=(6000, 8))
    active = np.maximum(x[:, 0], x[:, 1]) > 1.8
    y = 3 * x[:, 2] + x[:, 3] + rng.normal(size=len(x)) * 0.5
    y += 3 * active * x[:, 2:].sum(axis=1)
    model = fit_adaptive(
        x[:4000],
        y[:4000],
        validation=(x[4000:4500], y[4000:4500]),
        calibration=(x[4500:5000], y[4500:5000]),
        stages=4,
    )
    assert model.selection["reason"] == "accepted"
    assert model.selection["retained_experts"] == len(model.experts)
    gate = next(e for e in model.experts if isinstance(e, GatedLinear))
    test = x[5000:]
    w = gate.weight(test)
    assert np.all((0 <= w) & (w <= 1))
    # Check both arms separately. A single threshold cannot identify both.
    for j in (0, 1):
        assert w[(test[:, j] > 1.8) & (test[:, 1 - j] <= 1.8)].mean() > 0.6
    assert w[~active[5000:]].mean() < 0.2
    path = tmp_path / "adaptive.json"
    model.save_model(path)
    assert LocalModel.load_model(path).selection == model.selection
    np.save(tmp_path / "features.npy", test)
    subprocess.run(
        [
            sys.executable,
            "-c",
            """import sys
from pathlib import Path
import numpy as np
from lightgbm_moe.local_growth import LocalModel
folder = Path(sys.argv[1])
model = LocalModel.load_model(folder / 'adaptive.json')
np.save(folder / 'result.npy', model.contributions(np.load(folder / 'features.npy')))
""",
            str(tmp_path),
        ],
        check=True,
    )
    values = np.load(tmp_path / "result.npy")
    np.testing.assert_allclose(values, model.contributions(test), atol=1e-10)
    np.testing.assert_allclose(values.sum(axis=1), model.predict(test), atol=1e-10)
    # Removing this correction should leave all shared updates intact.
    target = model.predict(test) - gate.predict(test)
    reduced = model.prune(test, target, tolerance=0)
    assert not any(isinstance(e, GatedLinear) for e in reduced.experts)
    np.testing.assert_allclose(reduced.predict(test), target, atol=1e-10)


def test_adaptive_rejects_expert_when_calibration_prefers_global():
    x, y = dataset("local")
    valid = x[4000:4500], y[4000:4500]
    check = x[4500:5000]
    shared = fit(x[:4000], y[:4000], *valid, stages=4, local=False)
    model = fit_adaptive(
        x[:4000],
        y[:4000],
        validation=valid,
        calibration=(check, shared.predict(check)),
        stages=4,
    )
    assert model.selection["grown_experts"] > 0
    assert model.selection["reason"] != "accepted"
    assert model.selection["candidate_path"] != [s["choice"] for s in model.history]
    assert not model.experts
    np.testing.assert_allclose(model.predict(x[5000:]), shared.predict(x[5000:]))


def test_adaptive_disjoint_splits_and_constant_data(tmp_path):
    x = np.ones((100, 3), dtype=int)
    y = np.full(100, 7)
    valid = x[60:80], y[60:80]
    with pytest.raises(ValueError, match="disjoint"):
        fit_adaptive(x[:60], y[:60], validation=valid, calibration=(x[75:], y[75:]))
    with pytest.raises(ValueError, match="calibration"):
        fit_adaptive(
            x[:60], y[:60], validation=valid, calibration=(x[80:], y[80:, None])
        )
    m = fit_adaptive(x[:60], y[:60], validation=valid, calibration=(x[80:], y[80:]))
    assert m.selection["reason"] == "no_expert"
    assert not m.experts
    np.testing.assert_allclose(m.predict(x), 7)
    path = tmp_path / "legacy.json"
    m.save_model(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload.pop("selection")
    payload["version"] = 1
    path.write_text(json.dumps(payload), encoding="utf-8")
    restored = LocalModel.load_model(path)
    assert restored.selection is None
    np.testing.assert_allclose(restored.predict(x), 7)


def test_frozen_control_refits_effects_without_rediscovering_gates(monkeypatch):
    x, y = dataset("local")
    proposals = local_growth._proposals
    calls = []

    def record(*args):
        calls.append(list(proposals(*args)))
        return calls[-1]

    monkeypatch.setattr(local_growth, "_proposals", record)
    args = x[:4000], y[:4000], x[4000:5000], y[4000:5000]
    fixed = fit(*args, stages=4, learned_gate=True, freeze_gates=True)
    assert len(calls) == 1 and len(fixed.history) > 1
    assert fixed.experts
    for expert in fixed.experts:
        assert any(
            np.array_equal(expert.weight(x[5000:]), seed.weight(x[5000:]))
            for seed in calls[0]
        )
    assert all(s["candidates"] == len(calls[0]) for s in fixed.history)
    calls.clear()
    adaptive = fit(*args, stages=4, learned_gate=True)
    assert len(calls) == len(adaptive.history) > 1
    assert adaptive.history[0] == fixed.history[0]


def test_second_region_is_discovered_after_the_first_correction():
    rng = np.random.default_rng(9616)
    x = rng.normal(size=(6000, 10))
    strong = x[:, :2].max(axis=1) > 1.8
    weak = x[:, 2:4].max(axis=1) > 1.8
    y = 3 * x[:, 4] + x[:, 5] + 0.5 * rng.normal(size=len(x))
    y += 6 * strong * x[:, 4:].sum(axis=1)
    y += 3 * weak * (x[:, 4:] @ np.tile([1, -1], 3))
    model = fit_adaptive(
        x[:4000],
        y[:4000],
        validation=(x[4000:4500], y[4000:4500]),
        calibration=(x[4500:5000], y[4500:5000]),
    )
    residual = y[:4000] - model.initial.predict(x[:4000], num_threads=1)
    initial = local_growth._proposals(
        x[:4000], residual, regional=True, learned_gate=True, product=True
    )

    def overlap(gate, mask):
        selected = gate.weight(x[5000:]) > 0.5
        return (selected & mask[5000:]).sum() / (selected | mask[5000:]).sum()

    assert max(overlap(e, weak) for e in initial) < 0.2
    assert overlap(model.experts[0], strong) > 0.5
    assert max(overlap(e, weak) for e in model.experts[1:]) > 0.5
