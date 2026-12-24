"""End-to-end contracts for supervised discovery and joint refitting."""

import inspect
import json
import subprocess
import sys

import numpy as np
import pytest
from lightgbm_moe._additive import (
    _Additive,
    _fit_additive,
    _stack,
)

from ._moe_controls import _fit_experts, _iterative_fit


def _data(seed=9503):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(6000, 10))
    strong = x[:, :2].max(axis=1) > 1.8
    weak = x[:, 2:4].max(axis=1) > 1.8
    y = 3 * x[:, 4] + x[:, 5] + 0.5 * rng.normal(size=len(x))
    y += 6 * strong * x[:, 4:].sum(axis=1)
    y += 3 * weak * (x[:, 4:] @ np.tile([1, -1], 3))
    return x, y, strong, weak


def _fit(x, y, **kwargs):
    fit = _fit_experts if kwargs else _fit_additive
    return fit(
        x[:4000],
        y[:4000],
        validation=(x[4000:4500], y[4000:4500]),
        calibration=(x[4500:5000], y[4500:5000]),
        **kwargs,
    )


def test_overlapping_experts_and_serialization(tmp_path):
    x, y, strong, weak = _data()
    model = _fit(x, y)
    control = _fit(x, y, local=False)
    test = x[5000:]
    assert model.selection["path"] == "joint"
    gates = model.gate_weights(test)
    assert 2 <= gates.shape[1] <= 4
    assert np.all((gates >= 0) & (gates <= 1))
    assert np.any(gates.sum(axis=1) > 1)
    assert sum(h["retained"] for h in model.history) == gates.shape[1]
    for active in [strong[5000:], weak[5000:]]:
        groups = gates > 0.5
        scores = (groups & active[:, None]).sum(0) / (groups | active[:, None]).sum(0)
        assert scores.max() > 0.7
    parts = model.contributions(test)
    assert parts.shape == (len(test), gates.shape[1] + 1)
    assert np.all(parts[:, 1:][gates == 0] == 0)
    np.testing.assert_allclose(parts.sum(1), model.predict(test))
    assert sum(model.weights.values()) == pytest.approx(1.0)
    assert min(model.weights.values()) >= 0
    assert control.gate_weights(test).shape == (len(test), 0)
    assert np.mean((model.predict(test) - y[5000:]) ** 2) < 0.5 * np.mean(
        (control.predict(test) - y[5000:]) ** 2
    )
    path = tmp_path / "fit.json"
    path.write_text(json.dumps(model._record(), allow_nan=False))
    restored = _Additive._restore(json.loads(path.read_text()))
    assert restored.history == model.history
    assert restored.weights == model.weights
    np.testing.assert_allclose(restored.gate_weights(test), gates)
    np.save(tmp_path / "test.npy", test)
    subprocess.run(
        [
            sys.executable,
            "-c",
            """import sys
from pathlib import Path
import numpy as np
import json
from lightgbm_moe._additive import _Additive
root = Path(sys.argv[1])
model = _Additive._restore(json.loads((root / "fit.json").read_text()))
np.save(root / "out.npy", model.contributions(np.load(root / "test.npy")))
""",
            str(tmp_path),
        ],
        check=True,
    )
    np.testing.assert_allclose(np.load(tmp_path / "out.npy"), parts, atol=1e-9)


@pytest.mark.parametrize("kind", ["oblique", "xor"])
def test_learns_joint_switch_without_regime_labels(kind, tmp_path):
    rng = np.random.default_rng(431)
    x = rng.normal(size=(6000, 5))
    active = x[:, 0] > 0.5 * x[:, 3] if kind == "oblique" else x[:, 0] * x[:, 3] < 0
    y = 3 * np.where(active, 1, -1) * x[:, 1] + x[:, 2] + 0.5 * rng.normal(size=len(x))
    m = _fit(x, y)
    assert m.gates
    assert np.mean((m.predict(x[5000:]) - y[5000:]) ** 2) ** 0.5 < 1
    path = tmp_path / "fit.json"
    path.write_text(json.dumps(m._record(), allow_nan=False))
    restored = _Additive._restore(json.loads(path.read_text()))
    np.testing.assert_allclose(
        restored.contributions(x[5000:]), m.contributions(x[5000:]), atol=1e-10
    )


def test_shallow_fallback_does_not_fit_blend_with_scarce_rows(tmp_path):
    x, y, _, _ = _data()
    model = _fit_additive(
        x[:40],
        y[:40],
        validation=(x[40:60], y[40:60]),
        calibration=(x[60:80], y[60:80]),
    )
    assert not model.gates
    assert model.evolution == [
        {"action": "stop", "reason": "insufficient_rows", "count": 0}
    ]
    assert len(model.trees) == 6
    np.testing.assert_allclose(list(model.weights.values()), 1 / 6)
    path = tmp_path / "small.json"
    path.write_text(json.dumps(model._record(), allow_nan=False))
    np.testing.assert_allclose(
        _Additive._restore(json.loads(path.read_text())).predict(x[80:100]),
        model.predict(x[80:100]),
    )


def test_constant_and_invalid_input(tmp_path):
    x, _, _, _ = _data()
    y = np.full(len(x), 2.65)
    model = _fit(x, y)
    assert model.evolution == [{"action": "stop", "reason": "constant", "count": 0}]
    np.testing.assert_array_equal(model.predict(x), y)
    assert model.predict(x[:0]).shape == (0,)
    assert model.gate_weights(x[:0]).shape == (0, 0)
    with pytest.raises(ValueError, match="disjoint"):
        _fit_additive(
            x[:80],
            y[:80],
            validation=(x[79:100], y[79:100]),
            calibration=(x[100:], y[100:]),
        )
    with pytest.raises(ValueError, match="pairs"):
        _fit_additive(x, y, validation=None, calibration=None)
    with pytest.raises(ValueError, match="finite"):
        model.predict(x[:, 1:])
    with pytest.raises(ValueError, match="finite"):
        _fit(x, y[:, None])
    x[4700, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        _fit(x, y)
    path = tmp_path / "model.json"
    path.write_text(json.dumps({"format": "other"}), encoding="utf-8")
    with pytest.raises(ValueError, match="format"):
        _Additive._restore(json.loads(path.read_text()))


def test_stack_handles_near_perfect_prediction_and_redundancy():
    y = np.ones(100)
    values = np.stack([y, y, y + 1])
    np.testing.assert_allclose(_stack(values, y), [0.5, 0.5, 0])
    values[:2] += 1e-14
    np.testing.assert_allclose(_stack(values, y), [0.5, 0.5, 0])
    values = np.stack([y + 0.1, y - 0.1, y + 1])
    weights = _stack(values, y)
    assert weights.sum() == pytest.approx(1)
    assert np.all(weights >= 0)
    np.testing.assert_allclose(weights @ values, y, atol=0.01)


def test_experts_rejected_when_the_effect_is_absent_in_calibration():
    x, y, _, _ = _data()
    calibration = x[4500:5000]
    base = np.column_stack([x[:4000], np.ones(4000)])
    coef = np.linalg.lstsq(base, y[:4000], rcond=None)[0]
    y[4500:5000] = calibration @ coef[:-1] + coef[-1]
    model = _fit(x, y)
    assert model.history
    assert not any(step["retained"] for step in model.history)
    assert not model.gates


def test_outlying_row_does_not_determine_blend():
    y = np.zeros(1000)
    # The first prediction has lower raw MSE, but almost all of that
    # advantage comes from a single row missed by both regressors.
    first = np.ones(len(y))
    second = np.full(len(y), 0.2)
    first[-1], second[-1] = 100, 110
    assert first @ first < second @ second
    weights = _stack(np.stack([first, second]), y)
    assert weights[1] > 0.9


def test_gated_path_pays_an_extra_penalty_only_when_selected():
    labels = np.zeros(100)
    identical = np.ones((2, len(labels)))
    np.testing.assert_allclose(_stack(identical, labels), [0.5, 0.5])
    np.testing.assert_allclose(_stack(identical, labels, gated_index=1), [2 / 3, 1 / 3])


def test_sparse_start_recovers_swapped_slope_and_gate_features():
    # An ambiguous leading singular vector previously put the effect variable
    # into the gate. The two marginal associations are both close to zero.
    rng = np.random.default_rng(11010)
    x = rng.normal(size=(6000, 7))
    y = 3 * x[:, 1] + x[:, 2] + 0.5 * rng.normal(size=len(x))
    y += 5 * (x[:, 0] * x[:, 4] < 0) * x[:, 5]
    model = _fit(x, y)
    test = x[5000:]
    assert np.sqrt(np.mean((model.predict(test) - y[5000:]) ** 2)) < 0.85
    active = test[:, 0] * test[:, 4] < 0
    agreement = ((model.gate_weights(test) > 0.5) == active[:, None]).mean(axis=0)
    assert np.maximum(agreement, 1 - agreement).max() > 0.95


def test_short_rules_recover_both_tails_and_survive_reload(tmp_path):
    x, y, strong, weak = _data(seed=13007)
    model = _fit(x, y)
    assert any(g.kind == "region" for g in model.gates)
    gates = model.gate_weights(x[5000:]) > 0.5
    for truth in (strong[5000:, None], weak[5000:, None]):
        iou = (truth & gates).sum(axis=0) / (truth | gates).sum(axis=0)
        assert iou.max() > 0.9
    (tmp_path / "regions.json").write_text(json.dumps(model._record(), allow_nan=False))
    restored = _Additive._restore(json.loads((tmp_path / "regions.json").read_text()))
    np.testing.assert_allclose(restored.gate_weights(x), model.gate_weights(x))
    np.testing.assert_allclose(restored.contributions(x), model.contributions(x))


@pytest.mark.parametrize("grow", [True, False])
def test_shared_capacity_respects_leaf_limit(monkeypatch, grow):
    from lightgbm_moe import _additive as residual

    class Forest:
        def __init__(self, name, limit):
            self.name = name
            self.limit = limit

        def predict(self, x, *, num_iteration=None, num_threads=1):
            if self.name == "deep":
                n = num_iteration or self.current_iteration()
                error = 1 - n / 80 if grow else n / 40
            else:
                error = 0.0 if self.name == "extra" else 1.0
            return np.full(len(x), error)

        def current_iteration(self):
            return self.limit // 48

        def model_to_string(self, *, num_iteration):
            return Forest(self.name, 48 * num_iteration)

    def forest(x, y, name, config):
        return Forest(name, config[0])

    monkeypatch.setattr(residual, "_forest", forest)
    monkeypatch.setattr(residual, "Booster", lambda model_str: model_str)
    x, y = np.ones((100, 1)), np.zeros(100)
    trees, weights = residual._blend(x, y, x, y, {"ridge": np.ones(100)}, gated=False)
    assert sum(weights.values()) == pytest.approx(1)
    if grow:
        assert list(trees) == ["deep"]
        assert trees["deep"].current_iteration() == 3584 // 48
    else:
        assert list(trees) == ["extra"]
    assert sum(tree.limit for tree in trees.values()) + 480 <= 4096


def test_boundary_weights_follow_evidence_and_do_not_split_ties():
    from lightgbm_moe._additive import _Gate

    train = np.array([[-2.0], [0.0], [2.0], [3.0]])
    valid = np.array([[1.0], [1.0], [2.0], [0.0]])
    query = np.arange(-1, 4, 0.5)[:, None]
    gate = _Gate("axis", (0, 1.0))
    for gain, midpoint in [(0, 0.5), (1, 1.0), (-1, 0.0)]:
        # The endpoints and rows beyond them give no evidence for a cut
        # inside (0, 2). Opposite votes at the same coordinate cancel.
        gate.fit_boundaries(train, valid, np.array([1.0, gain - 1, -1e4, 1e4]), 0.01)
        weights = gate.weight(query, None, calibrated=True)
        np.testing.assert_allclose(
            weights, np.interp(query[:, 0], [0, 1, 2], [0, midpoint, 1])
        )
        np.testing.assert_array_equal(
            gate.weight(train, None, calibrated=True), [0, 0, 1, 1]
        )
        np.testing.assert_array_equal(gate.weight(query, None), query[:, 0] > 1)


@pytest.mark.parametrize("invert", [False, True])
def test_region_uses_only_rows_where_the_term_matters(invert):
    from lightgbm_moe._additive import _Gate

    gate = _Gate("region", (((0, 0.0, False), (1, 0.0, True)), invert))
    train = np.array([[-1.0, 1], [1, 1], [-0.01, -1], [0.01, -1]])
    valid = np.array([[0.0, -2], [0, 2]])
    gate.fit_boundaries(train, valid, np.array([-1e5, 1.0]), 0.01)
    query = np.array([[-1.0, 1], [0, 1], [1, 1], [0, -1]])
    np.testing.assert_allclose(
        gate.weight(query, None, calibrated=True),
        [1 - invert, 1, int(invert), int(invert)],
    )
    # With no support on the opposite side, the raw decision stays in force.
    gate.fit_boundaries(train[:1], valid, np.ones(2), 1.0)
    np.testing.assert_array_equal(
        gate.weight(query, None, calibrated=True), gate.weight(query, None)
    )


def test_soft_adjustment_requires_agreement_and_stays_monotone():
    from lightgbm_moe._additive import _bend, _strength

    d = np.ones(10)
    assert _strength(d, np.r_[d[:5], -d[5:]], 5) == 0
    assert _strength(d, np.r_[d[:5], np.zeros(5)], 5) == 0
    assert _strength(np.zeros_like(d), d, 5) == 0
    assert _strength(d, d, 5) == pytest.approx(10 / 14)
    assert _strength(d, -d, 5) == pytest.approx(-10 / 14)
    assert 0 < _strength(0.01 * d, d, 5) < 0.001
    p = np.linspace(0, 1, 1001)
    for sign in [-1, 1]:
        q = p + sign * _bend(p)
        assert np.all(np.diff(q) >= 0)
        np.testing.assert_array_equal(q[::500], [0, 0.5, 1])
        assert np.max(np.abs(q - p)) < 0.097


def test_boundary_miss_and_legacy_prediction(tmp_path):
    x, y, _, _ = _data(seed=15009)
    model = _fit(x, y)
    test = x[5000:]
    raw = model.predict(test, calibrated=False)
    adjusted = model.predict(test)
    assert np.linalg.norm(adjusted - y[5000:]) < 0.9 * np.linalg.norm(raw - y[5000:])
    np.testing.assert_allclose(model.contributions(test, calibrated=False).sum(1), raw)
    np.testing.assert_array_equal(
        model.contributions(test)[:, 0],
        model.contributions(test, calibrated=False)[:, 0],
    )
    path = tmp_path / "experts.json"
    path.write_text(json.dumps(model._record(), allow_nan=False))
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["format"] == "residual-experts-v2"
    loaded = _Additive._restore(json.loads(path.read_text()))
    np.testing.assert_allclose(loaded.predict(test), adjusted)
    np.testing.assert_allclose(loaded.predict(test, calibrated=False), raw)
    data["format"] = "residual-experts-v1"
    for gate in data["gates"]:
        gate.pop("curves", None)
        gate.pop("strength", None)
    path.write_text(json.dumps(data), encoding="utf-8")
    legacy = _Additive._restore(json.loads(path.read_text()))
    np.testing.assert_allclose(legacy.predict(test), raw)
    np.testing.assert_allclose(
        legacy.gate_weights(test), model.gate_weights(test, calibrated=False)
    )


def test_wide_gap_requires_evidence_against_the_original_cut():
    from lightgbm_moe._additive import _boundary

    train = np.r_[np.arange(-30.0, -4), np.arange(5.0, 31)]
    values = np.array([1.0])
    # Moving right of the observation would turn off a useful correction.
    assert _boundary(train, 0.0, values, np.array([100.0]), 1.0) is None
    assert _boundary(train, 0.0, values, np.array([-0.1]), 1.0) is None
    # A large, contradictory loss justifies changing even a very wide split.
    knots, cdf = _boundary(train, 0.0, values, np.array([-100.0]), 1.0)
    np.testing.assert_array_equal(knots, [-5, 1, 5])
    np.testing.assert_allclose(cdf, [0, 0, 1], atol=1e-12)
    # Repeated measurements carry no extra information about local spacing.
    assert _boundary(np.repeat(train, 5), 0.0, values, np.zeros(1), 1.0) is None


def test_ordinary_gap_still_interpolates_without_selection_rows():
    from lightgbm_moe._additive import _boundary

    knots, cdf = _boundary(
        np.arange(-30.0, 30), 0.5, np.array([-1.0, 2.0]), np.zeros(2), 1.0
    )
    np.testing.assert_array_equal(knots, [0, 1])
    np.testing.assert_array_equal(cdf, [0, 1])


def test_competing_routes_do_not_reward_cancellation():
    from lightgbm_moe._additive import _credit

    # Omitting both existing corrections (-3 and -5) explains an apparent
    # benefit of +8. Omitting either alone would still credit the new expert.
    off = np.array([8.0, 6.0, -2.0, 10.0])
    on = np.array([0.0, 0.0, 0.0, 2.0])
    others = np.array([[-3.0, -5.0], [-10.0, 0.0], [4.0, 0.0], [-10.0, 0.0]])
    # Opposing effects can both be needed. In row two, +6 and -10
    # together predict -4 and the closest alternative has loss 16.
    expected = [0, 16, 4, 0]
    np.testing.assert_array_equal(_credit(off, on, others), expected)
    np.testing.assert_array_equal(_credit(off, on, others[:, ::-1]), expected)
    np.testing.assert_array_equal(_credit(on, off, others), -np.asarray(expected))
    np.testing.assert_array_equal(_credit(off, on, others[:, :0]), off**2 - on**2)


def test_soft_step_cannot_claim_a_miss_explained_by_other_experts():
    from lightgbm_moe._additive import _strength

    delta = np.ones(10)
    error = 5 * delta
    assert _strength(delta, error, 5) > 0
    # A smaller step after dropping another term fits better than a larger
    # step with that term. Neither direction earns a vote.
    assert _strength(delta, error, 5, others=-6 * delta[:, None]) == 0
    assert _strength(delta, error, 5, others=np.zeros((10, 2))) == pytest.approx(
        _strength(delta, error, 5)
    )


def test_cut_move_requires_both_scores_and_respects_ties():
    from lightgbm_moe._additive import _best_cut

    x = np.array([3.0, 2.0, 2.0, 0.0, 1.0, 4.0])
    benefit = np.array([[2, 2], [-1, -2], [-3, -1], [-1, -1], [-1, -1], [2, 2]])
    assert _best_cut(x, 1.5, benefit.astype(float), minimum=2) == (3, 2.5)
    assert _best_cut(x, 1.5, benefit.astype(float), minimum=3) is None
    # The current route improves, the alternative routes disagree.
    benefit[:, 1] = -benefit[:, 0]
    assert _best_cut(x, 1.5, benefit.astype(float), minimum=2) is None


def test_revisit_uses_the_other_terms_and_refits_all_coefficients():
    from lightgbm_moe._additive import _Gate, _revisit, _ridge

    x = np.array([(i, j) for i in range(10) for j in range(10)] * 10, dtype=float)
    z = np.column_stack([x - x.mean(0), np.ones(len(x))])
    y = 0.2 * x[:, 0] + 5 * ((x[:, 0] > 6.5) | (x[:, 1] > 6.5))
    gate = _Gate("region", (((0, 4.5, False), (1, 6.5, False)), True))

    def design(g):
        return np.column_stack([z, z * g.weight(x, z)[:, None]])

    old = _ridge(design(gate), y)
    gates, beta = _revisit([gate], x, z, y, old)
    assert gate.rule[0][0][1] == 4.5
    assert gates[0].rule[0][0][1] == 6.5
    np.testing.assert_allclose(beta, _ridge(design(gates[0]), y))
    assert np.linalg.norm(design(gates[0]) @ beta - y) < 0.01 * np.linalg.norm(
        design(gate) @ old - y
    )
    # At a fixed point there is no further revision.
    _, second = _revisit(gates, x, z, y, beta)
    np.testing.assert_array_equal(second, beta)


def test_revisit_repairs_a_spurious_overlapping_assignment(tmp_path):
    x, y, strong, weak = _data(seed=20048)
    train = np.flatnonzero((np.abs(x[:4000, :4] - 1.8) > 0.03).all(axis=1))
    model = _fit_additive(
        x[train],
        y[train],
        validation=(x[4000:4500], y[4000:4500]),
        calibration=(x[4500:5000], y[4500:5000]),
    )
    assert any("previous_cuts" in step for step in model.history)
    assert not strong[4734] and not weak[4734]
    assert np.max(model.gate_weights(x[[4734]])) < 0.01
    test = x[5000:]
    assert np.sqrt(np.mean((model.predict(test) - y[5000:]) ** 2)) < 0.7
    both = test[(strong & weak)[5000:]]
    assert len(both) > 0
    assert (model.gate_weights(both) > 0.5).sum(axis=1).mean() > 1.5
    path = tmp_path / "revised.json"
    path.write_text(json.dumps(model._record(), allow_nan=False))
    loaded = _Additive._restore(json.loads(path.read_text()))
    assert loaded.history == model.history
    for mode in (True, False):
        np.testing.assert_allclose(
            loaded.contributions(test, calibrated=mode),
            model.contributions(test, calibrated=mode),
        )


@pytest.mark.parametrize("stop_first", [True, False])
def test_lookahead_can_replace_a_better_opening(monkeypatch, tmp_path, stop_first):
    from lightgbm_moe import _additive as residual

    # A single union captures either switch but misses their double effect.
    rng = np.random.default_rng(13)
    x = rng.normal(size=(6000, 4))
    a, b = x[:, 0] > 0.8, x[:, 1] > 0.8
    x[:, 2] = a | b
    y = (a.astype(float) + b) * x[:, 3] + 0.05 * rng.normal(size=len(x))
    calls = []

    def propose(x, z, design, target, residuals, *, stage):
        calls.append(stage)
        if stage == 0:
            yield residual._Gate("axis", (2, 0.5))
            yield residual._Gate("axis", (0, 0.8))
        if stage == 1:
            is_union = np.array_equal(design[:, -1], x[:, 2])
            if not (stop_first and is_union):
                yield residual._Gate("axis", (1, 0.8))

    monkeypatch.setattr(residual, "_propose", propose)
    greedy = _fit(x, y, lookahead=False)
    assert "lookahead" not in greedy.history[0]
    assert calls == ([0, 1] if stop_first else [0, 1, 2])
    calls.clear()
    current = _fit(x, y, lookahead="two_step")
    # With a fixed decision both branches get a second proposal. Only one may advance.
    assert calls == [0, 1, 1, 2]
    trace = current.history[0]["lookahead"]
    assert trace["switched"]
    assert len(trace["greedy"]["rmse"]) == (1 if stop_first else 2)
    assert trace["greedy"]["rmse"][0] < trace["alternative"]["rmse"][0]
    assert trace["greedy"]["rmse"][-1] > trace["alternative"]["rmse"][-1]
    assert [s["growth_rmse"] for s in current.history] == trace["alternative"]["rmse"]
    assert len(current.gates) == 2
    assert {g.rule[0] for g in current.gates} == {0, 1}
    test = x[5000:]
    assert np.mean((current.predict(test) - y[5000:]) ** 2) < 0.01
    path = tmp_path / "lookahead.json"
    path.write_text(json.dumps(current._record(), allow_nan=False))
    restored = _Additive._restore(json.loads(path.read_text()))
    assert restored.history == current.history
    np.testing.assert_allclose(
        restored.contributions(test), current.contributions(test)
    )

    # Calibration can reject the path but cannot change which opening won.
    changed = y.copy()
    changed[4500:5000] *= -1
    rejected = _fit(x, changed, lookahead="two_step")
    assert rejected.history[0]["lookahead"] == trace
    assert not rejected.gates


def test_lookahead_ignores_duplicate_and_complement_and_stops(monkeypatch):
    from lightgbm_moe import _additive as residual

    x, y, _, _ = _data()
    y = (x[:, 0] > 0) * x[:, 1]
    calls = []

    def propose(*args, stage):
        calls.append(stage)
        if stage == 0:
            yield residual._Gate("axis", (0, 0.0))
            yield residual._Gate("axis", (0, 0.0))
            yield residual._Gate("region", (((0, 0.0, True),), True))

    monkeypatch.setattr(residual, "_propose", propose)
    current = _fit(x, y, lookahead=True)
    assert calls == [0, 1]
    assert "lookahead" not in current.history[0]
    greedy = _fit(x, y, lookahead=False)
    np.testing.assert_allclose(current.predict(x), greedy.predict(x))
    calls.clear()
    _fit(x, y, lookahead=True, local=False)
    assert not calls


def test_lookahead_keeps_greedy_when_one_row_drives_the_gain(monkeypatch):
    from lightgbm_moe import _additive as residual

    rng = np.random.default_rng(7)
    x = rng.normal(size=(200, 2))
    z = np.column_stack([x, np.ones(len(x))])
    target = rng.normal(size=len(x))

    def propose(*args, stage):
        if stage == 0:
            yield residual._Gate("axis", (0, 0.0))
            yield residual._Gate("axis", (1, 0.0))
        elif stage == 1:
            yield residual._Gate("axis", (0, 0.5))

    monkeypatch.setattr(residual, "_propose", propose)
    # Baseline, two openings, then one continuation per opening.
    scores = iter(
        [np.full(8, v) for v in [10, 6, 7]]
        + [np.array([9.0] + [1.0] * 7), np.array([0.0] + [1.1] * 7)]
    )
    (steps,), trace = residual._grow(
        x,
        z,
        target,
        x[:8],
        z[:8],
        initial=residual._ridge(z, target),
        errors=lambda pred: next(scores),
        lookahead=True,
    )
    assert trace["alternative"]["rmse"][-1] < trace["greedy"]["rmse"][-1]
    assert not trace["switched"]
    assert steps[0].gate.rule[0] == 0


@pytest.mark.parametrize("depth", [3, 4])
def test_continuation_recovers_a_late_reversal(monkeypatch, tmp_path, depth):
    from lightgbm_moe import _additive as residual

    rng = np.random.default_rng(473)
    x = rng.normal(size=(6000, 5))
    y = x[:, 4] * ((x[:, :depth] > 0) @ np.arange(4, 4 - depth, -1))
    y += 0.05 * rng.normal(size=len(x))
    calls = []

    def propose(x, z, design, target, residuals, *, stage):
        calls.append(stage)
        if not stage:
            yield residual._Gate("axis", (0, 0.0))
            yield residual._Gate("axis", (1, 0.0))
            return
        # The first path discovers the second strongest term last. The
        # alternative has it immediately but never finds the weakest term.
        first = np.array_equal(design[:, 2 * z.shape[1] - 1], x[:, 0] > 0)
        order = list(range(depth - 1, 0, -1)) if first else [0, *range(2, depth - 1)]
        if stage <= len(order):
            yield residual._Gate("axis", (order[stage - 1], 0.0))

    monkeypatch.setattr(residual, "_propose", propose)
    old = _fit(x, y, lookahead="two_step")
    assert old.history[0]["lookahead"]["switched"]
    calls.clear()
    model = _fit(x, y)
    choice = model.history[0]["lookahead"]
    extra = choice["continuation"]
    assert extra["initial_switch"] and not choice["switched"]
    assert choice["greedy"]["rmse"][-1] > choice["alternative"]["rmse"][-1]
    assert len(extra["greedy"]["rmse"]) == depth
    assert extra["greedy"]["rmse"][-1] < extra["alternative"]["rmse"][-1]
    assert calls == ([0, 1, 1, 2, 2, 3] if depth == 3 else [0, 1, 1, 2, 3, 2, 3])
    assert len(model.gates) == depth
    assert [s["growth_rmse"] for s in model.history] == extra["greedy"]["rmse"]
    test = x[5000:]
    # The generator uses exact hard cuts, while calibration smooths predictions
    # on unseen values inside the gaps between training rows.
    raw = model.predict(test, calibrated=False)
    assert np.mean((raw - y[5000:]) ** 2) < 0.01
    assert np.mean((model.predict(test) - y[5000:]) ** 2) < np.mean(
        (old.predict(test) - y[5000:]) ** 2
    )
    path = tmp_path / "continued.json"
    path.write_text(json.dumps(model._record(), allow_nan=False))
    loaded = _Additive._restore(json.loads(path.read_text()))
    assert loaded.history == model.history
    np.testing.assert_allclose(loaded.contributions(test), model.contributions(test))
    changed = y.copy()
    changed[4500:5000] *= -1
    rejected = _fit(x, changed)
    assert rejected.history[0]["lookahead"] == choice
    assert not rejected.gates


@pytest.mark.parametrize(
    "second,final_gain,continued,switched",
    [
        (5.0, 2.0, False, False),
        (4.0, 1.5, True, False),
        (4.0, 2.1, True, True),
    ],
)
def test_continuation_requires_stronger_evidence_on_a_second_attempt(
    monkeypatch, second, final_gain, continued, switched
):
    from lightgbm_moe import _additive as residual

    x = np.random.default_rng(7).normal(size=(200, 2))
    z = np.column_stack([x, np.ones(len(x))])
    calls = []

    def propose(*args, stage):
        calls.append(stage)
        if stage == 0:
            yield residual._Gate("axis", (0, 0.0))
            yield residual._Gate("axis", (1, 0.0))
        elif stage <= 2:
            yield residual._Gate("axis", (0, stage * 0.2))

    monkeypatch.setattr(residual, "_propose", propose)
    # Both paths reach step two. The late improvement has standard error one.
    scores = iter(
        [np.full(4, s) for s in [12, 8, 9, 4, second, 3.9]]
        + [3.9 - final_gain + np.sqrt(3) * np.array([-1, 1, -1, 1])]
    )
    _, info = residual._grow(
        x,
        z,
        x[:, 0],
        x[:4],
        z[:4],
        initial=np.zeros(3),
        errors=lambda p: next(scores),
        lookahead=True,
    )
    assert ("continuation" in info) is continued
    assert info["switched"] is switched
    assert calls.count(2) == (2 if continued else 1)


def test_blend_replaces_a_redundant_expert_and_shares_forests(monkeypatch, tmp_path):
    from lightgbm_moe import _additive as residual

    rng = np.random.default_rng(812)
    x = rng.normal(size=(6000, 5))
    x[:, 2] = np.sign(x[:, 2])
    dominant = 2 * np.sign(x[:, 0]) * x[:, 2]
    y = dominant + 1.6 * np.sign(x[:, 1]) * x[:, 3] + 0.1 * rng.normal(size=len(x))

    def propose(*args, stage):
        if stage == 0:
            yield residual._Gate("axis", (0, 0.0))
            yield residual._Gate("axis", (1, 0.0))

    # Isolate complementarity. Shared trees can explain only the stronger term.
    calls = []
    train = residual._forest

    def shared(rows, target, name, config):
        calls.append((name, config))
        return train(rows, 2 * np.sign(rows[:, 0]) * rows[:, 2], name, config)

    monkeypatch.setattr(residual, "_propose", propose)
    monkeypatch.setattr(residual, "_forest", shared)
    growth = _fit(x, y, lookahead=True)
    calls.clear()
    model = _fit(x, y, lookahead="blend")
    assert len(calls) == len(set(calls))
    assert set(residual._TREES).issubset(name for name, _ in calls)
    trace = model.history[0]["lookahead"]
    decision = trace["blend"]
    assert not decision["growth_switched"]
    assert decision["replaced"] and trace["switched"]
    assert trace["greedy"]["rmse"][0] < trace["alternative"]["rmse"][0]
    assert model.history[0]["growth_rmse"] == trace["alternative"]["rmse"][0]
    assert growth.gates[0].rule[0] == 0 and model.gates[0].rule[0] == 1
    test = x[5000:]
    assert np.mean((model.predict(test) - y[5000:]) ** 2) < 0.8 * np.mean(
        (growth.predict(test) - y[5000:]) ** 2
    )
    path = tmp_path / "blend.json"
    path.write_text(json.dumps(model._record(), allow_nan=False))
    restored = _Additive._restore(json.loads(path.read_text()))
    assert restored.history == model.history
    np.testing.assert_allclose(restored.contributions(test), model.contributions(test))

    # Calibration may reject a candidate but cannot change either growth path.
    changed = y.copy()
    changed[4500:5000] = dominant[4500:5000]
    again = _fit(x, changed, lookahead="blend")
    info = again.history[0]["lookahead"]
    assert info["continuation"] == trace["continuation"]
    assert info["blend"]["growth_switched"] == decision["growth_switched"]
    assert not info["blend"]["replaced"]


def test_blend_requires_a_material_paired_gain_and_confirmation():
    from lightgbm_moe._additive import _compare_blends

    current = np.ones(100)

    def replace(other):
        return _compare_blends(current, other, 80)["replaced"]

    assert replace(np.full(100, -0.97))
    assert not replace(np.full(100, 0.995))
    # A large improvement on a single calibration row drives pooled RMSE.
    spike = current.copy()
    spike[-1] = 20
    assert not _compare_blends(spike, current + 0.01, 80)["replaced"]
    # Calibration has a better MAE but a worse RMSE, then the converse.
    assert not replace(np.r_[np.zeros(99), 5])
    incumbent = np.r_[np.ones(80), np.zeros(19), 5]
    assert not _compare_blends(incumbent, np.full(100, 0.6), 80)["replaced"]


def test_blend_without_two_openings_preserves_the_existing_fit(monkeypatch):
    from lightgbm_moe import _additive as residual

    x, y, *_ = _data()

    def one(*args, stage):
        if stage == 0:
            yield residual._Gate("axis", (0, 1.8))

    monkeypatch.setattr(residual, "_propose", one)
    for local in (True, False):
        plain = _fit(x, y, lookahead=True, local=local)
        candidate = _fit(x, y, lookahead="blend", local=local)
        assert plain.history == candidate.history
        np.testing.assert_allclose(plain.predict(x[5000:]), candidate.predict(x[5000:]))


def test_transition_compares_against_sharp_and_random_routing():
    from lightgbm_moe._boundary_noise import transition

    x = np.arange(96.0) - 47.5
    odds = np.sign(x) * 50
    assert transition(x, 0, odds)[1] == 0
    assert transition(x, 0, np.zeros_like(x)) is None
    assert transition(x[:42], 0, odds[:42]) is None
    odds[[40, 43, 45, 50, 52, 55]] *= -1
    (knots, p), gain = transition(x, 0, odds)
    assert gain > np.log(1000)
    assert np.all(np.diff(knots) > 0) and np.all(np.diff(p) > 0)
    assert p[0] == 0 and p[-1] == 1
    assert np.interp(0, knots, p) == pytest.approx(0.5)
    (mirror, q), score = transition(5 - 3 * x, 5, -odds)
    np.testing.assert_allclose(mirror, 5 - 3 * np.array(knots[::-1]))
    np.testing.assert_allclose(q, 1 - np.array(p[::-1]))
    assert score == pytest.approx(gain)
    assert transition(np.floor(x / 2), 0, odds) is None


def test_noisy_boundary_refits_after_growth_and_preserves_curves(tmp_path):
    x, y, _, _ = _data(35007)
    x[:, :4] += np.random.default_rng([35007, 1]).normal(scale=0.02, size=(len(y), 4))
    fitted = _fit(x, y, lookahead="blend", boundary_noise=True)
    original = _fit(x, y, lookahead="blend", boundary_noise=False)
    # Both searches finish before the new fit can influence the blend.
    assert (
        fitted.history[0]["lookahead"]["continuation"]
        == original.history[0]["lookahead"]["continuation"]
    )
    evidence = []
    for entry, gate in zip(
        [h for h in fitted.history if h["retained"]], fitted.gates, strict=True
    ):
        if "boundary_noise" not in entry:
            continue
        info = entry["boundary_noise"]
        assert info["gate"] == gate.kind
        for gain, curve in zip(info["log_gains"], gate.curves, strict=True):
            if gain is not None:
                evidence.append(gain)
                assert len(curve[0]) == 33
                assert curve[0][0] < 1.8 < curve[0][-1]
    assert sum(evidence) >= np.log(1000)
    test = x[5000:]
    assert np.mean((fitted.predict(test) - y[5000:]) ** 2) < np.mean(
        (original.predict(test) - y[5000:]) ** 2
    )
    path = tmp_path / "noise.json"
    path.write_text(json.dumps(fitted._record(), allow_nan=False))
    loaded = _Additive._restore(json.loads(path.read_text()))
    assert fitted.history == loaded.history
    for calibrated in (True, False):
        parts = fitted.contributions(test, calibrated=calibrated)
        np.testing.assert_allclose(
            loaded.contributions(test, calibrated=calibrated), parts
        )
        np.testing.assert_allclose(
            loaded.predict(test, calibrated=calibrated), parts.sum(1)
        )


def test_noisy_boundary_abstains_on_clean_steps():
    x, y, _, _ = _data()
    baseline = _fit(x, y, boundary_noise=False)
    trial = _fit(x, y)
    assert baseline.history == trial.history
    np.testing.assert_array_equal(baseline.predict(x[5000:]), trial.predict(x[5000:]))


def test_noisy_candidate_must_still_pass_selection(monkeypatch):
    from lightgbm_moe import _additive as residual

    rng = np.random.default_rng(523)
    x = rng.normal(size=(6000, 3))
    y = (x[:, 0] > 0) * x[:, 1] * 4 + 0.1 * rng.normal(size=len(x))

    def propose(*args, stage):
        if stage == 0:
            yield residual._Gate("axis", (0, 0.0))

    seen = []

    def candidate(gates, train, z, target):
        seen.append(len(train))
        # A wider transition still beats the ungated fit but loses to the step.
        gate = residual._Gate("axis", (0, 0.0), (([-0.8, 0.8], [0.0, 1.0]),))
        soft = gate.weight(train, z, calibrated=True)
        design = np.column_stack([z, z * soft[:, None]])
        return (
            [gate],
            residual._ridge(design, target),
            {0: {"gate": gate.kind, "log_gains": [12.0]}},
        )

    monkeypatch.setattr(residual, "_propose", propose)
    monkeypatch.setattr(residual, "_noisy_fit", candidate)
    step = _fit(x, y, boundary_noise=False)
    assert not seen
    model = _fit(x, y)
    assert seen == [4000]
    assert model.gates and model.history == step.history
    np.testing.assert_array_equal(model.predict(x[5000:]), step.predict(x[5000:]))


def test_additive_candidate_automatically_estimates_width():
    signature = inspect.signature(_fit_additive)
    assert list(signature.parameters) == ["x", "y", "validation", "calibration"]
    for key in ("validation", "calibration"):
        assert signature.parameters[key].kind is inspect.Parameter.KEYWORD_ONLY
    x, y, _, _ = _data(35007)
    x[:, :4] += np.random.default_rng([35007, 1]).normal(scale=0.02, size=(len(x), 4))
    model = _fit(x, y)
    assert any(h["retained"] and "boundary_noise" in h for h in model.history)
    for old_option in ("local", "lookahead", "boundary_noise"):
        with pytest.raises(TypeError, match=old_option):
            _fit_additive(x, y, validation=None, calibration=None, **{old_option: True})


def test_expert_found_after_blending_preserves_base_contributions(tmp_path):
    rng = np.random.default_rng(33309)
    x = rng.normal(size=(6000, 10))
    y = (
        3 * (x[:, 6] > 0)
        - 5.0 * (x[:, 7] > 0.4)
        + 4.0 * ((x[:, 8] < 0) & (x[:, 9] > 0))
    )
    y += (x[:, 0] > 0.8) * (x[:, 2] + x[:, 3]) + (x[:, 1] > 0.8) * (x[:, 4] - x[:, 5])
    y += rng.normal(scale=0.5, size=len(x))
    before = _fit(x, y, boundary_noise=True)
    model = _iterative_fit(
        x[:4000],
        y[:4000],
        validation=(x[4000:4500], y[4000:4500]),
        calibration=(x[4500:5000], y[4500:5000]),
    )
    assert model.history[: len(before.history)] == before.history
    assert [e["action"] for e in model.evolution] == ["add", "add", "stop"]
    first, second = model.evolution[:2]
    assert second["refitted"] == [first["added"], second["added"]]
    assert {g.rule[0][0][0] for g in model.gates} == {0, 1}
    assert all(v > 0 for v in model.history[-1]["residual_fit"].values())
    assert model.history[-1]["retained"]
    assert len(model.gates) == len(before.gates) + 2
    test = x[5000:]
    parts = model.contributions(test)
    np.testing.assert_allclose(parts[:, :-2], before.contributions(test))
    np.testing.assert_allclose(parts.sum(axis=1), model.predict(test))
    assert np.mean((model.predict(test) - y[5000:]) ** 2) < np.mean(
        (before.predict(test) - y[5000:]) ** 2
    )
    path = tmp_path / "after-trees.json"
    path.write_text(json.dumps(model._record(), allow_nan=False))
    restored = _Additive._restore(json.loads(path.read_text()))
    assert restored.history == model.history
    assert model.evolution == restored.evolution
    np.testing.assert_allclose(restored.contributions(test), parts)
    legacy = json.loads(path.read_text())
    del legacy["evolution"]
    path.write_text(json.dumps(legacy))
    legacy_model = _Additive._restore(json.loads(path.read_text()))
    assert legacy_model.evolution == []
    np.testing.assert_allclose(legacy_model.contributions(test), parts)


@pytest.mark.parametrize("conflict", ["training", "validation", "calibration", None])
def test_residual_expert_requires_transfer_to_all_three_sets(conflict):
    from lightgbm_moe._additive import _residual_specialist

    rng = np.random.default_rng(231)
    x = rng.normal(size=(3000, 3))
    y = (x[:, 0] > 0.6) * (2 * x[:, 1] - x[:, 2])
    train, valid, confirm = np.split(np.arange(len(y)), 3)
    for rows, group in [
        (train, "training"),
        (valid, "validation"),
        (confirm, "calibration"),
    ]:
        if conflict == group:
            y[rows] *= -1
    model = _Additive(np.zeros(3), np.ones(3), np.zeros((1, 4)), [], {}, [], {})
    _residual_specialist(
        model, x[train], y[train], (x[valid], y[valid]), (x[confirm], y[confirm])
    )
    if conflict is None:
        assert len(model.gates) == 1
        assert [e["action"] for e in model.evolution] == ["add", "replace", "stop"]
        assert model.evolution[1]["removed"] == model.evolution[0]["added"]
        assert [h["retained"] for h in model.history] == [False, True]
        assert np.mean((model.predict(x) - y) ** 2) < 0.05 * np.mean(y**2)
    else:
        assert not model.history
        assert not model.gates
        assert [e["action"] for e in model.evolution] == ["stop"]


def test_unsupported_transition_keeps_the_continuous_gate(monkeypatch):
    from lightgbm_moe import _additive as residual

    x, y, _, _ = _data(35007)
    x[:, :4] += np.random.default_rng([35007, 1]).normal(scale=0.02, size=(len(x), 4))
    original = residual.transition

    def incomplete(values, cut, log_odds):
        # Simulate an unidentifiable term in each proposed two-tail rule.
        columns = [set(x[:4000, j]) for j in (0, 2)]
        if any(values[0] in col for col in columns):
            return None
        return original(values, cut, log_odds)

    monkeypatch.setattr(residual, "transition", incomplete)
    base = _fit(x, y, boundary_noise=False)
    fitted = _fit(x, y)
    assert (
        [g.kind for g in fitted.gates]
        == [g.kind for g in base.gates]
        == ["tree", "tree"]
    )
    np.testing.assert_allclose(fitted.predict(x[5000:]), base.predict(x[5000:]))


@pytest.mark.parametrize("action", ["drop", "refit", "replace"])
def test_reconsider_initial_expert(action):
    from lightgbm_moe._additive import _Gate, _residual_specialist

    x = np.random.default_rng(231).normal(size=(3000, 3))
    y = {
        "drop": np.zeros(len(x)),
        "refit": 4 * (x[:, 0] > 0) * x[:, 1],
        "replace": 4 * (x[:, 2] > 0.5) * x[:, 1],
    }[action]
    model = _Additive(
        np.zeros(3),
        np.ones(3),
        np.array([[0.0, 0, 0, 0], [0, -5, 0, 0]]),
        [_Gate("axis", (0, 0.0))],
        {},
        [{"gate": "tree", "retained": False}, {"gate": "axis", "retained": True}],
        {},
    )
    a, b, c = np.split(np.arange(len(y)), 3)
    before = model.predict(x)
    _residual_specialist(model, x[a], y[a], (x[b], y[b]), (x[c], y[c]))
    assert model.evolution[0]["action"] == action
    assert model.history[1]["retained"] == (action == "refit")
    assert len(model.gates) == int(action != "drop")
    assert model.evolution[-1]["action"] == "stop"
    assert np.mean((model.predict(x) - y) ** 2) < 1e-4
    gain = (y - before) ** 2 - (y - model.predict(x)) ** 2
    for rows, key in [(a, "training_mse_gain"), (np.r_[b, c], "pooled_mse_gain")]:
        assert sum(e[key] for e in model.evolution[:-1]) == pytest.approx(
            gain[rows].mean()
        )


def test_residual_gain_must_survive_removing_the_best_row():
    from lightgbm_moe._evolution import _gain

    assert _gain(np.array([10.0, 1, 1]), np.array([0.0, 2, 2])) == 0
    # Squared loss improves without either big row but absolute loss does not.
    assert _gain(np.array([10.0, 10, 0]), np.array([9.0, 9, 1.2])) == 0
    assert _gain(np.ones(10), np.zeros(10)) == 1


def test_repeated_discovery_can_exceed_the_initial_four_experts(tmp_path):
    rng = np.random.default_rng(45000)
    x = rng.normal(size=(10000, 14))
    y = x[:, 13] + rng.normal(scale=0.5, size=len(x))
    for j in range(6):
        y += 4 * (x[:, j] > 0.9) * x[:, 6 + j]
    selection = {
        "validation": (x[5000:6500], y[5000:6500]),
        "calibration": (x[6500:8000], y[6500:8000]),
    }
    before = _fit_experts(x[:5000], y[:5000], **selection, boundary_noise=True)
    model = _iterative_fit(x[:5000], y[:5000], **selection)
    assert len(before.gates) == 4 < len(model.gates)
    assert sum(h["retained"] for h in model.history) == len(model.gates)
    assert model.evolution[-1] == {
        "action": "stop",
        "reason": "no_improving_move",
        "count": len(model.gates),
    }
    assert {"add", "refit", "replace"} <= {e["action"] for e in model.evolution}
    for event in model.evolution[:-1]:
        assert all(v > 0 for k, v in event.items() if k.endswith("_gain"))
    test = x[8000:]
    np.testing.assert_allclose(
        model.contributions(test)[:, 0], before.contributions(test)[:, 0]
    )
    assert np.mean((model.predict(test) - y[8000:]) ** 2) < 0.7 * np.mean(
        (before.predict(test) - y[8000:]) ** 2
    )
    path = tmp_path / "evolved.json"
    path.write_text(json.dumps(model._record(), allow_nan=False))
    restored = _Additive._restore(json.loads(path.read_text()))
    assert restored.history == model.history
    assert restored.evolution == model.evolution
    np.testing.assert_allclose(restored.contributions(test), model.contributions(test))
