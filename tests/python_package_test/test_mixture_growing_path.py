import json

import numpy as np
import pytest

from lightgbm_moe import _growing_path as path
from lightgbm_moe import growing
from lightgbm_moe._growing_train import _params
from lightgbm_moe.basic import Dataset
from lightgbm_moe.engine import train


def _blocks(x, y, cuts):
    a, b, c = cuts
    return (x[:a], y[:a]), (x[a:b], y[a:b]), (x[b:c], y[b:c])


@pytest.fixture(scope="module")
def reversal():
    """Opposite slopes and different noise, visible through the product of two inputs."""
    rng = np.random.default_rng(5)
    x = rng.normal(size=(1500, 4))
    state = x[:, 0] * x[:, 2] > 0
    y = x[:, 3] + np.where(state, 2.5, -2.5) * x[:, 1]
    y += rng.normal(size=len(x)) * np.where(state, 0.4, 1.0)
    a, b, c = _blocks(x, y, (750, 950, 1200))
    return growing.fit(*a, validation=b, calibration=c), x, y, state


def test_populations_are_found_and_routed_before_the_target_is_seen(reversal):
    model, x, y, state = reversal
    test = slice(1200, None)
    prior, side = model.predict_proba(x[test]), state[test]
    assert model.n_experts >= 2
    assert np.abs(prior[side].mean(0) - prior[~side].mean(0)).sum() / 2 > 0.8
    # Always issuing the average law has a standard deviation above 2.5.
    assert np.mean((model.predict(x[test]) - y[test]) ** 2) < 1.6
    order = np.random.default_rng(1).permutation(300)
    np.testing.assert_allclose(model.predict(x[test])[order], model.predict(x[test][order]), atol=1e-12)


def test_roundtrip_and_reject_corrupt_scores(reversal, tmp_path):
    model, x, y, _ = reversal
    file = tmp_path / "model.json"
    model.save_model(file)
    record = json.loads(file.read_text())
    assert record["format"] == "growing-moe-v7"
    loaded = growing.GrowingMoE.load_model(file)
    for method in ("predict", "predict_proba", "predict_experts", "predict_scales"):
        np.testing.assert_allclose(getattr(model, method)(x), getattr(loaded, method)(x), atol=1e-12)
    np.testing.assert_allclose(model.responsibilities(x, y), loaded.responsibilities(x, y), atol=1e-12)
    record["scores"]["base"][0] = None
    file.write_text(json.dumps(record))
    with pytest.raises(ValueError):
        growing.GrowingMoE.load_model(file)


def test_experts_are_ordinary_boosters(reversal):
    model, x, _, _ = reversal
    inner = model._model
    for k, tree in enumerate(inner.trees):
        line = inner.trend[0, k] + x @ inner.trend[1:, k]
        np.testing.assert_allclose(model.predict_experts(x)[:, k], line + tree.predict(x), atol=1e-10)


@pytest.mark.parametrize("name", ["constant", "wave"])
def test_one_population_keeps_one_expert(name):
    rng = np.random.default_rng(8)
    x = rng.normal(size=(1200, 4))
    y = 0.6 * rng.normal(size=len(x))
    if name == "wave":
        y += 2 * x[:, 0] + np.sin(2 * x[:, 1])
    a, b, c = _blocks(x, y, (700, 950, 1200))
    model = growing.fit(*a, validation=b, calibration=c)
    assert model.n_experts == 1
    np.testing.assert_allclose(model.predict_proba(x), 1.0)


def test_random_assignments_reach_the_same_populations():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(900, 4))
    state = x[:, 0] > 0
    y = np.where(state, 2.0, -2.0) * x[:, 1] + 6 * np.sin(2 * x[:, 3]) + 0.5 * rng.normal(size=len(x))
    problem = path._Problem(x, y, np.repeat(np.arange(3), 300), _params(len(y)))
    trunk = path._effects(problem)
    for seed in range(3):
        child = np.random.default_rng(seed).random(len(y))
        trial = path._begin(problem, trunk, np.column_stack([1 - child, child]))
        assert path._converge(trial) is not None
        accuracy = np.mean((trial.gamma[:, 1] > 0.5) == state)
        assert max(accuracy, 1 - accuracy) > 0.9


def test_held_out_predictions_never_use_their_own_target():
    rng = np.random.default_rng(6)
    x = rng.normal(size=(300, 3))
    y = x[:, 0] + rng.normal(size=len(x))
    block = np.repeat(np.arange(3), 100)
    gamma = np.full((300, 2), 0.5)

    def predictions(target):
        state = path._Problem(x, target, block, _params(300)).state(gamma)
        state.fit_lines()
        for kind in ("effect", "shared"):
            state.boost(kind)
        state.boost("mean", 1)
        return state.held(state.mean)[block == 1]

    changed = y.copy()
    changed[block == 1] += 100 * rng.normal(size=100)
    np.testing.assert_allclose(predictions(y), predictions(changed), atol=1e-12)
    changed = y.copy()
    changed[block == 0] += 10
    assert abs(predictions(y) - predictions(changed)).max() > 1


def test_rejected_trees_leave_no_trace():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(300, 3))
    y = x[:, 0] * x[:, 1] + rng.normal(size=len(x))
    problem = path._Problem(x, y, np.repeat(np.arange(3), 100), _params(300))
    state = problem.state(np.ones((300, 1)))
    state.fit_lines()
    state.boost("shared")
    before, tape = state.mean.copy(), len(state.tape)
    _, kept = state.attempt("shared", 0, np.full(300, np.inf))
    assert not kept
    assert len(state.tape) == tape
    np.testing.assert_array_equal(state.mean, before)
    assert all(f["shared", 0].booster.num_trees() == 1 for f in state.functions)


def test_replay_reproduces_the_model_that_is_returned():
    rng = np.random.default_rng(4)
    x = rng.normal(size=(600, 3))
    y = np.where(x[:, 0] > 0, 2, -2) * x[:, 1] + 0.5 * rng.normal(size=len(x))
    problem = path._Problem(x, y, np.repeat(np.arange(3), 200), _params(600))
    trunk = path._effects(problem)
    state = path._discover(problem, trunk, [])
    path._grow(state, rounds=10)
    final = path._replay(problem, state.tape, state.size)
    model = path._freeze(final)
    np.testing.assert_allclose(model.means(x), final.mean[0][:, final.alive], atol=1e-9)
    np.testing.assert_allclose(model.sigma(x), np.exp(final.noise[0][:, final.alive] / 2), rtol=1e-9)
    prior = np.exp(final.score[0] - np.logaddexp.reduce(final.score[0], axis=1, keepdims=True))
    np.testing.assert_allclose(model.gate.probabilities(x), prior[:, final.alive], atol=1e-9)


def test_merged_booster_adds_linear_and_constant_trees():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(300, 3))
    y = x[:, 0] * x[:, 1]
    common = {"verbosity": -1, "num_threads": 1}
    parts = [
        train(dict(common, linear_tree=True, num_leaves=4), Dataset(x, label=y), num_boost_round=3),
        train(dict(common, num_leaves=6), Dataset(x, label=y), num_boost_round=5),
    ]
    merged = path.merge([None, *parts])
    assert merged.num_trees() == 8
    np.testing.assert_allclose(merged.predict(x), sum(b.predict(x) for b in parts), atol=1e-12)
    assert path.merge([None]) is None


def test_admission_reserves_mass_and_keeps_odds(reversal):
    scores, x = reversal[0]._model.gate.scores, reversal[1][:50]
    before = scores.probabilities(x)
    after = scores.admit(np.arange(before.shape[1]), 0.08).probabilities(x)
    np.testing.assert_allclose(after[:, -1], 0.08)
    np.testing.assert_allclose(after[:, :-1], 0.92 * before, atol=1e-12)
    kept = scores.admit(np.array([1]), 0.08).probabilities(x)
    np.testing.assert_allclose(kept, [[0.92, 0.08]] * 50)


def test_stream_admits_a_law_never_seen_in_training(reversal, tmp_path):
    model = reversal[0]
    rng = np.random.default_rng(12)
    x = rng.normal(size=(640, 4))
    y = 9 + 4 * x[:, 3] + 0.3 * rng.normal(size=len(x))
    stream = model.filter()
    first = stream.predict_then_observe(x[:320], y[:320])
    assert any(event["accepted"] for event in stream.history)
    file = tmp_path / "stream.json"
    stream.save_model(file)
    resumed = growing.GrowingFilter.load_model(file)
    a, b = (s.predict_then_observe(x[320:], y[320:]) for s in (stream, resumed))
    np.testing.assert_allclose(a.mean, b.mean, atol=1e-9)
    assert np.mean((a.mean - y[320:]) ** 2) < 0.2 * np.mean((first.mean[:64] - y[:64]) ** 2)


def test_noise_cannot_shrink_below_the_resolution_of_the_target():
    rng = np.random.default_rng(9)
    x = rng.normal(size=(600, 3))
    y = np.round(2 * x[:, 0] + rng.normal(size=len(x)))
    model, _ = path.fit(x[:300], y[:300], (x[300:450], y[300:450]), (x[450:], y[450:]), root=_params(600))
    assert model.sigma(x).min() >= 1 / np.sqrt(12) - 1e-12
