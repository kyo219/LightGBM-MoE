import json

import numpy as np
import pytest

from lightgbm_moe import _growing_path as path
from lightgbm_moe import _growing_train, growing
from lightgbm_moe._growing_train import _params
from lightgbm_moe.basic import Dataset
from lightgbm_moe.engine import train


@pytest.fixture(scope="module", autouse=True)
def relearn():
    """The path is off by default. These tests follow the research option."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_growing_train, "RELEARN", True)
        yield


def _blocks(x, y, cuts):
    a, b, c = cuts
    return (x[:a], y[:a]), (x[a:b], y[a:b]), (x[b:c], y[b:c])


@pytest.fixture(scope="module")
def reversal(relearn):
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
        z = np.clip(x, *inner.bounds[k])
        line = inner.trend[0, k] + z @ inner.trend[1:, k]
        np.testing.assert_allclose(model.predict_experts(x)[:, k], line + tree.predict(z), atol=1e-10)


def test_slopes_stop_at_the_edge_of_the_training_inputs(reversal):
    model, x = reversal[0], reversal[1]
    edge = x[:1200].max(0)
    far = np.vstack([edge, edge * 1000])
    prediction = model.predict_experts(far)
    np.testing.assert_allclose(prediction[0], prediction[1])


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


@pytest.mark.parametrize("seed", [1, 3, 9])
def test_smooth_noise_does_not_add_experts(seed):
    """The folds that guided growth favour a mixture here. Rows kept out of it do not."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(1200, 4))
    sd = 0.3 + 0.9 / (1 + np.exp(-3 * x[:, 2]))
    y = 2 * x[:, 0] + np.sin(2 * x[:, 1]) + sd * rng.normal(size=len(x))
    block = np.repeat(np.arange(3), (700, 250, 250))
    history = []
    assert not path._divide(path._Problem(x, y, block, _params(len(y))), history)
    assert history[-1]["action"] == "confirm"
    assert history[-1]["count"] > 1


def test_verdict_stops_early_only_when_the_answer_is_clear():
    noise = np.random.default_rng(0).normal(size=200)
    noise -= noise.mean()
    quiet = np.zeros(200)
    deviation = noise.std() / np.sqrt(200)
    # Two standard errors convince the last look but not the first.
    assert path._verdict(noise + 2 * deviation, quiet, 1) is None
    assert path._verdict(noise + 2 * deviation, quiet, path.RESERVES) is True
    assert path._verdict(noise + 5 * deviation, quiet, 1) is True
    assert path._verdict(noise - 3 * deviation, quiet, 1) is False
    # A gain in density does not excuse a worse mean, and no difference is no reason to split.
    assert path._verdict(noise + 5 * deviation, noise + 5 * deviation, 1) is None
    assert path._verdict(noise + 5 * deviation, noise + 5 * deviation, path.RESERVES) is False
    assert path._verdict(quiet, quiet, path.RESERVES) is False


def test_early_looks_do_not_multiply_false_splits():
    rng = np.random.default_rng(0)
    split = 0
    for _ in range(4000):
        gain = rng.normal(size=500)
        looks = (path._verdict(gain[: 100 * m], np.zeros(100 * m), m) for m in range(1, 6))
        split += next(verdict for verdict in looks if verdict is not None)
    # A single look at all rows accepts 6.7% of tables without any gain. Stopping early
    # costs 1.5 points more (20,000 draws), far from what an unscaled threshold at every look would.
    assert split / 4000 < 0.1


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


def test_growth_looks_past_a_tree_that_does_not_help_alone(monkeypatch):
    rng = np.random.default_rng(2)
    x = rng.normal(size=(300, 3))
    y = x[:, 0] * x[:, 1] + rng.normal(size=len(x))
    state = path._Problem(x, y, np.repeat(np.arange(3), 100), _params(300)).state(np.ones((300, 1)))
    state.fit_lines()
    before = state.likelihood()
    real, calls = state.likelihood, []

    def delayed():
        calls.append(1)
        return before - 1 if len(calls) < 3 else real() + 1e6

    monkeypatch.setattr(state, "likelihood", delayed)
    _, kept = state.attempt("shared", 0, before)
    assert kept
    assert [kind for kind, _, _ in state.tape] == ["lines"] + ["shared"] * 3
    assert all(f["shared", 0].booster.num_trees() == 3 for f in state.functions)


def test_a_first_tree_without_splits_is_discarded():
    x = np.zeros((60, 2))
    x[:, 0] = np.arange(60)
    y = np.random.default_rng(0).normal(size=60)
    state = path._Problem(x, y, np.repeat(np.arange(3), 20), dict(_params(60), min_gain_to_split=1e9)).state(
        np.ones((60, 1))
    )
    before = state.likelihood()
    after, kept = state.attempt("shared", 0, before)
    assert not kept
    np.testing.assert_array_equal(before, after)
    assert not state.tape
    assert all(f["shared", 0].length == 0 for f in state.functions)


def test_an_emptied_booster_survives_a_retry_without_splits():
    x = np.random.default_rng(1).normal(size=(200, 2))
    grower = path._Additive(
        Dataset(x, label=x[:, 0]), x, {"verbosity": -1, "num_threads": 1, "min_gain_to_split": 1e-6}
    )
    assert grower.step(-x[:, 0], np.ones(200)) is not None
    grower.shorten(0)
    grower.step(np.zeros(200), np.ones(200))
    grower.shorten(0)
    np.testing.assert_array_equal(path._raw(grower.booster, x), 0)
    before = grower.length
    assert np.ptp(grower.step(-x[:, 0], np.ones(200))) > 0
    grower.shorten(before)
    np.testing.assert_array_equal(path._raw(grower.booster, x), 0)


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


def test_uninformative_columns_leave_one_expert_without_trees():
    y = np.random.default_rng(3).normal(size=400)
    x = np.zeros((400, 3))
    x[7, 1] = 1.0
    a, b, c = _blocks(x, y, (200, 300, 400))
    model = growing.fit(*a, validation=b, calibration=c)
    assert model.n_experts == 1
    np.testing.assert_allclose(model.predict(np.zeros((2, 3))), y.mean(), atol=0.2)


def test_public_fit_keeps_the_structural_search(monkeypatch):
    monkeypatch.setattr(_growing_train, "RELEARN", False)
    monkeypatch.setattr(path, "fit", lambda *_, **__: pytest.fail("The research option must stay off"))
    rng = np.random.default_rng(0)
    x = rng.normal(size=(400, 3))
    a, b, c = _blocks(x, x[:, 0] + rng.normal(size=400), (200, 300, 400))
    assert growing.fit(*a, validation=b, calibration=c)._record()["format"] == "growing-moe-v3"
