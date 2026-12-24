"""Exercise online discovery with a fixed zero-mean model, independent of training."""

import json

import numpy as np
import pytest
from lightgbm_moe import AdaptiveRegimeFilter, AdaptiveRegimeRegressor
from lightgbm_moe._regime_model import _Branch, _Mixture


@pytest.fixture
def sequence(rng_fixed_seed):
    base = _Mixture(
        np.zeros(3), np.ones(3), np.zeros((4, 1)), (None,), np.array([0.5]), np.ones(1)
    )
    branch = _Branch("single", base)
    x = rng_fixed_seed.normal(size=(3000, 3))
    y = rng_fixed_seed.normal(scale=0.5, size=len(x))
    # The conditional slope first appears, then reverses.
    shift = 4 * (x[:, 0] > 0.1) * x[:, 1]
    y[256:1600] += shift[256:1600]
    y[1600:] -= shift[1600:]
    return AdaptiveRegimeRegressor(branch, branch, []), x, y


def test_discovery_corrects_each_phase_without_changing_model(sequence):
    model, x, y = sequence
    stream = model.filter()
    dist = stream.predict_then_observe(x, y)
    assert isinstance(stream.discoveries, int)
    assert stream.discoveries > 0
    assert isinstance(stream.experts, tuple)
    assert stream.experts
    assert all(isinstance(info, dict) for info in stream.experts)
    np.testing.assert_array_equal(dist.scales, [0.5])
    np.testing.assert_array_equal(dist.probabilities, np.ones((len(x), 1)))
    np.testing.assert_allclose(dist.component_means[:, 0], dist.mean)
    for phase in (slice(1000, 1600), slice(2400, None)):
        assert np.mean((dist.mean[phase] - y[phase]) ** 2) < 0.5 * np.mean(
            y[phase] ** 2
        )

    fresh = model.filter()
    assert fresh.discoveries == 0
    assert fresh.experts == ()
    np.testing.assert_array_equal(model.predict(x), 0)
    np.testing.assert_array_equal(fresh.predict(x), 0)


def test_feedback_uses_only_past_labels(sequence):
    model, x, y = sequence
    batch = model.filter().predict_then_observe(x, y)
    cut = 1189
    changed_x, changed_y = x.copy(), y.copy()
    changed_x[cut + 1 :] *= -1
    changed_y[cut:] *= -1
    changed = model.filter().predict_then_observe(changed_x, changed_y)
    np.testing.assert_allclose(changed.mean[: cut + 1], batch.mean[: cut + 1])

    stream = model.filter()
    predictions = []
    for i in range(cut + 1):
        predictions.append(stream.predict(x[i : i + 1])[0])
        stream.observe(x[i : i + 1], y[i : i + 1])
    np.testing.assert_allclose(predictions, batch.mean[: cut + 1], atol=1e-12)
    assert stream.discoveries > 0


def test_partial_window_and_active_experts_survive_restart(sequence, tmp_path):
    model, x, y = sequence
    whole = model.filter()
    batch = whole.predict_then_observe(x, y)
    stream = model.filter()
    path = tmp_path / "stream.json"
    start = 0
    for stop in (317, 1439, len(y)):
        block = slice(start, stop)
        forecast = stream.predict_distribution(x[block])
        observed = stream.predict_then_observe(x[block], y[block])
        np.testing.assert_allclose(forecast.mean[0], observed.mean[0], atol=1e-12)
        np.testing.assert_allclose(observed.mean, batch.mean[block], atol=1e-12)
        np.testing.assert_allclose(observed.logpdf(y[block]), batch.logpdf(y)[block])
        if stop == len(y):
            break
        stream.save_model(path)
        record = json.loads(path.read_text())
        assert record["format"] == "adaptive-regime-filter-v4"
        assert record["model"]["format"] == "adaptive-regimes-v2"
        assert isinstance(record["discovery"], dict)
        resumed = AdaptiveRegimeFilter.load_model(path)
        assert resumed.discoveries == stream.discoveries
        assert resumed.experts == stream.experts
        if stop == 1439:
            assert resumed.experts
        stream = resumed
        start = stop
    assert stream.discoveries == whole.discoveries
    np.testing.assert_allclose(stream.predict(x), whole.predict(x), atol=1e-12)


def test_rejects_isolated_shock_and_unconfirmed_relation(sequence):
    model, x, _ = sequence
    stream = model.filter()
    y = np.zeros(len(x))
    y[:128] = 6 * (x[:128, 2] > 0) * x[:128, 1]
    y[573] = 1e5
    stream.observe(x, y)
    assert stream.discoveries == 0
    assert stream.experts == ()


def test_two_plateaus_are_checked_before_admission(sequence, tmp_path):
    model, x, _ = sequence
    stream = model.filter()
    y = 4.0 * ((x[:, 1] > 0) & (x[:, 2] < 0))
    y -= 3.0 * ((x[:, 0] < 0) & (x[:, 2] > 0))
    pred = stream.predict_then_observe(x[:192], y[:192])
    np.testing.assert_array_equal(pred.mean, 0)
    assert stream.discoveries == 2
    assert [info["kind"] for info in stream.experts] == ["region", "region"]
    assert np.mean((stream.predict(x[192:]) - y[192:]) ** 2) < 0.15 * np.mean(
        y[192:] ** 2
    )
    path = tmp_path / "plateaus.json"
    stream.save_model(path)
    resumed = AdaptiveRegimeFilter.load_model(path)
    np.testing.assert_allclose(resumed.predict(x), stream.predict(x))
    assert resumed.experts == stream.experts


def test_responsibilities_include_variance_and_keep_dormant_effect():
    from lightgbm_moe._regime_discovery import _em

    # Each row overwhelmingly belongs to a different expert. The narrower
    # component therefore contributes sixteen times as much in the M step.
    residuals = np.array([[1.0, -19.0], [23.0, 3.0]])
    post = _em(
        np.array([[1.0, 0.0], [1.0, 0.0]]),
        residuals,
        np.full((2, 2), 0.5),
        np.array([0.25, 1.0]),
        [1.0, -2.0],
    )
    np.testing.assert_allclose(post, [1 + 2 / 17, -2], rtol=1e-5)


def test_markov_posterior_uses_issued_component_means(sequence, tmp_path):
    model, x, _ = sequence
    means = np.zeros((4, 2))
    means[0] = [-1, 1]
    transition = np.array([[0.95, 0.05], [0.1, 0.9]])
    base = _Mixture(
        np.zeros(3),
        np.ones(3),
        means,
        (None, None),
        np.array([0.3, 0.6]),
        np.full(2, 0.5),
        transition,
    )
    stream = AdaptiveRegimeRegressor(
        model._static, _Branch("markov", base), []
    ).filter()
    stream.observe(x[:192], np.full(192, 7.0))
    assert stream.discoveries == 1
    pred = stream.predict_distribution(x[192:193])
    target = pred.component_means[0, 0]
    assert target > 3
    posterior = (
        pred.probabilities[0]
        * np.exp(-0.5 * ((target - pred.component_means[0]) / pred.scales) ** 2)
        / pred.scales
    )
    stream.observe(x[192:193], [target])
    actual = stream.predict_distribution(x[193:194])
    np.testing.assert_allclose(
        actual.probabilities[0], (posterior / posterior.sum()) @ transition
    )
    path = tmp_path / "markov.json"
    stream.save_model(path)
    resumed = AdaptiveRegimeFilter.load_model(path)
    np.testing.assert_allclose(resumed.predict(x[193:197]), stream.predict(x[193:197]))


def test_invalid_feedback_and_checkpoint_do_not_advance_filter(sequence, tmp_path):
    model, x, y = sequence
    stream = model.filter()
    path = tmp_path / "resume.json"
    stream.observe(x[:1301], y[:1301])
    stream.save_model(path)
    original = path.read_bytes()
    with pytest.raises(ValueError, match="finite target"):
        stream.observe(x, np.r_[y[:-1], np.nan])
    stream.save_model(path)
    assert path.read_bytes() == original
    record = json.loads(original)
    window = record["discovery"]["rows"]
    assert 0 < len(window) < 192
    window[-1][-1] = -1
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="discovery window"):
        AdaptiveRegimeFilter.load_model(path)
    record = json.loads(original)
    record["discovery"]["experts"][0]["rule"] = [3, 0.0, True, 0, 0.0, False]
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="online region"):
        AdaptiveRegimeFilter.load_model(path)


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_old_checkpoints_start_with_no_buffer(sequence, tmp_path, version):
    model, x, y = sequence
    path = tmp_path / "legacy.json"
    stream = model.filter()
    stream.observe(x[:120], y[:120])
    stream.save_model(path)
    legacy = json.loads(path.read_text())
    legacy["format"] = "adaptive-regime-filter-" + version
    legacy.pop("discovery")
    path.write_text(json.dumps(legacy))
    resumed = AdaptiveRegimeFilter.load_model(path)
    assert resumed.discoveries == 0
    resumed.observe(x[:128], np.full(128, 5.0))
    assert resumed.discoveries == 0
    resumed.observe(x[128:192], np.full(64, 5.0))
    assert resumed.discoveries == 1


def test_pair_of_plateaus_can_become_one_slope(sequence, tmp_path):
    model, x, _ = sequence
    stream = model.filter()
    # Initially a pair of steps is exactly right. After that a smooth
    # effect takes over on the same support, with both signs present.
    active = x[:, 0] > 0
    y = 3 * active * x[:, 1]
    y[:192] = 2.5 * active[:192] * np.sign(x[:192, 1])
    stream.observe(x[:192], y[:192])
    assert [e["kind"] for e in stream.experts] == ["region", "region"]
    # A new state would duplicate the two corrections and persist after the merge.
    assert stream.states == ()
    chunks = model.filter()
    for first, last in [(0, 150), (150, 191), (191, 192)]:
        chunks.observe(x[first:last], y[first:last])
    assert chunks.states == ()
    assert chunks.experts == stream.experts
    before = stream.predict(x[384:])
    stream.observe(x[192:384], y[192:384])
    assert [e["kind"] for e in stream.experts] == ["slope"]
    assert stream.discoveries == 2
    assert stream.experts[0]["feature"] == 1
    after = stream.predict(x[384:])
    assert np.mean((after - y[384:]) ** 2) < 0.2 * np.mean((before - y[384:]) ** 2)
    path = tmp_path / "merged.json"
    stream.save_model(path)
    resumed = AdaptiveRegimeFilter.load_model(path)
    np.testing.assert_allclose(resumed.predict(x[384:]), after)
