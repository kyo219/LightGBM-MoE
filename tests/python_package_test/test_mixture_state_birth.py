"""Causal state creation must affect the whole distribution, including gated returns."""

import json

import numpy as np
import pytest
from lightgbm_moe import AdaptiveRegimeFilter, AdaptiveRegimeRegressor
from lightgbm_moe._regime_birth import _Law, _regress, _Tracker
from lightgbm_moe._regime_model import _Branch, _Mixture
from lightgbm_moe.residual import ExpertRegressor, _Gate


def model():
    base = _Mixture(
        np.zeros(4), np.ones(4), np.zeros((5, 1)), (None,), np.array([0.5]), np.ones(1)
    )
    branch = _Branch("single", base)
    return AdaptiveRegimeRegressor(branch, branch, [])


def sequence():
    rng = np.random.default_rng(415)
    x = rng.normal(size=(1800, 4))
    y = 0.5 * rng.normal(size=len(x))
    new = 1 + 3.4 * x[:, 2] - 2.2 * x[:, 3] + rng.normal(scale=1.4, size=len(x))
    active = (np.arange(len(y)) // 47) % 2 == 1
    y[active] = new[active]
    return x, y


def test_recurring_law_gets_its_own_mean_scale_and_posterior(tmp_path):
    x, y = sequence()
    m = model()
    stream = m.filter()
    dist = stream.predict_then_observe(x, y)
    assert 1 <= len(stream.states) <= 3
    assert np.mean((dist.mean[800:] - y[800:]) ** 2) < 0.65 * np.mean(y[800:] ** 2)
    assert all(law["kind"] != "tree" for law in stream.states)
    regression = next(e for e in stream.states if e["kind"] == "regression")
    assert regression["scale"] > 0.8
    assert regression["beta"][3] > 2 and regression["beta"][4] < -1
    assert m.filter().states == ()
    np.testing.assert_allclose(
        dist.mean, (dist.probabilities * dist.component_means).sum(1)
    )
    np.testing.assert_allclose(dist.probabilities.sum(1), 1)
    assert np.all(np.diff(dist.scales) >= 0)
    # The first 192 observations are required before any admission.
    new = dist.scales != 0.5
    np.testing.assert_array_equal(dist.probabilities[:192, new], 0)
    np.testing.assert_array_equal(dist.component_means[:192, new], 0)
    assert stream.predict_distribution(x[:0]).mean.size == 0
    first = stream.states[0]["created_at"]
    stream = m.filter()
    path = tmp_path / "state.json"
    start = 0
    for stop in (first - 1, first + 17, first + 201, len(x)):
        idx = slice(start, stop)
        part = stream.predict_then_observe(x[idx], y[idx])
        np.testing.assert_allclose(part.mean, dist.mean[idx], atol=1e-11)
        np.testing.assert_allclose(part.logpdf(y[idx]), dist.logpdf(y)[idx], atol=1e-11)
        np.testing.assert_allclose(part.cdf(y[idx]), dist.cdf(y)[idx], atol=1e-11)
        for bound, full in zip(part.interval(), dist.interval(), strict=True):
            np.testing.assert_allclose(bound, full[idx], atol=1e-10)
        stream.save_model(path)
        copy = AdaptiveRegimeFilter.load_model(path)
        assert copy.states == stream.states
        np.testing.assert_allclose(copy.predict(x[:11]), stream.predict(x[:11]))
        stream = copy
        start = stop


def test_variance_only_change_can_switch_back():
    rng = np.random.default_rng(21)
    x = rng.normal(size=(1600, 4))
    y = rng.normal(size=len(x)) * 0.5
    y[300:950] *= 4
    stream = model().filter()
    dist = stream.predict_then_observe(x, y)
    np.testing.assert_array_equal(dist.mean, 0)
    assert stream.states and all(law["kind"] == "scale" for law in stream.states)
    assert dist.std[650:925].mean() > 1.4
    assert dist.std[1100:].mean() < 1.0
    assert dist.std[:300].max() == 0.5


def test_repeated_forecasts_and_current_target_cannot_change_issued_distribution():
    x, y = sequence()
    left = model().filter()
    left.observe(x[:1200], y[:1200])
    assert left.states
    snapshot = left.states
    right = left.predict_distribution(x[1200:1210])
    snapshot_again = left.predict_distribution(x[1200:1210])
    assert left.states == snapshot
    np.testing.assert_array_equal(right.probabilities, snapshot_again.probabilities)
    changed = y.copy()
    changed[1200:] *= -3
    batch = model().filter().predict_then_observe(x, changed)
    np.testing.assert_allclose(right.mean[0], batch.mean[1200], atol=1e-10)
    np.testing.assert_allclose(right.std[0], batch.std[1200], atol=1e-10)
    pred = left.predict_then_observe(x[1200:1201], y[1200:1201])
    np.testing.assert_allclose(
        pred.probabilities[0], right.probabilities[0], atol=1e-10
    )
    np.testing.assert_allclose(pred.mean[0], right.mean[0], atol=1e-10)


def test_markov_gate_returns_inactive_mass_to_base():
    law = _Law(192, 3.0, gate=(1, 0.0, True))
    tracker = _Tracker((law,), np.array([[0.9, 0.1], [0.2, 0.8]]), np.array([0.0, 1.0]))
    x = np.zeros((2, 4))
    x[1, 1] = 1
    d = tracker.predict(x, model().predict_distribution(x))
    np.testing.assert_allclose(d.probabilities, [[1, 0], [0.34, 0.66]])
    np.testing.assert_allclose(d.variance, [0.25, 0.25 * 0.34 + 9 * 0.66])


def test_checkpoint_validation_and_v3_restart(tmp_path):
    x, y = sequence()
    stream = model().filter()
    stream.observe(x[:1200], y[:1200])
    path = tmp_path / "checkpoint.json"
    stream.save_model(path)
    raw = path.read_text()
    for key, value in [
        ("transition", [[1.0]]),
        ("previous", [-1, 2]),
        ("laws", []),
        ("rows", [[np.nan]]),
    ]:
        obj = json.loads(raw)
        obj["tracker"][key] = value
        path.write_text(json.dumps(obj))
        with pytest.raises(ValueError, match="online"):
            AdaptiveRegimeFilter.load_model(path)
    for key, value in [
        ("created_at", 1),
        ("scale", 0),
        ("gate", [100, 0, True]),
        ("beta", [1.0]),
    ]:
        obj = json.loads(raw)
        obj["tracker"]["laws"][0][key] = value
        path.write_text(json.dumps(obj))
        with pytest.raises(ValueError, match="online"):
            AdaptiveRegimeFilter.load_model(path)
    obj = json.loads(raw)
    obj["format"] = "adaptive-regime-filter-v3"
    del obj["tracker"]
    path.write_text(json.dumps(obj))
    legacy = AdaptiveRegimeFilter.load_model(path)
    assert legacy.states == ()
    assert legacy.experts == stream.experts
    assert legacy.discoveries == stream.discoveries


def test_wide_regression_keeps_original_feature_indices():
    rng = np.random.default_rng(309)
    x = rng.normal(size=(128, 300))
    y = 3 + 2 * x[:, 276] - 4 * x[:, 82]
    beta = _regress(x, y, np.ones(len(x)))
    assert np.count_nonzero(beta) <= 17
    np.testing.assert_allclose(beta[0] + x @ beta[1:], y, atol=0.08)


def nonlinear_sequence(*, curved=False):
    rng = np.random.default_rng(733)
    x = rng.normal(size=(2400, 4))
    a, b, c, _ = x.T
    active = (np.arange(len(x)) // 80) % 2 == 1
    noise = rng.normal(size=len(x))
    mean = 4 * np.sin(2 * c) if curved else 3 * a * np.sign(b)
    return x, np.where(active, mean + 0.7 * noise, 0.5 * noise), active


@pytest.mark.parametrize("curved", [False, True])
def test_tree_state_returns_and_resumes_at_arbitrary_boundaries(tmp_path, curved):
    x, y, active = nonlinear_sequence(curved=curved)
    m = model()
    stream = m.filter()
    full = stream.predict_then_observe(x, y)
    tree = next(law for law in stream.states if law["kind"] == "tree")
    assert tree["beta"] is None and tree["gate"] is None
    assert 0 < tree["n_trees"] <= 28
    if not curved:
        assert tree["split"][::2] == (1, 0)
    start = tree["created_at"]
    assert 192 <= start < 900
    j = np.flatnonzero(full.scales == tree["scale"]).item()
    np.testing.assert_array_equal(full.probabilities[:start, j], 0)
    np.testing.assert_array_equal(full.component_means[:start, j], full.mean[:start])
    late = np.arange(len(y)) >= 900
    assert full.probabilities[late & active, j].mean() > 0.75
    assert full.probabilities[late & ~active, j].mean() < 0.25
    assert np.mean((full.mean[late] - y[late]) ** 2) < 0.4 * np.mean(y[late] ** 2)
    np.testing.assert_allclose(
        full.mean, (full.probabilities * full.component_means).sum(1), atol=1e-11
    )
    np.testing.assert_array_equal(m.predict(x), 0)
    assert stream.predict_distribution(x[:0]).mean.size == 0

    path = tmp_path / "tree.json"
    other = m.filter()
    pos = 0
    for stop in (start - 1, start, start + 1, start + 227, len(y)):
        expected = other.predict_distribution(x[pos : pos + 1])
        idx = slice(pos, stop)
        part = other.predict_then_observe(x[idx], y[idx])
        np.testing.assert_allclose(part.mean[0], expected.mean[0], atol=1e-10)
        np.testing.assert_allclose(part.std[0], expected.std[0], atol=1e-10)
        np.testing.assert_allclose(part.mean, full.mean[idx], atol=1e-10)
        np.testing.assert_allclose(part.logpdf(y[idx]), full.logpdf(y)[idx], atol=1e-10)
        np.testing.assert_allclose(part.cdf(y[idx]), full.cdf(y)[idx], atol=1e-10)
        other.save_model(path)
        obj = json.loads(path.read_text())
        version = "v5" if stop >= start else "v4"
        assert obj["format"] == f"adaptive-regime-filter-{version}"
        previous = other
        other = AdaptiveRegimeFilter.load_model(path)
        assert other.states == previous.states
        np.testing.assert_allclose(other.predict(x[:10]), previous.predict(x[:10]))
        pos = stop


def test_tree_checkpoint_rejects_corrupt_transform_and_version(tmp_path):
    x, y, _ = nonlinear_sequence()
    stream = model().filter()
    stream.observe(x[:900], y[:900])
    path = tmp_path / "tree.json"
    stream.save_model(path)
    raw = path.read_text()
    for defect in ("downgrade", "missing", "width", "axis", "beta", "tree"):
        obj = json.loads(raw)
        law = next(law for law in obj["tracker"]["laws"] if "tree" in law)
        if defect == "downgrade":
            obj["format"] = "adaptive-regime-filter-v4"
        elif defect == "missing":
            del law["tree"]
        elif defect == "width":
            law["tree"]["split"] = None
        elif defect == "axis":
            law["tree"]["split"][0] = x.shape[1]
        elif defect == "beta":
            law["beta"] = [0.0] * (x.shape[1] + 1)
        else:
            law["tree"]["model"] = None
        path.write_text(json.dumps(obj))
        with pytest.raises(ValueError, match="online"):
            AdaptiveRegimeFilter.load_model(path)


def test_affine_projections_keep_the_same_sum_order_for_single_rows():
    # Tiny changes in residuals can break ties between equally good splits.
    rng = np.random.default_rng(8)
    x = rng.normal(size=(192, 8))
    beta = rng.normal(size=(9, 1))
    mixture = _Mixture(np.zeros(8), np.ones(8), beta, (None,), np.ones(1), np.ones(1))
    law = _Law(192, 1.0, beta=beta[:, 0])
    additive = ExpertRegressor(
        np.zeros(8),
        np.ones(8),
        rng.normal(size=(2, 9)),
        [_Gate("projection", beta[:, 0])],
        {},
        [],
        {},
    )
    for project in (mixture.means, lambda z: law.mean(z, None), additive.contributions):
        batch = project(x)
        singles = np.concatenate([project(row[None, :]) for row in x])
        np.testing.assert_array_equal(batch, singles)


def full_filter(*, similar=False):
    """Start at capacity with three known laws, independently of birth order."""
    rng = np.random.default_rng(605)
    stream = model().filter()
    stream.observe(rng.normal(size=(576, 4)), rng.normal(scale=0.5, size=576))
    beta = np.eye(4)[:3] * 3
    scales = [0.7, 0.7, 0.7]
    if similar:
        beta[:2] = [[2.5, 0, 0, 0], [3.5, 0, 0, 0]]
        scales[:2] = [1.6, 1.6]
    laws = tuple(
        _Law(i * 192, s, beta=np.r_[0.0, b])
        for i, (s, b) in enumerate(zip(scales, beta, strict=True), 1)
    )
    stream._tracker = _Tracker(laws, 0.9 * np.eye(4) + 0.025, np.full(4, 0.25))
    return stream


def revision_data(n):
    rng = np.random.default_rng(0)
    x = rng.normal(size=(n, 4))
    return x, rng.normal(size=n)


@pytest.mark.parametrize(
    "move", ["refit", "split", "merge", "replace", "stable", "noise"]
)
def test_full_filter_revises_only_supported_states(move):
    x, e = revision_data(192)
    a, b, _, d = x.T
    y = {
        "refit": 4 * a + 1.6 * b + 0.7 * e,
        "split": np.where((np.arange(192) // 16) % 2, 2 * a - 2 * d, -2 * b + 3 * d)
        + 0.45 * e,
        "merge": 3 * a + 1.8 * b + 0.55 * e,
        "replace": 3.7 * np.sin(2.1 * a) + 0.55 * e,
        "noise": 3 * a + 1.95 * e,
        "stable": 3 * a + 0.7 * e,
    }[move]
    stream = full_filter(similar=move == "merge")
    stream.observe(x[:191], y[:191])
    assert sum(stream.state_updates.values()) == 0
    stream.observe(x[191:], y[191:])
    assert len(stream.states) == (2 if move == "merge" else 3)
    assert sum(stream.state_updates.values()) == int(move != "stable")
    if move == "stable":
        return
    assert stream.state_updates["refit" if move == "noise" else move] == 1
    changed = [s for s in stream.states if s["created_at"] == 768]
    assert len(changed) == (2 if move == "split" else 1)
    if move == "noise":
        np.testing.assert_array_equal(changed[0]["beta"], [0, 3, 0, 0, 0])
        assert changed[0]["scale"] > 1.3
    if move == "replace":
        assert changed[0]["kind"] == "tree"
    if move == "merge":
        assert stream.states[0]["created_at"] == 576


def test_revision_preserves_past_distributions_and_resumes_full_windows(tmp_path):
    x, e = revision_data(192)
    y = 3.7 * np.sin(2.1 * x[:, 0]) + 0.55 * e
    x = np.tile(x, (3, 1))
    y = np.r_[y, y, -3 * x[384:, 3]]
    original = full_filter()
    full = original.predict_then_observe(x, y)
    assert original.state_updates["replace"] >= 1
    assert np.max((full.probabilities > 0).sum(axis=1)) <= 4
    assert len(full.scales) > 4
    np.testing.assert_allclose(
        full.mean, (full.probabilities * full.component_means).sum(1), atol=1e-11
    )
    path = tmp_path / "full.json"
    stream = full_filter()
    stream.save_model(path)
    assert json.loads(path.read_text())["format"] == "adaptive-regime-filter-v4"
    stream = AdaptiveRegimeFilter.load_model(path)
    pos = 0
    for stop in (1, 191, 192, 207, 384, 499, 576):
        part = slice(pos, stop)
        issued = stream.predict_distribution(x[pos : pos + 1])
        chunk = stream.predict_then_observe(x[part], y[part])
        np.testing.assert_allclose(issued.mean[0], chunk.mean[0], atol=1e-10)
        np.testing.assert_allclose(full.mean[part], chunk.mean, atol=1e-10)
        np.testing.assert_allclose(
            full.logpdf(y)[part], chunk.logpdf(y[part]), atol=1e-10
        )
        np.testing.assert_allclose(full.cdf(y)[part], chunk.cdf(y[part]), atol=1e-10)
        np.testing.assert_allclose(
            np.array(full.interval())[:, part], chunk.interval(), atol=1e-10
        )
        stream.save_model(path)
        assert json.loads(path.read_text())["format"] == "adaptive-regime-filter-v6"
        restored = AdaptiveRegimeFilter.load_model(path)
        assert restored.states == stream.states
        assert restored.state_updates == stream.state_updates
        stream = restored
        pos = stop
    assert stream.state_updates == original.state_updates
    np.testing.assert_allclose(
        stream.predict(x[:13]), original.predict(x[:13]), atol=1e-10
    )


def test_invalid_revision_counters_and_window(tmp_path):
    stream = full_filter()
    x, e = revision_data(192)
    stream.observe(x, 3.7 * np.sin(2.1 * x[:, 0]) + 0.55 * e)
    stream.observe(x[:16], e[:16])
    path = tmp_path / "full.json"
    stream.save_model(path)
    raw = path.read_text()
    for invalid in (-1, 100, True, 1.2, None):
        obj = json.loads(raw)
        obj["tracker"]["updates"]["replace"] = invalid
        path.write_text(json.dumps(obj))
        with pytest.raises(ValueError, match="online"):
            AdaptiveRegimeFilter.load_model(path)
    obj = json.loads(raw)
    obj["tracker"]["rows"] = None
    path.write_text(json.dumps(obj))
    with pytest.raises(ValueError, match="window"):
        AdaptiveRegimeFilter.load_model(path)
