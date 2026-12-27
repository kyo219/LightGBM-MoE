"""Feature-only routing, including regimes invisible from either marginal."""

import numpy as np
from lightgbm_moe import growing
from lightgbm_moe._growing_scores import _paired_cut


def test_joint_score_detects_shifted_slope_and_rejects_degenerate_cells():
    rng = np.random.default_rng(686)
    x = rng.normal(size=(3000, 5))
    state = (x[:, 1] > 0.35) != (x[:, 4] > -0.25)
    r = np.where(state, -2, 2) * x[:, 2] + rng.normal(size=len(x)) * 0.1
    cuts, side = _paired_cut(x, r)
    assert [axis for axis, _ in cuts] == [1, 4]
    assert (side == state).mean() > 0.97
    assert _paired_cut(x, np.zeros(len(x))) is None
    assert _paired_cut(np.ones_like(x), r) is None
    assert _paired_cut(x[:120], r[:120]) is None


def test_paired_predictions_use_only_the_current_row(tmp_path):
    rng = np.random.default_rng(71)
    x = rng.normal(size=(6000, 5))
    state = x[:, 0] * x[:, 2] > 0
    y = (
        x[:, 3]
        + np.where(state, 2.5, -2.5) * x[:, 1]
        + rng.normal(size=len(x)) * np.where(state, 0.4, 1.0)
    )
    model = growing.fit(
        x[:3000],
        y[:3000],
        validation=(x[3000:3800], y[3000:3800]),
        calibration=(x[3800:4800], y[3800:4800]),
    )
    assert any(e.get("seed") == "paired" and e["accepted"] for e in model.history)
    t, group = x[4800:], state[4800:]
    prob = model.predict_proba(t)
    assert np.abs(prob[group].mean(0) - prob[~group].mean(0)).sum() / 2 > 0.9
    path = tmp_path / "paired.json"
    model.save_model(path)
    loaded = growing.GrowingMoE.load_model(path)
    order = rng.permutation(len(t))
    for method in ("predict", "predict_proba", "predict_experts", "predict_scales"):
        np.testing.assert_allclose(
            getattr(model, method)(t)[order],
            getattr(loaded, method)(t[order]),
            atol=1e-10,
        )


def test_late_partition_recovers_without_initial_pair(monkeypatch):
    from lightgbm_moe import _growing_train as train

    edits = train._edits

    def withhold(*args):
        return (edit for edit in edits(*args) if edit.seed != "paired")

    monkeypatch.setattr(train, "_edits", withhold)
    # The final relearning of independent rows has its own tests. This one follows the older search.
    monkeypatch.setattr(train, "_independent", lambda *_, **__: False)
    rng = np.random.default_rng(14308)
    x = rng.normal(size=(6000, 5))
    group = x[:, 0] * x[:, 2] < 0
    y = (
        x[:, 3]
        + np.where(group, -2.5, 2.5) * x[:, 1]
        + rng.normal(size=len(x)) * np.where(group, 1.0, 0.4)
    )
    model = growing.fit(
        x[:3000],
        y[:3000],
        validation=(x[3000:3800], y[3000:3800]),
        calibration=(x[3800:4800], y[3800:4800]),
    )
    assert not any(event.get("seed") == "paired" for event in model.history)
    edit = next(event for event in model.history if event["action"] == "rediscover")
    assert edit["accepted"] and edit["count"] == 2
    assert model.n_experts == 2
    p = model.predict_proba(x[4800:])
    side = group[4800:]
    assert abs(p[side].mean(0) - p[~side].mean(0)).sum() / 2 > 0.95
    assert np.mean((model.predict(x[4800:]) - y[4800:]) ** 2) < 0.85


def test_reopening_three_experts_requires_density_evidence():
    from lightgbm_moe._growing_chain import Gate, Model
    from lightgbm_moe._growing_train import _rediscover

    rng = np.random.default_rng(8963)
    x = rng.normal(size=(2000, 3))
    effect = np.where(x[:, 0] * x[:, 1] > 0, 1.0, -1.0) * x[:, 2]
    gate = Gate((), np.full((1, 3), 1 / 3), 0.0)
    trend = np.zeros((4, 3))
    trend[0] = [-4.0, 0.0, 4.0]
    # The existing modes include the unresolved unit-variance slope effect.
    model = Model((None,) * 3, np.full(3, np.hypot(1.0, 0.25)), gate, trend)
    history = []
    noise = 0.25 * rng.normal(size=len(x))
    y = effect + noise + rng.choice(trend[0], size=len(x))
    # The same three modes are visible on every row. A mean improvement
    # must not erase them if this worsens held-out log likelihood.
    assert (
        _rediscover(model, x[:1400], y[:1400], (x[1400:], y[1400:]), history) is model
    )
    assert history[-1]["reduction"] > 0 and not history[-1]["accepted"]
    y = 2.5 * effect + noise
    recovered = _rediscover(model, x[:1400], y[:1400], (x[1400:], y[1400:]), history)
    assert recovered.size == 2
    assert history[-1]["accepted"]
