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
