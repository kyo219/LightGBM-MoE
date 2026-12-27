"""Local refinement preserves unrelated experts and their gate probabilities."""

from dataclasses import replace

import numpy as np
from lightgbm_moe import growing
from lightgbm_moe._growing_chain import Gate, Model
from lightgbm_moe._growing_train import _Branch, _local_partition
from lightgbm_moe._growing_variance import VarianceTree


def test_local_split_factors_only_one_probability_column():
    x = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)])
    gate = Gate(((0, 0.0),), np.array([[0.6, 0.3, 0.1], [0.1, 0.7, 0.2]]), 0.0)
    var = VarianceTree(((0, 0, 0.0),), np.array([1.0, 2.0]))
    original = Model(
        (None,) * 3, np.ones(3), gate, np.arange(12.0).reshape(4, 3), (var, var, None)
    )
    conditional = Gate(
        ((1, 0.0), (2, 0.0)),
        np.array([[0.1, 0.9], [0.3, 0.7], [0.6, 0.4], [0.8, 0.2]]),
        0.0,
    )
    children = Model((None, None), np.array([0.2, 0.6]), conditional, np.ones((4, 2)))
    combined = _Branch(1, children, gate).attach(original)
    p = gate.probabilities(x)
    q = combined.gate.probabilities(x)
    np.testing.assert_allclose(q.sum(1), 1)
    selected = x[:, 0] > 0
    np.testing.assert_allclose(
        q[selected, 3:], p[selected, 1, None] * conditional.probabilities(x[selected])
    )
    np.testing.assert_array_equal(q[~selected, :3], p[~selected])
    assert (q[~selected, 3:] < 1e-100).all()
    assert (q > 0).all()
    assert (q[selected, 1] < 1e-100).all()
    for before, after in [
        (p, q),
        (original.means(x), combined.means(x)),
        (original.sigma(x), combined.sigma(x)),
    ]:
        np.testing.assert_array_equal(before[:, [0, 2]], after[:, [0, 2]])
    np.testing.assert_allclose(
        combined.sigma(x)[:, 3:], np.tile(children.scales, (len(x), 1))
    )


def test_local_search_preserves_adjacent_law_and_roundtrips(tmp_path, monkeypatch):
    monkeypatch.setattr("lightgbm_moe._growing_train._independent", lambda *_, **__: False)
    rng = np.random.default_rng(301)
    x = rng.normal(size=(6400, 6))
    right = x[:, 0] > 0
    hidden = x[:, 2] * x[:, 3] > 0
    y = (
        np.where(right, 4 * x[:, 1], -4 * x[:, 1])
        + x[:, 5]
        + np.where(right, np.where(hidden, 2.0, -2.0) * x[:, 4], 0.0)
    )
    y += np.where(right, np.where(hidden, 0.4, 0.9), 0.45) * rng.normal(size=len(x))
    model = growing.fit(
        x[:3200],
        y[:3200],
        validation=(x[3200:4000], y[3200:4000]),
        calibration=(x[4000:4800], y[4000:4800]),
    )
    assert any(e["action"] == "local" and e["accepted"] for e in model.history)
    assert model.n_experts == 5
    t = x[4800:]
    r = model.predict(t) - y[4800:]
    for subset in (right[4800:], ~right[4800:]):
        assert np.mean(r[subset] ** 2) < 1.0
    path = tmp_path / "local.json"
    model.save_model(path)
    loaded = growing.GrowingMoE.load_model(path)
    for method in ("predict", "predict_proba", "predict_scales", "predict_experts"):
        np.testing.assert_allclose(
            getattr(model, method)(t),
            getattr(loaded, method)(t[::-1])[::-1],
            atol=1e-10,
        )


def test_local_search_skips_temporal_and_full_gates():
    x = np.ones((200, 3))
    y = np.ones(len(x))
    gate = Gate(((0, 0.0),), np.full((2, 2), 0.5), 0.3)
    model = Model((None,) * 2, np.ones(2), gate, np.ones((4, 2)))
    for candidate in (
        gate,
        Gate(((0, 0.0), (1, 0.0), (2, 0.0)), np.full((8, 2), 0.5), 0.0),
    ):
        history = []
        assert (
            _local_partition(replace(model, gate=candidate), x, y, (x, y), history)
            is None
        )
        assert not history


def test_local_seed_distinguishes_a_single_slope_change_from_two_boundaries():
    from lightgbm_moe._growing_train import _local_seed

    rng = np.random.default_rng(901)
    x = rng.normal(size=(2400, 4))
    weights = rng.uniform(0.6, 1.0, (len(x), 1))
    for sign, expected in [(x[:, 0], [0]), (x[:, 0] * x[:, 2], [0, 2])]:
        y = np.sign(sign) * x[:, 1] * 3 + 0.1 * rng.normal(size=len(x))
        cuts, membership = _local_seed(x, y, weights)
        assert [j for j, _ in cuts] == expected
        np.testing.assert_allclose(membership.sum(1), weights[:, 0])
