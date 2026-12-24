"""Tree-only discovery, backfitting and automatic path selection."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from lightgbm_moe import _additive as residual
from lightgbm_moe._additive import _Additive, _fit_additive
from lightgbm_moe._tree_first import _choose

from ._moe_controls import _iterative_fit


def test_discover_six_slopes_from_trees_and_rebuild_the_shared_predictor(
    monkeypatch, tmp_path
):
    rng = np.random.default_rng(51000)
    x = rng.normal(size=(10000, 14))
    y = x[:, 13] + rng.normal(scale=0.5, size=len(x))
    for j in range(6):
        y += 4 * (x[:, j] > 0.9) * x[:, 6 + j]
    args = {
        "validation": (x[5000:6500], y[5000:6500]),
        "calibration": (x[6500:8000], y[6500:8000]),
    }
    baseline = _iterative_fit(x[:5000], y[:5000], **args)
    calls = []
    forest = residual._forest

    def capture(features, target, name, config):
        np.testing.assert_array_equal(features, x[:5000])
        calls.append(((name, config), target.copy()))
        return forest(features, target, name, config)

    monkeypatch.setattr(residual, "_forest", capture)
    model = _fit_additive(x[:5000], y[:5000], **args)
    assert model.selection["path"] == "tree_first"
    assert model.selection["joint_count"] == len(baseline.gates)
    assert model.selection["tree_first_count"] == 6
    assert not {"joint", "ridge"}.intersection(model.weights)
    assert not model.coefficients[0].any()
    assert [e["action"] for e in model.evolution] == ["sparse"] * 6 + [
        "backfit",
        "stop",
    ]
    assert model.evolution[-2]["refitted"] == list(range(6))
    for h, coef in zip(model.history, model.coefficients[1:], strict=True):
        axis, cut, right = h["rule"]
        assert right and abs(cut - 0.9) < 0.01
        assert h["slope"] == axis + 6
        assert np.flatnonzero(coef).tolist() == [axis + 6]
        assert coef[axis + 6] / model.scale[axis + 6] == pytest.approx(4, abs=0.1)
    assert {h["rule"][0] for h in model.history} == set(range(6))

    net = y[:5000] - model.contributions(x[:5000])[:, 1:].sum(axis=1)
    seen = [set(), set()]
    for key, target in calls:
        stage = int(not np.array_equal(target, y[:5000]))
        assert key not in seen[stage]
        seen[stage].add(key)
        if stage:
            np.testing.assert_allclose(target, net, atol=1e-12)
    for keys in seen:
        assert set(residual._TREES.items()) <= keys
    test = x[8000:]
    assert np.linalg.norm(model.predict(test) - y[8000:]) < 0.8 * np.linalg.norm(
        baseline.predict(test) - y[8000:]
    )
    path = tmp_path / "trees.json"
    path.write_text(json.dumps(model._record(), allow_nan=False))
    loaded = _Additive._restore(json.loads(path.read_text()))
    assert loaded.selection == model.selection
    np.testing.assert_allclose(loaded.contributions(test), model.contributions(test))
    legacy = json.loads(path.read_text())
    del legacy["selection"]
    path.write_text(json.dumps(legacy))
    assert _Additive._restore(json.loads(path.read_text())).selection == {}


@pytest.mark.parametrize("case", ["validation", "calibration", "outlier", "small"])
def test_reject_unstable_improvement(case):
    labels = np.ones(200)
    prediction = np.ones(200)
    if case == "validation":
        prediction[:100] = -0.1
    elif case == "calibration":
        prediction[100:] = -0.1
    elif case == "outlier":
        labels[101:] = prediction[101:] = 0
    else:
        prediction[100:] = 0.001
    data = SimpleNamespace(labels=labels, valid=None, split=100)
    joint = SimpleNamespace(gates=[], predict=lambda _: np.zeros(200))
    candidate = SimpleNamespace(gates=[1], predict=lambda _: prediction)
    assert _choose(data, joint, candidate) is joint
    assert joint.selection["reason"] == "insufficient_gain"


def test_no_signal_and_small_selection_sets():
    rng = np.random.default_rng(888)
    x = rng.normal(size=(600, 4))
    y = rng.normal(size=len(x))
    for target, split, reason in (
        (np.ones_like(y), 500, "constant"),
        (y, 596, "insufficient_rows"),
        (y, 445, "insufficient_rows"),
        (y, 500, "no_local_slope"),
    ):
        model = _fit_additive(
            x[:400],
            target[:400],
            validation=(x[400:split], target[400:split]),
            calibration=(x[split:], target[split:]),
        )
        assert model.selection["reason"] == reason
        assert model.selection["path"] in ("joint", "fallback")
