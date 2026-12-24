"""The default regression API owns model fitting and the stream lifecycle."""

import inspect
import json

import lightgbm_moe as lgb
import numpy as np
import pytest


def test_one_automatic_regression_api():
    current = {"fit_moe", "MoERegressor", "MoEFilter", "PredictiveDistribution"}
    assert current <= set(lgb.__all__)
    assert {name for name in lgb.__all__ if name.startswith("fit_")} == {"fit_moe"}
    assert not {
        "fit_experts",
        "fit_regimes",
        "fit_adaptive_regimes",
        "AdaptiveRegimeRegressor",
        "AdaptiveRegimeFilter",
        "ExpertRegressor",
        "ExpertMonitor",
        "AdaptiveStream",
        "SwitchingRegressor",
        "SwitchingFilter",
    }.intersection(vars(lgb))
    parameters = inspect.signature(lgb.fit_moe).parameters
    assert list(parameters) == ["x", "y", "validation", "calibration"]
    for name in ("validation", "calibration"):
        assert parameters[name].kind is inspect.Parameter.KEYWORD_ONLY
        assert parameters[name].default is inspect.Parameter.empty


@pytest.mark.parametrize("option", ["local", "lookahead", "boundary_noise", "blend"])
def test_fit_rejects_manual_selection_options(option):
    with pytest.raises(TypeError, match=option):
        lgb.fit_moe(None, None, validation=None, calibration=None, **{option: True})


def test_small_model_and_separate_filters(tmp_path):
    rng = np.random.default_rng(15)
    x = rng.normal(size=(80, 3))
    y = x[:, 0] + 0.2 * rng.normal(size=len(x))
    model = lgb.fit_moe(
        x[:32],
        y[:32],
        validation=(x[32:40], y[32:40]),
        calibration=(x[40:44], y[40:44]),
    )
    assert type(model) is lgb.MoERegressor
    assert not any(
        hasattr(model, method)
        for method in ("monitor", "adaptive_stream", "fit_switching")
    )
    path = tmp_path / "model.json"
    model.save_model(path)
    restored = lgb.MoERegressor.load_model(path)
    np.testing.assert_allclose(restored.predict(x), model.predict(x))
    batch = restored.predict_distribution(x[44:])
    assert type(batch) is lgb.PredictiveDistribution
    np.testing.assert_allclose(batch.mean, model.predict(x[44:]))
    stream = restored.filter()
    assert type(stream) is lgb.MoEFilter
    expected = model.filter().predict_then_observe(x[44:], y[44:])
    stream.observe(x[44:59], y[44:59])
    stream.save_model(path)
    resumed = lgb.MoEFilter.load_model(path)
    actual = resumed.predict_then_observe(x[59:], y[59:])
    np.testing.assert_allclose(actual.mean, expected.mean[15:])
    np.testing.assert_allclose(actual.std, expected.std[15:])
    np.testing.assert_allclose(restored.filter().predict(x[44:45]), expected.mean[:1])


@pytest.mark.parametrize(
    "fmt", ["residual-experts-v3", "switching-regimes-v2", "adaptive-expert-stream-v1"]
)
def test_standalone_baselines_cannot_be_misread_as_moe(tmp_path, fmt):
    path = tmp_path / "legacy.json"
    path.write_text(json.dumps({"format": fmt}))
    for cls in (lgb.MoERegressor, lgb.MoEFilter):
        with pytest.raises(ValueError, match="format"):
            cls.load_model(path)
