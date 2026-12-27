"""Guard the training-only observer and paired comparisons."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("lightgbm")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "examples"))
import benchmark_early_split as experiment


def test_first_stable_cut_is_frozen(monkeypatch):
    x = np.arange(120)[:, None]
    watch = experiment.Watch(x, x[:, 0])
    columns = iter([0, 1, 1])
    monkeypatch.setattr(
        experiment, "detect", lambda x, r: (((next(columns), 60),), r > 60)
    )
    model = SimpleNamespace(predict=lambda x, **kwargs: np.zeros(len(x)))
    for n in range(1, 10):
        model.current_iteration = lambda n=n: n
        watch(SimpleNamespace(iteration=n - 1, model=model))
    assert watch.at == 4 and watch.checks == 3


def test_observer_preserves_root():
    rng = np.random.default_rng(120)
    x = rng.normal(size=(500, 3))
    y = x[:, 0] + rng.normal(size=len(x))
    args = (x[:400], y[:400], x[400:], y[400:])
    observed, watch = experiment.grow(*args)
    plain = experiment.tr._root(*args)
    assert watch.checks > 0
    np.testing.assert_array_equal(observed.means(x), plain.means(x))


def test_saved_pairs():
    folder = ROOT / "bench_results/early_split"
    keys = ["suite", "task", "fold"]
    runs = pd.concat(
        [
            pd.read_csv(folder / f"{s}.csv").assign(suite=s)
            for s in ("dev", "extra", "repeat", "synthetic")
        ]
    )

    def scores(method):
        frame = runs[runs.method == method].set_index(keys).sort_index()
        assert frame.index.is_unique
        return frame

    early = scores("early")
    assert (early["at"].dropna() < early.loc[early["at"].notna(), "root_trees"]).all()
    accepted = early.status == "accepted"
    cols = ["sse", "nll_sum"]
    np.testing.assert_allclose(
        early.loc[~accepted, cols], scores("root").loc[~accepted, cols]
    )
    control = pd.read_csv(folder / "controls.csv").set_index(keys).sort_index()
    pd.testing.assert_index_equal(control.index, early[accepted].index)
    np.testing.assert_allclose(
        control[["early_sse", "early_nll"]], early.loc[accepted, cols]
    )
    zero = pd.read_csv(folder / "zero.csv").set_index(keys).sort_index()
    pd.testing.assert_index_equal(zero.index, early.index)
    assert (zero.edit.ne("ineligible") == accepted).all()
    base = (
        pd.read_csv(folder.parent / "first_gate/late.csv")
        .set_index(["task", "fold"])
        .sort_index()
    )
    current = scores("current").loc[["dev", "extra"]].droplevel("suite").sort_index()
    pd.testing.assert_index_equal(base.index, current.index)
    np.testing.assert_allclose(base[["base_sse", "base_nll"]], current[cols])
