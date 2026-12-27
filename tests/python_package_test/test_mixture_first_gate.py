"""Check the matched routing experiment independently of the UCI archives."""

import sys
from pathlib import Path

import numpy as np
import pytest
from lightgbm_moe._growing_chain import Gate, Model

pd = pytest.importorskip("pandas")
pytest.importorskip("lightgbm")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "examples"))
import benchmark_first_gate as first
import benchmark_gate_replay as replay


def test_fixed_experts_recover_a_known_feature_prior():
    rng = np.random.default_rng(2781)
    x = rng.normal(size=(1000, 3))
    y = np.where(x[:, 1] > 0, 3.0, -3.0) + rng.normal(size=len(x)) * 0.3
    trend = np.zeros((4, 2))
    trend[0] = [-3.0, 3.0]
    model = Model(
        (None, None), np.full(2, 0.3), Gate((), np.array([[0.5, 0.5]]), 0.0), trend
    )
    routed = first.route(model, x[:700], y[:700])
    assert routed.gate.cuts[0][0] == 1
    assert routed.trend is model.trend and routed.scales is model.scales
    assert routed.trees is model.trees
    assert not model.gate.cuts
    t = x[700:]
    p = routed.gate.probabilities(t)
    assert np.mean((p[:, 1] > 0.5) == (t[:, 1] > 0)) > 0.98
    np.testing.assert_allclose(p.sum(1), 1.0)
    assert first.cut(np.ones((200, 1)), p[:200]) is None
    assert first.cut(x[:70], p[:70]) is None


def test_regroup_never_splits_an_existing_group(monkeypatch):
    import types

    groups = np.repeat(np.arange(25), 3)
    task = types.SimpleNamespace(x=np.ones((75, 1)), y=np.zeros(75), splits=[])
    for i in range(5):
        ix = np.flatnonzero(groups % 5 == i)
        task.splits.append(types.SimpleNamespace(test=ix, blocks=groups[ix]))
    monkeypatch.setattr(replay.tasks, "_load", lambda name: task)
    tests = []
    for fold in range(5):
        _, _, parts = replay.regroup("fixture", fold)
        tests.extend(parts[-1])
        np.testing.assert_array_equal(np.sort(np.concatenate(parts)), np.arange(75))
        assert sum(len(np.unique(groups[ix])) for ix in parts) == 25
    np.testing.assert_array_equal(np.sort(tests), np.arange(75))


def test_late_route_only_changes_accepted_folds():
    folder = ROOT / "bench_results" / "first_gate"
    for file in ("late.csv", "repeat.csv"):
        d = pd.read_csv(folder / file)
        assert len(d) == 70 and not d.duplicated(["task", "fold"]).any()
        accepted = d.status == "accepted"
        assert (accepted == ((d.valid > 0) & (d.confirm > 0))).all()
        for key in ("sse", "nll"):
            np.testing.assert_array_equal(
                d.loc[~accepted, "base_" + key], d.loc[~accepted, "late_" + key]
            )


def test_validation_row_does_not_supply_its_own_gate_weight():
    from probe_prior_transfer import proportions

    prior = np.array([0.4, 0.6])
    index = np.array([0, 1, 0, 1])
    gamma = np.array([[0.9, 0.1], [0.8, 0.2], [0.2, 0.8], [0.7, 0.3]])
    table, held = proportions(prior, index, gamma)
    gamma[0] = [0.0, 1.0]
    updated, other = proportions(prior, index, gamma)
    np.testing.assert_allclose(held[0], other[0])
    np.testing.assert_allclose(table[1], updated[1])
    assert not np.allclose(table[0], updated[0])
    np.testing.assert_allclose(held.sum(1), 1.0)


def test_anchoring_preserves_marginal_and_relative_odds():
    from probe_prior_transfer import anchored

    table = np.array([[0.8, 0.2], [0.3, 0.7]])
    frequencies = np.array([0.7, 0.3])
    prior = np.array([0.1, 0.9])
    adjusted = anchored(table, frequencies, prior)
    np.testing.assert_allclose(frequencies @ adjusted, prior)
    np.testing.assert_allclose(adjusted.sum(1), 1.0)

    def contrast(p):
        return np.diff(np.log(p[:, 0] / p[:, 1]))

    np.testing.assert_allclose(contrast(adjusted), contrast(table))


def test_transfer_pairs_share_the_original_test_rows_and_acceptance_rule():
    folder = ROOT / "bench_results" / "first_gate"
    transfer = pd.read_csv(folder / "transfer.csv")
    for suite, rows in transfer.groupby("suite"):
        reference = pd.read_csv(folder / (suite + ".csv"))
        matched = rows.merge(reference, on=["task", "fold"], validate="one_to_one")
        assert len(matched) == reference.axis.notna().sum() == len(rows)
        for col in ("n", "base_sse", "base_nll"):
            np.testing.assert_allclose(matched[col + "_x"], matched[col + "_y"])
    fresh = pd.read_csv(folder / "fresh.csv")
    assert len(fresh) == 70 and not fresh.duplicated(["task", "fold"]).any()
    for frame in (transfer, fresh):
        assert (frame.accepted == ((frame.valid > 0) & (frame.confirm > 0))).all()
        assert (
            frame.loc[frame.accepted, ["centered_sse", "centered_nll"]]
            .notna()
            .all()
            .all()
        )
