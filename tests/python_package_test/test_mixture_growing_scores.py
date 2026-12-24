"""Keep the matched EM control and the full comparison reproducible without a network."""

import sys
from pathlib import Path

import numpy as np
import pytest

pd = pytest.importorskip("pandas")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "examples"))
import benchmark_growing as replay
import benchmark_membership as control

RESULTS = ROOT / "bench_results" / "growing"


def test_published_metrics_use_every_reference_split(tmp_path):
    ref = pd.read_csv(replay.REFERENCE)
    data = pd.read_csv(RESULTS / "folds.csv")
    replay.report(data, ref, tmp_path)
    for table in ("tasks.csv", "summary.csv"):
        pd.testing.assert_frame_equal(
            pd.read_csv(RESULTS / table), pd.read_csv(tmp_path / table), rtol=1e-10
        )
    with pytest.raises(ValueError, match="fingerprint"):
        replay.report(data.assign(dataset_sha256="invalid"), ref, tmp_path)
    with pytest.raises(ValueError, match="sequential"):
        replay.report(data.assign(sequential_rmse=np.nan), ref, tmp_path)


def test_control_groups_start_at_the_same_memberships():
    raw = pd.read_csv(RESULTS / "membership.csv")
    stats = control.summarize(raw)
    pd.testing.assert_frame_equal(
        stats, pd.read_csv(RESULTS / "cadence.csv"), rtol=1e-10
    )
    assert raw.groupby(["task", "seed", "corrupt"]).initial.nunique().eq(1).all()
    fixed = raw[raw.stride == 0]
    assert fixed.initial.equals(fixed.final)
    assert fixed.movement.eq(0).all()
    with pytest.raises(ValueError, match="Incomplete"):
        control.summarize(raw.iloc[:-1])


def test_history_root_and_first_version_are_compared_on_identical_rows(tmp_path):
    ref = pd.read_csv(replay.REFERENCE)
    data = pd.read_csv(RESULTS / "folds.csv")
    ordered = data.task.isin(replay.tasks.ORDERED)
    data["memory"] = False
    for name in ("rmse", "mae"):
        data["causal_root_" + name] = data["sequential_" + name].where(ordered)
    replay.report(data, ref, tmp_path)
    report = pd.read_csv(tmp_path / "tasks.csv")
    np.testing.assert_allclose(report.vs_v1, 1)
    np.testing.assert_allclose(report.loc[report["mode"] == "sequential", "vs_root"], 1)
    with pytest.raises(ValueError, match="causal root"):
        replay.report(data.assign(causal_root_rmse=np.nan), ref, tmp_path)


def test_recovery_cases_share_prefix_and_use_new_replication_seeds():
    import benchmark_recovery as b

    assert not set(b.SEEDS).intersection(b.REPLICATION)
    for seed in (*b.SEEDS, *b.REPLICATION):
        x, y, cases, change = b.sample(seed)
        assert len(y) == b.FIT and len(x) == b.FIT + 2048
        assert 128 <= change < 768
        for values in cases.values():
            np.testing.assert_array_equal(values[:change], cases["stable"][:change])
        np.testing.assert_array_equal(
            cases["linear"][: change + 512], cases["return"][: change + 512]
        )
        np.testing.assert_array_equal(
            cases["stable"][change + 512 :], cases["return"][change + 512 :]
        )


def test_regime_comparison_uses_complete_paired_test_sets():
    import benchmark_latent_regimes as latent
    import report_growing_regimes as report

    folder = RESULTS.parent / "growing_v3"
    old = pd.read_csv(folder / "v2" / "latent.csv")
    new = pd.read_csv(folder / "latent.csv")
    cases = (*latent.CASES, "turnover")
    table = pd.DataFrame(report.paired(old, new, cases, latent.FRESH))
    saved = pd.read_csv(folder / "comparison.csv")
    pd.testing.assert_frame_equal(table, saved[saved.suite == "latent"][table.columns])
    for broken in (
        new.iloc[1:],
        pd.concat([new, new.iloc[:1]]),
        new.assign(balanced=np.nan),
    ):
        with pytest.raises(ValueError):
            list(report.paired(old, broken, cases, latent.FRESH))
    cadence = control.summarize(pd.read_csv(folder / "membership.csv"))
    pd.testing.assert_frame_equal(cadence, pd.read_csv(folder / "cadence.csv"))
