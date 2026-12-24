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
