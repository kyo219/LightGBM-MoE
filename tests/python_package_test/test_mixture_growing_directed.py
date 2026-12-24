"""Directed gate sufficient statistics, causal propagation and validation."""

from itertools import product

import numpy as np
import pytest
from lightgbm_moe import growing
from lightgbm_moe._growing_chain import Gate, Model, maximize


def test_smoothing_matches_enumeration():
    p = np.array([[0.04, 0.93, 0.03], [0.01, 0.18, 0.81], [0.82, 0.01, 0.17]])
    q = np.array([[0.25, 0.3, 0.45]])
    gate = Gate((), q, 0.0, p)
    likelihood = np.array(
        [[0.1, 0.8, 0.3], [0.7, 0.2, 0.1], [0.6, 0.4, 0.8], [0.3, 0.2, 0.9]]
    )
    table = np.tile(q, (len(likelihood), 1))
    gamma, flow = gate.infer(table, np.log(likelihood), smooth=True)
    prior, filtered, lp = gate.infer(table, np.log(likelihood))
    counts = np.zeros_like(p)
    mass = np.zeros_like(table)
    total = 0.0
    for path in product(range(len(p)), repeat=len(table)):
        prob = q[0, path[0]] * likelihood[0, path[0]]
        for t in range(1, len(path)):
            prob *= p[path[t - 1], path[t]] * likelihood[t, path[t]]
        total += prob
        for t, state in enumerate(path):
            mass[t, state] += prob
            if t:
                counts[path[t - 1], state] += prob
    np.testing.assert_allclose(gamma, mass / total, atol=1e-13)
    np.testing.assert_allclose(flow.counts, counts / total, atol=1e-13)
    np.testing.assert_allclose(lp.sum(), np.log(total))
    np.testing.assert_allclose(prior[1:], filtered[:-1] @ p)
    np.testing.assert_allclose(gate.predict(table[1:], filtered[0])[0], prior[1])
    np.testing.assert_allclose(
        gate.predict(table)[-1], q[0] @ np.linalg.matrix_power(p, len(table) - 1)
    )


def test_reversal_discovered_from_iid_and_saved(tmp_path):
    table = np.tile([0.5, 0.5], (256, 1))
    gate = Gate((), table[:1], 0.0)
    likelihood = np.tile([[0.02, 0.98], [0.98, 0.02]], (128, 1))
    gamma, flow = gate.infer(table, np.log(likelihood), smooth=True)
    updated = maximize((), np.zeros(len(table), int), gamma, flow)
    assert updated.matrix[0, 1] > 0.9 and updated.matrix[1, 0] > 0.9
    model = growing.GrowingMoE(Model((None, None), np.ones(2), updated, np.eye(2)), [])
    x = np.arange(14.0)[:, None]
    y = np.arange(14.0) % 2
    full = model.filter().predict_then_observe(x, y)
    stream = model.filter()
    stream.observe(x[:5], y[:5])
    path = tmp_path / "stream.json"
    stream.save_model(path)
    restored = growing.GrowingFilter.load_model(path)
    pred = restored.predict_then_observe(x[5:], y[5:])
    np.testing.assert_allclose(pred.mean, full.mean[5:])
    np.testing.assert_allclose(pred.logpdf(y[5:]), full.logpdf(y)[5:])
    for bad in (np.ones((3, 3)), np.eye(2), np.full((2, 2), np.nan), np.ones(2)):
        with pytest.raises(ValueError):
            growing.GrowingMoE._restore(dict(model._record(), matrix=bad))


def test_no_transition_from_constant_evidence():
    table = np.tile([0.35, 0.65], (200, 1))
    gate = Gate((), table[:1], 0.0)
    gamma, flow = gate.infer(table, np.zeros_like(table), smooth=True)
    updated = maximize((), np.zeros(len(table), int), gamma, flow)
    assert updated.matrix is None and updated.stay == 0
