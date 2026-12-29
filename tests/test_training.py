"""Training tests: fixed points, determinism, and the honest 1D behavior.

The full-protocol training run is marked slow; the fast tests use a reduced
restart/iteration budget that still converges at N = 9.
"""

from __future__ import annotations

import numpy as np
import pytest

from qonvolve.model import ground_state
from qonvolve.qcnn import build_qcnn
from qonvolve.training import qcnn_output, train_qcnn, training_set


@pytest.fixture(scope="module")
def trained():
    # Reduced budget (2 restarts, 200 iterations): every restart converges to
    # the same loss plateau at this size, verified in the slow test below.
    return train_qcnn(n_sites=9, n_restarts=2, seed=7, maxiter=200)


def test_training_is_deterministic():
    a = train_qcnn(n_sites=9, n_restarts=1, seed=11, maxiter=30)
    b = train_qcnn(n_sites=9, n_restarts=1, seed=11, maxiter=30)
    assert np.array_equal(a.params, b.params)


def test_fixed_point_states_classified_correctly(trained):
    # The cluster state (deep SPT) must read as SPT, the near-product
    # paramagnetic ground state as not-SPT. These are the fixed-point states
    # of the two phases on the training line.
    qcnn = build_qcnn(9)
    cluster = ground_state(9, h1=0.0, h2=0.0).vector
    para = ground_state(9, h1=4.0, h2=0.0).vector
    assert qcnn_output(qcnn, trained.params, cluster) > 0.85
    assert qcnn_output(qcnn, trained.params, para) < 0.15


def test_training_accuracy(trained):
    # 92.5% (37/40) on the training line: the three misses sit in the
    # finite-size crossover window h1 in [0.85, 1.0) where the N = 9 states
    # genuinely interpolate between the phases (see docs/decisions.md D10).
    assert trained.accuracy >= 0.9


def test_output_monotone_through_crossover(trained):
    # Along h2 = 0 the output must decrease monotonically through the
    # transition region — the crossover is smooth at N = 9, not noisy.
    qcnn = build_qcnn(9)
    states, _, h1s = training_set(9)
    mask = (h1s > 0.4) & (h1s < 1.6)
    outs = [qcnn_output(qcnn, trained.params, s) for s, m in zip(states, mask) if m]
    assert all(a > b for a, b in zip(outs, outs[1:]))


@pytest.mark.slow
def test_full_protocol_restarts_agree():
    # All five restarts of the full protocol land on the same loss plateau,
    # evidence that the reduced-budget fixture is adequate. Measured restart
    # losses (seed 7): 0.0344, 0.0406, 0.0365, 0.0359, 0.0365 — spread
    # 0.0062; the bound below is 2x that, guarding against a restart
    # genuinely stuck at a bad local minimum (which would show as a spread
    # comparable to the loss itself, ~0.03).
    result = train_qcnn(n_sites=9, n_restarts=5, seed=7, maxiter=300)
    assert result.accuracy >= 0.9
    assert max(result.restart_losses) - min(result.restart_losses) < 1.25e-2
