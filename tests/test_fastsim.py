"""The NumPy engine must agree with Qiskit exactly — states and gradients.

These tests are what lets the training results be trusted: the engine used
for training is compared against the engine used for (noisy) evaluation on
the same circuits, as required by the project brief. The chain of custody is
blocks -> elementary gates -> Qiskit, each link tested.
"""

from __future__ import annotations

import numpy as np
import pytest
from qiskit.quantum_info import Pauli, Statevector

from qonvolve.fastsim import (
    batched_block_gradient,
    expectation_z,
    run,
    run_blocks,
)
from qonvolve.qcnn import build_qcnn, to_qiskit
from qonvolve.training import qcnn_output


def _random_state(n: int, rng: np.random.Generator) -> np.ndarray:
    vec = rng.normal(size=2**n) + 1j * rng.normal(size=2**n)
    return vec / np.linalg.norm(vec)


def test_blocks_match_elementary_gates():
    # The composed-block fast path and the elementary-gate expansion must be
    # the same unitary.
    rng = np.random.default_rng(3)
    qcnn = build_qcnn(9)
    params = rng.uniform(0, 2 * np.pi, qcnn.n_params)
    psi0 = _random_state(9, rng)

    via_blocks = run_blocks(list(qcnn.blocks), params, psi0[:, None], 9)[:, 0]
    via_gates = run(qcnn.gates, params, psi0, 9)
    assert np.max(np.abs(via_blocks - via_gates)) < 1e-10


def test_statevector_matches_qiskit_on_qcnn():
    # Same circuit, same parameters: the NumPy engine and Qiskit must produce
    # the same state (both conventions phase-free, so exactly).
    rng = np.random.default_rng(0)
    qcnn = build_qcnn(9)
    params = rng.uniform(0, 2 * np.pi, qcnn.n_params)
    psi0 = _random_state(9, rng)

    ours = run_blocks(list(qcnn.blocks), params, psi0[:, None], 9)[:, 0]
    theirs = Statevector(psi0).evolve(to_qiskit(qcnn, params)).data
    assert np.max(np.abs(ours - theirs)) < 1e-10


def test_expectation_matches_qiskit():
    rng = np.random.default_rng(1)
    qcnn = build_qcnn(9)
    params = rng.uniform(0, 2 * np.pi, qcnn.n_params)
    psi0 = _random_state(9, rng)

    f = qcnn_output(qcnn, params, psi0)
    sv = Statevector(psi0).evolve(to_qiskit(qcnn, params))
    z = sv.expectation_value(Pauli("Z"), [qcnn.readout_qubit]).real
    assert f == pytest.approx(0.5 * (1 - z), abs=1e-10)


def test_block_gradient_matches_finite_differences():
    # Analytic block-adjoint gradients against central finite differences of
    # the weighted sum, including shared-parameter accumulation and batching.
    rng = np.random.default_rng(2)
    n = 3
    qcnn = build_qcnn(n)
    params = rng.uniform(0, 2 * np.pi, qcnn.n_params)
    batch = np.column_stack([_random_state(n, rng) for _ in range(4)])
    weights = rng.normal(size=4)
    blocks = list(qcnn.blocks)

    _, grad = batched_block_gradient(
        blocks, params, batch, lambda z: weights, qcnn.readout_qubit, n
    )

    def objective(p: np.ndarray) -> float:
        psi = run_blocks(blocks, p, batch, n)
        zs = [expectation_z(psi[:, a], qcnn.readout_qubit, n) for a in range(4)]
        return float(np.dot(weights, zs))

    eps = 1e-6
    for idx in rng.choice(qcnn.n_params, size=12, replace=False):
        plus, minus = params.copy(), params.copy()
        plus[idx] += eps
        minus[idx] -= eps
        fd = (objective(plus) - objective(minus)) / (2 * eps)
        assert grad[idx] == pytest.approx(fd, abs=1e-6)


def test_qcnn_rejects_bad_sizes():
    with pytest.raises(ValueError):
        build_qcnn(8)
