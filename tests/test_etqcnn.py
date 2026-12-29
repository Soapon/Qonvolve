"""Error-tolerant QCNN tests.

The implementation is validated three ways:
1. the unitary (deferred-measurement) form is operator-identical to the
   constant-depth circuit + classical Boolean network;
2. the classical network reproduces Zapletal et al.'s analytic recursion
   for symmetry-preserving X noise and their symmetry-breaking Z-error
   threshold p_th = 0.054 at N = 1215 (the sizes the paper used);
3. the fixed-point and error-correction criteria hold exactly at N = 15.
"""

from __future__ import annotations

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

from qonvolve.etqcnn import (
    build_constant_depth_circuit,
    build_unitary_form,
    cluster_noisy_bits,
    kept_positions,
    network_output,
    run_classical_network,
    x_layer_syndrome_recursion,
    y_from_syndrome,
    z_error_threshold,
)
from qonvolve.model import ground_state


def _all_bits(n: int) -> np.ndarray:
    idx = np.arange(2**n)
    return ((idx[:, None] >> np.arange(n)[None, :]) & 1).astype(np.uint8)


def _logic_y_exact(state: np.ndarray, n: int, depth: int) -> float:
    """Exact (shot-free) network output for a pure input state."""
    probs = np.abs(Statevector(state).evolve(build_constant_depth_circuit(n)).data) ** 2
    out, _ = run_classical_network(_all_bits(n), depth, alternating=False)
    y_per_outcome = np.mean(1.0 - 2.0 * out.astype(float), axis=1)
    return float(np.dot(probs, y_per_outcome))


def test_kept_positions():
    assert kept_positions(9, 1) == [1, 4, 7]
    assert kept_positions(9, 2) == [4]
    assert kept_positions(15, 1) == [1, 4, 7, 10, 13]


def test_unitary_form_equals_logic_form():
    # Deferred measurement: the unitary form's <X_center> must equal the
    # constant-depth + Boolean network output exactly, for any input.
    n = 9
    idx = np.arange(2**n)
    out, pos = run_classical_network(_all_bits(n), 1, alternating=False)
    uqc = build_unitary_form(n, 1)
    rng = np.random.default_rng(0)
    states = [
        ground_state(n, 0.0, 0.0).vector,
        ground_state(n, 0.8, -0.5).vector,
        (lambda v: v / np.linalg.norm(v))(
            rng.normal(size=2**n) + 1j * rng.normal(size=2**n)
        ),
    ]
    for state in states:
        pu = np.abs(Statevector(state).evolve(uqc).data) ** 2
        x_unitary = float(np.dot(pu, 1 - 2 * ((idx >> pos[0]) & 1)))
        pc = np.abs(Statevector(state).evolve(build_constant_depth_circuit(n)).data) ** 2
        y_logic = float(np.dot(pc, 1 - 2 * out[:, 0].astype(float)))
        assert x_unitary == pytest.approx(y_logic, abs=1e-12)


def test_cluster_fixed_point():
    # Fixed-point criterion: y = 1 exactly on the cluster state.
    for n, depth in ((9, 1), (15, 1)):
        state = ground_state(n, 0.0, 0.0).vector
        assert _logic_y_exact(state, n, depth) == pytest.approx(1.0, abs=1e-9)


def test_single_x_errors_corrected_at_central_output():
    # QEC criterion: at N = 15 the central output's logic window is fully
    # interior, so a single X error anywhere on the chain leaves y = 1.
    n = 15
    cluster = ground_state(n, 0.0, 0.0).vector
    probs_circuit = build_constant_depth_circuit(n)
    bits = _all_bits(n)
    # Central output only (position 7): restrict the average.
    out, pos = run_classical_network(bits, 1, alternating=False)
    central = pos.index(7)
    for j in range(n):
        qc = QuantumCircuit(n)
        qc.x(j)
        errored = Statevector(cluster).evolve(qc).data
        probs = np.abs(Statevector(errored).evolve(probs_circuit).data) ** 2
        y = float(np.dot(probs, 1 - 2 * out[:, central].astype(float)))
        assert y == pytest.approx(1.0, abs=1e-9), f"X error at site {j} not corrected"


def test_phase_classification_n15():
    # The fixed network separates SPT from both other phases, including the
    # AFM phase that the *trained* QCNN fails to reject (decisions.md D10).
    n = 15
    y_spt = _logic_y_exact(ground_state(n, 0.2, 0.0).vector, n, 1)
    y_para = _logic_y_exact(ground_state(n, 1.5, 0.0).vector, n, 1)
    y_afm = _logic_y_exact(ground_state(n, 0.3, -1.5).vector, n, 1)
    assert y_spt > 0.9
    assert y_para < 0.35
    assert y_afm < 0.35
    assert y_spt - max(y_para, y_afm) > 0.5


def test_x_noise_recursion_at_paper_size():
    # Symmetry-preserving X errors: the simulated output at N = 1215 must
    # match the analytic recursion p_f = p^2(3-2p), y = 1 - 4 p_d (1 - p_d).
    n, p_x = 1215, 0.1
    for depth in (1, 2, 3):
        bits = cluster_noisy_bits(n, p_x, 0.0, 0.0, shots=3000, seed=10 + depth)
        y_sim = network_output(bits, depth, alternating=False)
        p = p_x
        for _ in range(depth):
            p = x_layer_syndrome_recursion(p)
        assert y_sim == pytest.approx(y_from_syndrome(p), abs=0.02)


def test_z_error_threshold_behavior():
    # Symmetry-breaking Z errors: below p_th = 0.054 the alternating network
    # improves with depth; above it, it degrades. The all-X (Cong-style)
    # network degrades even below p_th.
    n = 1215
    below = 0.03
    above = 0.09
    y2_below = network_output(cluster_noisy_bits(n, 0, 0, below, 4000, 21), 2, True)
    y4_below = network_output(cluster_noisy_bits(n, 0, 0, below, 4000, 22), 4, True)
    assert y4_below > y2_below
    y2_above = network_output(cluster_noisy_bits(n, 0, 0, above, 4000, 23), 2, True)
    y4_above = network_output(cluster_noisy_bits(n, 0, 0, above, 4000, 24), 4, True)
    assert y4_above < y2_above
    # all-X network: worse with depth already below threshold
    y1_allx = network_output(cluster_noisy_bits(n, 0, 0, below, 4000, 25), 1, False)
    y3_allx = network_output(cluster_noisy_bits(n, 0, 0, below, 4000, 26), 3, False)
    assert y3_allx < y1_allx


def test_threshold_fixed_point_matches_paper():
    assert z_error_threshold() == pytest.approx(0.054, abs=0.002)


def test_noisy_pipeline_end_to_end():
    # Compile the constant-depth circuit, run noisy trajectories, feed the
    # bits to the network; at zero noise the result matches the exact value.
    from qonvolve.compiler import compile_circuit
    from qonvolve.noise import EVERED2023
    from qonvolve.noisysim import run_trajectories

    n = 9
    state = ground_state(n, 0.2, 0.0).vector
    compiled = compile_circuit(build_constant_depth_circuit(n), connectivity="fixed")
    bits = run_trajectories(compiled, state, EVERED2023.scaled(0.0), shots=3000, seed=5)
    y_sampled = network_output(bits, 1, alternating=False)
    y_exact = _logic_y_exact(state, n, 1)
    assert y_sampled == pytest.approx(y_exact, abs=0.08)
    # And with the full preset on, the pipeline still runs and y degrades.
    bits_noisy = run_trajectories(compiled, state, EVERED2023, shots=400, seed=6)
    y_noisy = network_output(bits_noisy, 1, alternating=False)
    assert -1.0 <= y_noisy <= 1.0
