"""Tests for the cluster-Ising model, ground states, and string order.

Each test states the physics claim it protects.
"""

from __future__ import annotations

import numpy as np
import pytest

from qonvolve.model import (
    GroundStateSpec,
    _pauli_label,
    cluster_ising_hamiltonian,
    cluster_stabilizer_expectations,
    compute_ground_state,
    ground_state,
    string_order_expectation,
    string_order_operator,
    sublattice_symmetries,
)


def test_pauli_label_endianness():
    # Site i must be Qiskit qubit i (little-endian labels).
    assert _pauli_label(4, {0: "Z", 2: "X"}) == "IXIZ"


def test_symmetries_commute_with_hamiltonian():
    # X_even and X_odd generate the protecting Z2 x Z2 symmetry; they must
    # commute with H for any couplings under open boundaries.
    for n in (5, 6):
        ham = cluster_ising_hamiltonian(n, j=1.0, h1=0.7, h2=-0.4)
        for sym in sublattice_symmetries(n):
            comm = (ham @ sym - sym @ ham).simplify()
            assert np.allclose(comm.coeffs, 0.0, atol=1e-12)


def test_cluster_point_energy_and_stabilizers():
    # At h1 = h2 = 0 the ground state is a cluster state: energy -J(N-2) and
    # every bulk stabilizer <Z X Z> = +1.
    n = 8
    state = compute_ground_state(GroundStateSpec(n_sites=n, j=1.0, h1=0.0, h2=0.0))
    assert state.energy == pytest.approx(-(n - 2), abs=1e-9)
    stabs = cluster_stabilizer_expectations(state)
    assert np.allclose(stabs, 1.0, atol=1e-9)
    # The tie-break selects the (+1, +1) sector of (X_even, X_odd).
    assert state.sector[0] == pytest.approx(1.0, abs=1e-8)
    assert state.sector[1] == pytest.approx(1.0, abs=1e-8)


def test_string_order_is_stabilizer_product_at_cluster_point():
    # <S_ab> = +1 exactly at the cluster point.
    n = 9
    state = compute_ground_state(GroundStateSpec(n_sites=n, j=1.0, h1=0.0, h2=0.0))
    assert string_order_expectation(state) == pytest.approx(1.0, abs=1e-9)


def test_string_order_falls_in_paramagnet():
    # Deep in the paramagnet (h1 >> J) the ground state approaches |+...+>
    # and the string order parameter drops toward zero (<S> = 0 exactly for
    # |+...+> because of the endpoint Z operators).
    n = 9
    spt = compute_ground_state(GroundStateSpec(n_sites=n, j=1.0, h1=0.2, h2=0.0))
    para = compute_ground_state(GroundStateSpec(n_sites=n, j=1.0, h1=4.0, h2=0.0))
    assert string_order_expectation(spt) > 0.8
    assert abs(string_order_expectation(para)) < 0.05


def test_string_order_operator_shape():
    # S_ab for N=9, a=1, b=7: Z1 X2 X4 X6 Z7 — matches Herrmann et al.'s N=7
    # string shifted into the bulk.
    op = string_order_operator(9, 1, 7)
    assert op.paulis.to_labels() == ["IZXIXIXZI"]
    with pytest.raises(ValueError):
        string_order_operator(9, 1, 6)  # b - a odd


def test_determinism_and_cache(tmp_path):
    # Same spec -> bit-identical vector, from scratch and through the cache.
    kwargs = dict(n_sites=6, h1=0.9, h2=-0.3)
    a = ground_state(**kwargs, cache_dir=tmp_path)
    b = ground_state(**kwargs, cache_dir=tmp_path)  # cache hit
    c = ground_state(**kwargs, cache_dir=None)  # recomputed
    assert np.array_equal(a.vector, b.vector)
    assert np.array_equal(a.vector, c.vector)


def test_tiebreak_does_not_disturb_nondegenerate_states():
    # In the paramagnet the ground state is unique; computing with a 10x
    # larger tie-break field must give the same state to high precision.
    spec_small = GroundStateSpec(n_sites=6, j=1.0, h1=3.0, h2=0.0)
    spec_large = GroundStateSpec(n_sites=6, j=1.0, h1=3.0, h2=0.0, tiebreak_lambda=1e-2)
    a = compute_ground_state(spec_small)
    b = compute_ground_state(spec_large)
    assert abs(np.vdot(a.vector, b.vector)) == pytest.approx(1.0, abs=1e-8)


def _curvature_peak_h1(n: int) -> float:
    """Location of the peak of -d2E/dh1^2 along h2 = 0.

    The energy curvature is singular at the quantum phase transition in the
    thermodynamic limit; its finite-size peak location is the standard
    estimator used by both Cong et al. and Zapletal et al. (they use the
    h2 curvature on their cuts).
    """
    h1s = np.arange(0.4, 1.4001, 0.025)
    energies = np.array(
        [
            compute_ground_state(GroundStateSpec(n_sites=n, j=1.0, h1=h, h2=0.0)).energy
            for h in h1s
        ]
    )
    curvature = -(energies[2:] - 2 * energies[1:-1] + energies[:-2])
    return float(h1s[1:-1][np.argmax(curvature)])


@pytest.mark.slow
def test_transition_moves_toward_h1_equals_j_with_n():
    # The exact critical point on the h2 = 0 line is h1 = J. At finite N with
    # open boundaries the energy-curvature peak sits below it and must drift
    # monotonically toward h1 = J as N grows (measured: 0.525, 0.55, 0.625,
    # 0.675 for N = 8, 10, 12, 14).
    peaks = [_curvature_peak_h1(n) for n in (8, 11, 14)]
    assert peaks[0] < peaks[1] < peaks[2] < 1.0


def test_afm_ground_state_deterministic():
    # Deep in the AFM phase the two X-Neel states are quasi-degenerate; the
    # selection rule must still give a reproducible symmetry eigenstate.
    spec = GroundStateSpec(n_sites=7, j=1.0, h1=0.1, h2=-3.0)
    a = compute_ground_state(spec)
    b = compute_ground_state(spec)
    assert np.array_equal(a.vector, b.vector)
    assert abs(abs(a.sector[0]) - 1.0) < 1e-6
    assert abs(abs(a.sector[1]) - 1.0) < 1e-6
