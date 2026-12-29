"""Noise-model tests: CPTP channels, zero-noise limit, trajectory-vs-DM
convergence, per-mechanism switches, loss semantics, determinism."""

from __future__ import annotations

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

from qonvolve.compiler import compile_circuit
from qonvolve.noise import ALL_MECHANISMS, EVERED2023, GRAHAM2022, TSAI2025_PROJECTED, get_preset
from qonvolve.noisysim import (
    _loss_kraus,
    _pauli_kraus,
    density_matrix,
    expectation_z_from_bits,
    logical_probabilities,
    run_trajectories,
)


def _test_circuit(n: int = 3) -> QuantumCircuit:
    qc = QuantumCircuit(n)
    qc.h(0)
    qc.cz(0, 1)
    qc.ry(0.7, 2)
    qc.cz(1, 2)
    qc.rz(0.4, 0)
    return qc


def _plus_state(n: int) -> np.ndarray:
    return np.full(2**n, 1 / np.sqrt(2**n), dtype=complex)


def test_channels_are_cptp():
    # Every custom channel must be completely positive and trace preserving.
    assert _loss_kraus(0.3).is_cptp()
    assert _pauli_kraus(0.1, 0.05, 0.2).is_cptp()
    assert _pauli_kraus(0.0, 0.0, 0.0).is_cptp()


def test_presets_sane():
    for preset in (EVERED2023, GRAHAM2022, TSAI2025_PROJECTED):
        assert 0 < preset.cz_error < 0.1
        assert preset.t2_us <= 2 * preset.t1_us  # twirled idle channel valid
        px, py, pz = preset.idle_pauli_probs(100.0)
        assert px >= 0 and py >= 0 and pz >= 0 and px + py + pz < 1
    assert get_preset("evered2023") is EVERED2023
    with pytest.raises(ValueError):
        get_preset("quera-official")


def test_zero_noise_matches_ideal():
    # With every rate scaled to zero both simulators must reproduce the
    # ideal compiled circuit exactly.
    n = 3
    circuit = _test_circuit(n)
    compiled = compile_circuit(circuit, connectivity="fixed")
    params = EVERED2023.scaled(0.0)
    psi0 = _plus_state(n)

    ideal = Statevector(psi0).evolve(compiled.to_qiskit()).data
    rho = density_matrix(compiled, psi0, params)
    fidelity = float(np.real(ideal.conj() @ rho @ ideal))
    assert fidelity == pytest.approx(1.0, abs=1e-9)

    bits = run_trajectories(compiled, psi0, params, shots=4000, seed=1)
    probs = logical_probabilities(np.outer(ideal, ideal.conj()), compiled)
    for q in range(n):
        exact_z = float(
            sum(p * (1 - 2 * ((i >> q) & 1)) for i, p in enumerate(probs))
        )
        sampled_z = expectation_z_from_bits(bits, q)
        assert sampled_z == pytest.approx(exact_z, abs=0.08)  # ~4 sigma at 4000 shots


def test_trajectories_converge_to_density_matrix():
    # On the mechanisms exact in both simulators (loss off), the trajectory
    # average must converge to the density-matrix expectation.
    n = 3
    compiled = compile_circuit(_test_circuit(n), connectivity="fixed")
    params = EVERED2023.without("atom_loss").scaled(20.0)  # strong, visible noise
    psi0 = _plus_state(n)

    rho = density_matrix(compiled, psi0, params)
    probs = logical_probabilities(rho, compiled)
    bits = run_trajectories(compiled, psi0, params, shots=6000, seed=2)
    for q in range(n):
        dm_z = float(sum(p * (1 - 2 * ((i >> q) & 1)) for i, p in enumerate(probs)))
        traj_z = expectation_z_from_bits(bits, q)
        assert traj_z == pytest.approx(dm_z, abs=0.07)


@pytest.mark.parametrize("mechanism", sorted(ALL_MECHANISMS - {"spam"}))
def test_each_mechanism_acts_and_switches_off(mechanism):
    # Each mechanism alone must change the output state; switching it off
    # must restore the ideal state exactly (density-matrix fidelity 1).
    n = 3
    compiled = compile_circuit(_test_circuit(n), connectivity="transport")
    psi0 = _plus_state(n)
    ideal = Statevector(psi0).evolve(compiled.to_qiskit()).data

    strong = EVERED2023.scaled(50.0)
    only = strong.with_mechanisms(mechanism)
    rho_on = density_matrix(compiled, psi0, only)
    fid_on = float(np.real(ideal.conj() @ rho_on @ ideal))
    assert fid_on < 0.999  # the mechanism does something

    none = strong.with_mechanisms()  # everything off
    rho_off = density_matrix(compiled, psi0, none)
    fid_off = float(np.real(ideal.conj() @ rho_off @ ideal))
    assert fid_off == pytest.approx(1.0, abs=1e-9)


def test_spam_readout_flips_bits():
    # SPAM alone: readout flips change sampled statistics but not the state.
    n = 2
    qc = QuantumCircuit(n)  # identity circuit on |00>
    compiled = compile_circuit(qc, connectivity="fixed")
    params = EVERED2023.with_mechanisms("spam").scaled(100.0)  # p_ro = 0.17
    psi0 = np.zeros(2**n, dtype=complex)
    psi0[0] = 1.0
    bits = run_trajectories(compiled, psi0, params, shots=3000, seed=3)
    rate = bits.mean()
    assert 0.1 < rate < 0.25  # ~0.17 expected


def test_lost_atoms_read_dark():
    # With certain background loss every atom reads |1> regardless of state.
    n = 2
    compiled = compile_circuit(QuantumCircuit(n), connectivity="fixed")
    from dataclasses import replace

    params = replace(EVERED2023, background_loss=1.0).with_mechanisms("atom_loss")
    psi0 = np.zeros(2**n, dtype=complex)
    psi0[0] = 1.0  # |00> would read 0 without loss
    bits = run_trajectories(compiled, psi0, params, shots=50, seed=4)
    assert np.all(bits == 1)


def test_trajectories_deterministic():
    compiled = compile_circuit(_test_circuit(3), connectivity="fixed")
    params = EVERED2023.scaled(5.0)
    psi0 = _plus_state(3)
    a = run_trajectories(compiled, psi0, params, shots=100, seed=11)
    b = run_trajectories(compiled, psi0, params, shots=100, seed=11)
    assert np.array_equal(a, b)


def test_scale_zero_switches_everything():
    # scaled(0) must behave exactly like all mechanisms off.
    params = EVERED2023.scaled(0.0)
    assert params.p_cz_pauli() == 0.0
    assert params.p_cz_loss() == 0.0
    assert params.idle_pauli_probs(1e6) == (0.0, 0.0, 0.0)
    assert params.sigma_miscal() == 0.0
