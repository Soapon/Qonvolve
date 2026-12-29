"""Noisy simulation of compiled schedules: trajectories and density matrices.

Two independent implementations of the same noise model:

- :func:`run_trajectories` — Monte Carlo statevector trajectories. This is
  the *reference* implementation: atom loss is tracked with a per-atom flag
  (a lost atom stops participating in gates and reads out as |1⟩), and the
  quasi-static amplitude miscalibration is drawn once per shot.
- :class:`DensityMatrixSimulator` — exact density-matrix evolution in Qiskit
  Aer with Kraus channels. Loss is approximated as reset-to-|1⟩ (the atom
  keeps participating in later gates, which the trajectory simulator treats
  correctly); miscalibration is averaged with Gauss-Hermite quadrature.

Both consume the same :class:`~qonvolve.compiler.CompiledCircuit` schedule
and :class:`~qonvolve.noise.NoiseParams`; their agreement on the mechanisms
that are exact in both (everything except loss) is enforced by tests.

Measurement is always in the computational basis; experiments that need an
X-basis readout append the basis-change layer to the circuit *before*
compilation so that it is compiled and noisy like everything else.
Bitstrings are returned in logical qubit order (routing permutations are
undone using the schedule's ``final_permutation``).
"""

from __future__ import annotations

import math

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Kraus

from qonvolve.compiler import CompiledCircuit
from qonvolve.fastsim import apply_gate
from qonvolve.noise import NoiseParams

_X = np.array([[0, 1], [1, 0]], dtype=complex)
_Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
_Z = np.array([[1, 0], [0, -1]], dtype=complex)
_PAULIS = (_X, _Y, _Z)


def _r_matrix(theta: float, phi: float) -> np.ndarray:
    """R(theta, phi) = exp(-i theta (cos phi X + sin phi Y)/2)."""
    axis = math.cos(phi) * _X + math.sin(phi) * _Y
    return np.cos(theta / 2) * np.eye(2) - 1j * np.sin(theta / 2) * axis


def _rz_matrix(angle: float) -> np.ndarray:
    return np.diag([np.exp(-0.5j * angle), np.exp(0.5j * angle)])


def _cphase_full(angle: float, n_controls: int) -> np.ndarray:
    """Diagonal controlled-phase on 2**(n_controls+1) dims: phase e^{i angle}
    on the all-ones state. angle = pi gives exact CZ/CCZ."""
    dim = 2 ** (n_controls + 1)
    diag = np.ones(dim, dtype=complex)
    diag[-1] = np.exp(1j * angle)
    return np.diag(diag)


def _moment_duration(kind: str, params: NoiseParams) -> float:
    t = params.times
    return {
        "global": t.global_us,
        "rz": t.local_rz_us,
        "cz": t.cz_us,
        "ccz": t.ccz_us,
        "move": t.move_us,
    }[kind]


# ---------------------------------------------------------------------------
# Trajectory simulator (reference implementation)
# ---------------------------------------------------------------------------


def run_trajectories(
    compiled: CompiledCircuit,
    input_state: np.ndarray,
    params: NoiseParams,
    shots: int,
    seed: int,
    start_from_zero: bool = False,
    samples_per_shot: int = 1,
) -> np.ndarray:
    """Sample measurement bitstrings from the noisy schedule.

    Returns a (shots * samples_per_shot, n) uint8 array in logical qubit
    order. The input state is taken as loaded exactly unless
    ``start_from_zero`` is set, in which case the state is |0...0> and the
    SPAM preparation flips apply.

    ``samples_per_shot > 1`` draws several measurement outcomes from the
    same noisy trajectory: the state evolution dominates the cost, so this
    is a cheap way to tighten expectation estimates. Samples within a
    trajectory share its noise realization (they are unbiased but
    correlated); for honest *shot-count* accounting — the sample-complexity
    experiment — use samples_per_shot = 1.
    """
    n = compiled.n_qubits
    rng = np.random.default_rng(seed)
    perm = list(compiled.final_permutation) or list(range(n))
    xyz = params.pauli_xyz_split()
    bits_out = np.empty((shots * samples_per_shot, n), dtype=np.uint8)

    for shot in range(shots):
        eps = rng.normal(0.0, params.sigma_miscal()) if params.sigma_miscal() > 0 else 0.0
        lost = np.zeros(n, dtype=bool)

        if start_from_zero:
            psi = np.zeros(2**n, dtype=complex)
            index = 0
            for q in range(n):
                if rng.random() < params.p_prep():
                    index |= 1 << q
            psi[index] = 1.0
        else:
            psi = input_state.astype(complex).copy()

        def pauli_kick(qubit: int) -> None:
            """Random X/Y/Z with the CZ bias split."""
            r = rng.random()
            which = 0 if r < xyz[0] else (1 if r < xyz[0] + xyz[1] else 2)
            nonlocal psi
            psi = apply_gate(psi, _PAULIS[which], (qubit,), n)

        def depolarize(qubit: int, p: float) -> None:
            if p > 0 and rng.random() < p:
                nonlocal psi
                psi = apply_gate(psi, _PAULIS[rng.integers(0, 3)], (qubit,), n)

        for moment in compiled.moments:
            # Idle decoherence over this moment's wall-clock on every atom.
            px, py, pz = params.idle_pauli_probs(_moment_duration(moment.kind, params))
            p_idle = px + py + pz
            if p_idle > 0:
                for q in range(n):
                    if lost[q]:
                        continue
                    r = rng.random()
                    if r < p_idle:
                        which = 0 if r < px else (1 if r < px + py else 2)
                        psi = apply_gate(psi, _PAULIS[which], (q,), n)

            if moment.kind == "global":
                theta, phi = moment.data
                mat = _r_matrix(theta * (1.0 + eps), phi)
                p_g = params.p_global_1q()
                for q in range(n):
                    if lost[q]:
                        continue
                    psi = apply_gate(psi, mat, (q,), n)
                    depolarize(q, p_g)
            elif moment.kind == "rz":
                p_l = params.p_local_rz()
                for q, angle in moment.data.items():
                    if lost[q]:
                        continue
                    psi = apply_gate(psi, _rz_matrix(angle * (1.0 + eps)), (q,), n)
                    depolarize(q, p_l)
            elif moment.kind in ("cz", "ccz"):
                is_cz = moment.kind == "cz"
                phase = math.pi * (1.0 + eps)
                gate = _cphase_full(phase, 1 if is_cz else 2)
                p_pauli = params.p_cz_pauli() if is_cz else params.p_ccz_pauli()
                p_loss = params.p_cz_loss() if is_cz else params.p_ccz_loss()
                for group in moment.data:
                    if any(lost[q] for q in group):
                        # A lost atom cannot blockade: the gate does nothing
                        # for the whole group (stated simplification).
                        continue
                    psi = apply_gate(psi, gate, tuple(group), n)
                    r = rng.random()
                    if r < p_pauli:
                        pauli_kick(int(rng.choice(group)))
                    elif r < p_pauli + p_loss:
                        lost[int(rng.choice(group))] = True
            elif moment.kind == "move":
                p_t = params.p_transport_loss()
                if p_t > 0:
                    for q in range(n):
                        if not lost[q] and rng.random() < p_t:
                            lost[q] = True

        # Background loss, charged once per sequence.
        p_bg = params.p_background_loss()
        if p_bg > 0:
            for q in range(n):
                if not lost[q] and rng.random() < p_bg:
                    lost[q] = True

        # Sample the final state; marginalizing a lost atom's stale qubit by
        # sampling-and-overwriting equals the partial trace because no gate
        # touched it after the loss event.
        probs = np.abs(psi) ** 2
        probs = probs / probs.sum()
        indices = rng.choice(probs.size, size=samples_per_shot, p=probs)
        p_ro = params.p_readout()
        for k, idx in enumerate(indices):
            idx = int(idx)
            for logical in range(n):
                wire = perm[logical]
                bit = (idx >> wire) & 1
                if lost[wire]:
                    bit = 1  # a lost atom is dark, i.e. reads |1>
                if p_ro > 0 and rng.random() < p_ro:
                    bit ^= 1
                bits_out[shot * samples_per_shot + k, logical] = bit
    return bits_out


# ---------------------------------------------------------------------------
# Density-matrix simulator (Qiskit Aer)
# ---------------------------------------------------------------------------


def _loss_kraus(p: float) -> Kraus:
    """Reset-to-|1> with probability p (the DM approximation of atom loss).

    K0 = sqrt(1-p) I, K1 = sqrt(p)|1><0|, K2 = sqrt(p)|1><1|; trace
    preserving by construction (tested).
    """
    k0 = math.sqrt(1.0 - p) * np.eye(2)
    k1 = math.sqrt(p) * np.array([[0, 0], [1, 0]], dtype=complex)
    k2 = math.sqrt(p) * np.array([[0, 0], [0, 1]], dtype=complex)
    return Kraus([k0, k1, k2])


def _pauli_kraus(px: float, py: float, pz: float) -> Kraus:
    p0 = 1.0 - px - py - pz
    ops = [math.sqrt(p0) * np.eye(2)]
    for p, mat in zip((px, py, pz), _PAULIS):
        if p > 0:
            ops.append(math.sqrt(p) * mat)
    return Kraus(ops)


def _depol_kraus(p: float) -> Kraus:
    return _pauli_kraus(p / 3, p / 3, p / 3)


def build_noisy_circuit(
    compiled: CompiledCircuit,
    params: NoiseParams,
    eps: float,
) -> QuantumCircuit:
    """The noisy schedule as a Qiskit circuit with inline Kraus channels,
    at a fixed amplitude-miscalibration value ``eps``."""
    n = compiled.n_qubits
    qc = QuantumCircuit(n)
    xyz = params.pauli_xyz_split()

    def idle_layer(kind: str) -> None:
        px, py, pz = params.idle_pauli_probs(_moment_duration(kind, params))
        if px + py + pz > 0:
            chan = _pauli_kraus(px, py, pz).to_instruction()
            for q in range(n):
                qc.append(chan, [q])

    for moment in compiled.moments:
        idle_layer(moment.kind)
        if moment.kind == "global":
            theta, phi = moment.data
            p_g = params.p_global_1q()
            chan = _depol_kraus(p_g).to_instruction() if p_g > 0 else None
            for q in range(n):
                qc.r(theta * (1.0 + eps), phi, q)
                if chan is not None:
                    qc.append(chan, [q])
        elif moment.kind == "rz":
            p_l = params.p_local_rz()
            chan = _depol_kraus(p_l).to_instruction() if p_l > 0 else None
            for q, angle in moment.data.items():
                qc.rz(angle * (1.0 + eps), q)
                if chan is not None:
                    qc.append(chan, [q])
        elif moment.kind in ("cz", "ccz"):
            is_cz = moment.kind == "cz"
            p_pauli = params.p_cz_pauli() if is_cz else params.p_ccz_pauli()
            p_loss = params.p_cz_loss() if is_cz else params.p_ccz_loss()
            for group in moment.data:
                if is_cz:
                    qc.cp(math.pi * (1.0 + eps), group[0], group[1])
                else:
                    # Aer's density_matrix method rejects mcphase; use the
                    # explicit diagonal unitary (phase on |111> only).
                    from qiskit.circuit.library import UnitaryGate

                    qc.append(
                        UnitaryGate(_cphase_full(math.pi * (1.0 + eps), 2)),
                        list(group),
                    )
                if p_pauli > 0:
                    # The Pauli error hits one of the atoms uniformly.
                    share = p_pauli / len(group)
                    chan = _pauli_kraus(
                        share * xyz[0], share * xyz[1], share * xyz[2]
                    ).to_instruction()
                    for q in group:
                        qc.append(chan, [q])
                if p_loss > 0:
                    chan = _loss_kraus(p_loss / len(group)).to_instruction()
                    for q in group:
                        qc.append(chan, [q])
        elif moment.kind == "move":
            p_t = params.p_transport_loss()
            if p_t > 0:
                chan = _loss_kraus(p_t).to_instruction()
                for q in range(n):
                    qc.append(chan, [q])

    p_bg = params.p_background_loss()
    if p_bg > 0:
        chan = _loss_kraus(p_bg).to_instruction()
        for q in range(n):
            qc.append(chan, [q])
    # Readout bit flips, modeled as an X channel just before measurement.
    p_ro = params.p_readout()
    if p_ro > 0:
        chan = _pauli_kraus(p_ro, 0.0, 0.0).to_instruction()
        for q in range(n):
            qc.append(chan, [q])
    return qc


def _gauss_hermite_eps(sigma: float, points: int = 7) -> tuple[np.ndarray, np.ndarray]:
    """Nodes and weights averaging a standard-normal eps of width sigma."""
    if sigma <= 0:
        return np.array([0.0]), np.array([1.0])
    nodes, weights = np.polynomial.hermite_e.hermegauss(points)
    return sigma * nodes, weights / weights.sum()


def density_matrix(
    compiled: CompiledCircuit,
    input_state: np.ndarray,
    params: NoiseParams,
    gh_points: int = 7,
) -> np.ndarray:
    """The exact output density matrix (miscalibration GH-averaged).

    Loss uses the reset-to-|1> approximation; see module docstring. The
    returned matrix is in *physical wire* order; use
    :func:`logical_probabilities` for measurement statistics in logical
    order.
    """
    from qiskit_aer import AerSimulator

    backend = AerSimulator(method="density_matrix")
    eps_nodes, weights = _gauss_hermite_eps(params.sigma_miscal(), gh_points)
    n = compiled.n_qubits
    rho = np.zeros((2**n, 2**n), dtype=complex)
    for eps, w in zip(eps_nodes, weights):
        qc = QuantumCircuit(n)
        qc.set_statevector(input_state.astype(complex))
        qc.compose(build_noisy_circuit(compiled, params, float(eps)), inplace=True)
        qc.save_density_matrix()
        result = backend.run(qc).result()
        rho += w * np.asarray(result.data(0)["density_matrix"])
    return rho


def logical_probabilities(rho: np.ndarray, compiled: CompiledCircuit) -> np.ndarray:
    """Computational-basis probabilities reordered to logical qubits."""
    n = compiled.n_qubits
    probs = np.real(np.diag(rho))
    perm = list(compiled.final_permutation) or list(range(n))
    out = np.zeros_like(probs)
    for idx in range(probs.size):
        logical_idx = 0
        for logical in range(n):
            if (idx >> perm[logical]) & 1:
                logical_idx |= 1 << logical
        out[logical_idx] += probs[idx]
    return out


def expectation_z_from_bits(bits: np.ndarray, qubit: int) -> float:
    """<Z_qubit> estimated from sampled bitstrings (logical order)."""
    return float(1.0 - 2.0 * bits[:, qubit].mean())
