"""Compilation to the neutral-atom native gate set, with a duration model.

Native operations
-----------------
- ``global``: one resonant pulse GR(theta, phi) = exp(-i theta (cos phi X +
  sin phi Y)/2) applied to *every* atom simultaneously (Raman/microwave
  drive). The noise model later charges this pulse to every atom, including
  logically idle ones.
- ``rz``: local Rz rotations on addressed atoms (AC-Stark beams), assumed
  parallel within a layer.
- ``cz``: Rydberg-blockade CZ gates on disjoint pairs, parallel in a layer.
- ``ccz``: native three-qubit CCZ (optional; Evered et al. demonstrated it).
- ``move``: an atom rearrangement step (transport connectivity only).

Single-qubit layer synthesis
----------------------------
A layer of arbitrary single-qubit unitaries {U_i} is implemented with only
global pi/2 pulses and local Rz layers via the ZYZ decomposition
U_i = Rz(phi_i) Ry(theta_i) Rz(lambda_i) and the identity

    Ry(theta) = Rx(pi/2) Rz(-theta) Rx(-pi/2),

so the layer becomes (in time order)

    Rz(lambda_i) -> GX(-pi/2) -> Rz(-theta_i) -> GX(+pi/2) -> Rz(phi_i).

An idle atom receives zero local Rz angles, and the two opposite global
pulses cancel on it exactly — but it *was* driven, which is exactly the
exposure the noise model must charge. Layers that are purely diagonal
(all theta_i = 0) skip the global pulses.

Connectivity models
-------------------
- ``fixed``: a static linear array; CZ only between nearest neighbors
  (|i-j| = 1, within the blockade radius), so distant gates are routed with
  SWAPs (Qiskit's deterministic routing); CCZ only on consecutive triples
  (the triple spans two lattice spacings — modeling choice documented in
  docs/decisions.md).
- ``transport``: any pair (or triple) may interact; every entangling layer
  that involves a non-nearest-neighbor group is preceded by one ``move``
  step of duration ``move_us``. One move per layer is a simplification
  (real schedules batch rearrangements); it is stated in the report.

Durations (sourced; see docs/noise-model.md for the full table):
CZ 270 ns and local-Rz layer 8 us (5 us pulse + 3 us AOD retune)
[arXiv:2312.03982, Methods]; global pulse ~1 us composite [arXiv:2112.03923,
Methods]; CCZ = CZ x 1.751/1.215 [arXiv:2304.05420, Methods]; move 200 us
[arXiv:2312.03982, Methods].
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import CCZGate
from qiskit.quantum_info import Operator
from qiskit.transpiler import CouplingMap


@dataclass(frozen=True)
class GateTimes:
    """Durations of native operations, microseconds."""

    cz_us: float = 0.270  # arXiv:2312.03982 Methods (270 ns)
    ccz_us: float = 0.270 * 1.751 / 1.215  # scaled by Omega*T ratio, arXiv:2304.05420
    global_us: float = 1.0  # composite global pulse, arXiv:2112.03923 Methods
    local_rz_us: float = 8.0  # 5 us pulse + 3 us AOD retune, arXiv:2312.03982
    move_us: float = 200.0  # characteristic rearrangement, arXiv:2312.03982


@dataclass(frozen=True)
class Moment:
    """One parallel step of the native schedule.

    kind: 'global' (data = (theta, phi)), 'rz' (data = {qubit: angle}),
    'cz' (data = tuple of pairs), 'ccz' (data = tuple of triples),
    'move' (data = None).
    """

    kind: str
    data: object


@dataclass
class CompiledCircuit:
    """The native-gate schedule plus bookkeeping for reports and tests.

    ``final_permutation`` records the qubit permutation left by SWAP routing
    (fixed connectivity): the state of logical qubit i ends up on physical
    qubit ``final_permutation[i]``. Measurement-based consumers must read
    logical qubit i from that physical position; the identity permutation
    means none is needed.
    """

    n_qubits: int
    moments: list[Moment] = field(default_factory=list)
    times: GateTimes = field(default_factory=GateTimes)
    final_permutation: tuple[int, ...] = ()

    def counts(self) -> dict[str, int]:
        """Native operation counts. 'global'/'rz'/'move' count layers;
        'cz'/'ccz' count individual gates."""
        out = {"global": 0, "rz": 0, "cz": 0, "ccz": 0, "move": 0}
        for m in self.moments:
            if m.kind in ("cz", "ccz"):
                out[m.kind] += len(m.data)
            else:
                out[m.kind] += 1
        return out

    def depth(self) -> int:
        """Number of scheduled moments (parallel native layers)."""
        return len(self.moments)

    def duration_us(self) -> float:
        """Total schedule duration in microseconds (sum of layer times)."""
        t = self.times
        per_kind = {
            "global": t.global_us,
            "rz": t.local_rz_us,
            "cz": t.cz_us,
            "ccz": t.ccz_us,
            "move": t.move_us,
        }
        return sum(per_kind[m.kind] for m in self.moments)

    def to_qiskit(self) -> QuantumCircuit:
        """Reconstruct a Qiskit circuit implementing the exact same unitary
        (used by the equivalence tests)."""
        qc = QuantumCircuit(self.n_qubits)
        for m in self.moments:
            if m.kind == "global":
                theta, phi = m.data
                for q in range(self.n_qubits):
                    qc.r(theta, phi, q)
            elif m.kind == "rz":
                for q, angle in m.data.items():
                    qc.rz(angle, q)
            elif m.kind == "cz":
                for a, b in m.data:
                    qc.cz(a, b)
            elif m.kind == "ccz":
                for a, b, c in m.data:
                    qc.append(CCZGate(), [a, b, c])
            elif m.kind == "move":
                pass
        return qc


def _zyz(matrix: np.ndarray) -> tuple[float, float, float]:
    """ZYZ angles (theta, phi, lam) with U ~ Rz(phi) Ry(theta) Rz(lam)
    up to global phase."""
    # Normalize to SU(2); the sqrt branch flips u's overall sign at worst,
    # which shifts the extracted angles by multiples of 2 pi.
    det = np.linalg.det(matrix)
    u = matrix / np.sqrt(det)
    theta = 2.0 * math.atan2(abs(u[1, 0]), abs(u[0, 0]))
    # In SU(2): u = [[e^{-i(phi+lam)/2} c, -e^{-i(phi-lam)/2} s],
    #                [e^{+i(phi-lam)/2} s,  e^{+i(phi+lam)/2} c]],
    # c = cos(theta/2), s = sin(theta/2).
    if abs(u[1, 0]) < 1e-12:
        # Diagonal: only phi + lam matters; put it all in lam.
        phi = 0.0
        lam = -2.0 * float(np.angle(u[0, 0]))
    elif abs(u[0, 0]) < 1e-12:
        # Anti-diagonal (theta = pi): only phi - lam matters.
        lam = 0.0
        phi = 2.0 * float(np.angle(u[1, 0]))
    else:
        plus = float(np.angle(u[1, 1] / u[0, 0]))  # phi + lam
        phi = float(np.angle(u[1, 0] / u[0, 0]))  # phase of e^{i phi} tan(theta/2)
        lam = plus - phi
    return theta, phi, lam


def _emit_1q_layer(compiled: CompiledCircuit, unitaries: dict[int, np.ndarray]) -> None:
    """Emit a layer of arbitrary single-qubit unitaries as local-Rz layers
    sandwiching global pi/2 pulses (see module docstring)."""
    if not unitaries:
        return
    angles = {q: _zyz(u) for q, u in unitaries.items()}
    tol = 1e-9
    lam_layer = {q: lam for q, (_t, _p, lam) in angles.items() if abs(lam) > tol}
    theta_layer = {q: -t for q, (t, _p, _l) in angles.items() if abs(t) > tol}
    phi_layer = {q: p for q, (_t, p, _l) in angles.items() if abs(p) > tol}

    if not theta_layer:
        # Purely diagonal layer: merge z-angles, no global pulses needed.
        merged: dict[int, float] = {}
        for layer in (lam_layer, phi_layer):
            for q, a in layer.items():
                merged[q] = merged.get(q, 0.0) + a
        if merged:
            compiled.moments.append(Moment("rz", merged))
        return

    if lam_layer:
        compiled.moments.append(Moment("rz", lam_layer))
    compiled.moments.append(Moment("global", (-math.pi / 2, 0.0)))
    compiled.moments.append(Moment("rz", theta_layer))
    compiled.moments.append(Moment("global", (math.pi / 2, 0.0)))
    if phi_layer:
        compiled.moments.append(Moment("rz", phi_layer))


def _schedule_entangling(pending: list[tuple[str, tuple[int, ...]]]) -> list[Moment]:
    """Greedily pack pending cz/ccz gates into parallel disjoint layers."""
    moments: list[Moment] = []
    remaining = list(pending)
    while remaining:
        used: set[int] = set()
        layer: list[tuple[int, ...]] = []
        kind = remaining[0][0]
        rest: list[tuple[str, tuple[int, ...]]] = []
        for g_kind, qubits in remaining:
            if g_kind == kind and not (set(qubits) & used):
                layer.append(qubits)
                used.update(qubits)
            else:
                rest.append((g_kind, qubits))
        moments.append(Moment(kind, tuple(layer)))
        remaining = rest
    return moments


def compile_circuit(
    circuit: QuantumCircuit,
    connectivity: str = "fixed",
    use_ccz: bool = False,
    times: GateTimes | None = None,
) -> CompiledCircuit:
    """Compile an arbitrary circuit to the native neutral-atom schedule.

    Parameters
    ----------
    circuit:
        Any Qiskit circuit (no measurements).
    connectivity:
        'fixed' (linear array, nearest-neighbor CZ, SWAPs inserted by
        deterministic routing) or 'transport' (all-to-all, move steps
        charged per non-local entangling layer).
    use_ccz:
        Keep CCZ gates native instead of decomposing them to CZ + 1q.
    """
    if connectivity not in ("fixed", "transport"):
        raise ValueError(f"unknown connectivity {connectivity!r}")
    n = circuit.num_qubits
    basis = ["u", "cz"] + (["ccz"] if use_ccz else [])

    if connectivity == "fixed" and not use_ccz:
        routed = transpile(
            circuit,
            basis_gates=basis,
            coupling_map=CouplingMap.from_line(n),
            optimization_level=1,
            seed_transpiler=2026,
            layout_method="trivial",
            routing_method="sabre",
        )
    else:
        # Transport (all-to-all), or fixed with native CCZ: Qiskit cannot
        # route 3-qubit basis gates on a coupling map, so compile basis-only
        # and, for fixed connectivity, demand the circuit is already local
        # (nearest-neighbor CZ, consecutive-triple CCZ) — true of every
        # circuit this project compiles with native CCZ.
        routed = transpile(
            circuit, basis_gates=basis, optimization_level=1, seed_transpiler=2026
        )
        if connectivity == "fixed":
            for inst in routed.data:
                qs = sorted(routed.find_bit(q).index for q in inst.qubits)
                if inst.operation.name == "cz" and qs[1] - qs[0] != 1:
                    raise ValueError(
                        f"fixed connectivity with native CCZ cannot route CZ on {qs}; "
                        "compile with use_ccz=False or transport connectivity"
                    )
                if inst.operation.name == "ccz" and qs[2] - qs[0] != 2:
                    raise ValueError(
                        f"fixed connectivity requires CCZ on consecutive triples, got {qs}"
                    )

    if routed.layout is not None:
        perm = tuple(routed.layout.routing_permutation())
    else:
        perm = tuple(range(n))
    compiled = CompiledCircuit(n_qubits=n, times=times or GateTimes(), final_permutation=perm)

    # Walk the routed circuit in order, accumulating per-qubit 1q unitaries
    # and flushing them as synthesized layers whenever an entangling gate
    # needs one of the involved qubits.
    pending_1q: dict[int, np.ndarray] = {}
    pending_ent: list[tuple[str, tuple[int, ...]]] = []

    def flush_1q() -> None:
        _emit_1q_layer(compiled, pending_1q)
        pending_1q.clear()

    def flush_ent() -> None:
        if not pending_ent:
            return
        for moment in _schedule_entangling(pending_ent):
            if connectivity == "transport":
                nonlocal_group = any(
                    max(g) - min(g) > (1 if moment.kind == "cz" else 2) for g in moment.data
                )
                if nonlocal_group:
                    compiled.moments.append(Moment("move", None))
            compiled.moments.append(moment)
        pending_ent.clear()

    for inst in routed.data:
        name = inst.operation.name
        qubits = tuple(routed.find_bit(q).index for q in inst.qubits)
        if name == "u":
            flush_ent()
            theta, phi, lam = (float(p) for p in inst.operation.params)
            matrix = np.array(
                [
                    [math.cos(theta / 2), -np.exp(1j * lam) * math.sin(theta / 2)],
                    [
                        np.exp(1j * phi) * math.sin(theta / 2),
                        np.exp(1j * (phi + lam)) * math.cos(theta / 2),
                    ],
                ]
            )
            q = qubits[0]
            pending_1q[q] = matrix @ pending_1q.get(q, np.eye(2, dtype=complex))
        elif name in ("cz", "ccz"):
            if any(q in pending_1q for q in qubits):
                flush_ent()
                flush_1q()
            pending_ent.append((name, qubits))
        elif name in ("barrier",):
            continue
        else:
            raise ValueError(f"unexpected gate {name!r} after transpilation")
    flush_ent()
    flush_1q()
    return compiled


def equivalent_up_to_global_phase(
    circuit: QuantumCircuit, compiled: CompiledCircuit, atol: float = 1e-8
) -> bool:
    """Whether the compiled schedule implements the original unitary.

    The compiled schedule is compared after undoing its recorded routing
    permutation. Up to 10 qubits the full unitaries are compared as
    |Tr(A† B)| = 2^n (robust to a global phase); above that, the action on
    several fixed random statevectors is compared instead (|<A psi|B psi>|
    = 1 for each probe), which is a randomized but extremely stringent
    check — a full 2^15-dim operator would need 16 GiB.
    """
    restored = compiled.to_qiskit()
    if compiled.final_permutation and tuple(compiled.final_permutation) != tuple(
        range(compiled.n_qubits)
    ):
        # Undo routing: logical qubit i ended on wire final_permutation[i].
        # Walk the permutation cycles with explicit wire->logical bookkeeping.
        pos = list(compiled.final_permutation)  # pos[logical] = wire
        on_wire = [0] * len(pos)
        for logical, wire in enumerate(pos):
            on_wire[wire] = logical
        for wire in range(len(on_wire)):
            while on_wire[wire] != wire:
                other = on_wire[wire]  # logical sitting here; belongs on wire `other`
                restored.swap(wire, other)
                on_wire[wire], on_wire[other] = on_wire[other], on_wire[wire]
    if compiled.n_qubits <= 10:
        a = Operator(circuit).data
        b = Operator(restored).data
        dim = a.shape[0]
        return bool(abs(abs(np.trace(a.conj().T @ b)) - dim) < atol * dim)
    from qiskit.quantum_info import Statevector

    rng = np.random.default_rng(1234)
    dim = 2**compiled.n_qubits
    for _ in range(3):
        vec = rng.normal(size=dim) + 1j * rng.normal(size=dim)
        vec /= np.linalg.norm(vec)
        va = Statevector(vec).evolve(circuit).data
        vb = Statevector(vec).evolve(restored).data
        if abs(abs(np.vdot(va, vb)) - 1.0) > atol:
            return False
    return True
