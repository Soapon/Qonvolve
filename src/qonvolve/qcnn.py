"""The trainable QCNN: translation-invariant convolution + pooling.

Architecture (docs/decisions.md, D4)
------------------------------------
Factor-3 pooling as in Cong et al. (the Hamiltonian has 3-body terms). At
each level, acting on the currently active qubits:

- **Convolution**: three brickwork sublayers; each sublayer applies one
  *shared* general two-qubit unitary (KAK form, 15 parameters) to its pairs,
  so the layer is translation-invariant by construction.
- **Pooling**: the active qubits are grouped in consecutive triples
  (left, kept=middle, right); a shared two-qubit unitary couples the left
  qubit to the kept one, another shared unitary couples the right qubit to
  the kept one, and the outer qubits are then discarded (never acted on
  again). This is Cong et al.'s measurement + feed-forward pooling with the
  measurement deferred to the end (their footnote 39): because no later gate
  touches a discarded qubit, measuring it now or never gives the same
  statistics for the readout observable.

After the last level a general single-qubit unitary (the fully connected
layer at our sizes) acts on the surviving qubit, and the output is

    f = (1 - <Z_readout>) / 2  in [0, 1],   f -> 1 means "SPT".

The KAK form Rz·Ry·Rz (each qubit) + RXX·RYY·RZZ + Rz·Ry·Rz (each qubit)
parameterizes every two-qubit unitary up to global phase with 15 parameters.
The elementary sequence lives in :data:`qonvolve.fastsim.KAK_SEQUENCE`; the
circuit is stored as composed blocks for speed and expanded to elementary
gates for the Qiskit export.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from qiskit import QuantumCircuit

from qonvolve.fastsim import Block, Gate, blocks_to_gates


@dataclass(frozen=True)
class QCNN:
    """A built QCNN: composed blocks, parameter count, and readout qubit."""

    n_sites: int
    blocks: tuple[Block, ...]
    n_params: int
    readout_qubit: int

    @property
    def gates(self) -> list[Gate]:
        """The elementary-gate form (same unitary as the blocks)."""
        return blocks_to_gates(list(self.blocks))


def build_qcnn(n_sites: int = 9, pool_levels: int = 1, fc_rounds: int = 3) -> QCNN:
    """Build the translation-invariant QCNN.

    ``pool_levels`` conv+pool levels, each consuming one factor of 3 (so
    n_sites must be divisible by 3**pool_levels); then a fully connected
    layer on the surviving register — ``fc_rounds`` brickwork rounds of
    *unshared* two-qubit blocks plus a final single-qubit unitary on the
    readout qubit (the middle survivor). Shared parameter indices implement
    translation invariance inside conv/pool sublayers.

    Default (n=9, 1 level, 3 FC rounds) mirrors Cong et al.'s N=15, d=1
    network: pool to N/3 qubits, then an expressive unitary on all survivors.
    The multi-qubit FC layer is what detects the antiferromagnetic phase,
    whose signature lives in correlations *between* surviving qubits.
    """
    active = list(range(n_sites))
    blocks: list[Block] = []
    next_param = 0

    def shared_sublayer(pairs: list[tuple[int, int]]) -> None:
        nonlocal next_param
        base = next_param
        next_param += 15
        for q1, q2 in pairs:
            blocks.append(Block("kak2", (q1, q2), base))

    def unshared_block(q1: int, q2: int) -> None:
        nonlocal next_param
        blocks.append(Block("kak2", (q1, q2), next_param))
        next_param += 15

    for _ in range(pool_levels):
        if len(active) % 3 != 0:
            raise ValueError(
                f"active register of size {len(active)} is not divisible by 3; "
                f"n_sites must be divisible by 3**pool_levels"
            )
        # Convolution: three staggered brickwork sublayers on neighbors in
        # the *active* register (even pairs, odd pairs, even pairs).
        even_pairs = [(active[i], active[i + 1]) for i in range(0, len(active) - 1, 2)]
        odd_pairs = [(active[i], active[i + 1]) for i in range(1, len(active) - 1, 2)]
        shared_sublayer(even_pairs)
        if odd_pairs:
            shared_sublayer(odd_pairs)
        shared_sublayer(even_pairs)
        # Pooling: triples (left, kept, right); outer qubits couple into the
        # kept middle qubit, then are never touched again.
        kept: list[int] = []
        left_pairs: list[tuple[int, int]] = []
        right_pairs: list[tuple[int, int]] = []
        for i in range(0, len(active), 3):
            left, mid, right = active[i], active[i + 1], active[i + 2]
            left_pairs.append((left, mid))
            right_pairs.append((right, mid))
            kept.append(mid)
        shared_sublayer(left_pairs)
        shared_sublayer(right_pairs)
        active = kept

    readout = active[len(active) // 2]
    # Fully connected layer: unshared brickwork rounds over the survivors.
    for _ in range(fc_rounds):
        for i in range(0, len(active) - 1, 2):
            unshared_block(active[i], active[i + 1])
        for i in range(1, len(active) - 1, 2):
            unshared_block(active[i], active[i + 1])
    blocks.append(Block("u1", (readout,), next_param))
    next_param += 3

    return QCNN(
        n_sites=n_sites,
        blocks=tuple(blocks),
        n_params=next_param,
        readout_qubit=readout,
    )


def to_qiskit(qcnn: QCNN, params: np.ndarray) -> QuantumCircuit:
    """The same circuit as a bound Qiskit QuantumCircuit (for compilation
    and for the training-vs-Aer consistency tests)."""
    qc = QuantumCircuit(qcnn.n_sites)
    for gate in qcnn.gates:
        theta = float(params[gate.param]) if gate.param is not None else None
        if gate.name == "rz":
            qc.rz(theta, gate.qubits[0])
        elif gate.name == "ry":
            qc.ry(theta, gate.qubits[0])
        elif gate.name == "rx":
            qc.rx(theta, gate.qubits[0])
        elif gate.name == "rxx":
            qc.rxx(theta, *gate.qubits)
        elif gate.name == "ryy":
            qc.ryy(theta, *gate.qubits)
        elif gate.name == "rzz":
            qc.rzz(theta, *gate.qubits)
        elif gate.name == "cz":
            qc.cz(*gate.qubits)
        else:
            raise ValueError(f"no Qiskit export for gate {gate.name}")
    return qc
