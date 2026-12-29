"""A small exact statevector engine with adjoint-method gradients.

This exists for one purpose: training the QCNN in minutes. Qiskit's
general-purpose machinery spends milliseconds per circuit binding and
dispatching, which multiplied by (training states x L-BFGS iterations x
parameters) is too slow; this engine applies gates as reshaped matrix
products in microseconds and computes all parameter gradients analytically
with the adjoint (reverse) method — two sweeps per circuit instead of two
circuit evaluations per parameter.

Correctness is guaranteed by tests that compare both the statevector and
the gradients against Qiskit on random circuits (see tests/test_fastsim.py).

Conventions match Qiskit exactly:
- qubit 0 is the least significant bit of the statevector index;
- RZ(t) = exp(-i t Z/2), RY(t) = exp(-i t Y/2),
  RXX/RYY/RZZ(t) = exp(-i t P/2) for P = XX/YY/ZZ.

Circuits are flat lists of :class:`Gate`. A gate is either fixed (``param``
is None, ``matrix_fn`` ignores theta) or parameterized by ``params[param]``;
several gates may share one parameter index (translation invariance), in
which case the adjoint method accumulates their gradient contributions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

_I2 = np.eye(2, dtype=complex)
_X = np.array([[0, 1], [1, 0]], dtype=complex)
_Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
_Z = np.array([[1, 0], [0, -1]], dtype=complex)
_XX = np.kron(_X, _X)
_YY = np.kron(_Y, _Y)
_ZZ = np.kron(_Z, _Z)
CZ_MATRIX = np.diag([1.0, 1.0, 1.0, -1.0]).astype(complex)


def _rot(generator: np.ndarray) -> Callable[[float], np.ndarray]:
    """exp(-i theta G / 2) for an involutory generator (G^2 = 1)."""
    dim = generator.shape[0]
    eye = np.eye(dim, dtype=complex)

    def matrix(theta: float) -> np.ndarray:
        return np.cos(theta / 2) * eye - 1j * np.sin(theta / 2) * generator

    return matrix


_ROTATIONS: dict[str, tuple[Callable[[float], np.ndarray], np.ndarray]] = {
    "rz": (_rot(_Z), _Z),
    "ry": (_rot(_Y), _Y),
    "rx": (_rot(_X), _X),
    "rxx": (_rot(_XX), _XX),
    "ryy": (_rot(_YY), _YY),
    "rzz": (_rot(_ZZ), _ZZ),
}


@dataclass(frozen=True)
class Gate:
    """One gate: a name, target qubits, and an optional parameter index.

    For fixed gates set ``param=None`` and supply ``fixed`` (the matrix).
    For rotations, ``name`` picks the generator from ``_ROTATIONS``.
    """

    name: str
    qubits: tuple[int, ...]
    param: int | None = None
    fixed: np.ndarray | None = None

    def matrix(self, params: np.ndarray) -> np.ndarray:
        if self.param is None:
            if self.fixed is None:
                raise ValueError(f"fixed gate {self.name} has no matrix")
            return self.fixed
        return _ROTATIONS[self.name][0](params[self.param])

    def generator(self) -> np.ndarray:
        return _ROTATIONS[self.name][1]


def apply_gate(
    state: np.ndarray, matrix: np.ndarray, qubits: tuple[int, ...], n: int
) -> np.ndarray:
    """Apply a 1- or 2-qubit matrix to the given qubits of an n-qubit state.

    Little-endian: statevector index bit q is qubit q. Implemented by
    reshaping the state to a rank-n tensor whose axis for qubit q is
    ``n - 1 - q`` (NumPy's first axis is the most significant bit).
    """
    k = len(qubits)
    tensor = state.reshape((2,) * n)
    axes = tuple(n - 1 - q for q in qubits)
    tensor = np.moveaxis(tensor, axes, range(k))
    shape = tensor.shape
    tensor = matrix @ tensor.reshape(2**k, -1)
    tensor = np.moveaxis(tensor.reshape(shape), range(k), axes)
    return tensor.reshape(-1)


def run(circuit: list[Gate], params: np.ndarray, state: np.ndarray, n: int) -> np.ndarray:
    """Apply the whole circuit to a copy of ``state``."""
    psi = state.astype(complex).copy()
    for gate in circuit:
        psi = apply_gate(psi, gate.matrix(params), gate.qubits, n)
    return psi


def expectation_z(state: np.ndarray, qubit: int, n: int) -> float:
    """<Z_qubit> of a statevector."""
    probs = np.abs(state) ** 2
    index = np.arange(2**n)
    signs = 1.0 - 2.0 * ((index >> qubit) & 1)
    return float(np.dot(probs, signs))


def apply_gate_batch(
    batch: np.ndarray, matrix: np.ndarray, qubits: tuple[int, ...], n: int
) -> np.ndarray:
    """Apply a gate to a batch of states, shape (2**n, M), in one matmul.

    The batch axis rides along as the last tensor axis; everything else is
    identical to :func:`apply_gate`.
    """
    k = len(qubits)
    m = batch.shape[1]
    tensor = batch.reshape((2,) * n + (m,))
    axes = tuple(n - 1 - q for q in qubits)
    tensor = np.moveaxis(tensor, axes, range(k))
    shape = tensor.shape
    tensor = matrix @ tensor.reshape(2**k, -1)
    tensor = np.moveaxis(tensor.reshape(shape), range(k), axes)
    return tensor.reshape(2**n, m)


def run_batch(circuit: list[Gate], params: np.ndarray, batch: np.ndarray, n: int) -> np.ndarray:
    """Apply the circuit to every column of a (2**n, M) batch."""
    out = batch.astype(complex).copy()
    for gate in circuit:
        out = apply_gate_batch(out, gate.matrix(params), gate.qubits, n)
    return out


def batched_weighted_gradient(
    circuit: list[Gate],
    params: np.ndarray,
    batch: np.ndarray,
    weight_fn: Callable[[np.ndarray], np.ndarray],
    readout_qubit: int,
    n: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-state <Z_readout> and the gradient of sum_a w_a <Z>_a, in one sweep.

    This is the training workhorse. The MSE-loss gradient is
    sum_a w_a d<Z>_a/dtheta where the weights w_a depend on the forward-pass
    outputs (w_a = (f_a - y_a) df/dz / M), so ``weight_fn`` maps the vector of
    per-state <Z> values to the weight vector after the forward sweep. The
    sum over states is linear in the per-state adjoint expressions, so one
    backward sweep over the whole batch — with the weights absorbed into the
    observable-side vectors — yields the full gradient.
    """
    psi = run_batch(circuit, params, batch, n)
    index = np.arange(2**n)
    signs = (1.0 - 2.0 * ((index >> readout_qubit) & 1))[:, None]
    z_psi = signs * psi
    z_values = np.real(np.einsum("ia,ia->a", psi.conj(), z_psi))

    b = z_psi * np.asarray(weight_fn(z_values))[None, :]
    k = psi
    grad = np.zeros(params.size)
    for gate in reversed(circuit):
        if gate.param is not None:
            gk = apply_gate_batch(k, gate.generator(), gate.qubits, n)
            grad[gate.param] += float(np.imag(np.einsum("ia,ia->", b.conj(), gk)))
        mat_dag = gate.matrix(params).conj().T
        k = apply_gate_batch(k, mat_dag, gate.qubits, n)
        b = apply_gate_batch(b, mat_dag, gate.qubits, n)
    return z_values, grad


# ---------------------------------------------------------------------------
# Block-composed circuits: the training fast path.
#
# The QCNN is made of 15-parameter two-qubit blocks (KAK form) and one
# 3-parameter single-qubit block. Composing each block into a single small
# matrix means one batch-apply per block instead of fifteen, and the adjoint
# gradient of a whole block needs only the 4x4 "overlap density"
# R = sum_batch Tr_rest |k><b| on the block's qubits: for any block-local
# operator A, sum_batch <b|A|k> = Tr(A R), so all parameter derivatives are
# 4x4 traces.
# ---------------------------------------------------------------------------

# Elementary gate sequence of a KAK block, as (name, local qubit, param offset);
# local qubit 0 is the block's first (most significant) qubit. Must stay in
# sync with qonvolve.qcnn._kak_block, which is the Qiskit-exported form; the
# equivalence is covered by tests/test_fastsim.py.
KAK_SEQUENCE: tuple[tuple[str, int | None, int], ...] = (
    ("rz", 0, 0),
    ("ry", 0, 1),
    ("rz", 0, 2),
    ("rz", 1, 3),
    ("ry", 1, 4),
    ("rz", 1, 5),
    ("rxx", None, 6),
    ("ryy", None, 7),
    ("rzz", None, 8),
    ("rz", 0, 9),
    ("ry", 0, 10),
    ("rz", 0, 11),
    ("rz", 1, 12),
    ("ry", 1, 13),
    ("rz", 1, 14),
)

U1_SEQUENCE: tuple[tuple[str, int | None, int], ...] = (
    ("rz", None, 0),
    ("ry", None, 1),
    ("rz", None, 2),
)


@dataclass(frozen=True)
class Block:
    """A composed parameterized block: 'kak2' (15 params) or 'u1' (3 params)."""

    kind: str
    qubits: tuple[int, ...]
    base: int  # first parameter index; the block uses base..base+n_block-1

    @property
    def sequence(self) -> tuple[tuple[str, int | None, int], ...]:
        return KAK_SEQUENCE if self.kind == "kak2" else U1_SEQUENCE

    @property
    def n_block_params(self) -> int:
        return 15 if self.kind == "kak2" else 3


def _embed_local(name: str, local_qubit: int | None, theta: float, two_qubit: bool) -> np.ndarray:
    """The elementary gate's matrix in the block's full (2- or 1-qubit) space."""
    small = _ROTATIONS[name][0](theta)
    if not two_qubit:
        return small
    if small.shape[0] == 4:
        return small
    if local_qubit == 0:
        return np.kron(small, _I2)
    return np.kron(_I2, small)


def _embed_generator(name: str, local_qubit: int | None, two_qubit: bool) -> np.ndarray:
    gen = _ROTATIONS[name][1]
    if not two_qubit:
        return gen
    if gen.shape[0] == 4:
        return gen
    if local_qubit == 0:
        return np.kron(gen, _I2)
    return np.kron(_I2, gen)


def block_matrix(block: Block, params: np.ndarray) -> np.ndarray:
    """The composed block unitary (4x4 for kak2, 2x2 for u1)."""
    two = block.kind == "kak2"
    mat = np.eye(4 if two else 2, dtype=complex)
    for name, lq, off in block.sequence:
        mat = _embed_local(name, lq, params[block.base + off], two) @ mat
    return mat


def block_matrix_and_derivs(
    block: Block, params: np.ndarray
) -> tuple[np.ndarray, list[np.ndarray]]:
    """The block unitary and its derivative wrt each block parameter.

    Uses prefix/suffix products: with U = G_m ... G_1 and
    dG_j/dtheta = (-i/2) Gen_j G_j,
    dU/dtheta_j = (G_m..G_{j+1}) (-i/2) Gen_j G_j (G_{j-1}..G_1).
    """
    two = block.kind == "kak2"
    dim = 4 if two else 2
    seq = block.sequence
    mats = [_embed_local(name, lq, params[block.base + off], two) for name, lq, off in seq]
    m = len(mats)
    prefix = [np.eye(dim, dtype=complex)]  # prefix[j] = G_j ... G_1
    for mat in mats:
        prefix.append(mat @ prefix[-1])
    suffix = [np.eye(dim, dtype=complex)]  # suffix[j] = G_m ... G_{m-j+1}
    for mat in reversed(mats):
        suffix.append(suffix[-1] @ mat)
    derivs = []
    for j, (name, lq, _off) in enumerate(seq):
        gen = _embed_generator(name, lq, two)
        derivs.append(suffix[m - 1 - j] @ ((-0.5j) * gen) @ prefix[j + 1])
    return prefix[-1], derivs


def run_blocks(blocks: list[Block], params: np.ndarray, batch: np.ndarray, n: int) -> np.ndarray:
    """Apply composed blocks to a (2**n, M) batch of states."""
    out = batch.astype(complex).copy()
    for block in blocks:
        out = apply_gate_batch(out, block_matrix(block, params), block.qubits, n)
    return out


def _overlap_density(
    k: np.ndarray, b: np.ndarray, qubits: tuple[int, ...], n: int
) -> np.ndarray:
    """R such that sum_batch <b|A_qubits|k> = Tr(A R) for block-local A."""
    nq = len(qubits)
    m = k.shape[1]
    axes = tuple(n - 1 - q for q in qubits)

    def to_front(x: np.ndarray) -> np.ndarray:
        t = x.reshape((2,) * n + (m,))
        t = np.moveaxis(t, axes, range(nq))
        return t.reshape(2**nq, -1)

    k_mat = to_front(k)
    b_mat = to_front(b)
    return k_mat @ b_mat.conj().T


def batched_block_gradient(
    blocks: list[Block],
    params: np.ndarray,
    batch: np.ndarray,
    weight_fn: Callable[[np.ndarray], np.ndarray],
    readout_qubit: int,
    n: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Block-level version of :func:`batched_weighted_gradient`.

    Returns per-state <Z_readout> and the gradient of sum_a w_a <Z>_a.
    """
    psi = run_blocks(blocks, params, batch, n)
    index = np.arange(2**n)
    signs = (1.0 - 2.0 * ((index >> readout_qubit) & 1))[:, None]
    z_psi = signs * psi
    z_values = np.real(np.einsum("ia,ia->a", psi.conj(), z_psi))

    b = z_psi * np.asarray(weight_fn(z_values))[None, :]
    k = psi
    grad = np.zeros(params.size)
    for block in reversed(blocks):
        mat, derivs = block_matrix_and_derivs(block, params)
        mat_dag = mat.conj().T
        k = apply_gate_batch(k, mat_dag, block.qubits, n)  # state before block
        density = _overlap_density(k, b, block.qubits, n)
        for j, dmat in enumerate(derivs):
            # sum_a 2 Re(<b_a| dU |k_a>) = 2 Re(Tr(dU R))
            grad[block.base + j] += 2.0 * float(np.real(np.trace(dmat @ density)))
        b = apply_gate_batch(b, mat_dag, block.qubits, n)
    return z_values, grad


def blocks_to_gates(blocks: list[Block]) -> list[Gate]:
    """Expand composed blocks into the elementary Gate list (same unitary)."""
    gates: list[Gate] = []
    for block in blocks:
        two = block.kind == "kak2"
        for name, lq, off in block.sequence:
            if two and _ROTATIONS[name][1].shape[0] == 4:
                qubits = block.qubits
            elif two:
                qubits = (block.qubits[lq],)
            else:
                qubits = block.qubits
            gates.append(Gate(name, qubits, block.base + off))
    return gates


def expectation_and_gradient(
    circuit: list[Gate],
    params: np.ndarray,
    state: np.ndarray,
    readout_qubit: int,
    n: int,
) -> tuple[float, np.ndarray]:
    """``<psi|U† Z U|psi>`` and its gradient in every parameter (adjoint method).

    For each rotation gate U_i = exp(-i theta G/2),
    d<O>/dtheta_i = Im(<b| G |k>) evaluated with |k> the state just after
    gate i and <b| the back-propagated observable-side vector; shared
    parameter indices accumulate.
    """
    psi = run(circuit, params, state, n)
    # b = Z_readout |psi_final>
    index = np.arange(2**n)
    signs = 1.0 - 2.0 * ((index >> readout_qubit) & 1)
    b = signs * psi
    value = float(np.real(np.vdot(psi, b)))

    grad = np.zeros(params.size)
    k = psi
    for gate in reversed(circuit):
        if gate.param is not None:
            gen = gate.generator()
            gk = apply_gate(k, gen, gate.qubits, n)
            # dU/dt = (-i/2) G U  =>  contribution 2 Re(<b|(-i/2)G|k>) = Im(<b|G|k>)
            grad[gate.param] += float(np.imag(np.vdot(b, gk)))
        mat_dag = gate.matrix(params).conj().T
        k = apply_gate(k, mat_dag, gate.qubits, n)
        b = apply_gate(b, mat_dag, gate.qubits, n)
    return value, grad
