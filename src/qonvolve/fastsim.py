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
