"""Compiler tests: unitary equivalence for every option, native-only output.

The equivalence criterion |Tr(U_orig† U_compiled)| = 2^n is exact up to a
global phase; routing permutations are undone explicitly from the recorded
final_permutation.
"""

from __future__ import annotations

import numpy as np
import pytest
from qiskit import QuantumCircuit

from qonvolve.compiler import (
    compile_circuit,
    equivalent_up_to_global_phase,
)
from qonvolve.qcnn import build_qcnn, to_qiskit

NATIVE_NAMES = {"r", "rz", "cz", "ccz", "swap"}  # swap only in test restoration


def _random_circuit(n: int, depth: int, rng: np.random.Generator) -> QuantumCircuit:
    qc = QuantumCircuit(n)
    for _ in range(depth):
        kind = rng.integers(0, 3)
        if kind == 0:
            qc.u(*rng.uniform(0, 2 * np.pi, 3), int(rng.integers(0, n)))
        elif kind == 1:
            a, b = rng.choice(n, size=2, replace=False)
            qc.cz(int(a), int(b))
        else:
            a = int(rng.integers(0, n - 1))
            qc.rzz(float(rng.uniform(0, 2 * np.pi)), a, a + 1)
    return qc


@pytest.mark.parametrize("connectivity", ["fixed", "transport"])
def test_random_circuits_equivalent(connectivity):
    rng = np.random.default_rng(42)
    for _ in range(3):
        qc = _random_circuit(5, 12, rng)
        compiled = compile_circuit(qc, connectivity=connectivity)
        assert equivalent_up_to_global_phase(qc, compiled)


@pytest.mark.parametrize("connectivity", ["fixed", "transport"])
@pytest.mark.parametrize("use_ccz", [False, True])
def test_ccz_circuit_equivalent(connectivity, use_ccz):
    # CCZ on a consecutive triple (the only placement the error-tolerant
    # QCNN needs), native and decomposed, both connectivities.
    qc = QuantumCircuit(4)
    qc.h(0)
    qc.ccz(0, 1, 2)
    qc.ry(0.9, 1)
    qc.ccz(1, 2, 3)
    qc.cz(2, 3)
    compiled = compile_circuit(qc, connectivity=connectivity, use_ccz=use_ccz)
    assert equivalent_up_to_global_phase(qc, compiled)
    if use_ccz:
        assert compiled.counts()["ccz"] == 2


def test_qcnn_compiles_equivalently():
    # The real trainable QCNN at N = 9, random parameters, both
    # connectivities. (Operator comparison at 2^9 is still fast.)
    rng = np.random.default_rng(3)
    qcnn = build_qcnn(9)
    params = rng.uniform(0, 2 * np.pi, qcnn.n_params)
    qc = to_qiskit(qcnn, params)
    for connectivity in ("fixed", "transport"):
        compiled = compile_circuit(qc, connectivity=connectivity)
        assert equivalent_up_to_global_phase(qc, compiled)


def test_compiled_contains_only_native_gates():
    rng = np.random.default_rng(7)
    qc = _random_circuit(4, 10, rng)
    compiled = compile_circuit(qc, connectivity="fixed")
    names = {inst.operation.name for inst in compiled.to_qiskit().data}
    assert names <= {"r", "rz", "cz", "ccz"}


def test_global_pulses_touch_every_qubit():
    # A 'global' moment must act on all atoms — the reconstruction applies
    # the R gate to every qubit, which is what the noise model charges.
    qc = QuantumCircuit(3)
    qc.ry(0.5, 1)  # only one logical rotation...
    compiled = compile_circuit(qc, connectivity="fixed")
    recon = compiled.to_qiskit()
    r_gates = [inst for inst in recon.data if inst.operation.name == "r"]
    # ...but each of the two global pulses appears on all 3 qubits.
    assert len(r_gates) == 2 * 3


def test_duration_and_counts_report():
    qc = QuantumCircuit(4)
    qc.ry(0.5, 0)
    qc.cz(0, 3)  # long-range: SWAPs under fixed, a move under transport
    fixed = compile_circuit(qc, connectivity="fixed")
    transport = compile_circuit(qc, connectivity="transport")
    assert fixed.counts()["cz"] > transport.counts()["cz"]  # SWAP overhead
    assert transport.counts()["move"] == 1
    assert transport.duration_us() >= transport.times.move_us
    assert fixed.depth() == len(fixed.moments)


def test_fixed_with_ccz_rejects_nonlocal():
    qc = QuantumCircuit(5)
    qc.ccz(0, 2, 4)
    with pytest.raises(ValueError):
        compile_circuit(qc, connectivity="fixed", use_ccz=True)
