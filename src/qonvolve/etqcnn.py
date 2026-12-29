"""The error-tolerant (fixed, non-trained) QCNN of Zapletal et al.

Two equivalent forms are implemented (PRResearch 6, 033111 (2024)):

1. **Constant-depth form** (what Zapletal et al. actually simulate, their
   Fig. 1c): the quantum part is only the cluster disentangler U†_N — CZ on
   every bond, two parallel layers — followed by an X-basis measurement of
   all N qubits; *all* convolution/pooling beyond that is a classical
   Boolean network G(x) on the measured bits.
2. **Unitary form**: the same network with all pooling measurements
   deferred (CxZ = H·CZ·H and CxCxZ = H⊗2·CCZ·H⊗2 gates writing the
   corrections coherently onto the kept qubits), constructed mechanically
   from the Boolean layer so the two forms are operator-identical. It
   contains native CCZ material and is what the CZ-vs-CCZ compilation
   experiment uses; under hardware noise it is *deeper*, so comparing the
   forms shows what the constant-depth trick buys.

Classical network (exact gate-level logic, validated against the paper's
analytic recursions in tests):

- X-error-correcting layer f (s = 3^(f-1)):
      x'_j = (x_{j-4s} AND x_{j-2s}) XOR x_{j-2s} XOR x_j XOR x_{j+2s}
             XOR (x_{j+2s} AND x_{j+4s})
  then keep every third bit. Corrects isolated symmetry-preserving (X)
  errors; concentrates symmetry-breaking (Z) syndromes.
- Z-error-correcting layer f: 3-bit majority at spacing 7·3^(f-1), then
  keep every third bit. Removes isolated Z syndromes.
- Error-tolerant network: alternate X- and Z-correcting layers (threshold
  p_th = 0.054 for pure Z noise on the ZXZ cluster state). The all-X
  network (Cong-style) fails for any Z-error rate.

Sizes: layer f needs bits out to 4·3^(f-1) (X) or 7·3^(f-1) (Z) from each
kept position, so at N = 9/15 only d = 1 X-correction fits fully — results
at hardware sizes say so explicitly. The classical network itself is
validated at N = 1215 with the Clifford fast path below.

Site conventions match qonvolve.model (0-indexed chain, N odd for a center
site c = (N-1)/2; kept positions after layer f are c + k·3^f).
"""

from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit

# ---------------------------------------------------------------------------
# Quantum parts
# ---------------------------------------------------------------------------


def build_disentangler(n_sites: int) -> QuantumCircuit:
    """U†_N: CZ on every bond (CZs commute; scheduled as two brickwork rows).

    Maps the (edge-pinned) cluster state to |+...+>; equals its own inverse.
    """
    qc = QuantumCircuit(n_sites)
    for start in (0, 1):
        for i in range(start, n_sites - 1, 2):
            qc.cz(i, i + 1)
    return qc


def build_constant_depth_circuit(n_sites: int) -> QuantumCircuit:
    """Constant-depth ET-QCNN quantum part: U†_N then H on every qubit, so a
    computational measurement afterwards is the X-basis measurement."""
    qc = build_disentangler(n_sites)
    for q in range(n_sites):
        qc.h(q)
    return qc


def kept_positions(n_sites: int, level: int) -> list[int]:
    """Positions surviving ``level`` pooling layers: c + k·3^level, centered."""
    if n_sites % 2 == 0:
        raise ValueError("the error-tolerant QCNN needs odd N (centered outputs)")
    center = (n_sites - 1) // 2
    step = 3**level
    out = [center]
    k = 1
    while center + k * step < n_sites or center - k * step >= 0:
        if center + k * step < n_sites:
            out.append(center + k * step)
        if center - k * step >= 0:
            out.insert(0, center - k * step)
        k += 1
    return out


def build_unitary_form(n_sites: int, depth: int = 1) -> QuantumCircuit:
    """The unitary (deferred-measurement) form of the X-correcting network.

    Constructed mechanically from the Boolean layer via the deferred
    measurement principle, so it is *exactly* equivalent to
    ``build_constant_depth_circuit`` + ``run_classical_network(...,
    alternating=False)`` (an operator identity, enforced by tests). The
    X-correcting update

        x'_p = x_p XOR x_{p-2s} XOR x_{p+2s}
               XOR (x_{p-4s} AND x_{p-2s}) XOR (x_{p+2s} AND x_{p+4s})

    becomes, acting coherently on the post-U†_N state: flipping the X
    eigenvalue of qubit p is applying Z_p, so each XOR term is an
    X-controlled Z (H·CZ·H on the control) and each AND term an
    X-controlled-controlled Z (H⊗2·CCZ·H⊗2 on the controls) — exactly the
    CxZ / CxCxZ gates Zapletal et al. list for their pooling unitaries
    QEC~_f. All gates within a level commute (diagonal in X on controls and
    Z on targets, which are disjoint sets).

    Gates are emitted only for kept positions whose full window fits the
    chain — the same masking as the classical network. The circuit ends
    with H on every qubit, so a terminal computational measurement realizes
    all deferred X-basis measurements; the readout qubits are the central
    kept positions. Contains native CCZ material (two per corrected
    position per level) — this is the circuit the CZ-vs-CCZ compilation
    experiment uses.
    """
    qc = build_disentangler(n_sites)
    for f in range(1, depth + 1):
        s = 3 ** (f - 1)
        for p in kept_positions(n_sites, f):
            window = [p - 4 * s, p - 2 * s, p, p + 2 * s, p + 4 * s]
            if window[0] < 0 or window[-1] >= n_sites:
                continue
            a, b, _, d, e = window
            # XOR x_{p-2s} and x_{p+2s}: X-controlled Z onto p.
            for ctrl in (b, d):
                qc.h(ctrl)
                qc.cz(ctrl, p)
                qc.h(ctrl)
            # AND terms: X-controlled-controlled Z onto p.
            for c1, c2 in ((a, b), (d, e)):
                qc.h(c1)
                qc.h(c2)
                qc.ccz(c1, c2, p)
                qc.h(c1)
                qc.h(c2)
    for q in range(n_sites):
        qc.h(q)
    return qc


# ---------------------------------------------------------------------------
# Classical network
# ---------------------------------------------------------------------------


def x_correct_bits(
    bits: np.ndarray, valid: np.ndarray, positions: list[int], level: int
) -> tuple[np.ndarray, np.ndarray]:
    """One X-error-correcting layer on full-length bit arrays.

    bits: (shots, N) uint8 in chain positions; valid: (N,) bool mask of
    positions whose bits are meaningful. Returns updated (bits, valid) with
    values written at the ``positions`` kept by this layer.
    """
    s = 3 ** (level - 1)
    n = bits.shape[1]
    new_bits = bits.copy()
    new_valid = np.zeros(n, dtype=bool)
    for p in positions:
        window = [p - 4 * s, p - 2 * s, p, p + 2 * s, p + 4 * s]
        if window[0] < 0 or window[-1] >= n or not all(valid[w] for w in window):
            continue
        a, b, c, d, e = (bits[:, w] for w in window)
        new_bits[:, p] = (a & b) ^ b ^ c ^ d ^ (d & e)
        new_valid[p] = True
    return new_bits, new_valid


def z_correct_bits(
    bits: np.ndarray, valid: np.ndarray, positions: list[int], level: int
) -> tuple[np.ndarray, np.ndarray]:
    """One Z-error-correcting layer: majority vote at spacing 7·3^(level-1)."""
    s = 7 * 3 ** (level - 1)
    n = bits.shape[1]
    new_bits = bits.copy()
    new_valid = np.zeros(n, dtype=bool)
    for p in positions:
        lo, hi = p - s, p + s
        if lo < 0 or hi >= n or not (valid[lo] and valid[p] and valid[hi]):
            continue
        a, b, c = bits[:, lo], bits[:, p], bits[:, hi]
        new_bits[:, p] = (a & b) | (b & c) | (a & c)
        new_valid[p] = True
    return new_bits, new_valid


def run_classical_network(
    bits: np.ndarray, depth: int, alternating: bool
) -> tuple[np.ndarray, list[int]]:
    """Apply ``depth`` logic layers to measured X-basis bits.

    alternating=True: X-correct on odd layers, Z-correct on even layers
    (the error-tolerant design); alternating=False: all layers X-correcting
    (the Cong-style design, not tolerant to symmetry-breaking errors).

    Returns (output bits, output positions): the (shots, m) bits at the
    surviving central positions whose logic windows fit entirely inside the
    chain — positions whose windows fall off the edge are dropped, and the
    caller reports m.
    """
    n = bits.shape[1]
    valid = np.ones(n, dtype=bool)
    work = bits.astype(np.uint8)
    for f in range(1, depth + 1):
        positions = kept_positions(n, f)
        if alternating and f % 2 == 0:
            work, valid = z_correct_bits(work, valid, positions, f)
        else:
            work, valid = x_correct_bits(work, valid, positions, f)
    out_positions = [p for p in kept_positions(n, depth) if valid[p]]
    if not out_positions:
        raise ValueError(
            f"no output position has a full logic window at N={n}, depth={depth}"
        )
    return work[:, out_positions], out_positions


def network_output(bits: np.ndarray, depth: int, alternating: bool) -> float:
    """y = mean over shots and surviving positions of (1 - 2·bit), Eq. (5).

    y -> 1 deep in the ZXZ SPT phase, y -> 0 outside it.
    """
    out, _ = run_classical_network(bits, depth, alternating)
    return float(np.mean(1.0 - 2.0 * out.astype(float)))


# ---------------------------------------------------------------------------
# Clifford fast path: cluster state + iid Pauli noise at large N
# ---------------------------------------------------------------------------


def cluster_noisy_bits(
    n_sites: int,
    p_x: float,
    p_y: float,
    p_z: float,
    shots: int,
    seed: int,
) -> np.ndarray:
    """X-basis measurement bits of U†_N E(|cluster>), sampled exactly.

    For the cluster state everything is Clifford: U†_N maps the ideal state
    to an X-basis product state (interior bits deterministically 0; the two
    edge bits are random but equal, from the symmetry-sector choice of
    docs/decisions.md D2), and errors flip bits deterministically after
    conjugation through U†_N:  X_j flips x_{j±1}; Z_j flips x_j; Y_j both.
    This reproduces Zapletal et al.'s N ~ 1215 simulations in NumPy and is
    what validates the classical network against their published numbers.
    """
    rng = np.random.default_rng(seed)
    bits = np.zeros((shots, n_sites), dtype=np.uint8)
    edge = rng.integers(0, 2, size=shots, dtype=np.uint8)
    bits[:, 0] = edge
    bits[:, -1] = edge

    r = rng.random((shots, n_sites))
    x_err = r < p_x
    y_err = (r >= p_x) & (r < p_x + p_y)
    z_err = (r >= p_x + p_y) & (r < p_x + p_y + p_z)

    flips = np.zeros((shots, n_sites), dtype=np.uint8)
    xy = x_err | y_err
    flips[:, :-1] ^= xy[:, 1:].astype(np.uint8)  # X/Y at j flips x_{j-1}
    flips[:, 1:] ^= xy[:, :-1].astype(np.uint8)  # X/Y at j flips x_{j+1}
    flips ^= (y_err | z_err).astype(np.uint8)  # Y/Z at j flips x_j
    return bits ^ flips


# ---------------------------------------------------------------------------
# Analytic recursions from the paper (for validation and threshold marking)
# ---------------------------------------------------------------------------


def x_layer_syndrome_recursion(p: float) -> float:
    """p_f = p^2 (3 - 2p): X-syndrome density after one X-correcting layer."""
    return p * p * (3.0 - 2.0 * p)


def f_x(p: float) -> float:
    """Z-syndrome growth through an X-correcting layer (Zapletal Eq. fx)."""
    return p**3 + p * (1.0 - p) ** 2 * (3.0 - 2.0 * p + 4.0 * p * p)


def f_z(p: float) -> float:
    """Z-syndrome removal by a majority layer (Zapletal Eq. fz)."""
    return p * p * (3.0 - 2.0 * p)


def z_error_threshold() -> float:
    """Fixed point of f_z(f_x(p)): p_th = 0.054 (paper's value), by bisection."""
    lo, hi = 1e-4, 0.4
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        # Below threshold the two-layer map contracts toward 0.
        q = mid
        for _ in range(200):
            q = f_z(f_x(q))
        if q < 1e-6:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def y_from_syndrome(p: float) -> float:
    """y = 1 - 4 p (1 - p): output vs X-syndrome density (cluster input)."""
    return 1.0 - 4.0 * p * (1.0 - p)
