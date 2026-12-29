# Walkthrough

This is the guide to understanding the project well enough to defend every
line of it. It goes physics → architecture → modules → figures → the
questions an interviewer is likely to ask, with honest answers.

## 1. The physics, from the Hamiltonian up

### The model

Everything happens in the cluster-Ising chain (Cong et al., Eq. 2), open
boundaries:

    H = -J Σ Z_i X_{i+1} Z_{i+2}  -  h1 Σ X_i  -  h2 Σ X_i X_{i+1}

Three competing terms. The ZXZ "cluster" term alone (h1 = h2 = 0) has a
ground state that is the 1D cluster state — the canonical example of a
symmetry-protected topological (SPT) phase, protected by the Z2 × Z2
symmetry of flipping all even-site or all odd-site spins in the X basis
(`X_even`, `X_odd`; both commute with H). The transverse field h1 favors a
trivial product paramagnet |+…+⟩. The Ising term with h2 < 0 favors
antiferromagnetic (AFM) order in the X basis. Along h2 = 0 the model maps
to free fermions via Jordan–Wigner and the SPT–paramagnet transition is
exactly at h1 = J.

### Why "symmetry-protected" matters operationally

An SPT phase has no local order parameter: no single-site measurement
distinguishes it from the paramagnet. What does distinguish it is the
**string order parameter** (SOP)

    S_ab = Z_a X_{a+1} X_{a+3} … X_{b-1} Z_b

— a *non-local* product. At the cluster point ⟨S⟩ = 1 exactly, because the
string is literally a product of Hamiltonian stabilizers (multiply
K_{a+1} K_{a+3} … K_{b-1} and watch the interior Z's cancel pairwise —
`test_string_order_is_stabilizer_product_at_cluster_point` checks this).
Deep in the paramagnet ⟨S⟩ → 0 because the endpoint Z's have no
expectation in |+…+⟩.

### The problem with measuring the SOP directly

Near the phase boundary ⟨S⟩ decays toward 0 while its projection noise is
maximal, so the shots needed to decide "in phase or not" diverge. Cong et
al.'s Eq. (4) quantifies this: a projective measurement of S is a
Bernoulli trial with p = (⟨S⟩+1)/2, and deciding p > 1/2 at 95% confidence
needs M = 1.96²/(arcsin√p − arcsin√½)² shots. The QCNN's entire reason to
exist is to reduce that M: its output is effectively a *sum of many SOPs*
(a "multiscale" SOP) measured simultaneously, which stays sharp closer to
the boundary.

### The edge-mode trap (and why decisions.md D2 exists)

With open boundaries the SPT phase hosts edge modes: at the cluster point
the ground manifold is 4-fold degenerate (N−2 bulk stabilizers for N
qubits ⇒ 2 free logical qubits at the edges). A sparse eigensolver handed
a degenerate manifold returns an arbitrary vector from it — different runs,
different libraries, different states. We make the choice deterministic by
diagonalizing H − λ(X_even + X_odd) with λ = 10⁻³: the tilt commutes with
H exactly, so it changes nothing outside degenerate manifolds and inside
them selects the (+1, +1) symmetry eigenstate. Interview point: this is a
*tie-break*, not a perturbation — verify with the test that doubles λ and
gets the same non-degenerate states.

## 2. The two QCNNs

### Trained QCNN (`qcnn.py`, `training.py`)

Translation-invariant convolution (three brickwork sublayers of one
*shared* 15-parameter two-qubit unitary in KAK form), factor-3 pooling
(shared two-qubit unitaries coupling the discarded qubits into the kept
middle qubit, then the discarded qubits are never touched again — pooling
by deferred measurement), a multi-qubit fully connected layer on the three
survivors, readout f = (1 − ⟨Z⟩)/2 on the middle survivor. Trained exactly
as in Cong et al.: 40 ground states on h2 = 0, labels = in/out of SPT,
MSE loss — but with L-BFGS-B on *adjoint-method* analytic gradients
instead of finite differences, which is what makes training take ~2.5
minutes instead of hours.

**Honest result you must be able to discuss** (decisions.md D10): trained
only on the h2 = 0 line, the network separates SPT from paramagnet across
the whole plane but does *not* reject the AFM phase. All restarts reach
the same loss, so it is not an optimization failure: the training line
never enters the AFM phase, so infinitely many functions fit the data and
gradient descent picks one that happens to stay high on AFM states. The
*fixed* QCNN (below) rejects AFM by construction because its output is a
multiscale SOP, which vanishes there. Lesson: the celebrated
generalization of QCNNs to unseen phases is a property of the *solution
Cong et al. found*, not of the training problem.

### Error-tolerant QCNN (`etqcnn.py`)

Zapletal et al.'s fixed (zero-parameter) construction, used here in its
constant-depth form:

1. quantum part: CZ on every bond (the cluster "disentangler" U†_N — two
   parallel gate layers, period), then measure every qubit in the X basis;
2. classical part: a Boolean network on the measured bits —
   an X-error-correcting layer (5-bit AND/XOR majority on syndromes) and,
   in the error-tolerant variant, alternating 3-bit majority layers that
   remove symmetry-breaking (Z-type) syndromes.

Intuition: U†_N maps the ideal cluster state to |+…+⟩, so every measured
bit is 0; an X error on site j flips bits j±1 (a syndrome pair), a Z error
flips bit j. The logic layers are exactly a classical decoder for these
syndromes, coarse-graining by 3 per layer like an RG step. Symmetry-
preserving (X) errors are corrected at *any* rate ≠ 1/2; symmetry-breaking
(Z) errors are corrected only below a threshold p_th = 0.054.

Two implementation facts worth volunteering in an interview:

- Our Boolean layer is validated against the *paper's own numbers*: the
  analytic recursion p_f = p²(3−2p) for X noise and the 0.054 threshold,
  reproduced at N = 1215 with a pure-NumPy Clifford simulation
  (`cluster_noisy_bits`) — the quantum part is Clifford there, so bit
  flips are deterministic functions of sampled error locations.
- The "unitary form" (used for the CCZ compilation study) is generated
  *mechanically* from the Boolean network by the deferred-measurement
  principle — every XOR term becomes an X-controlled Z, every AND term an
  X-controlled-controlled Z — so the two forms agree as operators to
  1e-15. We first tried to transcribe the circuit from Cong's Fig. 2b
  description and got a construction that passed the fixed-point test but
  failed single-error correction; deriving it from the validated logic
  removed the ambiguity. (Good interview story about testing.)

### Size honesty

Zapletal's alternating design needs N ≥ 45 for even one X+Z layer pair and
N ~ 400+ for genuine threshold physics. At our simulable sizes (N ≤ 15)
only the d = 1 X-correcting layer fits. So: hardware-noise results use the
faithful d = 1 network at N = 15; the alternating design and threshold are
validated at N = 1215 where the Clifford fast path applies; and the
threshold marker on the noise-sweep figure comes from a stated first-order
mapping (`effective_bitflip_probability`) between our circuit-level noise
and their input-error probability.

## 3. The compiler (`compiler.py`)

Native set: global R(θ, φ) pulses (every atom), local Rz (AC-Stark,
addressed), CZ, optional native CCZ. The key synthesis identity:

    Ry(θ) = Rx(π/2) · Rz(−θ) · Rx(−π/2)

so an arbitrary layer of single-qubit gates = local-Rz layer → global
X(−π/2) → local-Rz layer → global X(π/2) → local-Rz layer (ZYZ with the Y
conjugated into Z). An idle atom gets zero local angles and the two global
pulses cancel on it — but it *was* driven, and the noise model charges it.
That is the whole point of modeling global pulses honestly.

Connectivity: `fixed` = linear array, nearest-neighbor CZ, SWAPs inserted
by deterministic SABRE routing (the final qubit permutation is recorded
and undone at readout); `transport` = any pair may interact, at ~200 µs
per rearrangement step. Compilation is verified by unitary equivalence up
to global phase for every option (full operator ≤ 10 qubits, random
statevector probes above).

## 4. The noise model (`noise.py`, `noisysim.py`)

Seven switchable mechanisms, every number sourced (docs/noise-model.md).
The two headline physics inputs: the Evered et al. CZ error budget —
**2% X, 2% Y, 41% Z, 17% leakage, 38% atom loss** — and the alkali readout
convention that **a lost atom reads |1⟩** (dark). Loss is therefore not a
depolarizing-like nuisance: it is a biased, state-destroying event that
the measurement misreports.

Two simulators implement the same model: Monte Carlo statevector
trajectories (reference: per-atom loss flags, per-shot quasi-static
amplitude error) and Qiskit Aer density matrices (exact in expectation;
loss approximated as reset-to-|1⟩; miscalibration Gauss–Hermite-averaged).
They are tested to agree on every mechanism that is exact in both.

## 5. The figures and how to read them

Each experiment is one `qonvolve run --config configs/exp-….yaml` plus one
`qonvolve plot` from the saved data; every figure caption states that the
input states are exact and noise acts on the circuit only.

- **exp-phase-diagram** — six panels at N = 9. Compare the trained QCNN's
  failure to darken the AFM region with the ET-QCNN and SOP panels; the
  preset panels show how much contrast today's hardware would keep.
- **exp-noise-sweep** — classification margin vs a scale factor on every
  evered2023 rate, ET-QCNN vs SOP baseline at N = 15, with preset markers
  and the (mapped) Zapletal threshold.
- **exp-error-budget** — same sweep, one mechanism at a time. This is the
  "which error mechanism limits it" answer.
- **exp-compilation** — native gate counts/durations and noisy margin for
  the constant-depth form vs the unitary form under fixed/transport/CCZ.
- **exp-sample-complexity** — Cong Eq. (4) shots-to-decide vs h1
  approaching the critical point, QCNN vs SOP, ideal and noisy.

## 6. Questions an interviewer will ask — with honest answers

**"Why is the quantum part of your main QCNN only two gate layers? Isn't
that trivial?"** — Deliberately not: that *is* Zapletal et al.'s
construction, and it is the right comparison point for hardware because
constant quantum depth is precisely why it tolerates realistic noise. The
deeper unitary form is in the compilation experiment, and it loses more
margin under the same noise. But yes: at d = 1, N = 15, the quantum
content is modest, and the QCNN-vs-SOP margin curves are close — the QCNN
advantage at these sizes is in sample complexity near the boundary, not
in raw noise robustness.

**"Your trained QCNN fails on the AFM phase. Why did you publish that?"**
— Because it's true, reproducible (all restarts), and informative: it
shows the inductive-bias dependence of a much-quoted generalization
claim. The repository separates what the architecture can represent
(the FC layer can express the AFM-rejecting solution) from what training
on the solvable line actually finds.

**"Is the noise model calibrated to a real device?"** — No. It is built
from published numbers of specific papers, each cited next to its value,
with assumptions labeled. The presets are named after papers, not
companies, and are not device specifications. Known omissions are listed
in docs/noise-model.md (crosstalk, correlated two-qubit Paulis, leakage
dynamics, the lost-atom partner phase).

**"Why N = 9 and 15? Those are tiny."** — Exact density matrices and
statevector trajectories cap out there on a laptop. The brief of this
project is circuit-level noise with correct loss semantics, which tensor
networks don't give cheaply. The N = 1215 Clifford validation shows the
classical network is right at scale; what is missing is hardware noise at
scale — listed as the main follow-up (MPS/Pauli-propagation simulator).

**"How do you know your simulators are right?"** — Zero-noise equals the
ideal circuit exactly; trajectories converge to the density matrix;
channels are CPTP by test; each mechanism's switch removes it exactly;
the training engine matches Qiskit to 1e-10; the compiled circuits are
unitarily equivalent to their sources; the ET network reproduces two
independent published numbers (the X-noise recursion and the 0.054
threshold).

**"What's the single biggest weakness?"** — The bridge between our
circuit-level noise and Zapletal's input-noise threshold is a first-order
scalar mapping, honest but crude; and the error-tolerant design proper
(alternating layers) is never run under hardware noise because it does
not fit below N = 45. Both are stated wherever they matter.
