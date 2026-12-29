# Design decisions

One entry per non-obvious decision: what was chosen, what was rejected, why.
Entries are added as milestones land; nothing here is retroactively rewritten
(corrections get a new dated entry).

## D1 — Libraries: Qiskit 2.6.3 + Qiskit Aer 0.18.4, plus a small NumPy statevector engine for training (2026-12-29)

**Chosen.** Qiskit 2.6.3 for circuit construction/transpilation and Qiskit Aer
0.18.4 for noisy simulation (`density_matrix` and `statevector` methods, Kraus
channels). For *training* the QCNN we additionally use a ~200-line NumPy
statevector engine with adjoint-method analytic gradients.

**Rejected.** Cirq/PennyLane (no advantage here and the author knows Qiskit);
training through Qiskit's `Statevector` (per-evaluation overhead of binding and
evolving made finite-difference training at ~150 parameters take tens of
minutes; the brief requires minutes); qiskit-algorithms gradient classes
(deprecated/externalized, unstable interface).

**Why.** Aer gives exact density-matrix simulation with custom Kraus noise and
a fast statevector backend for trajectories. The NumPy engine makes training
fast (adjoint gradients: two passes per state instead of 2×#params) and
transparent. The brief's required consistency test — training simulator and
noisy-evaluation simulator agree on the same circuit — is implemented as a
direct NumPy-engine vs Qiskit/Aer comparison on random circuits.

## D2 — Hamiltonian, boundary conditions, and deterministic ground-state selection (2026-12-29)

**Chosen.** The cluster-Ising model exactly as in Cong et al. Eq. (2), open
boundary conditions (OBC), sign conventions

    H = -J Σ_{i=1..N-2} Z_i X_{i+1} Z_{i+2} - h1 Σ_{i=1..N} X_i - h2 Σ_{i=1..N-1} X_i X_{i+1}

Ground states from sparse exact diagonalization (SciPy `eigsh`) up to N = 15,
cached to disk. The OBC edge-mode degeneracy of the SPT phase (4-fold at the
cluster point) is resolved deterministically by diagonalizing

    H' = H - λ (X_even + X_odd),   λ = 1e-3 · J,

where X_even/X_odd are the products of X over even/odd sites — the generators
of the protecting Z2×Z2 symmetry. They commute exactly with H, so the tilt
changes no eigenvector outside degenerate manifolds; inside a degenerate
manifold it selects the symmetry eigenstate with X_even = X_odd = +1 as the
unique lowest state. Global phase is fixed by making the largest-magnitude
amplitude real and positive. `eigsh` uses a fixed, seed-independent start
vector.

**Rejected.** Periodic boundaries (the Z2×Z2 sublattice symmetry is only
consistent on a ring of even N, while both QCNNs want N divisible by 3 — e.g.
9 and 15 — and both reference papers use OBC); explicit symmetry-breaking edge
pinning fields such as X_1 Z_2 + Z_{N-1} X_N (they gap the edge modes but
explicitly break the protecting symmetry at the boundary, which muddies the
error-tolerance story).

**Why.** OBC matches Cong et al. and Zapletal et al.; the λ-tilt is a pure
tie-breaker inside symmetry-degenerate manifolds, is deterministic, and keeps
the state an exact Z2×Z2 eigenstate. Tests verify: determinism (two runs give
identical vectors), cluster-point stabilizer eigenvalues, and that λ does not
shift non-degenerate states.

## D3 — System sizes (2026-12-29)

- Trainable QCNN: **N = 9, depth d = 2** (9 → 3 → 1 with factor-3 pooling).
  Matches the brief's "training at N = 8 or 9 in minutes". Evaluation of the
  trained model across the phase diagram also at N = 9.
- Error-tolerant QCNN under hardware noise: **N = 15, d = 1** (see D5).
- String-order-parameter baseline: same N as whichever QCNN it is compared to.
- Exact density-matrix simulation: N ≤ 10. Monte Carlo trajectories: N ≤ 15.
- Transition-drift test (critical point → h1 = J as N grows): N = 8..15 by ED.

Rejected: Cong's N = 15, d = 1, 1309-parameter trainable network (the
4^5-parameter fully-connected unitary dominates and is slow to train and
impossible to compile meaningfully; our N = 9, d = 2 network keeps the
translation-invariant conv/pool structure that is the point of a QCNN).

## D4 — Trainable QCNN architecture (2026-12-29)

Translation-invariant, factor-3 pooling (n = 3, as in Cong et al., matching
the 3-body Hamiltonian terms). Per depth level:

- **Convolution:** three staggered brickwork sublayers of a *shared* general
  two-qubit unitary in KAK form (Rz·Ry·Rz on each qubit, then
  RXX·RYY·RZZ, then Rz·Ry·Rz on each qubit — 15 parameters, exactly SU(4) up
  to phase). Sharing one gate per sublayer keeps translation invariance.
- **Pooling:** for each block of 3, a shared general two-qubit unitary from
  each of the two discarded qubits onto the kept qubit (measurement +
  feed-forward replaced by unitaries, as Cong et al. footnote 39 and
  Herrmann et al. do), then the discarded qubits are ignored.
- After d = 2 levels: a general single-qubit unitary (3 parameters) on the
  surviving qubit; readout f = (1 - ⟨Z⟩)/2 ∈ [0, 1].

Loss: MSE against binary labels on the Cong training set — 40 evenly spaced
points on h2 = 0, h1/J ∈ [0, 2], label = inside/outside SPT (critical point
h1 = J), which keeps the classes balanced. Optimizer: L-BFGS-B on adjoint
gradients, multiple random restarts with fixed seeds.

Rejected: Cong's exact parameterization (63-parameter Gell-Mann exponentials;
matrix-exponential gradients are messy and the paper itself says the
restriction/choice of parameterization is a hyperparameter); SPSA (noisier,
less reproducible); training on noisy circuits (extension, per the brief).

## D5 — Error-tolerant QCNN: what is faithful and what differs (2026-12-29)

Zapletal et al.'s construction is, in its constant-depth equivalent form, a
single CZ-brickwork layer U†_N + X-basis measurement of all qubits + a
classical Boolean network (X-error-correcting majority layers, alternating
with Z-error-correcting majority layers in the error-tolerant design).

**Size facts that force a compromise:** their Z-correcting layer at level f
needs bits at distance 7·3^(f-1); one full alternating X+Z pair needs N ≥ 45,
and their published threshold (p_th = 0.054 for symmetry-breaking Z errors on
the ZXZ cluster state) lives at N ~ 405–1215. No density-matrix or statevector
simulation reaches that.

**What we do (three tiers, each labeled in results):**
1. **Faithful-at-our-size:** N = 15, d = 1 X-error-correcting network under
   the full hardware noise model, output averaged over the central surviving
   bits for which the logic window fits. This is their circuit, truncated to
   the depth that fits.
2. **Large-N validation of our logic:** for cluster-state input and iid Pauli
   noise the whole pipeline is Clifford — bit flips are deterministic
   functions of sampled error positions (X_j flips x_{j±1}, Z_j flips x_j).
   We re-derive their threshold at N = 1215 with a pure-NumPy bitstring
   simulation and require agreement with p_th = 0.054. This validates our
   implementation of both logic layers at the sizes the paper actually used.
3. **Bridge:** Pauli-twirl the hardware CZ channel into effective (pX, pY, pZ)
   rates and place the hardware presets against the Zapletal threshold using
   tier 2. Labeled an approximation (twirling discards coherences).

Rejected: MPS simulation at N ~ 1000 under the full hardware noise model
(a tensor-network simulator is explicitly an extension in the brief, and the
hardware noise is not needed to validate the classical logic).

Note: Zapletal et al. apply noise only to the *input state* and treat the QCNN
circuit as noiseless. This project does the opposite (exact input state, noisy
circuit) — that is the new question, and it is stated wherever results appear.

## D6 — Native gate set, compiler scope, and durations (2026-12-29)

Native set: global rotations GR(θ, φ) (all atoms), local Rz(θ) (AC-Stark,
addressed), CZ, optional native CCZ. A layer of arbitrary single-qubit gates
is synthesized as local-Rz layer + global X(π/2) + local-Rz layer + global
X(-π/2) + local-Rz layer (ZYZ with the Y rotation conjugated into Z by global
π/2 pulses), verified by unitary-equivalence tests.

Connectivity models:
- **fixed:** linear chain, CZ only between blockade-radius neighbors
  (adjacent sites); distant pairs via SWAP chains (SWAP = 3 CZ + 1q layers).
- **transport:** any pair may interact; each rearrangement costs a move time.

Durations used by the schedule/idle-noise model (sourced; see the table in
docs/noise-model.md): CZ 270 ns [arXiv:2312.03982], CCZ ≈ 1.44 × CZ time
(ΩT/2π = 1.751 vs 1.215) [arXiv:2304.05420], global 1q rotation ~1 µs
(composite) [arXiv:2112.03923], local Rz(π/2) 5 µs + 3 µs AOD retune
[arXiv:2312.03982], characteristic move ~200 µs [arXiv:2312.03982].

Rejected: Superstaq or other hosted compilers (needs an account/API key,
forbidden by the brief; arXiv:2309.05157 kept as a reference point for what
production neutral-atom compilation does); all-to-all "long-range blockade"
connectivity as in Cong's Methods proposal (real devices do not give
arbitrary-range blockade gates at fixed geometry; our two models bracket it).

## D7 — Noise mechanisms and presets (2026-12-29)

Six named mechanisms, each independently switchable; every number sourced in
docs/noise-model.md. Summary of the key sourced values:

| Mechanism | Key numbers | Source |
|---|---|---|
| CZ error, Pauli bias | total ~0.5% error; bias 2% X, 2% Y, 41% Z, 17% leakage, 38% loss | arXiv:2304.05420 ED Fig. 4 |
| Rydberg decay branching | |r⟩: 89.4% leakage, 5.3%→|1⟩, 5.3%→|0⟩; T1(53S) = 88 µs | arXiv:2304.05420 ED Fig. 3a |
| Atom loss | 0.17%/atom/CZ; background 0.35%/sequence; lost atom reads |1⟩ (dark) | arXiv:2304.05420 Methods |
| Global 1q gates | >99.97% fidelity; acts on every atom incl. idle; ~7e-5 scattering/π | arXiv:2304.05420; arXiv:2112.03923 |
| Local Rz | 99.912% RB | arXiv:2312.03982 ED Fig. 2 |
| Idle decoherence | T1 = 4 s, T2(DD) ≈ 1.5 s, T2* = 4 ms | arXiv:2112.03923 ED Fig. 3 |
| SPAM | prep ~99.5%/qubit, readout 99.83% | arXiv:2304.05420 Methods |
| Amplitude miscalibration | 0.8% shot-to-shot Rabi std (quasi-static) | arXiv:2407.20184 App. B |
| CCZ | 97.9(2)% demonstrated | arXiv:2304.05420 Fig. 4d |

Presets (named after papers, not companies, and explicitly not official device
specifications):
- **evered2023** — arXiv:2304.05420 + arXiv:2312.03982 + arXiv:2112.03923 numbers.
- **graham2022** — arXiv:2112.14589 numbers (Cs platform; CZ ~95.5%
  SPAM-corrected, SPAM 2.5–3%, local Rz 7.5e-3).
- **tsai2025-projected** — optimistic: arXiv:2407.20184 best measured values +
  time-optimal-gate theory limits [arXiv:2202.00903]; labeled a projection.

Lost-atom semantics: the trajectory simulator tracks a per-atom "lost" flag —
a lost atom stops participating in gates (no blockade) and reads out as |1⟩
(dark), per the alkali pushout convention [arXiv:2304.05420 Methods]. The
density-matrix simulator approximates loss as reset-to-|1⟩ (the atom keeps
participating in gates), because a classical loss flag is outside a fixed
2^N Hilbert space. The trajectory simulator is the reference for loss; the
approximation error is measured at small N and reported. All other mechanisms
are exact in both simulators and tested to converge against each other.

## D8 — Reference corrections found during verification (2026-12-29)

All arXiv identifiers in the brief resolved correctly. Two bibliographic
details corrected: arXiv:2303.16395 is Chang, Wang, Jen, Chen (Academia
Sinica), "High-fidelity Rydberg controlled-Z gates with *optimized* pulses",
NJP 25, 123007 (2023) — a theory paper, not an experimental hardware
reference; the Endres-group benchmarking paper is arXiv:2407.20184 (Tsai et
al.), PRX Quantum 6, 010331 (2025).

## D9 — Results and reproducibility format (2026-12-29)

Every experiment: one CLI command reading one YAML config; results written as
`.npz` + a JSON sidecar carrying the resolved config, seed, git commit, and
package versions; figures drawn only from saved results by separate `plot-*`
commands. A `--quick` mode shrinks grids/shots to finish the full pipeline in
under ten minutes. Rejected: pickle (opaque, versioned-code-dependent), HDF5
(extra dependency for no need at these sizes).

## D10 — Trained-QCNN AFM generalization: an honest negative result (2026-12-29)

**Observation.** Trained exactly per Cong et al.'s protocol (40 ground states
on h2 = 0, h1/J ∈ [0, 2], MSE loss), our N = 9 QCNN separates SPT from
paramagnet across the whole (h1, h2) plane, with the finite-size crossover
at h1 ≈ 0.85 on the training line, but assigns *high* output (~0.8) to the
antiferromagnetic phase — it does not reproduce the AFM boundary that
Cong et al. report their trained N = 15 network finds.

**Why.** The exact (analytic) QCNN measures a multiscale string order
parameter, which vanishes in the AFM phase automatically. The training line
h2 = 0 never enters the AFM phase, so nothing in the loss forces the trained
network to pick that particular solution out of the many functions that fit
the line; gradient descent finds one that doesn't reject AFM. All restarts
converge to the same training loss, so this is not an optimization failure.

**What we did and did not do.** We did not add AFM states to the training
set, use AFM points for model selection, or otherwise tune until the plot
looked like the paper's — the brief forbids it and it would change the claim
being tested. The architecture was made *more* Cong-faithful (one pooling
level, multi-qubit fully connected layer on the three survivors, middle-qubit
readout — the FC layer can represent the AFM-rejecting solution, so this is
a trainability result, not an expressivity limit). The limitation is stated
wherever the trained-QCNN phase diagram appears, and the fixed error-tolerant
QCNN (milestone 6), whose output is a multiscale SOP by construction, is the
architecture used for the headline noise results.
