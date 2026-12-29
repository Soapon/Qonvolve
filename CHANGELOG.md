# Changelog

One entry per milestone. Each entry says what was built and what was verified.

## Milestone 7 — experiments and figures (2026-12-29)

- Built the five experiments (phase diagram, noise-scale sweep, error
  budget, compilation choices, sample complexity), each one `run` command
  saving provenance-stamped data and one `plot` command drawing from saved
  data only, with quick-mode overrides; `scripts/reproduce.ps1`
  regenerates everything (-Quick < 10 min).
- Full-size results: ET-QCNN keeps 0.76/0.79 margin at `evered2023` rates
  (N = 15); margin halves at ≈5–6× and vanishes at ≈30× today's rates;
  limiting mechanisms at 10× are amplitude miscalibration (0.39) and atom
  loss (0.47), idle decoherence negligible (0.79); native CCZ recovers
  the unitary form to 0.55 vs 0.56 (constant-depth) at published rates
  with 5× fewer entangling gates.

## Milestone 8 — documentation, CI, reproduction (2026-12-29)

- MkDocs site (material + mkdocstrings API reference, one page per
  experiment, commands reference) deployed to gh-pages by the docs
  workflow; CI workflow runs ruff + the fast test suite (both green).
- Clean-checkout validation: fresh clone → fresh venv → 56/56 fast tests →
  quick reproduction end-to-end; retraining reproduced the identical loss
  (0.03441), confirming bit-level determinism.
- README rewritten around the saved results; badges, repo description and
  topics set. GitHub Pages activates when the repository is made public.

## Milestone 6 — error-tolerant QCNN (2026-12-29)

- Built `qonvolve.etqcnn`: Zapletal et al.'s fixed QCNN in its
  constant-depth form (CZ-brickwork disentangler + X-basis measurement +
  classical Boolean network: X-correcting layers with the exact 5-bit
  AND/XOR update, Z-correcting majority layers, alternating = error-
  tolerant) and in a unitary deferred-measurement form constructed
  mechanically from the Boolean layer (CxZ and CxCxZ gates, i.e. native
  CCZ material) so the two are operator-identical; plus the Clifford
  fast path for cluster-state + Pauli noise at N = 1215 and the analytic
  recursions/threshold from the paper.
- Verified (9 tests): exact operator identity between the two forms;
  y = 1 exactly on the cluster state; every single-site X error corrected
  at the N = 15 central output; SPT/paramagnet/AFM separation (the fixed
  network rejects AFM, closing the trained network's D10 gap); simulated
  X-noise output matches the analytic recursion at N = 1215; Z-error
  threshold behavior straddles p_th and the fixed point solves to 0.054;
  noisy end-to-end pipeline agrees with the exact value at zero noise.
- Compile report (N = 15, d = 1): fixed 155 CZ / 3.3 ms; transport CZ-only
  56 CZ + 42 moves / 9.4 ms; transport + native CCZ 20 CZ + 6 CCZ / 2.4 ms.

## Milestone 5 — noise model and simulators (2026-12-29)

- Built `qonvolve.noise` (seven switchable mechanisms with sourced
  parameters; presets `evered2023`, `graham2022`, `tsai2025-projected`;
  global scale factor on all rates) and `qonvolve.noisysim` (Monte Carlo
  trajectory simulator with exact atom-loss semantics and per-shot
  quasi-static miscalibration — the reference implementation — plus a
  Qiskit Aer density-matrix simulator with inline Kraus channels,
  reset-to-dark loss approximation, and Gauss-Hermite miscalibration
  averaging). Wrote `docs/noise-model.md` with the full sourced table,
  labeled assumptions, and the list of effects left out.
- Verified (14 tests): all custom channels CPTP; zero noise reproduces the
  ideal compiled circuit exactly in both simulators; trajectories converge
  to the density matrix on the mechanisms exact in both; each mechanism
  changes the state when on and restores the ideal state exactly when off;
  lost atoms read dark (|1⟩); readout flips act; trajectories are
  seed-deterministic.

## Milestone 4 — neutral-atom compiler (2026-12-29)

- Built `qonvolve.compiler`: compilation of arbitrary circuits to the native
  set {global R(θ,φ) pulses, local Rz, CZ, optional native CCZ}, with
  single-qubit layers synthesized as local-Rz layers sandwiching global
  ±π/2 pulses (ZYZ + conjugation identity, so idle atoms are driven by the
  global pulses — the exposure the noise model charges); fixed-array
  (nearest-neighbor CZ, deterministic SABRE routing with recorded final
  permutation) and transport (all-to-all with per-layer move cost)
  connectivity; a sourced duration model; and the `compile-report` command.
- Verified (11 tests): unitary equivalence up to global phase for random
  circuits, CCZ circuits (native and decomposed), and the real trained QCNN,
  under both connectivities; compiled output contains only native gates;
  global pulses act on every atom; SWAP overhead and move accounting behave
  as expected; non-local CCZ under fixed connectivity is rejected.
- First numbers (trained QCNN, N = 9): fixed = 156 CZ, 4.1 ms; transport =
  144 CZ + 36 moves, 11.0 ms — transport trades SWAPs for slow rearrangement.

## Milestone 3 — trainable QCNN (2026-12-29)

- Built `qonvolve.fastsim` (NumPy statevector engine: elementary gates,
  composed parameter blocks, batched adjoint gradients — one backward sweep
  per loss evaluation), `qonvolve.qcnn` (translation-invariant conv/pool
  QCNN with a multi-qubit fully connected layer, Qiskit export), and
  `qonvolve.training` (Cong et al. protocol: 40 ground states on h2 = 0,
  MSE loss, L-BFGS-B with fixed-seed restarts). `train-qcnn` CLI command;
  full training at N = 9 takes ~2.5 minutes.
- Verified: engine matches Qiskit exactly (states and expectations);
  block-composed and elementary forms agree; adjoint gradients match finite
  differences including shared parameters; training is deterministic;
  trained model classifies the fixed-point states correctly and crosses
  over monotonically at h1 ≈ 0.85 (N = 9 finite-size position), with
  92.5% training accuracy (all restarts on the same loss plateau).
- Honest negative result (docs/decisions.md D10): trained on the h2 = 0
  line only, the network does not reject the antiferromagnetic phase —
  nothing in Cong's training protocol forces the multiscale-string-order
  solution at this size and ansatz.

## Milestone 2 — ground states and string order parameter (2026-12-29)

- Built `qonvolve.model`: the open-boundary cluster-Ising Hamiltonian
  (Cong et al. Eq. 2), deterministic sparse exact diagonalization up to
  N = 15 with the Z2×Z2 tie-break selection rule, a disk cache keyed on
  every physics input, the string order parameter
  S_ab = Z_a X_{a+1} X_{a+3} … X_{b−1} Z_b, and the `precompute-grid`
  CLI command (561-point N = 9 grid cached).
- Built `qonvolve.io`: YAML config loading and result saving with full
  provenance (resolved config, seed, git commit, package versions).
- Verified by tests: cluster-point energy −J(N−2) and all bulk stabilizers
  +1; ⟨S⟩ = 1 at the cluster point and < 0.05 deep in the paramagnet;
  the energy-curvature peak along h2 = 0 drifts monotonically toward the
  exact critical point h1 = J as N grows (0.525 → 0.675 for N = 8 → 14);
  bit-identical determinism of ground states incl. the quasi-degenerate
  AFM regime; the tie-break field leaves non-degenerate states unchanged.

## Milestone 1 — project setup and design (2026-12-29)

- Verified all literature references against arXiv (all identifiers from the
  project brief resolved correctly; the Endres-group benchmarking paper is
  arXiv:2407.20184, PRX Quantum 6, 010331 (2025)).
- Ran an additional prior-work search over papers citing Cong et al. and
  Zapletal et al.; no paper found that combines QCNN phase recognition,
  compilation to neutral-atom native gates, and a realistic neutral-atom
  noise model. See `docs/decisions.md` for the closest prior work.
- Set up the repository: installable package layout, pinned dependencies
  (Qiskit 2.6.3, Qiskit Aer 0.18.4, Python 3.11), MIT license, CITATION.cff.
- Wrote `docs/decisions.md` with the design: system sizes, library choice,
  both QCNN implementations, compiler scope, and the noise mechanisms with
  sourced parameter values.
