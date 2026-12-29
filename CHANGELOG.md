# Changelog

One entry per milestone. Each entry says what was built and what was verified.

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
