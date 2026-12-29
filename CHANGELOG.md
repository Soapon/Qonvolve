# Changelog

One entry per milestone. Each entry says what was built and what was verified.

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
