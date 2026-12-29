# Changelog

One entry per milestone. Each entry says what was built and what was verified.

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
