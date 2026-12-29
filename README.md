# Qonvolve

[![tests](https://github.com/Soapon/Qonvolve/actions/workflows/ci.yml/badge.svg)](https://github.com/Soapon/Qonvolve/actions/workflows/ci.yml)
[![docs](https://github.com/Soapon/Qonvolve/actions/workflows/docs.yml/badge.svg)](https://github.com/Soapon/Qonvolve/actions/workflows/docs.yml)

**If you run a quantum convolutional neural network (QCNN) for quantum
phase recognition on a gate-based neutral-atom quantum computer — compiled
to the hardware's native gates and subject to its real error mechanisms —
how well does it still work, and which error mechanism limits it?**

This repository answers that question by simulation: the cluster-Ising
phase-recognition task of Cong, Choi & Lukin [1], both a trained QCNN and
the error-tolerant fixed QCNN of Zapletal, McMahon & Hartmann [3], compiled
to a neutral-atom native gate set (global pulses, local Rz, CZ, optional
native CCZ) and simulated under a circuit-level noise model whose every
parameter is sourced from published hardware papers. To our knowledge it is
the first open simulation combining these three ingredients (prior-work
search documented in [docs/decisions.md](docs/decisions.md)).

![Noise sweep](docs/figures/exp-noise-sweep.png)

*Headline figure: classification margin (SPT vs paramagnet, N = 15) for
the error-tolerant QCNN and the string-order baseline, vs a scale factor
multiplying every error rate of the `evered2023` preset. Input ground
states are exact; noise acts on the circuit only. Regenerate:
`qonvolve run/plot --config configs/exp-noise-sweep.yaml`.*

## Main findings

- **It works at today's published error rates.** At the rates of the best
  published Rb-array numbers (preset `evered2023`: 99.52% CZ, 99.83%
  readout, 0.17% loss/CZ, 0.8% shot-to-shot Rabi noise), the error-tolerant
  QCNN at N = 15 keeps a classification margin of **0.76 of an ideal
  0.79** — about 95%. The margin halves at ≈5–6× today's rates and
  vanishes at ≈30×; a `graham2022`-class machine (CZ ≈ 95.5%) sits at
  ≈9× on this axis with ≈30% of the ideal margin left.
- **The limiting mechanisms are atom loss and pulse-amplitude
  miscalibration, not gate Pauli noise.** With one mechanism enabled at a
  time, at 10× today's rates the margin is 0.39 (miscalibration, a
  *coherent* quasi-static error) and 0.47 (atom loss, which reads out as
  a dark |1⟩), vs ≥0.71 for every other mechanism; idle decoherence is
  negligible for this constant-depth circuit (0.79 at 10×).
- **Constant quantum depth is the whole game, and native CCZ nearly
  substitutes for it.** The deferred-measurement (unitary) form of the
  same network loses margin fast when decomposed to CZ-only (0.44 vs 0.56
  at published rates, N = 9); keeping its X-basis Toffolis as native CCZ
  recovers almost everything (0.55) with 5× fewer entangling gates
  (N = 15 counts: 20 CZ + 6 CCZ vs 155 CZ). Transport removes SWAP
  overhead but costs ~200 µs per rearrangement, so fixed arrays finish
  these shallow circuits sooner.
- **An honest negative result on trainable QCNNs** (docs/decisions.md,
  D10): trained exactly per Cong et al.'s protocol (40 ground states on
  the h2 = 0 line), our N = 9 network separates SPT from paramagnet
  across the whole phase diagram but does **not** reject the
  antiferromagnetic phase — nothing in the training line forces the
  multiscale-string-order solution. The fixed QCNN rejects AFM by
  construction. The celebrated off-line generalization is a property of
  the solution, not of the training problem.
- **The sample-complexity advantage is real and survives noise.**
  Approaching the critical point along h2 = 0 at N = 15 (Cong et al.'s
  Eq. 4 metric, 95% confidence): at h1 = 0.95 the QCNN needs **62 shots
  vs 532** for direct string-order measurement ideally (8.5×), and
  **71 vs 680** under `evered2023` noise (9.6×) — the advantage *grows*
  toward the boundary (2× at h1 = 0.5) and is essentially untouched by
  today's noise level. Details in
  [the experiment page](docs/experiments/sample-complexity.md).

## What is replicated and what is new

Replicated (with tests against the papers' own numbers): the cluster-Ising
phase diagram and string order parameter of [1]; training on the solvable
line per [1]; Zapletal et al.'s classical decoding network, validated at
N = 1215 against their analytic X-noise recursion and their symmetry-
breaking error threshold p_th = 0.054 [3]; the measurement-deferred
constant-depth equivalence [2, 3].

New: compilation of both QCNNs to neutral-atom native gates with verified
unitary equivalence; a seven-mechanism circuit-level noise model built
from sourced numbers (CZ error *budget* with its Z/loss bias [arXiv:2304.05420],
dark-|1⟩ lost-atom readout, global pulses hitting idle atoms, quasi-static
amplitude noise [arXiv:2407.20184]); and the resulting noise, budget,
compilation and sample-complexity results above.

## Reproduce

```powershell
python -m venv .venv
.venv\Scripts\pip install -e .[dev]
.venv\Scripts\python -m pytest -m "not slow"   # 56 tests, ~2.5 min

.\scripts\reproduce.ps1 -Quick   # every figure at reduced size, < 10 min
.\scripts\reproduce.ps1          # full size, ~55 min on a laptop CPU
```

Every experiment is one `qonvolve run --config configs/exp-….yaml` that
saves data with its resolved configuration, seed, git commit and package
versions attached, and one `qonvolve plot` that draws the figure from the
saved data only. Determinism is tested; a clean checkout reproduces the
training loss bit-for-bit. All commands are documented with expected
output in [docs/commands.md](docs/commands.md).

## Documentation

The full documentation (experiment pages, noise model with the sourced
parameter table, a physics walkthrough, design decisions, API reference)
is built from `docs/` by MkDocs and deployed to GitHub Pages by the docs
workflow. *(The repository is currently private; GitHub Pages activates
when it is made public — the `gh-pages` branch is already deployed.)*
Start at [docs/index.md](docs/index.md), or read in-repo:

- [docs/noise-model.md](docs/noise-model.md) — every mechanism, every
  number with its citation, assumptions labeled, omissions listed.
- [docs/walkthrough.md](docs/walkthrough.md) — Hamiltonian → figures,
  module by module, with the hard interview questions answered honestly.
- [docs/decisions.md](docs/decisions.md) — what was chosen, what was
  rejected, why (D1–D10).

## Limitations (stated, not hidden)

- Main results load the **exact** ground state and apply noise to the
  circuit only (noisy state preparation is an extension); this is stated
  on every figure.
- System sizes are N ≤ 15 (exact statevector/density-matrix); Zapletal's
  alternating error-tolerant design needs N ≥ 45 and is therefore
  validated at N = 1215 only in the Clifford (cluster-state + Pauli
  noise) setting, not under the full hardware noise model.
- The Zapletal-threshold marker on the sweep axis is a first-order scalar
  mapping between circuit-level noise and their input-error probability.
- The noise model omits coherent crosstalk, correlated two-qubit Paulis,
  leakage dynamics and the lost-partner phase (docs/noise-model.md).
- The density-matrix simulator approximates atom loss as reset-to-dark;
  the trajectory simulator (used for all N = 15 results) is the reference.

## References

1. Cong, Choi, Lukin, *Quantum convolutional neural networks*,
   [Nat. Phys. 15, 1273 (2019)](https://arxiv.org/abs/1810.03787).
2. Herrmann et al., *Realizing QCNNs on a superconducting quantum
   processor*, [Nat. Commun. 13, 4144 (2022)](https://arxiv.org/abs/2109.05909).
3. Zapletal, McMahon, Hartmann, *Error-tolerant QCNNs for SPT phases*,
   [Phys. Rev. Research 6, 033111 (2024)](https://arxiv.org/abs/2307.03711).
4. Evered et al., *High-fidelity parallel entangling gates on a
   neutral-atom quantum computer*,
   [Nature 622, 268 (2023)](https://arxiv.org/abs/2304.05420).
5. Bluvstein et al., [arXiv:2112.03923](https://arxiv.org/abs/2112.03923)
   and [arXiv:2312.03982](https://arxiv.org/abs/2312.03982).
6. Graham et al., [Nature 604, 457 (2022)](https://arxiv.org/abs/2112.14589).
7. Tsai et al., *Benchmarking and fidelity response theory of
   high-fidelity Rydberg entangling gates*,
   [PRX Quantum 6, 010331 (2025)](https://arxiv.org/abs/2407.20184).
8. Jandura, Pupillo, *Time-optimal two- and three-qubit gates for Rydberg
   atoms*, [Quantum 6, 712 (2022)](https://arxiv.org/abs/2202.00903).
9. Lu et al., [arXiv:2401.02940](https://arxiv.org/abs/2401.02940);
   Agarwal et al., [arXiv:2411.09093](https://arxiv.org/abs/2411.09093)
   — nearest prior neutral-atom learning studies (see decisions.md).

MIT license. Cite via [CITATION.cff](CITATION.cff).
