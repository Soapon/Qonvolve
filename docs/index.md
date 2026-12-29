# Qonvolve

**If you run a quantum convolutional neural network for quantum phase
recognition on a gate-based neutral-atom quantum computer — compiled to the
hardware's native gates and subject to its real error mechanisms — how well
does it still work, and which error mechanism limits it?**

This site documents a simulation study answering that question: the
cluster-Ising phase-recognition task of Cong, Choi & Lukin (Nat. Phys.
2019), both a trained QCNN and the error-tolerant fixed QCNN of Zapletal,
McMahon & Hartmann (PRResearch 2024), compiled to neutral-atom native
gates (global pulses, local Rz, CZ, optional CCZ) and simulated under a
circuit-level noise model whose every parameter is sourced from published
hardware papers.

## Quickstart

```powershell
git clone https://github.com/Soapon/Qonvolve
cd Qonvolve
python -m venv .venv
.venv\Scripts\pip install -e .[dev]

# fast test suite
.venv\Scripts\python -m pytest -m "not slow"

# regenerate every figure at reduced size (< 10 minutes)
.\scripts\reproduce.ps1 -Quick

# full reproduction (runtime stated in the README)
.\scripts\reproduce.ps1
```

Every experiment is one `qonvolve run --config configs/exp-….yaml` command
that saves data (with configuration, seed, git commit, and package
versions attached) under `results/`, and one `qonvolve plot` command that
draws the figure from that saved data only.

## Where to go

- One page per experiment under **Experiments** — command, configuration,
  figure, and interpretation.
- **Noise model** — every mechanism, how it is modeled, the sourced
  parameter table, and what is left out.
- **Walkthrough** — the physics from the Hamiltonian to the figures, and
  the hard questions with honest answers.
- **Design decisions** — what was chosen, what was rejected, why.
- **API reference** — generated from the docstrings.
