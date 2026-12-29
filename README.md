# qonvolve

**How well does a quantum convolutional neural network for quantum phase
recognition survive on a gate-based neutral-atom quantum computer — compiled
to the hardware's native gates and subject to its real error mechanisms — and
which error mechanism limits it?**

This repository is a simulation study answering that question. It is under
active construction; this README is filled in milestone by milestone, and
every number and figure in it comes from a run of the code in this repository.

## Status

- [x] Milestone 1 — references verified, prior-work check, design in
      [`docs/decisions.md`](docs/decisions.md)
- [x] Milestone 2 — ground states and string order parameter
- [x] Milestone 3 — trainable QCNN, ideal phase diagram
- [x] Milestone 4 — neutral-atom compiler
- [x] Milestone 5 — noise model and simulators
- [x] Milestone 6 — error-tolerant QCNN
- [ ] Milestone 7 — experiments and figures
- [ ] Milestone 8 — documentation site, CI, full reproduction

## Setup

```powershell
python -m venv .venv
.venv\Scripts\pip install -e .[dev]
.venv\Scripts\python -m pytest -m "not slow"
```

## License

MIT — see [LICENSE](LICENSE).
