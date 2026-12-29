"""qonvolve: QCNN phase recognition on simulated neutral-atom hardware.

The package is organized by physical layer:

- :mod:`qonvolve.model` — the cluster-Ising Hamiltonian, exact
  diagonalization, and the string order parameter.
- :mod:`qonvolve.qcnn` — the trainable QCNN and the error-tolerant QCNN.
- :mod:`qonvolve.compiler` — transpilation to the neutral-atom native gate
  set and connectivity models.
- :mod:`qonvolve.noise` — the circuit-level noise model built from named
  physical mechanisms.
- :mod:`qonvolve.experiments` — the experiment drivers behind the CLI.
"""

__version__ = "0.1.0"
