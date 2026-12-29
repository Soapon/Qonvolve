# The noise model

Circuit-level, built from named physical mechanisms that can be switched on
and off independently (`NoiseParams.mechanisms`). Every parameter value is
sourced below; values we could not source are labeled **assumption** with
the reasoning. The presets are named after the papers they are built from —
they are literature-derived model inputs, **not** official specifications of
any device.

## How each mechanism is modeled

| Mechanism (switch) | Model |
|---|---|
| CZ/CCZ Pauli errors (`cz_pauli`) | After each entangling gate, with probability `cz_error × (x+y+z fractions)`, one Pauli X/Y/Z (bias-weighted) is applied to one of the participating atoms, chosen uniformly. |
| Atom loss (`atom_loss`) | Loss/leakage fraction of the entangling-gate budget marks an atom lost; plus background loss once per sequence and transport loss per move. A lost atom stops participating in gates (a gate with a lost partner does nothing — see "left out") and **reads out as \|1⟩** (dark), the alkali pushout convention [arXiv:2304.05420, Methods]. Leakage is lumped with loss (also dark at readout; approximation). The trajectory simulator tracks loss exactly with per-atom flags; the density-matrix simulator approximates it as reset-to-\|1⟩ (the atom keeps participating), so the trajectory simulator is the reference wherever loss is on. |
| Global-pulse errors (`global_1q`) | Depolarizing with probability `global_1q_error` on **every** atom per global pulse — a global drive hits logically idle atoms too. |
| Local Rz errors (`local_1q`) | Depolarizing with probability `local_rz_error` on each addressed atom per local-Rz layer (dominated by scattering from the addressing beam). |
| Idle decoherence (`idle`) | Pauli-twirled T1/T2 channel applied to every atom for the wall-clock duration of each scheduled moment (gates, local layers, and 200 µs transport steps): p_x = p_y = (1−e^(−t/T1))/4, p_z = (1−e^(−t/T2))/2 − p_x. |
| SPAM (`spam`) | Preparation: per-qubit bit flip on \|0…0⟩ initialization (only for circuits that start from \|0…0⟩ — the main experiments load exact ground states, stated wherever results appear). Measurement: classical per-qubit readout bit flip. |
| Amplitude miscalibration (`miscal`) | One Gaussian relative amplitude error ε per shot (quasi-static), scaling the rotation angle of global pulses and local Rz layers and the conditional phase of CZ/CCZ (phase π(1+ε)). Trajectories draw ε per shot; the density-matrix simulator averages over ε with 7-point Gauss–Hermite quadrature. |

A global `scale` factor multiplies every error probability, the rates 1/T1
and 1/T2, SPAM probabilities, and the miscalibration width; durations are
unchanged. `scale = 1` is the preset as published; `scale = 0` is the ideal
circuit (verified exactly in tests).

## Sourced parameter table

### Preset `evered2023` (Rb, Harvard-style: arXiv:2304.05420 + 2312.03982 + 2112.03923)

| Parameter | Value | Source |
|---|---|---|
| CZ error | 0.48% | 99.52(4)% Bell / 99.54(2)% RB fidelity [arXiv:2304.05420, Fig. 2d/3] |
| CZ error bias | 2% X, 2% Y, 41% Z, 17% leakage, 38% loss | error budget [arXiv:2304.05420, ED Fig. 4] |
| CZ duration | 270 ns | [arXiv:2312.03982, Methods] |
| CCZ error | 2.1% | 97.9(2)% per gate from GHZ decay [arXiv:2304.05420, Fig. 4d] |
| CCZ duration | 389 ns | CZ × (ΩT/2π = 1.751)/(1.215) [arXiv:2304.05420, Methods] |
| Global 1q error | 3×10⁻⁴/pulse | >99.97% Haar benchmark with BB1 [arXiv:2304.05420, Methods] |
| Global pulse duration | 1 µs | composite pulses ~1 µs [arXiv:2112.03923, Methods] |
| Local Rz error | 8.8×10⁻⁴ | 99.912(7)% RB [arXiv:2312.03982, ED Fig. 2] |
| Local Rz layer duration | 8 µs | 5 µs π/2 pulse + 3 µs AOD retune [arXiv:2312.03982, Methods] |
| T1 | 4 s | includes trap loss [arXiv:2112.03923, ED Fig. 3c] |
| T2 (dynamical decoupling) | 1.5 s | 1.49(8) s XY16-128 [arXiv:2112.03923, ED Fig. 3b]; **assumption**: DD maintained during idles, as done for transport in [arXiv:2312.03982] |
| Background loss | 0.35%/sequence | [arXiv:2304.05420, Methods] |
| Transport loss | ≤0.1%/transfer | [arXiv:2312.03982, Methods] |
| Move duration | 200 µs | characteristic ~100 µm move [arXiv:2312.03982, Methods] |
| Prep error | 0.5%/qubit | \|0⟩ 99.6(1)%, \|1⟩ 99.4(1)% [arXiv:2304.05420, Methods] |
| Readout error | 0.17%/qubit | pushout + imaging 99.83(1)% [arXiv:2304.05420, Methods] |
| Amplitude miscalibration σ | 0.8% | DC shot-to-shot Rabi noise [arXiv:2407.20184, App. B]; consistent with the 0.3% per-shot CZ-fidelity spread of [arXiv:2304.05420, ED Fig. 8] |
| Rydberg decay branching (motivates loss bias) | 89.4% leakage, 5.3%→\|1⟩, 5.3%→\|0⟩; T1(53S) = 88 µs | [arXiv:2304.05420, ED Fig. 3a] |

### Preset `graham2022` (Cs, Wisconsin-style: arXiv:2112.14589)

| Parameter | Value | Source |
|---|---|---|
| CZ error | 4.5% | ~95.5% SPAM-corrected Bell fidelity [arXiv:2112.14589, Fig. 1f] |
| CZ bias | as `evered2023` | **assumption** — no budget published; the dominant physics (Rydberg decay/dephasing) is the same |
| CZ duration | 1.1 µs | derived from two detuned 2π pulses at Ω_R/2π = 1.7 MHz [arXiv:2112.14589, Methods]; **derived, not stated** |
| CCZ error | 20% | **assumption**: CZ error × Evered's CCZ/CZ ratio; no CCZ demonstrated |
| Global 1q error | 1.1×10⁻³/pulse | 2.2×10⁻³ per Clifford RB over 49 qubits [arXiv:2112.14589, SM-IV], ~2 pulses/Clifford |
| Global π duration | 6.5 µs | µw Rabi 76.5 kHz [arXiv:2112.14589, SM] (derived) |
| Local Rz error | 7.5×10⁻³ | RB [arXiv:2112.14589, Fig. SM-5d] |
| Local Rz duration | 0.83 µs (+3 µs retune kept) | 459 nm Stark beam, +600 kHz shift [arXiv:2112.14589, SM] (derived) |
| T1 | 4 s | [arXiv:2112.14589, Methods] |
| T2 | 50 ms | XXXX DD [arXiv:2112.14589, Methods]; **assumption**: XXXX-level DD during idles (XY8 reaches ~1 s; T2* is 3.5 ms) |
| Background loss | 0.7% | [arXiv:2112.14589, Methods] |
| Transport loss / move | as `evered2023` | **assumption** — transport not demonstrated on this platform |
| Prep error | 0.5% | pumping component of SPAM [arXiv:2112.14589, SM-V] |
| Readout error | 2% | ~1.5% readout loss + imaging [arXiv:2112.14589, Fig. SM-5] |
| Miscalibration σ | 2% | **assumption** — only the 5% site-to-site Rabi spread is published |

### Preset `tsai2025-projected` (optimistic projection: arXiv:2407.20184 + 2202.00903)

Everything in this preset is a **projection**, anchored to the best measured
values (Sr CZ 99.71% [arXiv:2407.20184]) and time-optimal-gate theory
(predicted CZ error 7×10⁻⁵–4.6×10⁻⁴, CCZ 2.8×10⁻⁴ at large blockade
[arXiv:2202.00903, Sec. 7]): CZ error 10⁻³, CCZ 2×10⁻³, 1q errors 10⁻⁴,
T2 = 2 s [arXiv:2312.03982 projection], SPAM 0.2%/0.1%, miscalibration σ
0.4% (half of the measured 0.8% [arXiv:2407.20184]). It answers "what if
every published best number held simultaneously on one machine", which no
single paper demonstrates.

## What is left out (stated, not hidden)

- **Coherent crosstalk** between addressed and neighboring atoms (local Rz
  beams, blockade tails beyond the gated pair).
- **Correlated two-qubit Pauli errors** in the CZ budget (published budgets
  do not resolve them; we assign single-atom Paulis).
- **A lost atom's partner**: when a blockade partner is lost, the surviving
  atom actually acquires an uncompensated single-atom phase from the Rydberg
  pulses; we model the gate as identity for the group. Both choices are
  wrong at some level; ours underestimates the damage of loss slightly.
- **Leakage dynamics**: leaked population is treated as immediately lost
  (dark) rather than evolving in non-qubit states.
- **Laser phase noise spectra**: folded into the measured gate fidelities,
  not modeled spectrally (the servo-bump physics of [arXiv:2407.20184] is
  below our abstraction level).
- **Measurement crosstalk** and position-dependent inhomogeneities.
- **Noisy state preparation** of the input ground state: the main results
  load the exact ground state and apply noise only to the QCNN circuit
  (this is the project's question); preparation noise is an extension.
