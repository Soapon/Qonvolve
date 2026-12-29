"""The circuit-level noise model: named mechanisms, sourced parameters.

Every mechanism can be switched on or off independently, and every number
carries its citation here and in docs/noise-model.md. Rates are error
*probabilities per operation* unless stated otherwise; times are in
microseconds.

Mechanisms (switch names)
-------------------------
- ``cz_pauli``: Pauli errors accompanying each CZ/CCZ, with the measured
  bias toward Z (Rydberg-decay and laser-dephasing products).
- ``atom_loss``: loss/leakage events from the entangling-gate error budget,
  background loss over the sequence, and transport loss. A lost atom stops
  participating in gates (no blockade partner, no drive) and reads out as
  |1⟩ — the dark state in alkali pushout imaging [arXiv:2304.05420, Methods].
  Leakage out of the qubit subspace is lumped with loss (also dark at
  readout; stated approximation).
- ``global_1q``: depolarizing error on *every* atom for each global pulse —
  a global drive hits logically idle atoms too.
- ``local_1q``: depolarizing error on atoms addressed by a local Rz layer.
- ``idle``: Pauli-twirled T1/T2 decoherence on all atoms for the wall-clock
  duration of every scheduled moment, including transport.
- ``spam``: state-preparation flips (only for circuits that start from
  |0...0⟩; the main experiments load exact ground states, which is stated
  wherever results appear) and classical readout bit flips.
- ``miscal``: shot-to-shot pulse-amplitude miscalibration — one Gaussian
  relative amplitude error per shot (quasi-static), scaling the rotation
  angles of global pulses and local Rz layers and the conditional phase of
  CZ/CCZ.

The ``scale`` factor multiplies every error probability, 1/T1, 1/T2, SPAM
probabilities and the miscalibration width; durations are unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from qonvolve.compiler import GateTimes

ALL_MECHANISMS = frozenset(
    {"cz_pauli", "atom_loss", "global_1q", "local_1q", "idle", "spam", "miscal"}
)


@dataclass(frozen=True)
class CZBias:
    """How a CZ error event splits into outcomes (fractions sum to 1).

    Default: Evered et al. error budget — 2% X, 2% Y, 41% Z, 17% leakage,
    38% atom loss [arXiv:2304.05420, ED Fig. 4]. Pauli errors are applied to
    one of the two atoms, chosen uniformly (the published budget does not
    resolve single- vs two-atom correlated Paulis; stated assumption).
    """

    x: float = 0.02
    y: float = 0.02
    z: float = 0.41
    leak: float = 0.17
    loss: float = 0.38

    def __post_init__(self) -> None:
        total = self.x + self.y + self.z + self.leak + self.loss
        if abs(total - 1.0) > 1e-9:
            raise ValueError(f"CZ bias fractions must sum to 1, got {total}")


@dataclass(frozen=True)
class NoiseParams:
    """All noise parameters for one preset. See docs/noise-model.md for the
    sourced table; citations also appear next to each preset below."""

    name: str
    cz_error: float  # total error probability per CZ
    cz_bias: CZBias
    ccz_error: float  # total error probability per CCZ
    global_1q_error: float  # depolarizing prob per atom per global pulse
    local_rz_error: float  # depolarizing prob per addressed atom per Rz layer
    t1_us: float
    t2_us: float
    background_loss: float  # probability per atom per full sequence
    transport_loss: float  # probability per atom per move step
    prep_error: float  # |0> initialization flip prob per qubit
    readout_error: float  # classical bit-flip prob per qubit
    miscal_sigma: float  # relative amplitude std, quasi-static per shot
    times: GateTimes = field(default_factory=GateTimes)
    mechanisms: frozenset[str] = ALL_MECHANISMS
    scale: float = 1.0

    def on(self, mechanism: str) -> bool:
        if mechanism not in ALL_MECHANISMS:
            raise ValueError(f"unknown mechanism {mechanism!r}")
        return mechanism in self.mechanisms

    def with_mechanisms(self, *names: str) -> NoiseParams:
        """A copy with only the listed mechanisms enabled."""
        for n in names:
            if n not in ALL_MECHANISMS:
                raise ValueError(f"unknown mechanism {n!r}")
        return replace(self, mechanisms=frozenset(names))

    def without(self, *names: str) -> NoiseParams:
        """A copy with the listed mechanisms disabled."""
        return replace(self, mechanisms=self.mechanisms - set(names))

    def scaled(self, factor: float) -> NoiseParams:
        """A copy with every error rate multiplied by ``factor``."""
        return replace(self, scale=self.scale * factor)

    # --- effective (switch- and scale-aware) probabilities -----------------

    def _p(self, raw: float, mechanism: str) -> float:
        if not self.on(mechanism):
            return 0.0
        return min(1.0, raw * self.scale)

    def p_cz_pauli(self) -> float:
        """Probability per CZ of a Pauli error event (bias X/Y/Z part)."""
        pauli_frac = self.cz_bias.x + self.cz_bias.y + self.cz_bias.z
        return self._p(self.cz_error * pauli_frac, "cz_pauli")

    def p_cz_loss(self) -> float:
        """Probability per CZ of a loss/leakage event."""
        loss_frac = self.cz_bias.leak + self.cz_bias.loss
        return self._p(self.cz_error * loss_frac, "atom_loss")

    def p_ccz_pauli(self) -> float:
        pauli_frac = self.cz_bias.x + self.cz_bias.y + self.cz_bias.z
        return self._p(self.ccz_error * pauli_frac, "cz_pauli")

    def p_ccz_loss(self) -> float:
        loss_frac = self.cz_bias.leak + self.cz_bias.loss
        return self._p(self.ccz_error * loss_frac, "atom_loss")

    def pauli_xyz_split(self) -> tuple[float, float, float]:
        """Conditional (x, y, z) fractions of a Pauli error event."""
        s = self.cz_bias.x + self.cz_bias.y + self.cz_bias.z
        return (self.cz_bias.x / s, self.cz_bias.y / s, self.cz_bias.z / s)

    def p_global_1q(self) -> float:
        return self._p(self.global_1q_error, "global_1q")

    def p_local_rz(self) -> float:
        return self._p(self.local_rz_error, "local_1q")

    def p_background_loss(self) -> float:
        return self._p(self.background_loss, "atom_loss")

    def p_transport_loss(self) -> float:
        return self._p(self.transport_loss, "atom_loss")

    def p_prep(self) -> float:
        return self._p(self.prep_error, "spam")

    def p_readout(self) -> float:
        return self._p(self.readout_error, "spam")

    def sigma_miscal(self) -> float:
        if not self.on("miscal"):
            return 0.0
        return self.miscal_sigma * self.scale

    def idle_pauli_probs(self, duration_us: float) -> tuple[float, float, float]:
        """Pauli-twirled T1/T2 decoherence over ``duration_us``.

        p_x = p_y = (1 - exp(-t/T1))/4,
        p_z = (1 - exp(-t/T2))/2 - (1 - exp(-t/T1))/4,
        the standard Pauli twirl of amplitude damping plus pure dephasing
        (requires T2 <= 2 T1, which all presets satisfy). The scale factor
        multiplies the *rates* 1/T1 and 1/T2.
        """
        if not self.on("idle") or duration_us <= 0.0:
            return (0.0, 0.0, 0.0)
        g1 = self.scale / self.t1_us
        g2 = self.scale / self.t2_us
        pxy = (1.0 - np.exp(-duration_us * g1)) / 4.0
        pz = (1.0 - np.exp(-duration_us * g2)) / 2.0 - pxy
        return (float(pxy), float(pxy), float(max(pz, 0.0)))


# ---------------------------------------------------------------------------
# Presets. Named after papers, not companies; these are literature-derived
# model inputs, NOT official device specifications.
# ---------------------------------------------------------------------------

EVERED2023 = NoiseParams(
    name="evered2023",
    # 99.52% CZ fidelity [arXiv:2304.05420, Fig. 2d]
    cz_error=0.0048,
    # Error-budget bias [arXiv:2304.05420, ED Fig. 4]
    cz_bias=CZBias(),
    # 97.9% CCZ [arXiv:2304.05420, Fig. 4d]; bias assumed as CZ (assumption)
    ccz_error=0.021,
    # global Raman >99.97% with BB1 [arXiv:2304.05420, Methods]
    global_1q_error=3.0e-4,
    # local Rz 99.912% RB [arXiv:2312.03982, ED Fig. 2]
    local_rz_error=8.8e-4,
    # T1 = 4 s, T2(XY16) = 1.49 s [arXiv:2112.03923, ED Fig. 3]
    t1_us=4.0e6,
    t2_us=1.5e6,
    # 0.35% per sequence [arXiv:2304.05420, Methods]
    background_loss=0.0035,
    # <=0.1% per tweezer transfer [arXiv:2312.03982, Methods]
    transport_loss=0.001,
    # |0>/|1> prep 99.6/99.4% [arXiv:2304.05420, Methods]
    prep_error=0.005,
    # pushout + imaging 99.83% [arXiv:2304.05420, Methods]
    readout_error=0.0017,
    # 0.8% shot-to-shot Rabi std [arXiv:2407.20184, App. B]
    miscal_sigma=0.008,
    times=GateTimes(),  # CZ 270 ns, local Rz 8 us, move 200 us [arXiv:2312.03982]
)

GRAHAM2022 = NoiseParams(
    name="graham2022",
    # ~95.5% SPAM-corrected Bell fidelity [arXiv:2112.14589, Fig. 1f]
    cz_error=0.045,
    # No published budget; Evered-shaped bias assumed (assumption)
    cz_bias=CZBias(),
    # No CCZ demonstrated; scaled 4.4x like Evered's CZ->CCZ ratio (assumption)
    ccz_error=0.045 * (0.021 / 0.0048),
    # global microwave 2.2e-3 per Clifford over 49 qubits [arXiv:2112.14589, SM-IV]
    global_1q_error=1.1e-3,
    # local Rz RB error 7.5e-3 [arXiv:2112.14589, Fig. SM-5d]
    local_rz_error=7.5e-3,
    # T1 ~ 4 s; T2 ~ 50 ms with XXXX DD (assumption: DD maintained while idling)
    t1_us=4.0e6,
    t2_us=5.0e4,
    # 0.7% background [arXiv:2112.14589, Methods]
    background_loss=0.007,
    # No transport demonstrated; Evered-era value reused (assumption)
    transport_loss=0.001,
    # SPAM 2.5-3.1% per qubit [arXiv:2112.14589, Fig. SM-5]: ~0.5% prep
    prep_error=0.005,
    readout_error=0.02,
    # two-photon Rabi within 5% between sites; shot-to-shot std assumed 2%
    # (assumption; only site-to-site bounds published)
    miscal_sigma=0.02,
    # CZ ~1.1 us derived from two detuned pulses at 1.7 MHz; global pi 6.5 us;
    # local Rz(pi) 0.83 us [arXiv:2112.14589, Methods/SM] - retune kept at 3 us
    times=GateTimes(cz_us=1.1, ccz_us=1.1 * 1.751 / 1.215, global_us=6.5, local_rz_us=3.8),
)

TSAI2025_PROJECTED = NoiseParams(
    name="tsai2025-projected",
    # Projection: measured 99.71% (Sr) [arXiv:2407.20184] toward the
    # time-optimal theory limit ~1e-3 at high Rabi frequency
    # [arXiv:2202.00903, Sec. 7]. Labeled a projection, not a measurement.
    cz_error=0.001,
    cz_bias=CZBias(),
    # time-optimal CCZ predicted ~2.8e-4 at large blockade [arXiv:2202.00903];
    # kept at 2x CZ error as a conservative projection (assumption)
    ccz_error=0.002,
    global_1q_error=1.0e-4,  # projection (assumption)
    local_rz_error=1.0e-4,  # projection (assumption)
    t1_us=4.0e6,
    t2_us=2.0e6,  # ~2 s effective during circuits [arXiv:2312.03982, Methods]
    background_loss=0.002,  # projection (assumption)
    transport_loss=0.0005,  # projection (assumption)
    prep_error=0.002,  # projection (assumption)
    readout_error=0.001,  # projection (assumption)
    # half of the measured 0.8% DC Rabi noise [arXiv:2407.20184] (projection)
    miscal_sigma=0.004,
    times=GateTimes(),
)

PRESETS: dict[str, NoiseParams] = {
    p.name: p for p in (EVERED2023, GRAHAM2022, TSAI2025_PROJECTED)
}


def get_preset(name: str) -> NoiseParams:
    try:
        return PRESETS[name]
    except KeyError:
        raise ValueError(f"unknown preset {name!r}; have {sorted(PRESETS)}") from None
