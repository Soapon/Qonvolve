"""Experiment-layer tests: the analytic pieces and the baseline circuit.

The experiment runners themselves are exercised end-to-end by the quick
mode of the reproduction pipeline (scripts/reproduce.ps1); here we test
the pieces whose correctness the figures rely on.
"""

from __future__ import annotations

import numpy as np
import pytest

from qonvolve.compiler import compile_circuit
from qonvolve.etqcnn import build_constant_depth_circuit
from qonvolve.experiments import (
    _m_min,
    effective_bitflip_probability,
    sop_from_bits,
    sop_measurement_circuit,
    sop_sites,
)
from qonvolve.model import ground_state, string_order_expectation
from qonvolve.noise import EVERED2023
from qonvolve.noisysim import run_trajectories


def test_m_min_matches_cong_formula():
    # Cong et al. Eq. (4): M = 1.96^2 / (arcsin sqrt(p) - arcsin sqrt(1/2))^2.
    p = 0.8
    expected = 1.96**2 / (np.arcsin(np.sqrt(p)) - np.arcsin(np.sqrt(0.5))) ** 2
    assert _m_min(2 * p - 1) == pytest.approx(expected)
    # At the decision boundary the required shots diverge.
    assert _m_min(0.0) > 1e6


def test_sop_measurement_circuit_reproduces_exact_value():
    # Measuring the rotated circuit and multiplying the string's bits must
    # estimate <S_ab>: verified against the exact expectation at zero noise.
    n = 9
    state = ground_state(n, h1=0.3, h2=0.0).vector
    compiled = compile_circuit(sop_measurement_circuit(n), connectivity="fixed")
    bits = run_trajectories(compiled, state, EVERED2023.scaled(0.0), shots=6000, seed=9)
    estimate = sop_from_bits(bits, n)
    exact = string_order_expectation(state)
    assert estimate == pytest.approx(exact, abs=0.05)


def test_sop_sites_match_operator():
    # N = 9 default string: Z1 X2 X4 X6 Z7.
    assert sop_sites(9) == [1, 2, 4, 6, 7]


def test_effective_bitflip_scales_linearly_at_small_rates():
    compiled = compile_circuit(build_constant_depth_circuit(9), connectivity="fixed")
    p1 = effective_bitflip_probability(compiled, EVERED2023)
    p2 = effective_bitflip_probability(compiled, EVERED2023.scaled(2.0))
    assert 0 < p1 < 0.1
    assert p2 == pytest.approx(2 * p1, rel=0.02)
