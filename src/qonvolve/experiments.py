"""Experiment drivers. Each experiment is one CLI command and one figure.

Every runner takes a resolved config dict, computes, and saves one result
file under ``results/`` (arrays + provenance). The corresponding figure is
drawn by :mod:`qonvolve.plots` strictly from the saved file.

Conventions used throughout:

- The *main results* load the exact ground state and apply noise only to
  the QCNN/measurement circuit. This is stated in every figure caption.
- The error-tolerant (ET) QCNN is run in its constant-depth form (CZ
  brickwork + X-basis measurement + classical network, depth 1 at our
  sizes); the trained QCNN appears in the ideal phase diagram only
  (docs/decisions.md D10).
- The string-order-parameter (SOP) baseline measures S_ab with the same
  noise model and the same shot budget: its circuit is just the basis
  rotation (H on the X sites of the string), compiled and made noisy
  exactly like the QCNN's.
"""

from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit

from qonvolve.compiler import CompiledCircuit, compile_circuit
from qonvolve.etqcnn import (
    build_constant_depth_circuit,
    build_unitary_form,
    run_classical_network,
)
from qonvolve.io import save_result
from qonvolve.model import ground_state, string_order_expectation, string_order_operator
from qonvolve.noise import NoiseParams, get_preset
from qonvolve.noisysim import density_matrix, logical_probabilities, run_trajectories

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _axis(spec: dict) -> np.ndarray:
    return np.linspace(spec["min"], spec["max"], spec["num"])


def _all_bits(n: int) -> np.ndarray:
    idx = np.arange(2**n)
    return ((idx[:, None] >> np.arange(n)[None, :]) & 1).astype(np.uint8)


def _et_y_per_outcome(n: int, depth: int = 1) -> np.ndarray:
    """y contribution of every possible measured bitstring (logical order)."""
    out, _ = run_classical_network(_all_bits(n), depth, alternating=False)
    return np.mean(1.0 - 2.0 * out.astype(float), axis=1)


def et_y_ideal(state: np.ndarray, n: int, depth: int = 1) -> float:
    """Exact ideal ET-QCNN output for a pure state."""
    from qiskit.quantum_info import Statevector

    probs = np.abs(Statevector(state).evolve(build_constant_depth_circuit(n)).data) ** 2
    return float(np.dot(probs, _et_y_per_outcome(n, depth)))


def sop_measurement_circuit(n: int) -> QuantumCircuit:
    """Basis change so a computational measurement measures S_ab: H on the
    string's X sites (default string of qonvolve.model)."""
    op = string_order_operator(n)
    label = op.paulis.to_labels()[0]
    qc = QuantumCircuit(n)
    for q in range(n):
        if label[n - 1 - q] == "X":
            qc.h(q)
    return qc


def sop_sites(n: int) -> list[int]:
    op = string_order_operator(n)
    label = op.paulis.to_labels()[0]
    return [q for q in range(n) if label[n - 1 - q] != "I"]


def sop_from_bits(bits: np.ndarray, n: int) -> float:
    """<S_ab> estimated from measured bitstrings: product of (1-2 bit) over
    the string's sites."""
    sites = sop_sites(n)
    signs = 1.0 - 2.0 * bits[:, sites].astype(float)
    return float(np.mean(np.prod(signs, axis=1)))


def et_y_noisy_dm(
    compiled: CompiledCircuit, state: np.ndarray, params: NoiseParams, n: int
) -> float:
    """ET output from the exact density matrix (N <= 10; loss approximated
    as reset-to-dark, see docs/noise-model.md)."""
    rho = density_matrix(compiled, state, params)
    probs = logical_probabilities(rho, compiled)
    return float(np.dot(probs, _et_y_per_outcome(n)))


def et_y_trajectories(
    compiled: CompiledCircuit,
    state: np.ndarray,
    params: NoiseParams,
    shots: int,
    seed: int,
    samples_per_shot: int = 1,
) -> float:
    from qonvolve.etqcnn import network_output

    bits = run_trajectories(
        compiled, state, params, shots, seed, samples_per_shot=samples_per_shot
    )
    return network_output(bits, depth=1, alternating=False)


def effective_bitflip_probability(compiled: CompiledCircuit, params: NoiseParams) -> float:
    """First-order estimate of the per-qubit X-basis bit-flip probability
    the schedule inflicts — the quantity comparable to Zapletal et al.'s
    input Z-error probability (a Z error flips exactly its own measured
    bit). Counts, per qubit: readout flips; the (Y+Z)-share of entangling
    Pauli events; half of loss events; the flipping 2/3 of depolarizing
    events; the (Y+Z)-share of idle twirl. A rough, documented mapping —
    used only to place the p_th = 0.054 marker on the noise-scale axis.
    """
    n = compiled.n_qubits
    xyz = params.pauli_xyz_split()
    flip_share_pauli = xyz[1] + xyz[2]  # Y and Z flip an X-basis bit
    total = n * params.p_readout()
    for moment in compiled.moments:
        px, py, pz = params.idle_pauli_probs(
            {
                "global": params.times.global_us,
                "rz": params.times.local_rz_us,
                "cz": params.times.cz_us,
                "ccz": params.times.ccz_us,
                "move": params.times.move_us,
            }[moment.kind]
        )
        total += n * (py + pz)
        if moment.kind == "global":
            total += n * params.p_global_1q() * (2.0 / 3.0)
        elif moment.kind == "rz":
            total += len(moment.data) * params.p_local_rz() * (2.0 / 3.0)
        elif moment.kind in ("cz", "ccz"):
            p_pauli = params.p_cz_pauli() if moment.kind == "cz" else params.p_ccz_pauli()
            p_loss = params.p_cz_loss() if moment.kind == "cz" else params.p_ccz_loss()
            n_groups = len(moment.data)
            total += n_groups * (p_pauli * flip_share_pauli + p_loss * 0.5)
    total += n * params.p_background_loss() * 0.5
    return total / n


# ---------------------------------------------------------------------------
# Experiment 1: phase diagram
# ---------------------------------------------------------------------------


def run_phase_diagram(config: dict) -> str:
    """QCNN phase diagram over (h1, h2): ideal trained QCNN, ideal ET-QCNN,
    exact SOP on the fine grid, and the ET-QCNN under each noise preset
    (exact density matrix) on a coarser grid — the miscalibration-averaged
    density matrix costs ~1 s per point.

    The input ground state is exact at every point; only the circuit is
    noisy."""
    n = config["n_sites"]
    h1s, h2s = _axis(config["h1"]), _axis(config["h2"])
    ph1s, ph2s = _axis(config["preset_h1"]), _axis(config["preset_h2"])
    presets = config["presets"]
    gh_points = config.get("gh_points", 5)

    from qonvolve.io import load_result
    from qonvolve.qcnn import build_qcnn
    from qonvolve.training import qcnn_outputs

    trained_arrays, _ = load_result(config["trained_result"])
    qcnn = build_qcnn(n)
    compiled_cd = compile_circuit(build_constant_depth_circuit(n), connectivity="fixed")
    y_per_outcome = _et_y_per_outcome(n)

    shape = (len(h1s), len(h2s))
    trained = np.zeros(shape)
    et_ideal = np.zeros(shape)
    sop = np.zeros(shape)
    for i, h1 in enumerate(h1s):
        for j, h2 in enumerate(h2s):
            state = ground_state(n, h1=float(h1), h2=float(h2)).vector
            trained[i, j] = qcnn_outputs(qcnn, trained_arrays["params"], state[:, None])[0]
            et_ideal[i, j] = et_y_ideal(state, n)
            sop[i, j] = string_order_expectation(state)
        print(f"phase-diagram ideal: row {i + 1}/{len(h1s)}")

    noisy = {p: np.zeros((len(ph1s), len(ph2s))) for p in presets}
    for i, h1 in enumerate(ph1s):
        for j, h2 in enumerate(ph2s):
            state = ground_state(n, h1=float(h1), h2=float(h2)).vector
            for preset in presets:
                rho = density_matrix(compiled_cd, state, get_preset(preset), gh_points)
                probs = logical_probabilities(rho, compiled_cd)
                noisy[preset][i, j] = float(np.dot(probs, y_per_outcome))
        print(f"phase-diagram noisy: row {i + 1}/{len(ph1s)}")

    arrays = {
        "h1s": h1s, "h2s": h2s, "ph1s": ph1s, "ph2s": ph2s,
        "trained": trained, "et_ideal": et_ideal, "sop": sop,
    }
    for preset in presets:
        arrays[f"et_{preset.replace('-', '_')}"] = noisy[preset]
    return str(save_result(config["output_name"], arrays, config, seed=None))


# ---------------------------------------------------------------------------
# Experiment 2: noise-scale sweep
# ---------------------------------------------------------------------------


def run_noise_sweep(config: dict) -> str:
    """ET-QCNN and SOP baseline vs a scale factor multiplying every error
    rate of the evered2023 preset, at a deep-SPT and a paramagnetic point.

    The saved result includes marker positions: where each preset's CZ
    error sits on the scale axis, and the scale at which the schedule's
    effective per-bit flip probability reaches Zapletal et al.'s threshold
    0.054 (first-order mapping, see effective_bitflip_probability)."""
    n = config["n_sites"]
    scales = np.logspace(config["scales"]["log_min"], config["scales"]["log_max"],
                         config["scales"]["num"])
    shots = config["shots"]
    samples = config.get("samples_per_shot", 4)
    base = get_preset(config["preset"])

    spt_state = ground_state(n, **config["spt_point"]).vector
    para_state = ground_state(n, **config["para_point"]).vector

    compiled_et = compile_circuit(build_constant_depth_circuit(n), connectivity="fixed")
    compiled_sop = compile_circuit(sop_measurement_circuit(n), connectivity="fixed")

    et_spt, et_para, sop_spt, sop_para = (np.zeros(len(scales)) for _ in range(4))
    for k, scale in enumerate(scales):
        params = base.scaled(float(scale))
        et_spt[k] = et_y_trajectories(compiled_et, spt_state, params, shots, 100 + k, samples)
        et_para[k] = et_y_trajectories(compiled_et, para_state, params, shots, 200 + k, samples)
        bits = run_trajectories(compiled_sop, spt_state, params, shots, 300 + k,
                                samples_per_shot=samples)
        sop_spt[k] = sop_from_bits(bits, n)
        bits = run_trajectories(compiled_sop, para_state, params, shots, 400 + k,
                                samples_per_shot=samples)
        sop_para[k] = sop_from_bits(bits, n)
        print(f"noise-sweep: scale {scale:.3g} ({k + 1}/{len(scales)})")

    # Preset markers: place each preset at the scale where the base preset's
    # CZ error matches it (a one-number summary; stated in the caption).
    preset_marks = {
        name: get_preset(name).cz_error / base.cz_error
        for name in config["marker_presets"]
    }
    # Zapletal threshold marker (first-order effective-bit-flip mapping).
    p_eff_unit = effective_bitflip_probability(compiled_et, base)
    scale_threshold = 0.054 / p_eff_unit

    arrays = {
        "scales": scales,
        "et_spt": et_spt,
        "et_para": et_para,
        "sop_spt": sop_spt,
        "sop_para": sop_para,
        "ideal_et_spt": np.array([et_y_ideal(spt_state, n)]),
        "ideal_et_para": np.array([et_y_ideal(para_state, n)]),
        "ideal_sop_spt": np.array([string_order_expectation(spt_state)]),
        "ideal_sop_para": np.array([string_order_expectation(para_state)]),
        "preset_mark_names": np.array(sorted(preset_marks)),
        "preset_mark_scales": np.array([preset_marks[k] for k in sorted(preset_marks)]),
        "scale_threshold": np.array([scale_threshold]),
        "p_eff_unit": np.array([p_eff_unit]),
    }
    return str(save_result(config["output_name"], arrays, config, seed=100))


# ---------------------------------------------------------------------------
# Experiment 3: error budget
# ---------------------------------------------------------------------------


def run_error_budget(config: dict) -> str:
    """The noise-scale sweep with one mechanism enabled at a time: which
    mechanism does the damage. Margin = y(SPT) - y(para) for the ET-QCNN."""
    n = config["n_sites"]
    scales = np.logspace(config["scales"]["log_min"], config["scales"]["log_max"],
                         config["scales"]["num"])
    shots = config["shots"]
    samples = config.get("samples_per_shot", 4)
    base = get_preset(config["preset"])
    mechanisms = config["mechanisms"]

    spt_state = ground_state(n, **config["spt_point"]).vector
    para_state = ground_state(n, **config["para_point"]).vector
    compiled = compile_circuit(build_constant_depth_circuit(n), connectivity="fixed")

    margins = np.zeros((len(mechanisms) + 1, len(scales)))
    for k, scale in enumerate(scales):
        for m, mech in enumerate(mechanisms):
            params = base.with_mechanisms(mech).scaled(float(scale))
            y_spt = et_y_trajectories(compiled, spt_state, params, shots, 1000 + 37 * m + k,
                                      samples)
            y_para = et_y_trajectories(compiled, para_state, params, shots, 5000 + 37 * m + k,
                                       samples)
            margins[m, k] = y_spt - y_para
        params = base.scaled(float(scale))  # all mechanisms, for reference
        margins[-1, k] = et_y_trajectories(
            compiled, spt_state, params, shots, 9000 + k, samples
        ) - et_y_trajectories(compiled, para_state, params, shots, 9500 + k, samples)
        print(f"error-budget: scale {scale:.3g} ({k + 1}/{len(scales)})")

    arrays = {
        "scales": scales,
        "margins": margins,
        "mechanisms": np.array(list(mechanisms) + ["all"]),
    }
    return str(save_result(config["output_name"], arrays, config, seed=1000))


# ---------------------------------------------------------------------------
# Experiment 4: compilation choices
# ---------------------------------------------------------------------------


def run_compilation(config: dict) -> str:
    """CZ-only vs native CCZ and fixed vs transport, two ways: native
    gate counts/durations (at count_n_sites, from the unitary form) and
    noisy performance (at n_sites via exact density matrix).

    The constant-depth form is included as the reference each unitary-form
    option is compared against."""
    n = config["n_sites"]
    base = get_preset(config["preset"])
    scales = np.array(config["noise_scales"], dtype=float)

    spt_state = ground_state(n, **config["spt_point"]).vector
    para_state = ground_state(n, **config["para_point"]).vector

    options: list[tuple[str, CompiledCircuit, int]] = []  # (label, schedule, is_unitary)
    cd = build_constant_depth_circuit(n)
    uf = build_unitary_form(n, depth=1)
    options.append(("constant-depth fixed", compile_circuit(cd, "fixed"), 0))
    options.append(("unitary fixed cz", compile_circuit(uf, "fixed"), 1))
    options.append(("unitary transport cz", compile_circuit(uf, "transport"), 1))
    options.append(("unitary transport ccz", compile_circuit(uf, "transport", use_ccz=True), 1))

    margins = np.zeros((len(options), len(scales)))
    durations = np.zeros(len(options))
    cz_counts = np.zeros(len(options))
    ccz_counts = np.zeros(len(options))
    move_counts = np.zeros(len(options))
    for o, (label, compiled, _) in enumerate(options):
        durations[o] = compiled.duration_us()
        counts = compiled.counts()
        cz_counts[o], ccz_counts[o] = counts["cz"], counts["ccz"]
        move_counts[o] = counts["move"]
        for k, scale in enumerate(scales):
            params = base.scaled(float(scale))
            y_spt = et_y_noisy_dm(compiled, spt_state, params, n)
            y_para = et_y_noisy_dm(compiled, para_state, params, n)
            margins[o, k] = y_spt - y_para
        print(f"compilation: option '{label}' done ({o + 1}/{len(options)})")

    arrays = {
        "labels": np.array([o[0] for o in options]),
        "scales": scales,
        "margins": margins,
        "durations_us": durations,
        "cz": cz_counts,
        "ccz": ccz_counts,
        "moves": move_counts,
    }
    return str(save_result(config["output_name"], arrays, config, seed=None))


# ---------------------------------------------------------------------------
# Experiment 5: sample complexity
# ---------------------------------------------------------------------------


def _m_min(expectation: float, p0: float = 0.5) -> float:
    """Shots to decide 'in phase' at 95% confidence (Cong et al. Eq. 4):
    M = 1.96^2 / (arcsin sqrt(p) - arcsin sqrt(p0))^2, p = (<O>+1)/2."""
    p = np.clip((expectation + 1.0) / 2.0, 1e-9, 1 - 1e-9)
    denom = np.arcsin(np.sqrt(p)) - np.arcsin(np.sqrt(p0))
    if abs(denom) < 1e-12:
        return float("inf")
    return float(1.96**2 / denom**2)


def run_sample_complexity(config: dict) -> str:
    """Shots needed to identify the SPT phase at 95% confidence, QCNN vs
    direct SOP measurement, ideal and under the preset, approaching the
    transition along h2 = 0.

    M_min is Cong et al.'s analytic function of the *expectation value*
    (Eq. 4), so the simulation only has to estimate that expectation
    accurately — correlated samples_per_shot sampling is a legitimate
    estimator here; the shot count being reported is M_min itself, not the
    simulation budget."""
    n = config["n_sites"]
    h1s = np.array(config["h1_points"], dtype=float)
    shots = config["shots"]
    samples = config.get("samples_per_shot", 6)
    base = get_preset(config["preset"])

    compiled_et = compile_circuit(build_constant_depth_circuit(n), connectivity="fixed")
    compiled_sop = compile_circuit(sop_measurement_circuit(n), connectivity="fixed")

    rows = {key: np.zeros(len(h1s)) for key in
            ("et_ideal", "sop_ideal", "et_noisy", "sop_noisy")}
    for i, h1 in enumerate(h1s):
        state = ground_state(n, h1=float(h1), h2=0.0).vector
        rows["et_ideal"][i] = et_y_ideal(state, n)
        rows["sop_ideal"][i] = string_order_expectation(state)
        rows["et_noisy"][i] = et_y_trajectories(
            compiled_et, state, base, shots, 70 + i, samples_per_shot=samples
        )
        bits = run_trajectories(
            compiled_sop, state, base, shots, 170 + i, samples_per_shot=samples
        )
        rows["sop_noisy"][i] = sop_from_bits(bits, n)
        print(f"sample-complexity: h1={h1:.3f} ({i + 1}/{len(h1s)})")

    arrays = {"h1s": h1s}
    for key, values in rows.items():
        arrays[key] = values
        arrays[f"m_{key}"] = np.array([_m_min(v) for v in values])
    return str(save_result(config["output_name"], arrays, config, seed=70))


EXPERIMENTS = {
    "phase-diagram": run_phase_diagram,
    "noise-sweep": run_noise_sweep,
    "error-budget": run_error_budget,
    "compilation": run_compilation,
    "sample-complexity": run_sample_complexity,
}
