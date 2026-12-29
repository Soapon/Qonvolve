"""Figures, drawn strictly from saved results (never from live computation).

Style notes: Okabe-Ito colorblind-safe palette in fixed order for series
identity; viridis (perceptually uniform, single-direction lightness) for
magnitude maps; one y-axis per chart; recessive grids; direct labels when
few series, legend always when more than one.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from qonvolve.io import load_result

# Okabe-Ito, fixed assignment order.
COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000", "#999999"]

# Figures live under docs/ so both the README and the MkDocs site reference
# the same committed files; the data they are drawn from stays in results/.
FIGDIR = Path("docs/figures")


def _style(ax: plt.Axes) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(True, alpha=0.25, linewidth=0.6)
    ax.set_axisbelow(True)


def _save(fig: plt.Figure, name: str) -> str:
    FIGDIR.mkdir(parents=True, exist_ok=True)
    path = FIGDIR / f"{name}.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def plot_phase_diagram(config: dict) -> str:
    arrays, meta = load_result(config["output_name"])
    h1s, h2s = arrays["h1s"], arrays["h2s"]
    presets = config["presets"]
    panels = [
        ("trained", "Trained QCNN (ideal)"),
        ("et_ideal", "Error-tolerant QCNN (ideal)"),
        ("sop", "String order parameter"),
    ] + [(f"et_{p.replace('-', '_')}", f"ET-QCNN, {p}") for p in presets]

    ph1s, ph2s = arrays["ph1s"], arrays["ph2s"]
    ncols = 3
    nrows = int(np.ceil(len(panels) / ncols))
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(4.2 * ncols, 3.6 * nrows), squeeze=False,
        layout="constrained",
    )
    extent_fine = (h2s[0], h2s[-1], h1s[0], h1s[-1])
    extent_coarse = (ph2s[0], ph2s[-1], ph1s[0], ph1s[-1])
    for ax, (key, title) in zip(axes.flat, panels):
        extent = extent_fine if key in ("trained", "et_ideal", "sop") else extent_coarse
        im = ax.imshow(
            arrays[key], origin="lower", aspect="auto", extent=extent,
            cmap="viridis", vmin=0.0, vmax=1.0,
        )
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("$h_2/J$")
        ax.set_ylabel("$h_1/J$")
        if key == "trained":
            ax.plot([0.0, 0.0], [h1s[0], h1s[-1]], color="white", lw=1.2, ls="--")
            ax.annotate("training line", xy=(0.02, 0.75), xycoords="axes fraction",
                        color="white", fontsize=8)
    for ax in axes.flat[len(panels):]:
        ax.set_visible(False)
    cbar = fig.colorbar(im, ax=axes, shrink=0.85, label="classifier output / ⟨S⟩")
    cbar.outline.set_visible(False)
    fig.suptitle(
        f"Phase recognition at N = {config['n_sites']} "
        "(exact input states; noise acts on the circuit only)",
        fontsize=11,
    )
    return _save(fig, meta["name"])


def plot_noise_sweep(config: dict) -> str:
    arrays, meta = load_result(config["output_name"])
    scales = arrays["scales"]
    et_margin = arrays["et_spt"] - arrays["et_para"]
    sop_margin = arrays["sop_spt"] - arrays["sop_para"]
    ideal_et = float(arrays["ideal_et_spt"][0] - arrays["ideal_et_para"][0])
    ideal_sop = float(arrays["ideal_sop_spt"][0] - arrays["ideal_sop_para"][0])

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    _style(ax)
    ax.semilogx(scales, et_margin, "o-", color=COLORS[0], label="ET-QCNN margin")
    ax.semilogx(scales, sop_margin, "s-", color=COLORS[1], label="string order margin")
    ax.axhline(ideal_et, color=COLORS[0], lw=0.8, ls=":", alpha=0.7)
    ax.axhline(ideal_sop, color=COLORS[1], lw=0.8, ls=":", alpha=0.7)
    for name, x in zip(arrays["preset_mark_names"], arrays["preset_mark_scales"]):
        ax.axvline(float(x), color="#666666", lw=0.9, ls="--", alpha=0.8)
        ax.annotate(str(name), xy=(float(x), ax.get_ylim()[1]), fontsize=7.5,
                    rotation=90, va="top", ha="right", color="#444444")
    xth = float(arrays["scale_threshold"][0])
    ax.axvline(xth, color=COLORS[3], lw=1.2, ls="-.")
    ax.annotate("Zapletal $p_{th}$ (eff.)", xy=(xth, 0.05), fontsize=8,
                rotation=90, va="bottom", ha="right", color=COLORS[3])
    ax.set_xlabel("noise scale factor (× evered2023 rates)")
    ax.set_ylabel("classification margin  y(SPT) − y(para)")
    ax.set_title(
        f"N = {config['n_sites']}: margin vs noise scale "
        "(exact inputs, noisy circuit)",
        fontsize=11,
    )
    ax.legend(frameon=False)
    return _save(fig, meta["name"])


def plot_error_budget(config: dict) -> str:
    arrays, meta = load_result(config["output_name"])
    scales = arrays["scales"]
    margins = arrays["margins"]
    names = [str(m) for m in arrays["mechanisms"]]

    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    _style(ax)
    for i, name in enumerate(names):
        kwargs = {"lw": 2.2, "color": "#333333"} if name == "all" else \
                 {"lw": 1.4, "color": COLORS[i % len(COLORS)]}
        ax.semilogx(scales, margins[i], "-", label=name, **kwargs)
    ax.axvline(1.0, color="#888888", lw=0.9, ls="--")
    ax.annotate("preset as published", xy=(1.0, ax.get_ylim()[0] + 0.02), fontsize=8,
                rotation=90, va="bottom", ha="right", color="#555555")
    ax.set_xlabel("noise scale factor (one mechanism at a time)")
    ax.set_ylabel("classification margin  y(SPT) − y(para)")
    ax.set_title(f"Error budget, ET-QCNN at N = {config['n_sites']}", fontsize=11)
    ax.legend(frameon=False, fontsize=8, ncols=2)
    return _save(fig, meta["name"])


def plot_compilation(config: dict) -> str:
    arrays, meta = load_result(config["output_name"])
    labels = [str(x) for x in arrays["labels"]]
    scales = arrays["scales"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), layout="constrained")
    _style(ax1)
    _style(ax2)
    xs = np.arange(len(labels))
    ax1.bar(xs - 0.2, arrays["cz"], width=0.4, color=COLORS[0], label="CZ count")
    ax1.bar(xs + 0.2, arrays["ccz"] * 1.0, width=0.4, color=COLORS[1], label="CCZ count")
    tick_labels = [
        f"{lbl}\n{d:.0f} µs" for lbl, d in zip(labels, arrays["durations_us"])
    ]
    ax1.set_xticks(xs, tick_labels, rotation=15, ha="right", fontsize=8)
    ax1.set_ylabel("entangling gates")
    ax1.set_title("Native entangling counts (schedule duration under each bar)", fontsize=10)
    ax1.legend(frameon=False, fontsize=8)

    for o, label in enumerate(labels):
        ax2.semilogx(scales, arrays["margins"][o], "o-", color=COLORS[o], label=label)
    ax2.set_xlabel("noise scale factor")
    ax2.set_ylabel("classification margin")
    ax2.set_title(f"Noisy margin by compilation option (N = {config['n_sites']})", fontsize=10)
    ax2.legend(frameon=False, fontsize=8)
    return _save(fig, meta["name"])


def plot_sample_complexity(config: dict) -> str:
    arrays, meta = load_result(config["output_name"])
    h1s = arrays["h1s"]

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    _style(ax)
    series = [
        ("m_et_ideal", "ET-QCNN, ideal", COLORS[0], "-"),
        ("m_et_noisy", f"ET-QCNN, {config['preset']}", COLORS[0], "--"),
        ("m_sop_ideal", "string order, ideal", COLORS[1], "-"),
        ("m_sop_noisy", f"string order, {config['preset']}", COLORS[1], "--"),
    ]
    for key, label, color, ls in series:
        ax.semilogy(h1s, arrays[key], ls, marker="o", ms=4, color=color, label=label)
    ax.axvline(1.0, color="#888888", lw=0.9, ls=":")
    ax.annotate("critical point", xy=(1.0, ax.get_ylim()[1]), fontsize=8,
                rotation=90, va="top", ha="right", color="#555555")
    ax.set_xlabel("$h_1/J$ (along $h_2 = 0$)")
    ax.set_ylabel("shots for 95% confidence  $M_{min}$")
    ax.set_title(
        f"Sample complexity approaching the transition (N = {config['n_sites']})",
        fontsize=11,
    )
    ax.legend(frameon=False, fontsize=9)
    return _save(fig, meta["name"])


PLOTS = {
    "phase-diagram": plot_phase_diagram,
    "noise-sweep": plot_noise_sweep,
    "error-budget": plot_error_budget,
    "compilation": plot_compilation,
    "sample-complexity": plot_sample_complexity,
}
