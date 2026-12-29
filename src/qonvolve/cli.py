"""Command-line interface for qonvolve.

Each experiment is one subcommand that reads a YAML configuration file,
runs the experiment, and writes its results (data + metadata) under
``results/``. Figures are drawn only from those saved results by the
corresponding ``plot-*`` subcommands. Subcommands are registered as the
milestones that implement them land.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np


def _grid_axis(spec: dict) -> np.ndarray:
    """Turn {min, max, num} from a config into a linspace."""
    return np.linspace(spec["min"], spec["max"], spec["num"])


def _cmd_precompute_grid(args: argparse.Namespace) -> int:
    """Diagonalize and cache ground states on the configured (h1, h2) grid."""
    from qonvolve.io import load_config
    from qonvolve.model import ground_state, string_order_expectation

    config = load_config(args.config)
    n = config["n_sites"]
    h1s = _grid_axis(config["h1"])
    h2s = _grid_axis(config["h2"])
    total = len(h1s) * len(h2s)
    done = 0
    for h1 in h1s:
        for h2 in h2s:
            state = ground_state(n, h1=float(h1), h2=float(h2))
            done += 1
            if done % 50 == 0 or done == total:
                sop = string_order_expectation(state)
                print(
                    f"[{done}/{total}] N={n} h1={h1:+.3f} h2={h2:+.3f} "
                    f"E={state.energy:+.4f} <S>={sop:+.3f}"
                )
    print(f"cached {total} ground states for N={n}")
    return 0


def _cmd_train_qcnn(args: argparse.Namespace) -> int:
    """Train the QCNN on the h2 = 0 line and save parameters + diagnostics."""
    import numpy as np

    from qonvolve.io import load_config, save_result
    from qonvolve.qcnn import build_qcnn
    from qonvolve.training import qcnn_outputs, train_qcnn, training_set

    config = load_config(args.config)
    result = train_qcnn(
        n_sites=config["n_sites"],
        n_restarts=config["n_restarts"],
        seed=config["seed"],
        maxiter=config["maxiter"],
    )
    qcnn = build_qcnn(config["n_sites"])
    states, labels, h1s = training_set(config["n_sites"])
    outputs = qcnn_outputs(qcnn, result.params, np.column_stack(states))
    path = save_result(
        config["output_name"],
        {
            "params": result.params,
            "h1s": h1s,
            "labels": labels,
            "outputs": outputs,
            "restart_losses": np.array(result.restart_losses),
        },
        config=config,
        seed=config["seed"],
    )
    print(f"trained: loss={result.loss:.5f} train-accuracy={result.accuracy:.3f}")
    print(f"saved {path}")
    return 0


def _cmd_compile_report(args: argparse.Namespace) -> int:
    """Compile a circuit under each gate-set/connectivity option and report
    native gate counts, depth (parallel native layers), and duration."""
    import numpy as np

    from qonvolve.compiler import compile_circuit, equivalent_up_to_global_phase
    from qonvolve.io import load_config, load_result, save_result

    config = load_config(args.config)
    circuit_kind = config["circuit"]
    if circuit_kind == "qcnn-trained":
        from qonvolve.qcnn import build_qcnn, to_qiskit

        arrays, _ = load_result(config["trained_result"])
        qcnn = build_qcnn(config["n_sites"])
        circuit = to_qiskit(qcnn, arrays["params"])
    elif circuit_kind == "error-tolerant":
        from qonvolve.etqcnn import build_unitary_form

        circuit = build_unitary_form(config["n_sites"], depth=config.get("depth", 1))
    else:
        raise ValueError(f"unknown circuit kind {circuit_kind!r}")

    rows = []
    print(
        f"{'option':<24}{'cz':>6}{'ccz':>6}{'glob':>6}"
        f"{'rz':>6}{'move':>6}{'depth':>7}{'us':>10}"
    )
    for option in config["options"]:
        compiled = compile_circuit(
            circuit, connectivity=option["connectivity"], use_ccz=option["use_ccz"]
        )
        if config.get("verify", True):
            if not equivalent_up_to_global_phase(circuit, compiled):
                raise RuntimeError(f"compiled circuit not equivalent for {option}")
        counts = compiled.counts()
        label = f"{option['connectivity']}{'+ccz' if option['use_ccz'] else ''}"
        rows.append(
            [
                counts["cz"],
                counts["ccz"],
                counts["global"],
                counts["rz"],
                counts["move"],
                compiled.depth(),
                compiled.duration_us(),
            ]
        )
        print(
            f"{label:<24}{counts['cz']:>6}{counts['ccz']:>6}{counts['global']:>6}"
            f"{counts['rz']:>6}{counts['move']:>6}{compiled.depth():>7}"
            f"{compiled.duration_us():>10.2f}"
        )
    save_result(
        config["output_name"],
        {
            "table": np.array(rows, dtype=float),
            "columns": np.array(["cz", "ccz", "global", "rz", "move", "depth", "duration_us"]),
            "options": np.array(
                [f"{o['connectivity']}{'+ccz' if o['use_ccz'] else ''}" for o in config["options"]]
            ),
        },
        config=config,
        seed=None,
    )
    print(f"saved results/{config['output_name']}.npz (verified equivalent)")
    return 0


def _resolve_experiment_config(args: argparse.Namespace) -> dict:
    """Load a config; with --quick, merge its `quick:` override block."""
    from qonvolve.io import load_config

    config = load_config(args.config)
    if getattr(args, "quick", False):
        overrides = config.get("quick", {})
        config = {**config, **overrides}
    config.pop("quick", None)
    return config


def _cmd_run(args: argparse.Namespace) -> int:
    """Run the experiment named in the config and save its result."""
    from qonvolve.experiments import EXPERIMENTS

    config = _resolve_experiment_config(args)
    name = config["experiment"]
    if name not in EXPERIMENTS:
        raise ValueError(f"unknown experiment {name!r}; have {sorted(EXPERIMENTS)}")
    path = EXPERIMENTS[name](config)
    print(f"saved {path}")
    return 0


def _cmd_plot(args: argparse.Namespace) -> int:
    """Draw the experiment's figure from its saved result."""
    from qonvolve.plots import PLOTS

    config = _resolve_experiment_config(args)
    name = config["experiment"]
    if name not in PLOTS:
        raise ValueError(f"unknown experiment {name!r}; have {sorted(PLOTS)}")
    path = PLOTS[name](config)
    print(f"saved {path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level argument parser with one subparser per command."""
    parser = argparse.ArgumentParser(
        prog="qonvolve",
        description="QCNN phase recognition on simulated neutral-atom hardware.",
    )
    parser.add_argument(
        "--version", action="version", version="%(prog)s 0.1.0"
    )
    sub = parser.add_subparsers(dest="command")

    grid = sub.add_parser(
        "precompute-grid",
        help="diagonalize and cache ground states on an (h1, h2) grid",
        description=(
            "Reads a YAML config with n_sites and h1/h2 axis specs "
            "({min, max, num}) and fills the on-disk ground-state cache."
        ),
    )
    grid.add_argument("--config", required=True, help="YAML grid configuration")
    grid.set_defaults(func=_cmd_precompute_grid)

    train = sub.add_parser(
        "train-qcnn",
        help="train the QCNN on ground states along h2 = 0 (Cong et al. protocol)",
        description=(
            "Trains with L-BFGS-B on exact adjoint gradients from fixed-seed "
            "random restarts and saves parameters plus training diagnostics "
            "under results/."
        ),
    )
    train.add_argument("--config", required=True, help="YAML training configuration")
    train.set_defaults(func=_cmd_train_qcnn)

    report = sub.add_parser(
        "compile-report",
        help="gate counts, depth and duration for each compilation option",
        description=(
            "Compiles the configured circuit under every listed gate-set and "
            "connectivity option, verifies unitary equivalence, prints the "
            "table, and saves it under results/."
        ),
    )
    report.add_argument("--config", required=True, help="YAML report configuration")
    report.set_defaults(func=_cmd_compile_report)

    run = sub.add_parser(
        "run",
        help="run the experiment named in the config, saving data under results/",
        description=(
            "Runs the experiment given by the config's `experiment:` key and "
            "saves arrays + provenance under results/. --quick merges the "
            "config's `quick:` override block (smaller grids/shots)."
        ),
    )
    run.add_argument("--config", required=True, help="YAML experiment configuration")
    run.add_argument("--quick", action="store_true", help="reduced-size quick mode")
    run.set_defaults(func=_cmd_run)

    plot = sub.add_parser(
        "plot",
        help="draw the experiment's figure from its saved result",
        description=(
            "Reads the saved result named in the config and writes the figure "
            "to results/figures/. Never recomputes."
        ),
    )
    plot.add_argument("--config", required=True, help="YAML experiment configuration")
    plot.add_argument("--quick", action="store_true", help="match a --quick run")
    plot.set_defaults(func=_cmd_plot)

    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point for the ``qonvolve`` console script."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
