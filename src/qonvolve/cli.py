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
