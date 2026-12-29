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


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level argument parser with one subparser per command."""
    parser = argparse.ArgumentParser(
        prog="qonvolve",
        description="QCNN phase recognition on simulated neutral-atom hardware.",
    )
    parser.add_argument(
        "--version", action="version", version="%(prog)s 0.1.0"
    )
    parser.add_subparsers(dest="command")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point for the ``qonvolve`` console script."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
