"""Configuration loading and result saving.

Every experiment writes a result as a pair of files under ``results/``:

- ``<name>.npz`` — the numeric arrays, and
- ``<name>.json`` — the resolved configuration, random seed, git commit,
  package versions, and a timestamp.

Figures are drawn only from these saved files, never from in-memory state,
so every figure in the repository can be traced to the exact configuration
and code revision that produced it.
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import numpy as np
import yaml


def load_config(path: str | Path) -> dict:
    """Load a YAML experiment configuration as a plain dict."""
    with open(path, encoding="utf-8") as fh:
        config = yaml.safe_load(fh)
    if not isinstance(config, dict):
        raise ValueError(f"config {path} did not parse to a mapping")
    return config


def git_commit() -> str:
    """Current git commit hash, or 'unknown' outside a repository."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=Path(__file__).resolve().parent,
        )
        return out.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def _package_versions() -> dict[str, str]:
    import matplotlib
    import qiskit
    import qiskit_aer
    import scipy

    return {
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "qiskit": qiskit.__version__,
        "qiskit-aer": qiskit_aer.__version__,
        "matplotlib": matplotlib.__version__,
    }


def save_result(
    name: str,
    arrays: dict[str, np.ndarray],
    config: dict,
    seed: int | None,
    results_dir: str | Path = "results",
) -> Path:
    """Save arrays plus full provenance metadata; returns the .npz path."""
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    npz_path = results_dir / f"{name}.npz"
    np.savez_compressed(npz_path, **arrays)
    meta = {
        "name": name,
        "config": config,
        "seed": seed,
        "git_commit": git_commit(),
        "versions": _package_versions(),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    with open(results_dir / f"{name}.json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    return npz_path


def load_result(name: str, results_dir: str | Path = "results") -> tuple[dict, dict]:
    """Load a saved result: (arrays as a dict, metadata dict)."""
    results_dir = Path(results_dir)
    with np.load(results_dir / f"{name}.npz") as data:
        arrays = {key: data[key] for key in data.files}
    with open(results_dir / f"{name}.json", encoding="utf-8") as fh:
        meta = json.load(fh)
    return arrays, meta
