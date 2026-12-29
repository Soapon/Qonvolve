"""Training the QCNN on ground states along the solvable line h2 = 0.

Protocol (Cong et al., Methods; docs/decisions.md D4): M = 40 evenly spaced
points with h1/J in [0, 2] at h2 = 0, labeled y = 1 inside the SPT phase
(h1 < J) and y = 0 outside — the range is chosen so the classes are balanced.
Loss is the mean squared error of Cong et al. Eq. (1),

    L = (1/2M) sum_a (y_a - f(psi_a))^2,

minimized with L-BFGS-B on exact adjoint gradients, with several fixed-seed
random restarts (the loss landscape has local minima; restarts are cheap at
these sizes).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.optimize

from qonvolve.fastsim import batched_block_gradient, expectation_z, run_blocks
from qonvolve.model import ground_state
from qonvolve.qcnn import QCNN, build_qcnn


def training_set(
    n_sites: int = 9, n_points: int = 40, h1_max: float = 2.0
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    """Ground states, labels, and h1 values of the Cong training line.

    Labels: y = 1 (SPT) for h1 < J = 1, else 0. np.linspace(0, 2, 40) has no
    point exactly at the critical h1 = 1, and 20 points on each side.
    """
    h1s = np.linspace(0.0, h1_max, n_points)
    states = [ground_state(n_sites, h1=float(h1), h2=0.0).vector for h1 in h1s]
    labels = (h1s < 1.0).astype(float)
    return states, labels, h1s


def qcnn_output(qcnn: QCNN, params: np.ndarray, state: np.ndarray) -> float:
    """f(psi) = (1 - <Z_readout>)/2 in [0, 1]; f -> 1 means SPT."""
    psi = run_blocks(list(qcnn.blocks), params, state[:, None], qcnn.n_sites)[:, 0]
    return 0.5 * (1.0 - expectation_z(psi, qcnn.readout_qubit, qcnn.n_sites))


def qcnn_outputs(qcnn: QCNN, params: np.ndarray, batch: np.ndarray) -> np.ndarray:
    """Batched outputs for a (2**n, M) batch of input states."""
    psi = run_blocks(list(qcnn.blocks), params, batch, qcnn.n_sites)
    index = np.arange(2**qcnn.n_sites)
    signs = (1.0 - 2.0 * ((index >> qcnn.readout_qubit) & 1))[:, None]
    z = np.real(np.einsum("ia,ia->a", psi.conj(), signs * psi))
    return 0.5 * (1.0 - z)


def _loss_and_grad(
    params: np.ndarray, qcnn: QCNN, batch: np.ndarray, labels: np.ndarray
) -> tuple[float, np.ndarray]:
    """MSE loss and its exact gradient over the whole training batch.

    One batched forward + one batched adjoint sweep. With f = (1 - z)/2,
    dL/dtheta = (1/M) sum_a (f_a - y_a) * (-1/2) * dz_a/dtheta, so the
    adjoint weights are w_a = -(f_a - y_a) / (2M).
    """
    m = batch.shape[1]
    captured: dict[str, np.ndarray] = {}

    def weights(z_values: np.ndarray) -> np.ndarray:
        f = 0.5 * (1.0 - z_values)
        captured["f"] = f
        return -(f - labels) / (2.0 * m)

    _, grad = batched_block_gradient(
        list(qcnn.blocks), params, batch, weights, qcnn.readout_qubit, qcnn.n_sites
    )
    f = captured["f"]
    loss = float(np.sum((labels - f) ** 2) / (2.0 * m))
    return loss, grad


@dataclass(frozen=True)
class TrainingResult:
    params: np.ndarray
    loss: float
    accuracy: float
    restart_losses: tuple[float, ...]
    seed: int


def train_qcnn(
    n_sites: int = 9,
    n_restarts: int = 5,
    seed: int = 7,
    maxiter: int = 400,
) -> TrainingResult:
    """Train with L-BFGS-B from ``n_restarts`` fixed-seed random starts.

    Returns the best restart by final loss. Deterministic for fixed inputs.
    """
    qcnn = build_qcnn(n_sites)
    states, labels, _ = training_set(n_sites)
    batch = np.column_stack(states)
    rng = np.random.default_rng(seed)

    best: tuple[float, np.ndarray] | None = None
    restart_losses = []
    for _ in range(n_restarts):
        x0 = rng.uniform(0.0, 2.0 * np.pi, size=qcnn.n_params)
        result = scipy.optimize.minimize(
            _loss_and_grad,
            x0,
            args=(qcnn, batch, labels),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": maxiter},
        )
        restart_losses.append(float(result.fun))
        if best is None or result.fun < best[0]:
            best = (float(result.fun), result.x.copy())

    assert best is not None
    params = best[1]
    outputs = np.array([qcnn_output(qcnn, params, s) for s in states])
    accuracy = float(np.mean((outputs > 0.5) == (labels > 0.5)))
    return TrainingResult(
        params=params,
        loss=best[0],
        accuracy=accuracy,
        restart_losses=tuple(restart_losses),
        seed=seed,
    )
