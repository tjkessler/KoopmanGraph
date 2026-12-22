"""Swing-equation waves on power-grid-like networks, used by the front-page figures.

Each node is a synchronous machine with angle ``theta`` and frequency deviation
``omega``::

    d theta_i / dt = omega_i
    d omega_i / dt = -damping * omega_i + line * sum_{j ~ i} sin(theta_j - theta_i)

All machines and all lines are equal. The system is nonlinear. Near synchrony its
linearization has the known eigenvalues ``s^2 + damping * s + line * gap = 0``, one
pair for every eigenvalue ``gap`` of the graph Laplacian, so a learned spectrum can be
checked.
"""

from __future__ import annotations

import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial import Delaunay

from koopman_graph.baselines import GraphDMDBaseline
from koopman_graph.data import GraphSnapshotSequence, MultiTrajectory

DAMPING, LINE, TIME_STEP, NOISE = 0.15, 1.0, 0.2, 0.01


def grid_network(num_nodes: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Return node positions and the undirected edges of a planar network."""
    generator = np.random.default_rng(seed)
    points = generator.random((6 * num_nodes, 2))
    # Farthest-point sampling spreads the nodes evenly.
    chosen, distance = [0], ((points - points[0]) ** 2).sum(1)
    for _ in range(num_nodes - 1):
        chosen.append(int(distance.argmax()))
        distance = np.minimum(distance, ((points - points[chosen[-1]]) ** 2).sum(1))
    points = points[chosen]
    corners = Delaunay(points).simplices
    pairs = np.unique(
        np.sort(
            np.concatenate([corners[:, [0, 1]], corners[:, [1, 2]], corners[:, [0, 2]]])
        ),
        axis=0,
    )
    length = np.linalg.norm(points[pairs[:, 0]] - points[pairs[:, 1]], axis=1)
    pairs, length = (
        pairs[length < 2.2 * np.median(length)],
        length[length < 2.2 * np.median(length)],
    )
    tree = minimum_spanning_tree(
        coo_matrix((length, pairs.T), shape=(num_nodes, num_nodes))
    ).tocoo()
    in_tree = set(zip(tree.row.tolist(), tree.col.tolist(), strict=True))
    keep = [tuple(p) in in_tree or generator.random() < 0.55 for p in pairs.tolist()]
    pairs = pairs[keep]
    return points, np.concatenate([pairs, pairs[:, ::-1]]).T


def simulate(edges: np.ndarray, state: np.ndarray, steps: int) -> np.ndarray:
    """Integrate the swing equation with RK4; return ``(steps, nodes, 2)``."""
    source, target = edges

    def velocity(x: np.ndarray) -> np.ndarray:
        pull = np.bincount(
            target, np.sin(x[source, 0] - x[target, 0]), minlength=len(x)
        )
        return np.stack([x[:, 1], -DAMPING * x[:, 1] + LINE * pull], axis=1)

    substeps, states = 20, []
    h = TIME_STEP / substeps
    for _ in range(steps):
        states.append(state)
        for _ in range(substeps):
            k1 = velocity(state)
            k2 = velocity(state + h / 2 * k1)
            k3 = velocity(state + h / 2 * k2)
            k4 = velocity(state + h * k3)
            state = state + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return np.stack(states)


def as_sequence(states: np.ndarray, edges: np.ndarray) -> GraphSnapshotSequence:
    """Wrap simulated states as a snapshot sequence."""
    return GraphSnapshotSequence.from_arrays(
        torch.as_tensor(states), torch.as_tensor(edges.copy(), dtype=torch.long)
    )


def training_data(
    num_networks: int = 8, num_nodes: int = 30, steps: int = 40
) -> MultiTrajectory:
    """Return noisy transients on small networks."""
    trajectories = []
    for seed in range(num_networks):
        _, edges = grid_network(num_nodes, seed)
        generator = np.random.default_rng(seed)
        start = 0.6 * generator.standard_normal((num_nodes, 2)) * [0.35, 1.0]
        states = simulate(edges, start, steps)
        states = states + NOISE * generator.standard_normal(states.shape)
        trajectories.append(as_sequence(states, edges))
    return MultiTrajectory(trajectories)


def unseen_disturbance(
    num_nodes: int = 300, steps: int = 76, seed: int = 99
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return positions, edges, and states of a local disturbance on a large network."""
    points, edges = grid_network(num_nodes, seed)
    center = np.argmin(((points - [0.25, 0.3]) ** 2).sum(1))
    radius = np.linalg.norm(points - points[center], axis=1)
    kick = 2.0 * np.exp(-((radius / 0.07) ** 2))
    return points, edges, simulate(edges, np.stack([0 * kick, kick], axis=1), steps)


def fit_operator(data: MultiTrajectory) -> GraphDMDBaseline:
    """Fit the graph operator by least squares."""
    return GraphDMDBaseline(
        time_step=TIME_STEP,
        adjacency="laplacian",
        filter_degree=2,
        dictionary="linear",
    ).fit(data)


def graph_modes(edges: np.ndarray, num_nodes: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the eigenvalues and eigenvectors of the Laplacian, smoothest first."""
    links = np.zeros((num_nodes, num_nodes))
    links[edges[0], edges[1]] = 1.0
    return np.linalg.eigh(np.diag(links.sum(1)) - links)


def exact_rate(gap: np.ndarray) -> np.ndarray:
    """Return the upper eigenvalue ``s`` near synchrony for Laplacian eigenvalues."""
    return -DAMPING / 2 + np.sqrt((DAMPING / 2) ** 2 - LINE * gap + 0j)


def learned_rate(model: GraphDMDBaseline, gap: np.ndarray) -> np.ndarray:
    """Return the upper rate of the fitted operator for Laplacian eigenvalues."""
    hops = [k.detach().numpy() for k in model.operator._kronecker_hop_matrices()]
    rates = []
    for value in gap:
        block = sum(value**power * factor for power, factor in enumerate(hops))
        pair = np.log(np.linalg.eigvals(block).astype(complex)) / TIME_STEP
        rates.append(max(pair, key=lambda rate: (round(rate.imag, 9), rate.real)))
    return np.array(rates)
