"""Estimate which nodes influence each other from snapshots.

Fits a linear map from the full state at one step to the next by least squares, and
reduces it to one coupling strength per pair of nodes. Use it when the graph is unknown,
or to check a graph you assume. The estimate measures linear one-step prediction, so a
common cause can appear as coupling between two nodes.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor
from torch_geometric.data import Data

from koopman_graph.baselines.base import (
    fit_row_operator,
    flatten_snapshots,
    require_static_topology,
)
from koopman_graph.data import GraphSnapshotSequence, resolve_sequence
from koopman_graph.data.validation import warn_about_ignored_masks


@dataclass(frozen=True)
class CouplingEstimate:
    """Coupling strengths between nodes, estimated from snapshots.

    Attributes
    ----------
    coupling : Tensor
        Coupling strengths with shape ``(num_nodes, num_nodes)``. Entry ``(i, j)``
        measures how much node ``i`` at the next step depends on node ``j`` now:
        ``|K_ij|`` for one feature per node, and the Frobenius norm of the ``(i, j)``
        block of the fitted map otherwise.
    edge_index : Tensor
        Directed edges above the threshold with shape ``(2, E)``, without self-loops,
        oriented as requested by ``edge_convention``.
    edge_weight : Tensor
        Coupling strength of each edge with shape ``(E,)``.
    rank : int or None
        Rank of the truncated fit, or ``None`` for full least squares.
    """

    coupling: Tensor
    edge_index: Tensor
    edge_weight: Tensor
    rank: int | None


def _block_frobenius_coupling(
    operator: Tensor,
    num_nodes: int,
    in_channels: int,
) -> Tensor:
    """Reduce a map on the full state to one strength per pair of nodes.

    Parameters
    ----------
    operator : Tensor
        Map with shape ``(num_nodes * in_channels, num_nodes * in_channels)``.
    num_nodes : int
        Number of nodes.
    in_channels : int
        Number of features per node.

    Returns
    -------
    Tensor
        Block norms with shape ``(num_nodes, num_nodes)``.

    Raises
    ------
    ValueError
        If ``operator`` does not have the expected shape.
    """
    state_dim = num_nodes * in_channels
    if operator.shape != (state_dim, state_dim):
        msg = (
            f"operator must have shape {(state_dim, state_dim)}, "
            f"got {tuple(operator.shape)}"
        )
        raise ValueError(msg)
    if in_channels == 1:
        return operator.abs()

    coupling = torch.empty(
        num_nodes,
        num_nodes,
        dtype=operator.dtype,
        device=operator.device,
    )
    for row in range(num_nodes):
        row_slice = slice(row * in_channels, (row + 1) * in_channels)
        for col in range(num_nodes):
            col_slice = slice(col * in_channels, (col + 1) * in_channels)
            block = operator[row_slice, col_slice]
            coupling[row, col] = torch.linalg.vector_norm(block)
    return coupling


def _threshold_edges(coupling: Tensor, threshold: float) -> tuple[Tensor, Tensor]:
    """List the pairs of distinct nodes with coupling of at least ``threshold``.

    Parameters
    ----------
    coupling : Tensor
        Coupling strengths with shape ``(N, N)``.
    threshold : float
        Smallest strength to keep.

    Returns
    -------
    edge_index : Tensor
        ``(row, column)`` pairs with shape ``(2, E)``.
    edge_weight : Tensor
        Strengths with shape ``(E,)``.

    Raises
    ------
    ValueError
        If ``threshold`` is negative.
    """
    if threshold < 0:
        msg = f"threshold must be non-negative, got {threshold}"
        raise ValueError(msg)
    num_nodes = coupling.shape[0]
    mask = coupling >= threshold
    eye = torch.eye(num_nodes, dtype=torch.bool, device=coupling.device)
    mask = mask & ~eye
    rows, cols = torch.nonzero(mask, as_tuple=True)
    edge_index = torch.stack([rows, cols], dim=0)
    edge_weight = coupling[rows, cols]
    return edge_index, edge_weight


def estimate_coupling_from_snapshots(
    sequence: GraphSnapshotSequence | Sequence[Data],
    *,
    rank: int | None = None,
    threshold: float,
    edge_convention: Literal["operator", "source_to_target"] = "operator",
) -> CouplingEstimate:
    """Estimate coupling between nodes by a linear fit to snapshots.

    Fits one matrix for the whole network, so it needs more snapshots than ``num_nodes *
    in_channels``, or a small ``rank``. With fewer snapshots the fit is not unique and
    the strengths are unreliable.

    Parameters
    ----------
    sequence : GraphSnapshotSequence or sequence of Data
        Snapshots on a fixed graph without hyperedges, at least two. Only the node
        features are used.
    rank : int or None, optional
        Rank of a truncated singular value decomposition of the data. ``None`` (default)
        uses full least squares.
    threshold : float
        Smallest coupling strength that counts as an edge, in units of next-step change
        per unit of the neighbor's state.
    edge_convention : {"operator", "source_to_target"}, optional
        Orientation of the returned edges for an influence of ``j`` on ``i``.
        ``"operator"`` (default) stores ``(i, j)``, which
        :class:`~koopman_graph.operators.GraphKoopmanOperator` with
        ``adjacency="random_walk"`` expects. ``"source_to_target"`` stores ``(j, i)``,
        which PyTorch Geometric layers and the GNN encoders expect. Both agree for
        symmetric coupling.

    Returns
    -------
    CouplingEstimate
        Coupling matrix, edges above the threshold, and the rank used.

    Raises
    ------
    ValueError
        If the graph changes or has hyperedges, there are fewer than two snapshots, or
        ``rank``, ``threshold``, or ``edge_convention`` is invalid.
    """
    if edge_convention not in ("operator", "source_to_target"):
        msg = (
            "edge_convention must be 'operator' or 'source_to_target', "
            f"got {edge_convention!r}"
        )
        raise ValueError(msg)
    resolved = resolve_sequence(sequence)
    require_static_topology(resolved)
    warn_about_ignored_masks(resolved, "estimate_coupling_from_snapshots")
    if resolved.num_timesteps < 2:
        msg = "estimate_coupling_from_snapshots requires at least two snapshots"
        raise ValueError(msg)

    states = flatten_snapshots(resolved)
    operator = fit_row_operator(states[:-1], states[1:], rank)
    num_nodes = resolved.num_nodes
    in_channels = resolved.in_channels
    coupling = _block_frobenius_coupling(operator, num_nodes, in_channels)
    edge_index, edge_weight = _threshold_edges(coupling, threshold)
    if edge_convention == "source_to_target":
        edge_index = edge_index.flip(0)
    return CouplingEstimate(
        coupling=coupling,
        edge_index=edge_index,
        edge_weight=edge_weight,
        rank=rank,
    )
