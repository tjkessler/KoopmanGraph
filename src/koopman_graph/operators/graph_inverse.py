"""Approximate inverse steps for ``sparsity="block_diagonal"``.

One small system is solved per node instead of one large system for the network. For the
exact inverse use ``sparsity="dense"``.
"""

from __future__ import annotations

import torch
from torch import Tensor

from koopman_graph import _linalg
from koopman_graph.graph_utils.topology import (
    hyperedge_normalized_adjacency_matvec,
    random_walk_normalized_adjacency_matvec,
    symmetric_normalized_adjacency_matvec,
)
from koopman_graph.operators.graph_types import GraphAdjacency


def _invert_square(matrix: Tensor) -> Tensor:
    """Invert a matrix, or return the pseudo-inverse if it is singular.

    Parameters
    ----------
    matrix : Tensor
        Square matrix.

    Returns
    -------
    Tensor
        Inverse with the shape of ``matrix``.
    """
    try:
        return torch.linalg.inv(matrix)
    except RuntimeError:
        return _linalg.pinv(matrix)


def apply_self_inverse(
    rhs: Tensor,
    *,
    k_self: Tensor | None = None,
    k_self_blocks: Tensor | None = None,
) -> Tensor:
    """Solve ``Z @ K.T = R`` for ``Z``, node by node.

    Parameters
    ----------
    rhs : Tensor
        Right-hand side ``R`` with shape ``(num_nodes, latent_dim)``.
    k_self : Tensor or None, optional
        Matrix ``K`` shared by all nodes, with shape ``(latent_dim, latent_dim)``.
    k_self_blocks : Tensor or None, optional
        One matrix per node, with shape ``(num_nodes, latent_dim, latent_dim)``.

    Returns
    -------
    Tensor
        Solution ``Z`` with the shape of ``rhs``.

    Raises
    ------
    ValueError
        If both or neither of ``k_self`` and ``k_self_blocks`` are given, or a shape is
        wrong.
    """
    if (k_self is None) == (k_self_blocks is None):
        msg = "provide exactly one of k_self or k_self_blocks"
        raise ValueError(msg)
    if rhs.ndim != 2:
        msg = f"rhs must have shape (num_nodes, latent_dim), got {tuple(rhs.shape)}"
        raise ValueError(msg)

    if k_self is not None:
        if k_self.shape != (rhs.shape[-1], rhs.shape[-1]):
            msg = (
                f"k_self must have shape ({rhs.shape[-1]}, {rhs.shape[-1]}), "
                f"got {tuple(k_self.shape)}"
            )
            raise ValueError(msg)
        return rhs @ _invert_square(k_self).T

    assert k_self_blocks is not None
    num_nodes, latent_dim = rhs.shape
    if k_self_blocks.shape != (num_nodes, latent_dim, latent_dim):
        msg = (
            "k_self_blocks must have shape "
            f"({num_nodes}, {latent_dim}, {latent_dim}), "
            f"got {tuple(k_self_blocks.shape)}"
        )
        raise ValueError(msg)
    # K_i z_i = r_i, solved for all nodes at once.
    try:
        return torch.linalg.solve(k_self_blocks, rhs.unsqueeze(-1)).squeeze(-1)
    except RuntimeError:
        return torch.stack(
            [
                rhs[index] @ _invert_square(k_self_blocks[index]).T
                for index in range(num_nodes)
            ]
        )


def _apply_factor(mixed: Tensor, factor: Tensor) -> Tensor:
    """Multiply node states by one matrix, or by one matrix per node.

    Parameters
    ----------
    mixed : Tensor
        Node states with shape ``(N, d)``.
    factor : Tensor
        Matrix with shape ``(d, d)``, or matrices with shape ``(N, d, d)``.

    Returns
    -------
    Tensor
        Node states with shape ``(N, d)``.
    """
    if factor.ndim == 2:
        return mixed @ factor.T
    return torch.einsum("nab,nb->na", factor, mixed)


def block_diagonal_graph_inverse_advance(
    z_adjusted: Tensor,
    *,
    k_self: Tensor,
    k_nbr: Tensor,
    edge_index: Tensor,
    edge_weight: Tensor | None = None,
    k_self_blocks: Tensor | None = None,
    adjacency: GraphAdjacency = "symmetric",
    k_bwd: Tensor | None = None,
) -> Tensor:
    """Recover the previous state of a graph operator approximately.

    Subtracts the neighbor coupling evaluated at the later state, then inverts the self
    matrix of each node. This is one step of Jacobi iteration. It is exact when the
    graph has no edges or the neighbor matrices are zero, and accurate when they are
    small.

    Parameters
    ----------
    z_adjusted : Tensor
        Latent states after the forward step, minus the control term, with shape
        ``(num_nodes, latent_dim)``.
    k_self : Tensor
        Self matrix shared by all nodes. Ignored when ``k_self_blocks`` is given.
    k_nbr : Tensor
        Neighbor matrix with shape ``(latent_dim, latent_dim)``, or one per node.
    edge_index : Tensor
        Edge index with shape ``(2, num_edges)``.
    edge_weight : Tensor or None, optional
        Edge weights with shape ``(num_edges,)``.
    k_self_blocks : Tensor or None, optional
        One self matrix per node, with shape ``(num_nodes, latent_dim, latent_dim)``.
    adjacency : {"symmetric", "random_walk", "dual_random_walk"}, optional
        How the adjacency is normalized. Must match the forward step.
    k_bwd : Tensor or None, optional
        Backward neighbor matrix, required for ``"dual_random_walk"``.

    Returns
    -------
    Tensor
        Approximate previous latent states with the shape of ``z_adjusted``.

    Raises
    ------
    ValueError
        If ``adjacency`` is unknown or ``k_bwd`` is missing.
    """
    if adjacency == "symmetric":
        neighbor = symmetric_normalized_adjacency_matvec(
            edge_index,
            z_adjusted,
            edge_weight=edge_weight,
            num_nodes=z_adjusted.shape[0],
        )
        rhs = z_adjusted - _apply_factor(neighbor, k_nbr)
    elif adjacency == "random_walk":
        neighbor = random_walk_normalized_adjacency_matvec(
            edge_index,
            z_adjusted,
            edge_weight=edge_weight,
            num_nodes=z_adjusted.shape[0],
            direction="forward",
        )
        rhs = z_adjusted - _apply_factor(neighbor, k_nbr)
    elif adjacency == "dual_random_walk":
        if k_bwd is None:
            msg = "k_bwd is required when adjacency='dual_random_walk'"
            raise ValueError(msg)
        neighbor_fwd = random_walk_normalized_adjacency_matvec(
            edge_index,
            z_adjusted,
            edge_weight=edge_weight,
            num_nodes=z_adjusted.shape[0],
            direction="forward",
        )
        neighbor_bwd = random_walk_normalized_adjacency_matvec(
            edge_index,
            z_adjusted,
            edge_weight=edge_weight,
            num_nodes=z_adjusted.shape[0],
            direction="backward",
        )
        rhs = z_adjusted - _apply_factor(neighbor_fwd, k_nbr) - neighbor_bwd @ k_bwd.T
    else:
        msg = (
            "adjacency must be 'symmetric', 'random_walk', or "
            f"'dual_random_walk', got {adjacency!r}"
        )
        raise ValueError(msg)

    if k_self_blocks is None:
        return apply_self_inverse(rhs, k_self=k_self)
    return apply_self_inverse(rhs, k_self_blocks=k_self_blocks)


def block_diagonal_hypergraph_inverse_advance(
    z_adjusted: Tensor,
    *,
    k_self: Tensor,
    k_hedge: Tensor,
    hyperedge_index: Tensor,
    hyperedge_weight: Tensor | None = None,
    k_self_blocks: Tensor | None = None,
) -> Tensor:
    """Recover the previous state of a hypergraph operator approximately.

    Same method as :func:`block_diagonal_graph_inverse_advance`, with the hyperedge
    coupling in place of the neighbor coupling. It is exact when there are no hyperedges
    or ``k_hedge`` is zero.

    Parameters
    ----------
    z_adjusted : Tensor
        Latent states after the forward step, minus the control term, with shape
        ``(num_nodes, latent_dim)``.
    k_self : Tensor
        Self matrix shared by all nodes. Ignored when ``k_self_blocks`` is given.
    k_hedge : Tensor
        Hyperedge matrix with shape ``(latent_dim, latent_dim)``, or one per node.
    hyperedge_index : Tensor
        Pairs of node and hyperedge with shape ``(2, nnz)``.
    hyperedge_weight : Tensor or None, optional
        Hyperedge weights.
    k_self_blocks : Tensor or None, optional
        One self matrix per node, with shape ``(num_nodes, latent_dim, latent_dim)``.

    Returns
    -------
    Tensor
        Approximate previous latent states with the shape of ``z_adjusted``.
    """
    coupled = hyperedge_normalized_adjacency_matvec(
        hyperedge_index,
        z_adjusted,
        hyperedge_weight=hyperedge_weight,
        num_nodes=z_adjusted.shape[0],
    )
    rhs = z_adjusted - _apply_factor(coupled, k_hedge)
    if k_self_blocks is None:
        return apply_self_inverse(rhs, k_self=k_self)
    return apply_self_inverse(rhs, k_self_blocks=k_self_blocks)
