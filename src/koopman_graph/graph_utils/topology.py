"""Normalized adjacency matrices and Laplacians, and access to graph inputs.

Three normalizations are used:

- Symmetric, ``D^{-1/2} A D^{-1/2}``, for undirected graphs.
- Random walk, ``D_out^{-1} A`` along the edges or ``D_in^{-1} A^T`` against them, for
  directed graphs.
- Their counterparts for hyperedges.

Each comes as a dense matrix and as a function that multiplies node features by it. In
all of them the weights of repeated edges add up, and nodes without neighbors give
zeros.

References
----------
Ducournau, A. and Bretto, A. (2014). Random walks in directed hypergraphs and
application to semi-supervised image segmentation. *Computer Vision and Image
Understanding* 120:91–102. https://doi.org/10.1016/j.cviu.2013.10.012
(``Ducournau2014DirectedHypergraphs``).
"""

from __future__ import annotations

import copy
from collections.abc import Sequence
from typing import Literal

import torch
from torch import Tensor
from torch_geometric.data import Data, HeteroData

RandomWalkDirection = Literal["forward", "backward"]
RelationNormalization = Literal["rgcn_in_degree", "random_walk"]
RELATION_NORMALIZATION_MODES: frozenset[str] = frozenset(
    {"rgcn_in_degree", "random_walk"}
)

# Smallest degree used as divisor, as in DCRNN.
_RANDOM_WALK_DEGREE_FLOOR = 1e-6

# Last hyperedge matrix, with copies of the incidence and weights it was built from.
_HatCacheEntry = tuple[tuple[object, ...], Tensor, Tensor | None, Tensor]
_hat_cache: _HatCacheEntry | None = None


def clear_hyperedge_cache() -> None:
    """Forget the stored hyperedge matrix to free memory.

    Results never depend on this. The matrix is rebuilt when the incidence or the
    weights change, and it is not saved with models.
    """
    global _hat_cache
    _hat_cache = None


def _same_values(left: Tensor | None, right: Tensor | None) -> bool:
    """Return whether two tensors, or two missing tensors, are identical.

    Parameters
    ----------
    left, right : Tensor or None
        Tensors to compare.

    Returns
    -------
    bool
        ``True`` when both are ``None`` or agree in dtype, device, and values.
    """
    if left is None or right is None:
        return left is right
    return (
        left.dtype == right.dtype
        and left.device == right.device
        and torch.equal(left, right)
    )


def snapshot_edge_weight(snapshot: Data) -> Tensor | None:
    """Return the edge weights of a graph, if it has any.

    Parameters
    ----------
    snapshot : Data
        Graph that may have ``edge_weight``.

    Returns
    -------
    Tensor or None
        Weights with shape ``(num_edges,)``, or ``None``.
    """
    edge_weight = getattr(snapshot, "edge_weight", None)
    if edge_weight is None:
        return None
    return edge_weight


def snapshot_hyperedge_index(snapshot: Data) -> Tensor | None:
    """Return the hyperedges of a graph, if it has any.

    Parameters
    ----------
    snapshot : Data
        Graph that may have ``hyperedge_index``.

    Returns
    -------
    Tensor or None
        Pairs of node (row 0) and hyperedge (row 1) with shape ``(2, nnz)``, or
        ``None``.
    """
    hyperedge_index = getattr(snapshot, "hyperedge_index", None)
    if hyperedge_index is None:
        return None
    return hyperedge_index


def snapshot_tail_index(snapshot: Data) -> Tensor | None:
    """Return the tails of the directed hyperedges of a graph, if it has any.

    Parameters
    ----------
    snapshot : Data
        Graph that may have ``tail_index``.

    Returns
    -------
    Tensor or None
        Pairs of tail node and hyperedge with shape ``(2, nnz)``, or ``None``.
    """
    tail_index = getattr(snapshot, "tail_index", None)
    if tail_index is None:
        return None
    return tail_index


def snapshot_head_index(snapshot: Data) -> Tensor | None:
    """Return the heads of the directed hyperedges of a graph, if it has any.

    Parameters
    ----------
    snapshot : Data
        Graph that may have ``head_index``.

    Returns
    -------
    Tensor or None
        Pairs of head node and hyperedge with shape ``(2, nnz)``, or ``None``.
    """
    head_index = getattr(snapshot, "head_index", None)
    if head_index is None:
        return None
    return head_index


def snapshot_hyperedge_weight(snapshot: Data) -> Tensor | None:
    """Return the hyperedge weights of a graph, if it has any.

    Parameters
    ----------
    snapshot : Data
        Graph that may have ``hyperedge_weight``.

    Returns
    -------
    Tensor or None
        Weights with shape ``(num_hyperedges,)``, or ``None``.
    """
    hyperedge_weight = getattr(snapshot, "hyperedge_weight", None)
    if hyperedge_weight is None:
        return None
    return hyperedge_weight


def dense_hyperedge_normalized_adjacency(
    hyperedge_index: Tensor,
    *,
    num_nodes: int,
    hyperedge_weight: Tensor | None = None,
    dtype: torch.dtype,
    device: torch.device | None = None,
) -> Tensor:
    """Assemble the symmetric normalized matrix of a hypergraph.

    With the incidence matrix ``B``, which has one row per node and one column per
    hyperedge, the diagonal matrix ``W`` of hyperedge weights, node degrees
    ``D_v = diag(B w)``, and hyperedge sizes ``D_e = diag(B^T 1)``, it is

    .. math::

        \\hat{H} = D_v^{-1/2} B W D_e^{-1} B^{\\top} D_v^{-1/2}.

    Nodes without hyperedges give a zero row and column. The last matrix is kept and
    reused while the arguments stay the same.

    Parameters
    ----------
    hyperedge_index : Tensor
        Pairs of node (row 0) and hyperedge (row 1) with shape ``(2, nnz)``. Repeated
        pairs count once.
    num_nodes : int
        Number of nodes ``N``.
    hyperedge_weight : Tensor or None, optional
        Non-negative weights with shape ``(num_hyperedges,)``. Default is one.
    dtype : torch.dtype
        Type of the result.
    device : torch.device or None, optional
        Device of the result. Default is that of ``hyperedge_index``.

    Returns
    -------
    Tensor
        Matrix with shape ``(num_nodes, num_nodes)``.

    Raises
    ------
    ValueError
        If ``hyperedge_index`` or ``hyperedge_weight`` has the wrong shape, or
        ``num_nodes`` is negative.
    """
    global _hat_cache

    if num_nodes < 0:
        msg = f"num_nodes must be >= 0, got {num_nodes}"
        raise ValueError(msg)
    if hyperedge_index.ndim != 2 or hyperedge_index.shape[0] != 2:
        msg = (
            "hyperedge_index must have shape (2, nnz), "
            f"got {tuple(hyperedge_index.shape)}"
        )
        raise ValueError(msg)

    resolved_device = device if device is not None else hyperedge_index.device
    settings = (num_nodes, dtype, torch.device(resolved_device))
    # A matrix built from learnable weights belongs to one autograd graph, so it is not
    # kept.
    reusable = hyperedge_weight is None or not hyperedge_weight.requires_grad
    if (
        reusable
        and _hat_cache is not None
        and _hat_cache[0] == settings
        and _same_values(_hat_cache[1], hyperedge_index)
        and _same_values(_hat_cache[2], hyperedge_weight)
    ):
        return _hat_cache[3].clone()

    if hyperedge_index.numel() == 0 or num_nodes == 0:
        return torch.zeros((num_nodes, num_nodes), dtype=dtype, device=resolved_device)

    node_idx = hyperedge_index[0].to(device=resolved_device)
    hedge_idx = hyperedge_index[1].to(device=resolved_device)
    num_hyperedges = int(hedge_idx.max().item()) + 1

    incidence = torch.zeros(
        (num_nodes, num_hyperedges),
        dtype=dtype,
        device=resolved_device,
    )
    ones = torch.ones(node_idx.size(0), dtype=dtype, device=resolved_device)
    incidence.index_put_((node_idx, hedge_idx), ones, accumulate=True)
    # Repeated (node, hyperedge) pairs count once.
    incidence = incidence.clamp(max=1)

    if hyperedge_weight is None:
        weights = torch.ones(num_hyperedges, dtype=dtype, device=resolved_device)
    else:
        weights = hyperedge_weight.to(dtype=dtype, device=resolved_device)
        if weights.ndim != 1 or weights.shape[0] != num_hyperedges:
            msg = (
                "hyperedge_weight must have shape "
                f"(num_hyperedges={num_hyperedges},), "
                f"got {tuple(weights.shape)}"
            )
            raise ValueError(msg)

    node_degree = incidence @ weights
    hyperedge_degree = incidence.sum(dim=0)

    deg_v_inv_sqrt = node_degree.pow(-0.5)
    deg_v_inv_sqrt = torch.where(
        torch.isfinite(deg_v_inv_sqrt),
        deg_v_inv_sqrt,
        torch.zeros_like(deg_v_inv_sqrt),
    )
    deg_e_inv = hyperedge_degree.pow(-1.0)
    deg_e_inv = torch.where(
        torch.isfinite(deg_e_inv),
        deg_e_inv,
        torch.zeros_like(deg_e_inv),
    )

    # Ĥ = D_v^{-1/2} B W_e D_e^{-1} Bᵀ D_v^{-1/2}
    scaled = incidence * weights.unsqueeze(0) * deg_e_inv.unsqueeze(0)
    mid = scaled @ incidence.transpose(0, 1)
    result = deg_v_inv_sqrt.unsqueeze(1) * mid * deg_v_inv_sqrt.unsqueeze(0)
    if reusable:
        _hat_cache = (
            settings,
            hyperedge_index.clone(),
            None if hyperedge_weight is None else hyperedge_weight.clone(),
            result.clone(),
        )
    return result


# Second name for the same function.
hyperedge_normalized_incidence_weights = dense_hyperedge_normalized_adjacency


def _boolean_bipartite_incidence(
    bipartite_index: Tensor,
    *,
    num_nodes: int,
    num_hyperedges: int,
    dtype: torch.dtype,
    device: torch.device,
) -> Tensor:
    """Build a dense incidence matrix from pairs of node and hyperedge.

    Parameters
    ----------
    bipartite_index : Tensor
        Pairs of node (row 0) and hyperedge (row 1) with shape ``(2, nnz)``.
    num_nodes : int
        Number of nodes ``N``.
    num_hyperedges : int
        Number of hyperedges ``M``.
    dtype : torch.dtype
        Type of the result.
    device : torch.device
        Device of the result.

    Returns
    -------
    Tensor
        Matrix of zeros and ones with shape ``(num_nodes, num_hyperedges)``.
    """
    incidence = torch.zeros(
        (num_nodes, num_hyperedges),
        dtype=dtype,
        device=device,
    )
    if bipartite_index.numel() == 0:
        return incidence
    node_idx = bipartite_index[0].to(device=device)
    hedge_idx = bipartite_index[1].to(device=device)
    ones = torch.ones(node_idx.size(0), dtype=dtype, device=device)
    incidence.index_put_((node_idx, hedge_idx), ones, accumulate=True)
    return incidence.clamp(max=1)


def _validate_bipartite_incidence(index: Tensor, *, name: str) -> None:
    """Raise an error if an incidence tensor does not have two rows.

    Parameters
    ----------
    index : Tensor
        Pairs of node and hyperedge.
    name : str
        Name of the argument in the error message.

    Raises
    ------
    ValueError
        If ``index`` does not have shape ``(2, nnz)``.
    """
    if index.ndim != 2 or index.shape[0] != 2:
        msg = f"{name} must have shape (2, nnz), got {tuple(index.shape)}"
        raise ValueError(msg)


def _directed_hyperedge_count(
    tail_index: Tensor,
    head_index: Tensor,
) -> int:
    """Return the number of hyperedges, from the largest id.

    Parameters
    ----------
    tail_index : Tensor
        Pairs of tail node and hyperedge.
    head_index : Tensor
        Pairs of head node and hyperedge.

    Returns
    -------
    int
        Largest hyperedge id plus one.
    """
    max_id = -1
    if tail_index.numel() > 0:
        max_id = max(max_id, int(tail_index[1].max().item()))
    if head_index.numel() > 0:
        max_id = max(max_id, int(head_index[1].max().item()))
    return max_id + 1


def dense_hyperedge_forward_random_walk_adjacency(
    tail_index: Tensor,
    head_index: Tensor,
    *,
    num_nodes: int,
    hyperedge_weight: Tensor | None = None,
    dtype: torch.dtype,
    device: torch.device | None = None,
) -> Tensor:
    """Assemble the random walk matrix of a directed hypergraph.

    A step goes from a node to a hyperedge that has it as a tail, then to one of the
    heads of that hyperedge. With tail and head incidence matrices ``B_out`` and
    ``B_in`` and weights ``W``, the matrix is

    .. math::

        P = D_{v,\\mathrm{out}}^{-1} B_{\\mathrm{out}} W
            D_{e,\\mathrm{in}}^{-1} B_{\\mathrm{in}}^{\\top},

    where ``D_{v,out}`` holds the weighted number of hyperedges that leave each node and
    ``D_{e,in}`` the number of heads of each hyperedge. Nodes that are never a tail give
    a zero row. For hyperedges with one tail and one head this is ``D_out^{-1} A``
    (Ducournau and Bretto, 2014; ``Ducournau2014DirectedHypergraphs``).

    Parameters
    ----------
    tail_index : Tensor
        Pairs of tail node and hyperedge with shape ``(2, nnz_tail)``.
    head_index : Tensor
        Pairs of head node and hyperedge with shape ``(2, nnz_head)``.
    num_nodes : int
        Number of nodes ``N``.
    hyperedge_weight : Tensor or None, optional
        Non-negative weights with shape ``(num_hyperedges,)``. Default is one.
    dtype : torch.dtype
        Type of the result.
    device : torch.device or None, optional
        Device of the result. Default is that of ``tail_index``.

    Returns
    -------
    Tensor
        Matrix with shape ``(num_nodes, num_nodes)``.

    Raises
    ------
    ValueError
        If an incidence tensor or ``hyperedge_weight`` has the wrong shape, or
        ``num_nodes`` is negative.
    """
    if num_nodes < 0:
        msg = f"num_nodes must be >= 0, got {num_nodes}"
        raise ValueError(msg)
    _validate_bipartite_incidence(tail_index, name="tail_index")
    _validate_bipartite_incidence(head_index, name="head_index")

    resolved_device = device if device is not None else tail_index.device
    if num_nodes == 0:
        return torch.zeros((0, 0), dtype=dtype, device=resolved_device)

    num_hyperedges = _directed_hyperedge_count(tail_index, head_index)
    if num_hyperedges == 0:
        return torch.zeros(
            (num_nodes, num_nodes),
            dtype=dtype,
            device=resolved_device,
        )

    b_out = _boolean_bipartite_incidence(
        tail_index,
        num_nodes=num_nodes,
        num_hyperedges=num_hyperedges,
        dtype=dtype,
        device=resolved_device,
    )
    b_in = _boolean_bipartite_incidence(
        head_index,
        num_nodes=num_nodes,
        num_hyperedges=num_hyperedges,
        dtype=dtype,
        device=resolved_device,
    )

    if hyperedge_weight is None:
        weights = torch.ones(num_hyperedges, dtype=dtype, device=resolved_device)
    else:
        weights = hyperedge_weight.to(dtype=dtype, device=resolved_device)
        if weights.ndim != 1 or weights.shape[0] != num_hyperedges:
            msg = (
                "hyperedge_weight must have shape "
                f"(num_hyperedges={num_hyperedges},), "
                f"got {tuple(weights.shape)}"
            )
            raise ValueError(msg)

    # D_v_out = diag(B_out w), D_e_in = diag(B_in^T 1). Head sizes are not weighted.
    node_out_degree = b_out @ weights
    head_size = b_in.sum(dim=0)

    deg_v_inv = node_out_degree.pow(-1.0)
    deg_v_inv = torch.where(
        torch.isfinite(deg_v_inv),
        deg_v_inv,
        torch.zeros_like(deg_v_inv),
    )
    deg_e_inv = head_size.pow(-1.0)
    deg_e_inv = torch.where(
        torch.isfinite(deg_e_inv),
        deg_e_inv,
        torch.zeros_like(deg_e_inv),
    )

    # P = D_v_out^{-1} B_out W_e D_e_in^{-1} B_in^T
    mid = b_out * weights.unsqueeze(0) * deg_e_inv.unsqueeze(0)
    unnormalized = mid @ b_in.transpose(0, 1)
    return deg_v_inv.unsqueeze(1) * unnormalized


def hyperedge_forward_random_walk_matvec(
    tail_index: Tensor,
    head_index: Tensor,
    x: Tensor,
    *,
    hyperedge_weight: Tensor | None = None,
    num_nodes: int | None = None,
) -> Tensor:
    """Multiply node features by the random walk matrix of a directed hypergraph.

    See
    :func:`~koopman_graph.graph_utils.dense_hyperedge_forward_random_walk_adjacency`.

    Parameters
    ----------
    tail_index : Tensor
        Pairs of tail node and hyperedge with shape ``(2, nnz_tail)``.
    head_index : Tensor
        Pairs of head node and hyperedge with shape ``(2, nnz_head)``.
    x : Tensor
        Node features with shape ``(num_nodes, num_features)``.
    hyperedge_weight : Tensor or None, optional
        Weights with shape ``(num_hyperedges,)``. Default is one.
    num_nodes : int or None, optional
        Number of nodes. Default is the number of rows of ``x``.

    Returns
    -------
    Tensor
        Averages over the heads that each node reaches, with the shape of ``x``.

    Raises
    ------
    ValueError
        If ``x`` does not have two dimensions, or an incidence tensor or
        ``hyperedge_weight`` has the wrong shape.
    """
    if x.dim() != 2:
        msg = f"x must be 2D (num_nodes, features), got shape {tuple(x.shape)}"
        raise ValueError(msg)
    node_count = num_nodes if num_nodes is not None else x.size(0)
    transition = dense_hyperedge_forward_random_walk_adjacency(
        tail_index,
        head_index,
        num_nodes=node_count,
        hyperedge_weight=hyperedge_weight,
        dtype=x.dtype,
        device=x.device,
    )
    return transition @ x


def dense_hyperedge_backward_random_walk_adjacency(
    tail_index: Tensor,
    head_index: Tensor,
    *,
    num_nodes: int,
    hyperedge_weight: Tensor | None = None,
    dtype: torch.dtype,
    device: torch.device | None = None,
) -> Tensor:
    """Assemble the random walk matrix against the direction of the hyperedges.

    This is
    :func:`~koopman_graph.graph_utils.dense_hyperedge_forward_random_walk_adjacency`
    with tails and heads exchanged.

    Parameters
    ----------
    tail_index, head_index : Tensor
        Pairs of tail or head node and hyperedge.
    num_nodes : int
        Number of nodes ``N``.
    hyperedge_weight : Tensor or None, optional
        Non-negative weights with shape ``(num_hyperedges,)``. Default is one.
    dtype : torch.dtype
        Type of the result.
    device : torch.device or None, optional
        Device of the result.

    Returns
    -------
    Tensor
        Matrix with shape ``(num_nodes, num_nodes)``.
    """
    return dense_hyperedge_forward_random_walk_adjacency(
        head_index,
        tail_index,
        num_nodes=num_nodes,
        hyperedge_weight=hyperedge_weight,
        dtype=dtype,
        device=device,
    )


def dense_hyperedge_dual_random_walk_factors(
    tail_index: Tensor,
    head_index: Tensor,
    *,
    num_nodes: int,
    hyperedge_weight: Tensor | None = None,
    dtype: torch.dtype,
    device: torch.device | None = None,
) -> tuple[Tensor, Tensor]:
    """Assemble the random walk matrices along and against the hyperedges.

    Parameters
    ----------
    tail_index, head_index : Tensor
        Pairs of tail or head node and hyperedge.
    num_nodes : int
        Number of nodes ``N``.
    hyperedge_weight : Tensor or None, optional
        Non-negative weights with shape ``(num_hyperedges,)``. Default is one.
    dtype : torch.dtype
        Type of the results.
    device : torch.device or None, optional
        Device of the results. Default is that of the incidence tensors.

    Returns
    -------
    tuple[Tensor, Tensor]
        Forward and backward matrix, each with shape ``(num_nodes, num_nodes)``.

    Raises
    ------
    ValueError
        If an incidence tensor or ``hyperedge_weight`` has the wrong shape, or
        ``num_nodes`` is negative.
    """
    forward = dense_hyperedge_forward_random_walk_adjacency(
        tail_index,
        head_index,
        num_nodes=num_nodes,
        hyperedge_weight=hyperedge_weight,
        dtype=dtype,
        device=device,
    )
    backward = dense_hyperedge_backward_random_walk_adjacency(
        tail_index,
        head_index,
        num_nodes=num_nodes,
        hyperedge_weight=hyperedge_weight,
        dtype=dtype,
        device=device,
    )
    return forward, backward


def dense_hyperedge_dual_random_walk_adjacency(
    tail_index: Tensor,
    head_index: Tensor,
    *,
    num_nodes: int,
    hyperedge_weight: Tensor | None = None,
    dtype: torch.dtype,
    device: torch.device | None = None,
) -> Tensor:
    """Assemble the sum of the random walk matrices along and against the hyperedges.

    Parameters
    ----------
    tail_index, head_index : Tensor
        Pairs of tail or head node and hyperedge.
    num_nodes : int
        Number of nodes ``N``.
    hyperedge_weight : Tensor or None, optional
        Non-negative weights with shape ``(num_hyperedges,)``. Default is one.
    dtype : torch.dtype
        Type of the result.
    device : torch.device or None, optional
        Device of the result.

    Returns
    -------
    Tensor
        Matrix with shape ``(num_nodes, num_nodes)``.

    Raises
    ------
    ValueError
        If an incidence tensor or ``hyperedge_weight`` has the wrong shape, or
        ``num_nodes`` is negative.
    """
    forward, backward = dense_hyperedge_dual_random_walk_factors(
        tail_index,
        head_index,
        num_nodes=num_nodes,
        hyperedge_weight=hyperedge_weight,
        dtype=dtype,
        device=device,
    )
    return forward + backward


def hyperedge_dual_random_walk_matvec(
    tail_index: Tensor,
    head_index: Tensor,
    x: Tensor,
    *,
    hyperedge_weight: Tensor | None = None,
    num_nodes: int | None = None,
) -> Tensor:
    """Multiply node features by the sum of the forward and backward random walk.

    Parameters
    ----------
    tail_index, head_index : Tensor
        Pairs of tail or head node and hyperedge.
    x : Tensor
        Node features with shape ``(num_nodes, num_features)``.
    hyperedge_weight : Tensor or None, optional
        Weights with shape ``(num_hyperedges,)``. Default is one.
    num_nodes : int or None, optional
        Number of nodes. Default is the number of rows of ``x``.

    Returns
    -------
    Tensor
        Features with the shape of ``x``.

    Raises
    ------
    ValueError
        If ``x`` does not have two dimensions.
    """
    if x.dim() != 2:
        msg = f"x must be 2D (num_nodes, features), got shape {tuple(x.shape)}"
        raise ValueError(msg)
    node_count = num_nodes if num_nodes is not None else x.size(0)
    dual = dense_hyperedge_dual_random_walk_adjacency(
        tail_index,
        head_index,
        num_nodes=node_count,
        hyperedge_weight=hyperedge_weight,
        dtype=x.dtype,
        device=x.device,
    )
    return dual @ x


def hyperedge_normalized_adjacency_matvec(
    hyperedge_index: Tensor,
    x: Tensor,
    *,
    hyperedge_weight: Tensor | None = None,
    num_nodes: int | None = None,
) -> Tensor:
    """Multiply node features by the symmetric normalized matrix of a hypergraph.

    Assembles the ``N × N`` matrix of
    :func:`~koopman_graph.graph_utils.dense_hyperedge_normalized_adjacency`, so memory
    grows with the square of the number of nodes.

    Parameters
    ----------
    hyperedge_index : Tensor
        Pairs of node and hyperedge with shape ``(2, nnz)``.
    x : Tensor
        Node features with shape ``(num_nodes, num_features)``.
    hyperedge_weight : Tensor or None, optional
        Weights with shape ``(num_hyperedges,)``. Default is one.
    num_nodes : int or None, optional
        Number of nodes. Default is the number of rows of ``x``.

    Returns
    -------
    Tensor
        The product, with the shape of ``x``.

    Raises
    ------
    ValueError
        If ``x`` does not have two dimensions.
    """
    if x.dim() != 2:
        msg = f"x must be 2D (num_nodes, features), got shape {tuple(x.shape)}"
        raise ValueError(msg)
    node_count = num_nodes if num_nodes is not None else x.size(0)
    hat = dense_hyperedge_normalized_adjacency(
        hyperedge_index,
        num_nodes=node_count,
        hyperedge_weight=hyperedge_weight,
        dtype=x.dtype,
        device=x.device,
    )
    return hat @ x


def node_degrees(
    edge_index: Tensor,
    *,
    num_nodes: int,
    edge_weight: Tensor | None = None,
    dtype: torch.dtype,
    device: torch.device | None = None,
) -> Tensor:
    """Return the weighted number of edges that leave each node.

    For an undirected graph with each edge in both directions, this is the degree. The
    weights of repeated edges add up.

    Parameters
    ----------
    edge_index : Tensor
        Edge index with shape ``(2, num_edges)``.
    num_nodes : int
        Number of nodes.
    edge_weight : Tensor or None, optional
        Non-negative weights with shape ``(num_edges,)``. Default is one.
    dtype : torch.dtype
        Type of the result.
    device : torch.device or None, optional
        Device of the result. Default is that of ``edge_index``.

    Returns
    -------
    Tensor
        Degrees with shape ``(num_nodes,)``.
    """
    row = edge_index[0]
    resolved_device = device if device is not None else edge_index.device
    if edge_weight is None:
        weights = torch.ones(row.size(0), dtype=dtype, device=resolved_device)
    else:
        weights = edge_weight.to(dtype=dtype, device=resolved_device)
    deg = torch.zeros(num_nodes, dtype=dtype, device=resolved_device)
    deg.index_add_(0, row, weights)
    return deg


def degree_support_mask(
    edge_index: Tensor,
    *,
    num_nodes: int,
    edge_weight: Tensor | None = None,
    dtype: torch.dtype,
    device: torch.device | None = None,
) -> Tensor:
    """Return ``1`` for nodes with outgoing edges and ``0`` for all others.

    Parameters
    ----------
    edge_index : Tensor
        Edge index with shape ``(2, num_edges)``.
    num_nodes : int
        Number of nodes.
    edge_weight : Tensor or None, optional
        Non-negative weights with shape ``(num_edges,)``. Default is one.
    dtype : torch.dtype
        Type of the result.
    device : torch.device or None, optional
        Device of the result. Default is that of ``edge_index``.

    Returns
    -------
    Tensor
        Mask with shape ``(num_nodes,)``.
    """
    deg = node_degrees(
        edge_index,
        num_nodes=num_nodes,
        edge_weight=edge_weight,
        dtype=dtype,
        device=device,
    )
    return (deg > 0).to(dtype=dtype)


def symmetric_normalized_adjacency_edge_weights(
    edge_index: Tensor,
    *,
    num_nodes: int,
    edge_weight: Tensor | None = None,
    dtype: torch.dtype,
    device: torch.device | None = None,
) -> Tensor:
    """Return the edge weights of ``Â = D^{-1/2} A D^{-1/2}``.

    The graph must be undirected, with each edge in both directions. For directed graphs
    use
    :func:`~koopman_graph.graph_utils.random_walk_normalized_adjacency_edge_weights`.

    Parameters
    ----------
    edge_index : Tensor
        Edge index with shape ``(2, num_edges)``.
    num_nodes : int
        Number of nodes.
    edge_weight : Tensor or None, optional
        Non-negative weights with shape ``(num_edges,)``. Default is one.
    dtype : torch.dtype
        Type of the result.
    device : torch.device or None, optional
        Device of the result. Default is that of ``edge_index``.

    Returns
    -------
    Tensor
        Normalized weights with shape ``(num_edges,)``.
    """
    row, col = edge_index
    resolved_device = device if device is not None else edge_index.device
    deg = node_degrees(
        edge_index,
        num_nodes=num_nodes,
        edge_weight=edge_weight,
        dtype=dtype,
        device=resolved_device,
    )
    if edge_weight is None:
        weights = torch.ones(row.size(0), dtype=dtype, device=resolved_device)
    else:
        weights = edge_weight.to(dtype=dtype, device=resolved_device)
    deg_inv_sqrt = deg.pow(-0.5)
    deg_inv_sqrt = torch.where(
        torch.isfinite(deg_inv_sqrt),
        deg_inv_sqrt,
        torch.zeros_like(deg_inv_sqrt),
    )
    return deg_inv_sqrt[row] * weights * deg_inv_sqrt[col]


def dense_symmetric_normalized_adjacency(
    edge_index: Tensor,
    num_nodes: int,
    *,
    edge_weight: Tensor | None = None,
    dtype: torch.dtype,
) -> Tensor:
    """Assemble ``Â = D^{-1/2} A D^{-1/2}`` as a dense matrix.

    Meant for undirected graphs with each edge in both directions. The eigenvalues then
    lie in ``[-1, 1]``.

    Parameters
    ----------
    edge_index : Tensor
        Edge index with shape ``(2, num_edges)``.
    num_nodes : int
        Number of nodes.
    edge_weight : Tensor or None, optional
        Non-negative weights with shape ``(num_edges,)``. Default is one.
    dtype : torch.dtype
        Type of the result.

    Returns
    -------
    Tensor
        Matrix with shape ``(num_nodes, num_nodes)``. The weights of repeated edges add
        up.
    """
    row, col = edge_index
    norm = symmetric_normalized_adjacency_edge_weights(
        edge_index,
        num_nodes=num_nodes,
        edge_weight=edge_weight,
        dtype=dtype,
    )
    adj = torch.zeros((num_nodes, num_nodes), dtype=dtype, device=edge_index.device)
    adj.index_put_((row, col), norm, accumulate=True)
    return adj


def dense_symmetric_normalized_laplacian(
    edge_index: Tensor,
    num_nodes: int,
    *,
    edge_weight: Tensor | None = None,
    dtype: torch.dtype,
) -> Tensor:
    """Assemble the normalized Laplacian ``I - Â`` as a dense matrix.

    Isolated nodes have ``0`` on the diagonal instead of ``1``. The graph must be
    undirected, with each edge in both directions.

    Parameters
    ----------
    edge_index : Tensor
        Edge index with shape ``(2, num_edges)``.
    num_nodes : int
        Number of nodes.
    edge_weight : Tensor or None, optional
        Non-negative weights with shape ``(num_edges,)``. Default is one.
    dtype : torch.dtype
        Type of the result.

    Returns
    -------
    Tensor
        Matrix with shape ``(num_nodes, num_nodes)``.
    """
    adj = dense_symmetric_normalized_adjacency(
        edge_index,
        num_nodes,
        edge_weight=edge_weight,
        dtype=dtype,
    )
    support = degree_support_mask(
        edge_index,
        num_nodes=num_nodes,
        edge_weight=edge_weight,
        dtype=dtype,
        device=edge_index.device,
    )
    return torch.diag(support) - adj


def symmetric_normalized_adjacency_matvec(
    edge_index: Tensor,
    x: Tensor,
    *,
    edge_weight: Tensor | None = None,
    num_nodes: int | None = None,
) -> Tensor:
    """Multiply node features by ``Â = D^{-1/2} A D^{-1/2}`` without assembling it.

    Parameters
    ----------
    edge_index : Tensor
        Edge index with shape ``(2, num_edges)``.
    x : Tensor
        Node features with shape ``(num_nodes, num_features)``.
    edge_weight : Tensor or None, optional
        Non-negative weights with shape ``(num_edges,)``. Default is one.
    num_nodes : int or None, optional
        Number of nodes. Default is the number of rows of ``x``.

    Returns
    -------
    Tensor
        ``Â x``, with the shape of ``x``.

    Raises
    ------
    ValueError
        If ``x`` does not have two dimensions.
    """
    if x.dim() != 2:
        msg = f"x must be 2D (num_nodes, features), got shape {tuple(x.shape)}"
        raise ValueError(msg)

    node_count = num_nodes if num_nodes is not None else x.size(0)
    row, col = edge_index
    norm_weights = symmetric_normalized_adjacency_edge_weights(
        edge_index,
        num_nodes=node_count,
        edge_weight=edge_weight,
        dtype=x.dtype,
        device=x.device,
    )
    out = torch.zeros_like(x)
    out.index_add_(0, row, x[col] * norm_weights.unsqueeze(-1))
    return out


def graph_laplacian_matvec(
    edge_index: Tensor,
    x: Tensor,
    *,
    edge_weight: Tensor | None = None,
    num_nodes: int | None = None,
) -> Tensor:
    """Sum the differences between each node and the nodes its edges point to.

    Row ``i`` of the result is ``sum_j w_ij (x_i - x_j)``, that is ``L x`` with the
    combinatorial Laplacian ``L = D_out - A``. There is no normalization by degree.

    Parameters
    ----------
    edge_index : Tensor
        Edge index with shape ``(2, num_edges)``.
    x : Tensor
        Node features with shape ``(num_nodes, num_features)``.
    edge_weight : Tensor or None, optional
        Weights with shape ``(num_edges,)``. Default is one.
    num_nodes : int or None, optional
        Number of nodes. Default is the number of rows of ``x``.

    Returns
    -------
    Tensor
        ``L x``, with the shape of ``x``.

    Raises
    ------
    ValueError
        If ``x`` does not have two dimensions, or its rows do not match ``num_nodes``.

    Examples
    --------
    >>> import torch
    >>> from koopman_graph.graph_utils import graph_laplacian_matvec
    >>> path = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])
    >>> graph_laplacian_matvec(path, torch.tensor([[0.0], [1.0], [5.0]])).flatten()
    tensor([-1., -3.,  4.])
    """
    if x.dim() != 2:
        msg = f"x must be 2D (num_nodes, features), got shape {tuple(x.shape)}"
        raise ValueError(msg)
    if num_nodes is not None and num_nodes != x.size(0):
        msg = f"x has {x.size(0)} rows, but num_nodes is {num_nodes}"
        raise ValueError(msg)
    source, target = edge_index
    difference = x[source] - x[target]
    if edge_weight is not None:
        weight = edge_weight.reshape(-1, 1).to(dtype=x.dtype, device=x.device)
        difference = difference * weight
    return torch.zeros_like(x).index_add_(0, source, difference)


def scale_by_node(
    edge_index: Tensor, node_scale: Tensor, edge_weight: Tensor | None = None
) -> Tensor:
    """Return edge weights that include a known constant of each node.

    Use it when nodes react to their neighbors with known, unequal strength. In the
    swing equation, for example, a machine with twice the inertia reacts half as much,
    so its scale is ``1 / inertia``. With ``adjacency="laplacian"`` the coupling of node
    ``i`` is then ``s_i Σ_j w_ij (x_i - x_j)``, and the matrices of the model stay
    common to all nodes. ``"random_walk"`` divides by the sum of the weights, which
    removes the scale again.

    Inputs are not scaled. Divide them yourself if the constant applies to them too.

    Parameters
    ----------
    edge_index : Tensor
        Edge index with shape ``(2, num_edges)``, each edge from a node to one that it
        depends on.
    node_scale : Tensor
        Positive numbers with shape ``(num_nodes,)``.
    edge_weight : Tensor or None, optional
        Weights to multiply, with shape ``(num_edges,)``. Default is one.

    Returns
    -------
    Tensor
        Weights with shape ``(num_edges,)``. The two directions of an edge differ unless
        the scales are equal.

    Raises
    ------
    ValueError
        If a scale is not positive and finite, or there are too few.

    Examples
    --------
    >>> import torch
    >>> from koopman_graph.graph_utils import scale_by_node
    >>> path = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])
    >>> scale_by_node(path, 1 / torch.tensor([1.0, 2.0, 4.0]))
    tensor([1.0000, 0.5000, 0.5000, 0.2500])
    """
    scale = torch.as_tensor(node_scale)
    if scale.ndim != 1 or not bool((torch.isfinite(scale) & (scale > 0)).all()):
        msg = "node_scale must be one positive, finite number per node"
        raise ValueError(msg)
    if edge_index.numel() and int(edge_index.max()) >= len(scale):
        msg = f"node_scale has {len(scale)} entries, too few for the nodes of the graph"
        raise ValueError(msg)
    weights = scale[edge_index[0].to(scale.device)]
    return weights if edge_weight is None else weights * edge_weight.to(weights)


def dense_graph_laplacian(
    edge_index: Tensor,
    num_nodes: int,
    *,
    edge_weight: Tensor | None = None,
    dtype: torch.dtype,
) -> Tensor:
    """Assemble the combinatorial Laplacian ``L = D_out - A``.

    Parameters
    ----------
    edge_index : Tensor
        Edge index with shape ``(2, num_edges)``.
    num_nodes : int
        Number of nodes.
    edge_weight : Tensor or None, optional
        Weights with shape ``(num_edges,)``. Default is one.
    dtype : torch.dtype
        Type of the result.

    Returns
    -------
    Tensor
        Matrix with shape ``(num_nodes, num_nodes)``.
    """
    identity = torch.eye(num_nodes, dtype=dtype, device=edge_index.device)
    return graph_laplacian_matvec(edge_index, identity, edge_weight=edge_weight)


def random_walk_normalized_adjacency_edge_weights(
    edge_index: Tensor,
    *,
    num_nodes: int,
    edge_weight: Tensor | None = None,
    dtype: torch.dtype,
    device: torch.device | None = None,
    direction: RandomWalkDirection = "forward",
) -> Tensor:
    """Return the edge weights of a random walk on a directed graph.

    ``"forward"`` gives ``D_out^{-1} A``, in which each node averages the nodes its
    edges point to. ``"backward"`` gives ``D_in^{-1} A^T``, in which it averages the
    nodes that point to it. Nodes without such neighbors get zeros. Degrees below
    ``1e-6`` count as ``1e-6``.

    Parameters
    ----------
    edge_index : Tensor
        Edge index with shape ``(2, num_edges)``, sources in row 0 and targets in row 1.
    num_nodes : int
        Number of nodes.
    edge_weight : Tensor or None, optional
        Non-negative weights with shape ``(num_edges,)``. Default is one.
    dtype : torch.dtype
        Type of the result.
    device : torch.device or None, optional
        Device of the result. Default is that of ``edge_index``.
    direction : {"forward", "backward"}, optional
        Direction of the walk. Default is ``"forward"``.

    Returns
    -------
    Tensor
        Normalized weights with shape ``(num_edges,)``, in the order of ``edge_index``.

    Raises
    ------
    ValueError
        If ``direction`` is not ``"forward"`` or ``"backward"``.
    """
    if direction not in {"forward", "backward"}:
        msg = f'direction must be "forward" or "backward", got {direction!r}'
        raise ValueError(msg)

    resolved_device = device if device is not None else edge_index.device
    row = edge_index[0]
    col = edge_index[1]
    if edge_weight is None:
        weights = torch.ones(row.size(0), dtype=dtype, device=resolved_device)
    else:
        weights = edge_weight.to(dtype=dtype, device=resolved_device)

    if direction == "forward":
        # (Â_f x)_i = sum_j A_{ij} / d_out_i · x_j, so divide by the degree of the
        # source.
        deg = torch.zeros(num_nodes, dtype=dtype, device=resolved_device)
        deg.index_add_(0, row, weights)
        scale = deg[row].clamp_min(_RANDOM_WALK_DEGREE_FLOOR)
        return weights / scale

    # (Â_b x)_i = sum_j A_{ji} / d_in_i · x_j, so divide by the degree of the target.
    deg = torch.zeros(num_nodes, dtype=dtype, device=resolved_device)
    deg.index_add_(0, col, weights)
    scale = deg[col].clamp_min(_RANDOM_WALK_DEGREE_FLOOR)
    return weights / scale


def dense_random_walk_normalized_adjacency(
    edge_index: Tensor,
    num_nodes: int,
    *,
    edge_weight: Tensor | None = None,
    dtype: torch.dtype,
    direction: RandomWalkDirection = "forward",
) -> Tensor:
    """Assemble the random walk matrix of a directed graph.

    See :func:`~koopman_graph.graph_utils.random_walk_normalized_adjacency_edge_weights`
    for the two directions.

    Parameters
    ----------
    edge_index : Tensor
        Edge index with shape ``(2, num_edges)``.
    num_nodes : int
        Number of nodes.
    edge_weight : Tensor or None, optional
        Non-negative weights with shape ``(num_edges,)``. Default is one.
    dtype : torch.dtype
        Type of the result.
    direction : {"forward", "backward"}, optional
        Direction of the walk. Default is ``"forward"``.

    Returns
    -------
    Tensor
        Matrix with shape ``(num_nodes, num_nodes)``. The weights of repeated edges add
        up.

    Raises
    ------
    ValueError
        If ``direction`` is neither ``"forward"`` nor ``"backward"``.
    """
    row, col = edge_index
    device = edge_index.device
    if edge_weight is None:
        weights = torch.ones(row.size(0), dtype=dtype, device=device)
    else:
        weights = edge_weight.to(dtype=dtype, device=device)

    adjacency = torch.zeros((num_nodes, num_nodes), dtype=dtype, device=device)
    adjacency.index_put_((row, col), weights, accumulate=True)
    if direction == "backward":
        adjacency = adjacency.transpose(0, 1).contiguous()
    elif direction != "forward":
        msg = f'direction must be "forward" or "backward", got {direction!r}'
        raise ValueError(msg)

    degree = adjacency.sum(dim=1).clamp_min(_RANDOM_WALK_DEGREE_FLOOR)
    return adjacency / degree.unsqueeze(1)


def random_walk_normalized_adjacency_matvec(
    edge_index: Tensor,
    x: Tensor,
    *,
    edge_weight: Tensor | None = None,
    num_nodes: int | None = None,
    direction: RandomWalkDirection = "forward",
) -> Tensor:
    """Multiply node features by a random walk matrix without assembling it.

    See :func:`~koopman_graph.graph_utils.random_walk_normalized_adjacency_edge_weights`
    for the two directions.

    Parameters
    ----------
    edge_index : Tensor
        Edge index with shape ``(2, num_edges)``.
    x : Tensor
        Node features with shape ``(num_nodes, num_features)``.
    edge_weight : Tensor or None, optional
        Non-negative weights with shape ``(num_edges,)``. Default is one.
    num_nodes : int or None, optional
        Number of nodes. Default is the number of rows of ``x``.
    direction : {"forward", "backward"}, optional
        Direction of the walk. Default is ``"forward"``.

    Returns
    -------
    Tensor
        Averages over neighbors, with the shape of ``x``.

    Raises
    ------
    ValueError
        If ``x`` does not have two dimensions or ``direction`` is unknown.
    """
    if x.dim() != 2:
        msg = f"x must be 2D (num_nodes, features), got shape {tuple(x.shape)}"
        raise ValueError(msg)

    node_count = num_nodes if num_nodes is not None else x.size(0)
    row, col = edge_index
    norm_weights = random_walk_normalized_adjacency_edge_weights(
        edge_index,
        num_nodes=node_count,
        edge_weight=edge_weight,
        dtype=x.dtype,
        device=x.device,
        direction=direction,
    )
    out = torch.zeros_like(x)
    if direction == "forward":
        # Along A: each source collects from its targets.
        out.index_add_(0, row, x[col] * norm_weights.unsqueeze(-1))
    elif direction == "backward":
        # Along A^T: each target collects from its sources.
        out.index_add_(0, col, x[row] * norm_weights.unsqueeze(-1))
    else:
        msg = f'direction must be "forward" or "backward", got {direction!r}'
        raise ValueError(msg)
    return out


def synthesize_reverse_edge_types(
    edge_types: Sequence[Sequence[str]],
    *,
    reverse_prefix: str = "rev_",
) -> tuple[tuple[str, str, str], ...]:
    """Add a reverse relation for every relation of a schema.

    For ``(src, rel, dst)`` it appends ``(dst, "rev_" + rel, src)`` unless that relation
    is already listed. Relations whose name starts with the prefix get no reverse. The
    original relations keep their order and the new ones follow.

    Parameters
    ----------
    edge_types : sequence of sequence of str
        Relations as ``(src, rel, dst)``.
    reverse_prefix : str, optional
        Prefix of the names of reverse relations. Default is ``"rev_"``.

    Returns
    -------
    tuple of tuple of str
        The original relations, then the new ones.

    Raises
    ------
    ValueError
        If an entry is not three non-empty strings, a relation is listed twice,
        ``reverse_prefix`` is empty, or the name of a reverse is taken by another
        relation.

    Notes
    -----
    This changes only the schema.
    :func:`~koopman_graph.graph_utils.materialize_reverse_relation_edges` adds the edges
    to a graph.
    """
    if not reverse_prefix:
        msg = "reverse_prefix must be a non-empty string"
        raise ValueError(msg)

    originals: list[tuple[str, str, str]] = []
    for entry in edge_types:
        if len(entry) != 3:
            msg = (
                "edge_types entries must be (src, rel, dst) triples; "
                f"got {tuple(entry)!r}"
            )
            raise ValueError(msg)
        src, rel, dst = (str(entry[0]), str(entry[1]), str(entry[2]))
        if not src or not rel or not dst:
            msg = "edge_types entries must use non-empty strings"
            raise ValueError(msg)
        originals.append((src, rel, dst))

    if len(set(originals)) != len(originals):
        msg = f"edge_types must be unique; got {tuple(originals)!r}"
        raise ValueError(msg)

    present = set(originals)
    # Relations by name, to find name collisions.
    by_rel: dict[str, list[tuple[str, str, str]]] = {}
    for triple in originals:
        by_rel.setdefault(triple[1], []).append(triple)

    synthesized: list[tuple[str, str, str]] = []
    for src, rel, dst in originals:
        if rel.startswith(reverse_prefix):
            continue
        rev_rel = f"{reverse_prefix}{rel}"
        reverse = (dst, rev_rel, src)
        if reverse in present:
            continue
        conflicts = [triple for triple in by_rel.get(rev_rel, []) if triple != reverse]
        if conflicts:
            msg = (
                f"cannot synthesize reverse for {(src, rel, dst)!r}: "
                f"relation name {rev_rel!r} is already used by "
                f"{conflicts[0]!r} (not the geometric reverse)"
            )
            raise ValueError(msg)
        synthesized.append(reverse)
        present.add(reverse)
        by_rel.setdefault(rev_rel, []).append(reverse)

    return tuple(originals) + tuple(synthesized)


def materialize_reverse_relation_edges(
    snapshot: HeteroData,
    edge_types: Sequence[Sequence[str]],
    *,
    reverse_prefix: str = "rev_",
) -> HeteroData:
    """Add the edges of reverse relations to a graph.

    For each listed ``(src, rel, dst)`` whose reverse is also listed, the edges are
    copied with source and target exchanged. Reverse relations that already have edges
    stay as they are. A reverse edge has the weight of the edge it comes from.

    Parameters
    ----------
    snapshot : HeteroData
        Graph that contains the forward relations.
    edge_types : sequence of sequence of str
        All relations, usually the result of
        :func:`~koopman_graph.graph_utils.synthesize_reverse_edge_types`.
    reverse_prefix : str, optional
        Prefix of the names of reverse relations. Default is ``"rev_"``.

    Returns
    -------
    HeteroData
        Copy of the graph with the reverse edges.

    Raises
    ------
    ValueError
        If an entry is not three non-empty strings, ``reverse_prefix`` is empty, or
        ``snapshot`` lacks a forward relation whose reverse is listed.
    """
    if not reverse_prefix:
        msg = "reverse_prefix must be a non-empty string"
        raise ValueError(msg)

    schema: list[tuple[str, str, str]] = []
    for entry in edge_types:
        if len(entry) != 3:
            msg = (
                "edge_types entries must be (src, rel, dst) triples; "
                f"got {tuple(entry)!r}"
            )
            raise ValueError(msg)
        src, rel, dst = (str(entry[0]), str(entry[1]), str(entry[2]))
        if not src or not rel or not dst:
            msg = "edge_types entries must use non-empty strings"
            raise ValueError(msg)
        schema.append((src, rel, dst))

    schema_set = set(schema)
    out = snapshot.clone()
    for src, rel, dst in schema:
        if rel.startswith(reverse_prefix):
            continue
        reverse = (dst, f"{reverse_prefix}{rel}", src)
        if reverse not in schema_set:
            continue
        forward_key = (src, rel, dst)
        if forward_key not in out.edge_types:
            msg = (
                f"snapshot is missing forward edge type {forward_key!r} "
                f"required to materialize reverse {reverse!r}"
            )
            raise ValueError(msg)
        if (
            reverse in out.edge_types
            and out[reverse].edge_index is not None
            and out[reverse].edge_index.numel() > 0
        ):
            continue
        forward_index = out[forward_key].edge_index
        out[reverse].edge_index = forward_index.flip(0).contiguous()
        forward_weight = getattr(out[forward_key], "edge_weight", None)
        if forward_weight is not None:
            out[reverse].edge_weight = forward_weight.clone()
    return out


def _relation_normalization_to_rw_direction(
    normalization: RelationNormalization,
) -> RandomWalkDirection:
    """Return the random walk direction of a relation normalization.

    Parameters
    ----------
    normalization : {"rgcn_in_degree", "random_walk"}
        How the edges are normalized.

    Returns
    -------
    {"forward", "backward"}
        Direction for the random walk functions.

    Raises
    ------
    ValueError
        If ``normalization`` is unknown.
    """
    if normalization == "rgcn_in_degree":
        # Each target averages its sources: D_in^{-1} A^T.
        return "backward"
    if normalization == "random_walk":
        return "forward"
    msg = (
        "normalization must be one of "
        f"{sorted(RELATION_NORMALIZATION_MODES)}, got {normalization!r}"
    )
    raise ValueError(msg)


def relation_degree_normalize(
    edge_index: Tensor,
    *,
    num_nodes: int,
    edge_weight: Tensor | None = None,
    dtype: torch.dtype,
    device: torch.device | None = None,
    normalization: RelationNormalization = "rgcn_in_degree",
) -> Tensor:
    """Return the normalized edge weights of one relation.

    ``"rgcn_in_degree"`` divides by the number of edges that enter the target, so each
    node averages the nodes that point to it, as in R-GCN (Schlichtkrull et al.).
    ``"random_walk"`` divides by the number of edges that leave the source, so each node
    averages the nodes its edges point to. Degrees use the edge weights, and values
    below ``1e-6`` count as ``1e-6``.

    Parameters
    ----------
    edge_index : Tensor
        Edge index with shape ``(2, num_edges)``, sources in row 0 and targets in row 1.
    num_nodes : int
        Number of nodes of the target type, or of the source type for ``"random_walk"``.
    edge_weight : Tensor or None, optional
        Non-negative weights with shape ``(num_edges,)``. Default is one.
    dtype : torch.dtype
        Type of the result.
    device : torch.device or None, optional
        Device of the result. Default is that of ``edge_index``.
    normalization : {"rgcn_in_degree", "random_walk"}, optional
        How the edges are normalized. Default is ``"rgcn_in_degree"``.

    Returns
    -------
    Tensor
        Normalized weights with shape ``(num_edges,)``.

    Raises
    ------
    ValueError
        If ``normalization`` is unknown.
    """
    direction = _relation_normalization_to_rw_direction(normalization)
    return random_walk_normalized_adjacency_edge_weights(
        edge_index,
        num_nodes=num_nodes,
        edge_weight=edge_weight,
        dtype=dtype,
        device=device,
        direction=direction,
    )


def dense_relation_normalized_adjacency(
    edge_index: Tensor,
    num_nodes: int,
    *,
    edge_weight: Tensor | None = None,
    dtype: torch.dtype,
    normalization: RelationNormalization = "rgcn_in_degree",
) -> Tensor:
    """Assemble the normalized adjacency matrix of one relation.

    See :func:`~koopman_graph.graph_utils.relation_degree_normalize` for the two
    normalizations.

    Parameters
    ----------
    edge_index : Tensor
        Edge index with shape ``(2, num_edges)``.
    num_nodes : int
        Number of nodes. Source and target must share one numbering.
    edge_weight : Tensor or None, optional
        Non-negative weights with shape ``(num_edges,)``. Default is one.
    dtype : torch.dtype
        Type of the result.
    normalization : {"rgcn_in_degree", "random_walk"}, optional
        How the edges are normalized. Default is ``"rgcn_in_degree"``.

    Returns
    -------
    Tensor
        Matrix with shape ``(num_nodes, num_nodes)``.

    Raises
    ------
    ValueError
        If ``normalization`` is unknown.
    """
    direction = _relation_normalization_to_rw_direction(normalization)
    return dense_random_walk_normalized_adjacency(
        edge_index,
        num_nodes,
        edge_weight=edge_weight,
        dtype=dtype,
        direction=direction,
    )


def relation_normalized_adjacency_matvec(
    edge_index: Tensor,
    x: Tensor,
    *,
    edge_weight: Tensor | None = None,
    num_nodes: int | None = None,
    normalization: RelationNormalization = "rgcn_in_degree",
) -> Tensor:
    """Multiply node features by the adjacency of one relation without assembling it.

    See :func:`~koopman_graph.graph_utils.relation_degree_normalize` for the two
    normalizations.

    Parameters
    ----------
    edge_index : Tensor
        Edge index with shape ``(2, num_edges)``.
    x : Tensor
        Features of the source nodes with shape ``(num_sources, num_features)``.
    edge_weight : Tensor or None, optional
        Non-negative weights with shape ``(num_edges,)``. Default is one.
    num_nodes : int or None, optional
        Number of target nodes. Default is the number of rows of ``x``. It may differ
        from that only with ``"rgcn_in_degree"``.
    normalization : {"rgcn_in_degree", "random_walk"}, optional
        How the edges are normalized. Default is ``"rgcn_in_degree"``.

    Returns
    -------
    Tensor
        Averages with shape ``(num_nodes, num_features)``.

    Raises
    ------
    ValueError
        If ``x`` does not have two dimensions or ``normalization`` is unknown.
    """
    direction = _relation_normalization_to_rw_direction(normalization)
    if normalization == "rgcn_in_degree":
        # The target type may have another number of nodes than the source type.
        node_count = num_nodes if num_nodes is not None else x.size(0)
        if x.dim() != 2:
            msg = f"x must be 2D (num_nodes, features), got shape {tuple(x.shape)}"
            raise ValueError(msg)
        row, col = edge_index
        norm_weights = relation_degree_normalize(
            edge_index,
            num_nodes=node_count,
            edge_weight=edge_weight,
            dtype=x.dtype,
            device=x.device,
            normalization=normalization,
        )
        out = x.new_zeros((node_count, x.size(1)))
        if row.numel() == 0:
            return out
        out.index_add_(0, col, x[row] * norm_weights.unsqueeze(-1))
        return out
    return random_walk_normalized_adjacency_matvec(
        edge_index,
        x,
        edge_weight=edge_weight,
        num_nodes=num_nodes,
        direction=direction,
    )


def symmetric_normalized_laplacian_matvec(
    edge_index: Tensor,
    x: Tensor,
    *,
    edge_weight: Tensor | None = None,
    num_nodes: int | None = None,
) -> Tensor:
    """Multiply node features by the normalized Laplacian ``I - Â``.

    Isolated nodes give zeros. The graph must be undirected, with each edge in both
    directions.

    Parameters
    ----------
    edge_index : Tensor
        Edge index with shape ``(2, num_edges)``.
    x : Tensor
        Node features with shape ``(num_nodes, num_features)``.
    edge_weight : Tensor or None, optional
        Non-negative weights with shape ``(num_edges,)``. Default is one.
    num_nodes : int or None, optional
        Number of nodes. Default is the number of rows of ``x``.

    Returns
    -------
    Tensor
        ``x - Â x``, with the shape of ``x``.

    Raises
    ------
    ValueError
        If ``x`` does not have two dimensions.
    """
    if x.dim() != 2:
        msg = f"x must be 2D (num_nodes, features), got shape {tuple(x.shape)}"
        raise ValueError(msg)

    node_count = num_nodes if num_nodes is not None else x.size(0)
    support = degree_support_mask(
        edge_index,
        num_nodes=node_count,
        edge_weight=edge_weight,
        dtype=x.dtype,
        device=x.device,
    )
    adj_x = symmetric_normalized_adjacency_matvec(
        edge_index,
        x,
        edge_weight=edge_weight,
        num_nodes=node_count,
    )
    return support.unsqueeze(-1) * x - adj_x


def resolve_edge_index(
    x_or_data: Tensor | Data,
    edge_index: Tensor | None,
) -> Tensor:
    """Return the edge index of a graph, or the one given.

    Parameters
    ----------
    x_or_data : Tensor or Data
        Graph, or node features.
    edge_index : Tensor or None
        Edge index, required when ``x_or_data`` is a tensor.

    Returns
    -------
    Tensor
        Edge index with shape ``(2, num_edges)``.

    Raises
    ------
    ValueError
        If ``x_or_data`` is a tensor and ``edge_index`` is missing.
    """
    if isinstance(x_or_data, Data):
        return x_or_data.edge_index
    if edge_index is None:
        msg = "edge_index is required when x_or_data is a tensor"
        raise ValueError(msg)
    return edge_index


def resolve_edge_weight(
    x_or_data: Tensor | Data,
    edge_weight: Tensor | None,
) -> Tensor | None:
    """Return the edge weights of a graph, or the ones given.

    Parameters
    ----------
    x_or_data : Tensor or Data
        Graph, or node features.
    edge_weight : Tensor or None
        Edge weights. Used when ``x_or_data`` is a tensor.

    Returns
    -------
    Tensor or None
        Weights with shape ``(num_edges,)``, or ``None``.
    """
    if isinstance(x_or_data, Data):
        return snapshot_edge_weight(x_or_data)
    return edge_weight


def resolve_graph_inputs(
    x_or_data: Tensor | Data,
    edge_index: Tensor | None,
    edge_weight: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor | None]:
    """Return node features, edge index, and edge weights from any accepted input.

    Parameters
    ----------
    x_or_data : Tensor or Data
        Graph, or node features.
    edge_index : Tensor or None
        Edge index, required when ``x_or_data`` is a tensor.
    edge_weight : Tensor or None, optional
        Edge weights. Ignored when ``x_or_data`` is a graph.

    Returns
    -------
    tuple of (Tensor, Tensor, Tensor or None)
        Node features, edge index, and edge weights or ``None``.

    Raises
    ------
    ValueError
        If ``x_or_data`` is a tensor and ``edge_index`` is missing.
    """
    if isinstance(x_or_data, Data):
        return (
            x_or_data.x,
            x_or_data.edge_index,
            snapshot_edge_weight(x_or_data),
        )
    resolved_edge_index = resolve_edge_index(x_or_data, edge_index)
    return x_or_data, resolved_edge_index, edge_weight


def snapshot_to_device(
    snapshot: Data | HeteroData,
    device: torch.device,
) -> Data | HeteroData:
    """Return a graph on a device.

    For :class:`~torch_geometric.data.Data`, node features, edges, edge weights,
    positions, faces, and hyperedges are kept, and other attributes are dropped. The
    input is not changed. Tensors that are on the device already are shared with the
    result, not copied.

    Parameters
    ----------
    snapshot : Data or HeteroData
        Graph to copy.
    device : torch.device
        Target device.

    Returns
    -------
    Data or HeteroData
        Graph on ``device``.
    """
    if isinstance(snapshot, HeteroData):
        # ``HeteroData.to`` works in place, so copy first.
        return copy.copy(snapshot).to(device)

    fields: dict[str, Tensor] = {
        "x": snapshot.x.to(device),
        "edge_index": snapshot.edge_index.to(device),
    }
    edge_weight = snapshot_edge_weight(snapshot)
    if edge_weight is not None:
        fields["edge_weight"] = edge_weight.to(device)
    pos = getattr(snapshot, "pos", None)
    if pos is not None:
        fields["pos"] = pos.to(device)
    face_index = getattr(snapshot, "face_index", None)
    if face_index is not None:
        fields["face_index"] = face_index.to(device)
    hyperedge_index = snapshot_hyperedge_index(snapshot)
    if hyperedge_index is not None:
        fields["hyperedge_index"] = hyperedge_index.to(device)
    hyperedge_weight = snapshot_hyperedge_weight(snapshot)
    if hyperedge_weight is not None:
        fields["hyperedge_weight"] = hyperedge_weight.to(device)
    tail_index = snapshot_tail_index(snapshot)
    if tail_index is not None:
        fields["tail_index"] = tail_index.to(device)
    head_index = snapshot_head_index(snapshot)
    if head_index is not None:
        fields["head_index"] = head_index.to(device)
    return Data(**fields)
