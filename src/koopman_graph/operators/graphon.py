r"""Draw graphs of any size from one kernel, and estimate the kernel from graphs.

A graphon is a function :math:`W:[0,1]^2\to[0,1]` that gives the probability of an edge
between two nodes from their positions in :math:`[0,1]`. Graphs of different size drawn
from the same graphon are similar, which makes them a test bed for transfer between
graph sizes. The theory covers dense graphs (``LovaszSzegedy2006``;
``Ruiz2023Transferability``).

References
----------
Lovász, L. and Szegedy, B. (2006). Limits of dense graph sequences.
*Journal of Combinatorial Theory, Series B* 96:933–957.
doi:10.1016/j.jctb.2006.05.002 (``LovaszSzegedy2006``).

Ruiz, L., Chamon, L. F. O. and Ribeiro, A. (2023). Transferability
properties of graph neural networks. *IEEE Transactions on Signal
Processing* 71:3474–3489. doi:10.1109/TSP.2023.3297848
(``Ruiz2023Transferability``).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor
from torch_geometric.data import Data

from koopman_graph import _linalg

__all__ = [
    "MAX_GRAPHON_NODES",
    "GraphonEstimate",
    "GraphonKernelFamily",
    "estimate_graphon",
    "sample_graphon_adjacency",
]

GraphonKernelFamily = Literal["constant", "product", "low_rank"]
_FAMILIES = frozenset({"constant", "product", "low_rank"})
MAX_GRAPHON_NODES = 256
"""Largest number of nodes that :func:`estimate_graphon` accepts."""
_FAMILIES_DOC = '{"constant", "product", "low_rank"}'


def sample_graphon_adjacency(
    num_nodes: int,
    *,
    kernel: str = "constant",
    density: float = 0.3,
    generator: torch.Generator | None = None,
    positions: Tensor | None = None,
) -> Tensor:
    r"""Draw a random undirected graph from a graphon.

    Parameters
    ----------
    num_nodes : int
        Number of nodes.
    kernel : {"constant", "product"}, optional
        ``"constant"`` (default) gives every edge the probability ``density``.
        ``"product"`` uses :math:`W(u,v)=u v`.
    density : float, optional
        Edge probability of the constant kernel, in ``[0, 1]``. Default is ``0.3``.
    generator : torch.Generator or None, optional
        Random generator for reproducible draws.
    positions : Tensor or None, optional
        Node positions with shape ``(N,)`` in ``[0, 1]``, used by the product kernel.
        Drawn uniformly when omitted.

    Returns
    -------
    Tensor
        Edge index with shape ``(2, E)``, each edge in both directions.

    Raises
    ------
    ValueError
        If ``num_nodes < 2``, ``density`` is outside ``[0, 1]``,
        ``positions`` has the wrong shape or lies outside ``[0, 1]``,
        or ``kernel`` is unknown.

    Notes
    -----
    Dense graphs drawn this way converge as they grow (Lovász and Szegedy, 2006;
    ``LovaszSzegedy2006``), and graph filters then transfer between sizes
    (``Ruiz2023Transferability``). Sparse graphs, such as sensor networks, need not
    behave this way.
    """
    if num_nodes < 2:
        raise ValueError(f"num_nodes must be >= 2, got {num_nodes}")
    if kernel == "constant" and not 0.0 <= float(density) <= 1.0:
        raise ValueError(f"density must lie in [0, 1], got {density}")
    if positions is None:
        coords = torch.rand(num_nodes, generator=generator)
    else:
        if positions.ndim != 1 or int(positions.shape[0]) != num_nodes:
            msg = (
                f"positions must have shape (num_nodes,), got {tuple(positions.shape)}"
            )
            raise ValueError(msg)
        coords = positions.to(dtype=torch.float32)
        if float(coords.min()) < 0.0 or float(coords.max()) > 1.0:
            raise ValueError("positions must lie in [0, 1]")
    if kernel == "constant":
        probs = torch.full((num_nodes, num_nodes), float(density))
    elif kernel == "product":
        probs = coords.unsqueeze(1) * coords.unsqueeze(0)
    else:
        raise ValueError(f"unknown graphon kernel {kernel!r}")
    probs = torch.triu(probs, diagonal=1)
    samples = torch.rand((num_nodes, num_nodes), generator=generator) < probs
    src, dst = samples.nonzero(as_tuple=True)
    return torch.stack([torch.cat([src, dst]), torch.cat([dst, src])], dim=0)


def _graph_num_nodes(graph: Data) -> int:
    """Return the number of nodes of a graph.

    Parameters
    ----------
    graph : Data
        Graph with a single node and edge type.

    Returns
    -------
    int
        Number of nodes.

    Raises
    ------
    TypeError
        If ``graph`` is not a :class:`~torch_geometric.data.Data` object.
    ValueError
        If the number of nodes cannot be determined.
    """
    if type(graph) is not Data:
        msg = (
            "estimate_graphon supports homogeneous Data only, "
            f"got {type(graph).__name__}"
        )
        raise TypeError(msg)
    if graph.x is not None and graph.x.ndim == 2:
        return int(graph.x.shape[0])
    if "num_nodes" in graph and graph["num_nodes"] is not None:
        return int(graph["num_nodes"])
    edge_index = graph.edge_index
    if edge_index is not None and int(edge_index.numel()) > 0:
        return int(edge_index.max()) + 1
    msg = "cannot infer num_nodes from graph without x, num_nodes, or edges"
    raise ValueError(msg)


def _dense_adjacency(graph: Data, num_nodes: int) -> Tensor:
    """Return the adjacency matrix without weights, directions, or self-loops.

    Parameters
    ----------
    graph : Data
        Graph with a single node and edge type.
    num_nodes : int
        Number of nodes ``N``.

    Returns
    -------
    Tensor
        Matrix of zeros and ones with shape ``(N, N)`` in double precision.

    Raises
    ------
    ValueError
        If an edge uses a node outside 0 to ``num_nodes - 1``.
    """
    adjacency = torch.zeros(num_nodes, num_nodes, dtype=torch.float64)
    edge_index = graph.edge_index
    if edge_index is not None and int(edge_index.numel()) > 0:
        if int(edge_index.min()) < 0 or int(edge_index.max()) >= num_nodes:
            msg = (
                "edge_index endpoints must lie in "
                f"[0, {num_nodes}), got min={int(edge_index.min())}, "
                f"max={int(edge_index.max())}"
            )
            raise ValueError(msg)
        src = edge_index[0].long()
        dst = edge_index[1].long()
        adjacency[src, dst] = 1.0
        adjacency[dst, src] = 1.0
    adjacency.fill_diagonal_(0.0)
    return adjacency


def _mean_offdiag(adjacency: Tensor) -> float:
    """Return the mean of the entries above the diagonal.

    Parameters
    ----------
    adjacency : Tensor
        Square matrix.

    Returns
    -------
    float
        Mean entry.
    """
    num_nodes = int(adjacency.shape[0])
    tri = torch.triu(adjacency, diagonal=1)
    count = num_nodes * (num_nodes - 1) / 2.0
    return float(tri.sum() / count)


def _zero_diagonal(matrix: Tensor) -> Tensor:
    """Return a copy with a zero diagonal.

    Parameters
    ----------
    matrix : Tensor
        Square matrix.

    Returns
    -------
    Tensor
        Matrix with a zero diagonal.
    """
    out = matrix.clone()
    out.fill_diagonal_(0.0)
    return out


@dataclass(frozen=True, eq=False)
class GraphonEstimate:
    """Kernel estimated by :func:`~koopman_graph.operators.estimate_graphon`.

    Attributes
    ----------
    kernel_family : {"constant", "product", "low_rank"}
        Family that was fitted.
    density : float
        Mean edge probability over all pairs of nodes.
    probability_matrix : Tensor
        Edge probabilities with shape ``(N, N)`` and a zero diagonal.
    latent_scores : Tensor or None
        Node positions with shape ``(N,)``, for ``"product"`` only.
    factors : Tensor or None
        Factors with shape ``(N, rank)``, for ``"low_rank"`` only.
    rank : int or None
        Rank that was used, for ``"low_rank"`` only. At most ``N - 1``.
    n_graphs : int
        Number of graphs in the fit.
    num_nodes : int
        Number of nodes.

    Notes
    -----
    ``factors`` come from singular values, so ``F F^T`` need not equal the adjacency
    they approximate. Two estimates never compare equal, because they hold tensors.
    """

    kernel_family: GraphonKernelFamily
    density: float
    probability_matrix: Tensor
    latent_scores: Tensor | None
    factors: Tensor | None
    rank: int | None
    n_graphs: int
    num_nodes: int


def estimate_graphon(
    graphs: Sequence[Data],
    *,
    kernel_family: GraphonKernelFamily = "low_rank",
    rank: int = 4,
) -> GraphonEstimate:
    """Estimate edge probabilities from graphs on the same nodes.

    All graphs must have the same nodes in the same order, at most 256 of them. The
    estimate starts from the average adjacency matrix. ``"constant"`` returns its mean.
    ``"product"`` estimates node positions as :math:`\\hat u_i = 2 d_i / (N-1)` from the
    mean degrees :math:`d_i`. ``"low_rank"`` keeps the leading singular values and clips
    to ``[0, 1]``.

    Several graphons can explain the same graphs, so treat the result as a description
    of these nodes.

    Parameters
    ----------
    graphs : sequence of Data
        Graphs with the same number of nodes. Edge weights and self-loops are ignored.
    kernel_family : {"constant", "product", "low_rank"}, optional
        Family to fit. Default is ``"low_rank"``.
    rank : int, optional
        Number of singular values for ``"low_rank"``. Default is ``4``.

    Returns
    -------
    GraphonEstimate
        Estimated probabilities for the given nodes.

    Raises
    ------
    ValueError
        If there are no graphs, their sizes differ or are outside 2 to 256, or
        ``kernel_family`` or ``rank`` is invalid.
    TypeError
        If a graph is not a :class:`~torch_geometric.data.Data` object.
    """
    if kernel_family not in _FAMILIES:
        raise ValueError(
            f"kernel_family must be one of {_FAMILIES_DOC}, got {kernel_family!r}"
        )
    snapshots = tuple(graphs)
    if not snapshots:
        raise ValueError("estimate_graphon requires at least one graph")
    counts = [_graph_num_nodes(graph) for graph in snapshots]
    num_nodes = counts[0]
    if any(count != num_nodes for count in counts):
        msg = (
            "estimate_graphon requires aligned graphs with a shared N; "
            f"got {sorted(set(counts))}. Unaligned / unbounded node "
            "growth is refused."
        )
        raise ValueError(msg)
    if num_nodes < 2:
        raise ValueError(f"num_nodes must be >= 2, got {num_nodes}")
    if num_nodes > MAX_GRAPHON_NODES:
        msg = (
            f"estimate_graphon supports at most {MAX_GRAPHON_NODES} nodes, because it "
            f"stores a dense N x N matrix; got {num_nodes}"
        )
        raise ValueError(msg)
    stacked = torch.stack(
        [_dense_adjacency(graph, num_nodes) for graph in snapshots],
        dim=0,
    )
    mean_adj = stacked.mean(dim=0)
    density = _mean_offdiag(mean_adj)
    latent_scores: Tensor | None = None
    factors: Tensor | None = None
    fitted_rank: int | None = None
    if kernel_family == "constant":
        probs = density * torch.ones(
            num_nodes,
            num_nodes,
            dtype=torch.float64,
        )
        probability_matrix = _zero_diagonal(probs)
    elif kernel_family == "product":
        degrees = mean_adj.sum(dim=1)
        latent_scores = (2.0 * degrees / float(num_nodes - 1)).clamp(0.0, 1.0)
        probability_matrix = _zero_diagonal(
            latent_scores.unsqueeze(1) * latent_scores.unsqueeze(0)
        )
    else:
        if int(rank) < 1:
            raise ValueError(f"rank must be a positive int, got {rank}")
        fitted_rank = min(int(rank), num_nodes - 1)
        left, values, right = _linalg.svd(mean_adj)
        kept = left[:, :fitted_rank] * values[:fitted_rank]
        reconstructed = kept @ right[:fitted_rank]
        reconstructed = 0.5 * (reconstructed + reconstructed.T)
        probability_matrix = _zero_diagonal(reconstructed.clamp(0.0, 1.0))
        scale = values[:fitted_rank].clamp(min=0.0).sqrt()
        factors = left[:, :fitted_rank] * scale
    return GraphonEstimate(
        kernel_family=kernel_family,
        density=density,
        probability_matrix=probability_matrix,
        latent_scores=latent_scores,
        factors=factors,
        rank=fitted_rank,
        n_graphs=len(snapshots),
        num_nodes=num_nodes,
    )
