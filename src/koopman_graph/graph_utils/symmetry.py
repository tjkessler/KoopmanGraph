"""Find groups of nodes that a graph's symmetries map onto each other.

Such a group is called an orbit. :func:`~koopman_graph.graph_utils.node_orbit_partition`
finds the orbits, and graph operators can share matrices within them
(``orbit_partition``).
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import Literal

import torch
from torch import Tensor

OrbitMethod = Literal["auto", "exact"]
OrbitPartition = tuple[tuple[int, ...], ...]


def validate_orbit_partition(
    partition: Sequence[Sequence[int]],
    num_nodes: int,
) -> OrbitPartition:
    """Check a partition of the nodes and return it in standard order.

    Parameters
    ----------
    partition : sequence of sequence of int
        Groups of nodes. Every node must be in exactly one.
    num_nodes : int
        Number of nodes ``N``.

    Returns
    -------
    tuple of tuple of int
        Groups ordered by their smallest node, with sorted nodes.

    Raises
    ------
    ValueError
        If a group is empty, or a node is missing, repeated, or out of range.
    """
    if num_nodes < 1:
        msg = f"num_nodes must be positive, got {num_nodes}"
        raise ValueError(msg)
    if not partition:
        msg = "orbit_partition must contain at least one orbit"
        raise ValueError(msg)

    seen: set[int] = set()
    normalized: list[tuple[int, ...]] = []
    for orbit in partition:
        if not orbit:
            msg = "orbit_partition orbits must be non-empty"
            raise ValueError(msg)
        nodes = tuple(sorted(int(n) for n in orbit))
        for node in nodes:
            if node < 0 or node >= num_nodes:
                msg = (
                    f"orbit node {node} outside [0, {num_nodes - 1}] "
                    f"for num_nodes={num_nodes}"
                )
                raise ValueError(msg)
            if node in seen:
                msg = f"orbit_partition repeats node {node}"
                raise ValueError(msg)
            seen.add(node)
        normalized.append(nodes)

    if seen != set(range(num_nodes)):
        missing = sorted(set(range(num_nodes)) - seen)
        msg = f"orbit_partition missing nodes {missing}"
        raise ValueError(msg)

    normalized.sort(key=lambda orbit: orbit[0])
    return tuple(normalized)


def identity_orbit_partition(num_nodes: int) -> OrbitPartition:
    """Return the partition in which every node is its own group.

    Parameters
    ----------
    num_nodes : int
        Number of nodes, at least one.

    Returns
    -------
    OrbitPartition
        ``((0,), (1,), …)``.

    Raises
    ------
    ValueError
        If ``num_nodes < 1``.
    """
    if num_nodes < 1:
        msg = f"num_nodes must be positive, got {num_nodes}"
        raise ValueError(msg)
    return tuple((i,) for i in range(num_nodes))


def node_orbit_index(partition: OrbitPartition, num_nodes: int) -> Tensor:
    """Return the group of each node.

    Parameters
    ----------
    partition : OrbitPartition
        Groups that cover all nodes.
    num_nodes : int
        Number of nodes ``N``.

    Returns
    -------
    Tensor
        Integer tensor with shape ``(N,)``. Groups are numbered from ``0`` in the order
        of their smallest nodes.

    Raises
    ------
    ValueError
        If a group is empty, or a node is missing, repeated, or out of range.
    """
    validated = validate_orbit_partition(partition, num_nodes)
    mapping = torch.empty(num_nodes, dtype=torch.long)
    for orbit_id, orbit in enumerate(validated):
        for node in orbit:
            mapping[node] = orbit_id
    return mapping


def hyperedge_two_section(
    hyperedge_index: Tensor,
    num_nodes: int,
) -> Tensor:
    """Convert hyperedges to edges between all nodes they contain.

    The result is called the 2-section of the hypergraph.

    Parameters
    ----------
    hyperedge_index : Tensor
        Pairs of node (row 0) and hyperedge (row 1) with shape ``(2, nnz)``.
    num_nodes : int
        Number of nodes, at least one. Node ids are not checked against it.

    Returns
    -------
    Tensor
        Edge index with shape ``(2, num_edges)`` on the CPU, sorted, in both directions,
        without self-loops.

    Raises
    ------
    ValueError
        If ``hyperedge_index`` does not have two rows or ``num_nodes < 1``.
    """
    if hyperedge_index.ndim != 2 or hyperedge_index.shape[0] != 2:
        msg = (
            "hyperedge_index must have shape (2, nnz), "
            f"got {tuple(hyperedge_index.shape)}"
        )
        raise ValueError(msg)
    if num_nodes < 1:
        msg = f"num_nodes must be positive, got {num_nodes}"
        raise ValueError(msg)

    nodes = hyperedge_index[0].tolist()
    hedges = hyperedge_index[1].tolist()
    members: dict[int, list[int]] = {}
    for node, hedge in zip(nodes, hedges, strict=True):
        members.setdefault(int(hedge), []).append(int(node))

    undirected: set[tuple[int, int]] = set()
    for group in members.values():
        unique = sorted(set(group))
        for i, src in enumerate(unique):
            for dst in unique[i + 1 :]:
                undirected.add((src, dst))
                undirected.add((dst, src))
    if not undirected:
        return torch.empty((2, 0), dtype=torch.long)
    pairs = sorted(undirected)
    return torch.tensor(pairs, dtype=torch.long).t().contiguous()


def _edge_index_to_networkx(edge_index: Tensor, num_nodes: int):
    """Build an undirected ``networkx`` graph.

    Parameters
    ----------
    edge_index : Tensor
        Edge index with shape ``(2, num_edges)``. Self-loops are dropped.
    num_nodes : int
        Number of nodes.

    Returns
    -------
    networkx.Graph
        Graph with nodes ``0`` to ``num_nodes - 1``.

    Raises
    ------
    ImportError
        If networkx is not installed.
    """
    try:
        import networkx as nx
    except ImportError as exc:
        msg = (
            "Orbit computation requires the [symmetry] extra "
            "(networkx). Install with: pip install 'koopman-graph[symmetry]'"
        )
        raise ImportError(msg) from exc

    graph = nx.Graph()
    graph.add_nodes_from(range(num_nodes))
    if edge_index.numel() == 0:
        return graph
    edges = edge_index.t().tolist()
    for src, dst in edges:
        if src == dst:
            continue
        graph.add_edge(int(src), int(dst))
    return graph


def _orbits_from_wl(edge_index: Tensor, num_nodes: int) -> OrbitPartition:
    """Group nodes by Weisfeiler-Lehman color refinement.

    Nodes in the same orbit always get the same color. Nodes in different orbits can
    share a color too, so groups may be too large.

    Parameters
    ----------
    edge_index : Tensor
        Edge index with shape ``(2, num_edges)``.
    num_nodes : int
        Number of nodes.

    Returns
    -------
    tuple of tuple of int
        Groups of nodes with equal color.
    """
    graph = _edge_index_to_networkx(edge_index, num_nodes)
    colors = {node: graph.degree(node) for node in graph.nodes()}
    for _ in range(max(num_nodes, 1)):
        refined: dict[int, tuple] = {}
        for node in graph.nodes():
            neighbor_colors = tuple(
                sorted(colors[nbr] for nbr in graph.neighbors(node))
            )
            refined[node] = (colors[node], neighbor_colors)
        # Number the colors in sorted order, so results do not depend on iteration
        # order.
        signatures = sorted(set(refined.values()))
        mapping = {sig: idx for idx, sig in enumerate(signatures)}
        new_colors = {node: mapping[refined[node]] for node in graph.nodes()}
        if new_colors == colors:
            break
        colors = new_colors

    buckets: dict[int, list[int]] = {}
    for node, color in colors.items():
        buckets.setdefault(color, []).append(int(node))
    partition = [tuple(sorted(nodes)) for nodes in buckets.values()]
    return validate_orbit_partition(partition, num_nodes)


def _orbits_from_pynauty(edge_index: Tensor, num_nodes: int) -> OrbitPartition:
    """Compute the exact orbits with ``pynauty``.

    Parameters
    ----------
    edge_index : Tensor
        Edge index with shape ``(2, num_edges)``, read as undirected.
    num_nodes : int
        Number of nodes.

    Returns
    -------
    tuple of tuple of int
        Orbits of the symmetry group of the graph.

    Raises
    ------
    ImportError
        If pynauty is not installed.
    """
    try:
        import pynauty
    except ImportError as exc:
        msg = (
            "method='exact' requires pynauty. Install pynauty separately "
            "(the [symmetry] extra provides networkx for method='auto')"
        )
        raise ImportError(msg) from exc

    adjacency: dict[int, list[int]] = {i: [] for i in range(num_nodes)}
    if edge_index.numel() > 0:
        for src, dst in edge_index.t().tolist():
            src_i, dst_i = int(src), int(dst)
            if src_i == dst_i:
                continue
            if dst_i not in adjacency[src_i]:
                adjacency[src_i].append(dst_i)
            if src_i not in adjacency[dst_i]:
                adjacency[dst_i].append(src_i)

    graph = pynauty.Graph(
        number_of_vertices=num_nodes,
        directed=False,
        adjacency_dict=adjacency,
    )
    # pynauty versions differ in the name of this function.
    aut_fn = getattr(pynauty, "autgrp", None) or getattr(pynauty, "autgroup", None)
    if aut_fn is None:  # pragma: no cover - defensive
        msg = "pynauty.autgrp is unavailable"
        raise ImportError(msg)
    _generators, _grp1, _grp2, orbit_of_vertex, _numorbits = aut_fn(graph)
    buckets: dict[int, list[int]] = {}
    for node, orbit_id in enumerate(orbit_of_vertex):
        buckets.setdefault(int(orbit_id), []).append(node)
    partition = [tuple(sorted(nodes)) for nodes in buckets.values()]
    return validate_orbit_partition(partition, num_nodes)


def node_orbit_partition(
    edge_index: Tensor,
    num_nodes: int,
    method: OrbitMethod = "auto",
) -> OrbitPartition:
    """Find groups of nodes that the symmetries of a graph map onto each other.

    Edges are read as undirected, and edge weights and node features are not considered.

    Parameters
    ----------
    edge_index : Tensor
        Edge index with shape ``(2, num_edges)``.
    num_nodes : int
        Number of nodes ``N``.
    method : {"auto", "exact"}, optional
        ``"exact"`` needs the ``pynauty`` package. ``"auto"`` (default) uses it when
        installed. Otherwise it compares neighborhoods with networkx (``symmetry``
        extra), which can put nodes of different orbits in one group. Without either
        package every node is its own group, with a warning.

    Returns
    -------
    tuple of tuple of int
        Groups ordered by their smallest node.

    Raises
    ------
    ValueError
        If ``method`` is unknown, ``num_nodes`` is below 1, or ``edge_index`` does not
        have shape ``(2, E)``.
    ImportError
        If ``method="exact"`` and ``pynauty`` is not installed.
    """
    if method not in {"auto", "exact"}:
        msg = f"method must be 'auto' or 'exact', got {method!r}"
        raise ValueError(msg)
    if num_nodes < 1:
        msg = f"num_nodes must be positive, got {num_nodes}"
        raise ValueError(msg)
    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        msg = f"edge_index must have shape (2, E), got {tuple(edge_index.shape)}"
        raise ValueError(msg)

    if method == "exact":
        return _orbits_from_pynauty(edge_index, num_nodes)

    try:
        import pynauty  # noqa: F401
    except ImportError:
        pynauty = None  # type: ignore[assignment]
    if pynauty is not None:
        return _orbits_from_pynauty(edge_index, num_nodes)

    try:
        return _orbits_from_wl(edge_index, num_nodes)
    except ImportError:
        warnings.warn(
            "Neither pynauty nor networkx is available; using identity "
            "orbit partition. Install with: pip install 'koopman-graph[symmetry]'",
            UserWarning,
            stacklevel=2,
        )
        return identity_orbit_partition(num_nodes)


def apply_orbit_self(
    z: Tensor,
    orbit_matrices: Sequence[Tensor],
    node_orbit: Tensor,
) -> Tensor:
    """Multiply each node state by the matrix of its orbit.

    Parameters
    ----------
    z : Tensor
        Latent states with shape ``(num_nodes, latent_dim)``.
    orbit_matrices : sequence of Tensor
        One matrix with shape ``(latent_dim, latent_dim)`` per orbit.
    node_orbit : Tensor
        Orbit of each node, with shape ``(num_nodes,)``.

    Returns
    -------
    Tensor
        ``z[i] @ K.T`` for each node, with the shape of ``z``.

    Raises
    ------
    ValueError
        If ``z`` does not have two dimensions, or ``node_orbit`` has the wrong shape or
        an orbit without a matrix.
    """
    if z.ndim != 2:
        msg = f"z must have shape (num_nodes, latent_dim), got {tuple(z.shape)}"
        raise ValueError(msg)
    num_nodes = z.shape[0]
    if node_orbit.shape != (num_nodes,):
        msg = (
            f"node_orbit must have shape ({num_nodes},), got {tuple(node_orbit.shape)}"
        )
        raise ValueError(msg)
    if num_nodes and not (
        int(node_orbit.min()) >= 0 and int(node_orbit.max()) < len(orbit_matrices)
    ):
        msg = (
            f"node_orbit entries must lie in [0, {len(orbit_matrices)}), got "
            f"[{int(node_orbit.min())}, {int(node_orbit.max())}]"
        )
        raise ValueError(msg)
    z_next = torch.empty_like(z)
    for orbit_id, matrix in enumerate(orbit_matrices):
        mask = node_orbit == orbit_id
        if not bool(mask.any()):
            continue
        z_next[mask] = z[mask] @ matrix.T
    return z_next


def assemble_orbit_self_blocks(
    orbit_matrices: Sequence[Tensor],
    node_orbit: Tensor,
    num_nodes: int,
) -> Tensor:
    """Return the matrix of every node, given one per orbit.

    Parameters
    ----------
    orbit_matrices : sequence of Tensor
        One matrix with shape ``(latent_dim, latent_dim)`` per orbit.
    node_orbit : Tensor
        Orbit of each node, with shape ``(num_nodes,)``.
    num_nodes : int
        Number of nodes ``N``.

    Returns
    -------
    Tensor
        Matrices with shape ``(N, latent_dim, latent_dim)``.

    Raises
    ------
    ValueError
        If ``orbit_matrices`` is empty.
    """
    if not orbit_matrices:
        msg = "orbit_matrices must be non-empty"
        raise ValueError(msg)
    latent_dim = orbit_matrices[0].shape[0]
    blocks = torch.empty(
        num_nodes,
        latent_dim,
        latent_dim,
        dtype=orbit_matrices[0].dtype,
        device=orbit_matrices[0].device,
    )
    for node in range(num_nodes):
        blocks[node] = orbit_matrices[int(node_orbit[node].item())]
    return blocks
