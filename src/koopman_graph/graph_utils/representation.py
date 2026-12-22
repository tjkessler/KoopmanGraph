"""Split node signals into parts that the symmetries of a graph keep separate."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor

from koopman_graph import _linalg

IsotypicMethod = Literal["automorphism"]

MAX_ISOTYPIC_NODES = 20
_MAX_ENUMERATED_GROUP_ORDER = 100_000
_CLUSTER_ATOL = 1e-7
_PROJ_ATOL = 1e-6
_LINK_ATOL = 1e-6

_PYNAUTY_INSTALL_HINT = (
    "exact automorphism isotypic decomposition requires pynauty. "
    "Install pynauty separately (the [symmetry] extra provides networkx "
    "for WL orbits only and is not sufficient for isotypic projectors)"
)


@dataclass(frozen=True)
class IsotypicDecomposition:
    """Orthogonal projectors that commute with every symmetry of a graph.

    Any linear map of node signals that respects the symmetries of the graph also
    respects this split: it maps the range of each projector into itself.

    Attributes
    ----------
    projectors : tuple of Tensor
        Symmetric matrices with shape ``(num_nodes, num_nodes)``, mutually orthogonal,
        with sum ``I``. There is one per irreducible representation, which covers all
        copies of it.
    dimensions : tuple of int
        Rank of each projector.
    multiplicities : tuple of int
        How often each irreducible representation occurs. ``dimensions`` divided by this
        is its dimension.
    method : str
        ``"automorphism"``.
    num_nodes : int
        Number of nodes ``N``.
    group_order : int
        Number of symmetries of the graph.
    """

    projectors: tuple[Tensor, ...]
    dimensions: tuple[int, ...]
    multiplicities: tuple[int, ...]
    method: str
    num_nodes: int
    group_order: int


def compute_isotypic_decomposition(
    edge_index: Tensor,
    num_nodes: int,
    *,
    method: str = "automorphism",
) -> IsotypicDecomposition:
    """Split node signals by the exact symmetry group of a graph.

    Parameters
    ----------
    edge_index : Tensor
        Edge index with shape ``(2, num_edges)``, read as undirected. Self-loops are
        ignored.
    num_nodes : int
        Number of nodes ``N``, from 1 to 20.
    method : str, optional
        Must be ``"automorphism"``.

    Returns
    -------
    IsotypicDecomposition
        Projectors, their ranks, and the size of the symmetry group.

    Raises
    ------
    ValueError
        If ``method`` is not ``"automorphism"``, ``num_nodes`` is outside 1 to 20, the
        group has more than 100,000 elements, or an edge is invalid.
    ImportError
        If ``pynauty`` is not installed. Empty and complete graphs do not need it.
    RuntimeError
        If the number of listed symmetries differs from the group size reported by
        ``pynauty``.
    """
    if method != "automorphism":
        msg = (
            f"method={method!r} is refused for isotypic decomposition. "
            f"Weisfeiler–Lehman / approximate orbit coloring is not "
            f"representation theory; use method='automorphism' with pynauty"
        )
        raise ValueError(msg)
    if num_nodes < 1:
        msg = f"num_nodes must be positive, got {num_nodes}"
        raise ValueError(msg)
    if num_nodes > MAX_ISOTYPIC_NODES:
        msg = (
            f"isotypic decomposition supports at most {MAX_ISOTYPIC_NODES} nodes, "
            f"got {num_nodes}"
        )
        raise ValueError(msg)
    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        msg = f"edge_index must have shape (2, E), got {tuple(edge_index.shape)}"
        raise ValueError(msg)

    if _is_symmetric_group_graph(edge_index, num_nodes):
        return _symmetric_group_decomposition(num_nodes)

    generators, group_order = _automorphism_generators(edge_index, num_nodes)
    if group_order > _MAX_ENUMERATED_GROUP_ORDER:
        msg = (
            f"automorphism group order {group_order} exceeds the "
            f"enumeration ceiling {_MAX_ENUMERATED_GROUP_ORDER} for "
            f"isotypic projectors at N={num_nodes}"
        )
        raise ValueError(msg)

    group = _enumerate_group(generators, num_nodes, max_order=group_order)
    if len(group) != group_order:
        msg = f"enumerated |Aut(G)|={len(group)} != reported order {group_order}"
        raise RuntimeError(msg)

    projectors, multiplicities = _projectors_from_orbital_algebra(group, num_nodes)
    return _pack_decomposition(
        projectors,
        multiplicities,
        num_nodes=num_nodes,
        group_order=group_order,
    )


def _require_pynauty():
    """Import ``pynauty``, or explain how to install it.

    Returns
    -------
    module
        Imported ``pynauty`` module.

    Raises
    ------
    ImportError
        If ``pynauty`` is not installed.
    """
    try:
        import pynauty
    except ImportError as exc:  # pragma: no cover - exercised via mock
        raise ImportError(_PYNAUTY_INSTALL_HINT) from exc
    return pynauty


def _automorphism_generators(
    edge_index: Tensor,
    num_nodes: int,
) -> tuple[list[tuple[int, ...]], int]:
    """Return generators and size of the symmetry group of a graph.

    Parameters
    ----------
    edge_index : Tensor
        Edge index with shape ``(2, num_edges)``.
    num_nodes : int
        Number of nodes.

    Returns
    -------
    tuple of (list of tuple of int, int)
        Permutations that generate the group, and the number of its elements.

    Raises
    ------
    ImportError
        If the installed ``pynauty`` cannot compute symmetry groups.
    RuntimeError
        If ``pynauty`` reports a group size below 1.
    """
    pynauty = _require_pynauty()
    adjacency = _adjacency_dict(edge_index, num_nodes)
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
    generators, grpsize1, grpsize2, _orbits, _numorbits = aut_fn(graph)
    group_order = int(round(float(grpsize1) * (10.0 ** float(grpsize2))))
    if group_order < 1:
        msg = f"pynauty reported non-positive group order {group_order}"
        raise RuntimeError(msg)
    normalized = [tuple(int(v) for v in gen) for gen in generators]
    return normalized, group_order


def _adjacency_dict(edge_index: Tensor, num_nodes: int) -> dict[int, list[int]]:
    """Return the neighbors of each node, reading edges as undirected.

    Parameters
    ----------
    edge_index : Tensor
        Edge index with shape ``(2, num_edges)``.
    num_nodes : int
        Number of nodes.

    Returns
    -------
    dict of int to list of int
        Neighbors of each node, without self-loops.

    Raises
    ------
    ValueError
        If an edge uses a node outside 0 to ``num_nodes - 1``.
    """
    adjacency: dict[int, list[int]] = {i: [] for i in range(num_nodes)}
    if edge_index.numel() == 0:
        return adjacency
    for src, dst in edge_index.t().tolist():
        src_i, dst_i = int(src), int(dst)
        if src_i == dst_i:
            continue
        if src_i < 0 or src_i >= num_nodes or dst_i < 0 or dst_i >= num_nodes:
            msg = (
                f"edge ({src_i}, {dst_i}) outside [0, {num_nodes - 1}] "
                f"for num_nodes={num_nodes}"
            )
            raise ValueError(msg)
        if dst_i not in adjacency[src_i]:
            adjacency[src_i].append(dst_i)
        if src_i not in adjacency[dst_i]:
            adjacency[dst_i].append(src_i)
    return adjacency


def _is_symmetric_group_graph(edge_index: Tensor, num_nodes: int) -> bool:
    """Return whether every permutation of the nodes is a symmetry.

    Parameters
    ----------
    edge_index : Tensor
        Edge index with shape ``(2, num_edges)``.
    num_nodes : int
        Number of nodes.

    Returns
    -------
    bool
        ``True`` for graphs without edges and for complete graphs.
    """
    if num_nodes <= 1:
        return True
    undirected: set[tuple[int, int]] = set()
    if edge_index.numel() > 0:
        for src, dst in edge_index.t().tolist():
            src_i, dst_i = int(src), int(dst)
            if src_i == dst_i:
                continue
            undirected.add((min(src_i, dst_i), max(src_i, dst_i)))
    expected = num_nodes * (num_nodes - 1) // 2
    return len(undirected) in {0, expected}


def _symmetric_group_decomposition(num_nodes: int) -> IsotypicDecomposition:
    """Return the decomposition for a graph whose nodes are all interchangeable.

    The two parts are the mean of the signal and the deviation from it.

    Parameters
    ----------
    num_nodes : int
        Number of nodes.

    Returns
    -------
    IsotypicDecomposition
        Decomposition with one or two projectors.
    """
    eye = torch.eye(num_nodes, dtype=torch.float64)
    trivial = torch.full(
        (num_nodes, num_nodes),
        1.0 / float(num_nodes),
        dtype=torch.float64,
    )
    standard = eye - trivial
    projectors = [trivial, standard] if num_nodes > 1 else [trivial]
    return _pack_decomposition(
        projectors,
        [1] * len(projectors),
        num_nodes=num_nodes,
        group_order=int(math.factorial(num_nodes)),
    )


def _pack_decomposition(
    projectors: list[Tensor],
    multiplicities: list[int],
    *,
    num_nodes: int,
    group_order: int,
) -> IsotypicDecomposition:
    """Sort projectors by rank, largest first, and build the result.

    Parameters
    ----------
    projectors : list of Tensor
        Matrices with shape ``(num_nodes, num_nodes)``.
    multiplicities : list of int
        Number of copies of the representation behind each projector.
    num_nodes : int
        Number of nodes.
    group_order : int
        Number of symmetries of the graph.

    Returns
    -------
    IsotypicDecomposition
        Sorted projectors with their ranks.
    """
    ordered = sorted(
        zip(projectors, multiplicities, strict=True),
        key=lambda pair: (
            -int(round(float(torch.trace(pair[0]).item()))),
            float(pair[0].reshape(-1)[0].item()),
        ),
    )
    dimensions = tuple(int(round(float(torch.trace(p).item()))) for p, _ in ordered)
    return IsotypicDecomposition(
        projectors=tuple(p for p, _ in ordered),
        dimensions=dimensions,
        multiplicities=tuple(count for _, count in ordered),
        method="automorphism",
        num_nodes=int(num_nodes),
        group_order=int(group_order),
    )


def _enumerate_group(
    generators: list[tuple[int, ...]],
    num_nodes: int,
    *,
    max_order: int,
) -> list[tuple[int, ...]]:
    """List all elements of the group generated by permutations.

    Parameters
    ----------
    generators : list of tuple of int
        Permutations; entry ``i`` is the image of node ``i``.
    num_nodes : int
        Number of nodes.
    max_order : int
        Largest number of elements to list. More raise ``ValueError``.

    Returns
    -------
    list of tuple of int
        All permutations of the group.

    Raises
    ------
    ValueError
        If the group has more than ``max_order`` elements.
    """
    identity = tuple(range(num_nodes))
    if not generators:
        return [identity]
    seen: set[tuple[int, ...]] = {identity}
    queue: list[tuple[int, ...]] = [identity]
    while queue:
        current = queue.pop()
        for gen in generators:
            nxt = tuple(gen[current[i]] for i in range(num_nodes))
            if nxt in seen:
                continue
            seen.add(nxt)
            if len(seen) > max_order:
                msg = (
                    f"group enumeration exceeded max_order={max_order} at N={num_nodes}"
                )
                raise ValueError(msg)
            queue.append(nxt)
    return list(seen)


def _projectors_from_orbital_algebra(
    group: list[tuple[int, ...]],
    num_nodes: int,
) -> tuple[list[Tensor], list[int]]:
    """Compute projectors from random-looking matrices that commute with the group.

    Each eigenspace of the first matrix is one copy of an irreducible representation.
    Two copies of the same representation are recognized by a second matrix, which maps
    one into the other, and are merged.

    Parameters
    ----------
    group : list of tuple of int
        All permutations of the group.
    num_nodes : int
        Number of nodes.

    Returns
    -------
    projectors : list of Tensor
        One matrix with shape ``(num_nodes, num_nodes)`` per irreducible representation.
    multiplicities : list of int
        Number of copies of each representation.
    """
    orbitals = _pair_orbitals(group, num_nodes)
    matrices = [_orbital_matrix(orbit, num_nodes) for orbit in orbitals]
    # Fixed irrational-looking weights, so that eigenvalues do not coincide by accident.
    combo = torch.zeros(num_nodes, num_nodes, dtype=torch.float64)
    link = torch.zeros_like(combo)
    for index, matrix in enumerate(matrices):
        combo = combo + math.sqrt(2.0 + index) * matrix
        link = link + math.log(2.0 + index) * matrix
    combo = 0.5 * (combo + combo.T)
    eigenvalues, eigenvectors = _linalg.eigh(combo)
    scale = max(1.0, float(combo.abs().max().item()))
    atol = _CLUSTER_ATOL * scale
    clusters = _cluster_eigenvalues(eigenvalues, atol=atol)
    bases = [eigenvectors[:, start:stop] for start, stop in clusters]
    labels = list(range(len(bases)))
    for i, basis in enumerate(bases):
        for j, other in enumerate(bases[:i]):
            if float((basis.T @ link @ other).norm()) > _LINK_ATOL:
                labels = [
                    labels[j] if label == labels[i] else label for label in labels
                ]
    projectors: list[Tensor] = []
    multiplicities: list[int] = []
    for kept in dict.fromkeys(labels):
        copies = [b for b, label in zip(bases, labels, strict=True) if label == kept]
        joined = torch.cat(copies, dim=1)
        projectors.append(joined @ joined.T)
        multiplicities.append(len(copies))
    _validate_projectors(projectors, num_nodes)
    return projectors, multiplicities


def _pair_orbitals(
    group: list[tuple[int, ...]],
    num_nodes: int,
) -> list[frozenset[tuple[int, int]]]:
    """Group ordered pairs of nodes that a symmetry maps onto each other.

    Parameters
    ----------
    group : list of tuple of int
        All permutations of the group.
    num_nodes : int
        Number of nodes.

    Returns
    -------
    list of frozenset of (int, int)
        Disjoint groups that cover all pairs.
    """
    seen: set[tuple[int, int]] = set()
    orbitals: list[frozenset[tuple[int, int]]] = []
    for i in range(num_nodes):
        for j in range(num_nodes):
            if (i, j) in seen:
                continue
            orbit = {(g[i], g[j]) for g in group}
            seen.update(orbit)
            orbitals.append(frozenset(orbit))
    return orbitals


def _orbital_matrix(
    orbit: frozenset[tuple[int, int]],
    num_nodes: int,
) -> Tensor:
    """Return the symmetrized indicator matrix of a group of node pairs.

    Parameters
    ----------
    orbit : frozenset of (int, int)
        Pairs of nodes.
    num_nodes : int
        Number of nodes.

    Returns
    -------
    Tensor
        Symmetric matrix with shape ``(num_nodes, num_nodes)``.
    """
    matrix = torch.zeros(num_nodes, num_nodes, dtype=torch.float64)
    for i, j in orbit:
        matrix[i, j] = 1.0
    return 0.5 * (matrix + matrix.T)


def _cluster_eigenvalues(
    eigenvalues: Tensor,
    *,
    atol: float,
) -> list[tuple[int, int]]:
    """Group sorted eigenvalues that are equal up to a tolerance.

    Parameters
    ----------
    eigenvalues : Tensor
        Eigenvalues in ascending order.
    atol : float
        Largest difference within a group.

    Returns
    -------
    list of (int, int)
        First and one-past-last index of each group.
    """
    num = int(eigenvalues.numel())
    if num == 0:
        return []
    clusters: list[tuple[int, int]] = []
    start = 0
    for index in range(1, num + 1):
        if index == num or abs(float(eigenvalues[index] - eigenvalues[start])) > atol:
            clusters.append((start, index))
            start = index
    return clusters


def _validate_projectors(projectors: list[Tensor], num_nodes: int) -> None:
    """Check that projectors are idempotent, orthogonal, and sum to the identity.

    Parameters
    ----------
    projectors : list of Tensor
        Matrices with shape ``(num_nodes, num_nodes)``.
    num_nodes : int
        Number of nodes.

    Raises
    ------
    RuntimeError
        If a check fails.
    """
    eye = torch.eye(num_nodes, dtype=torch.float64)
    total = torch.zeros_like(eye)
    for index, projector in enumerate(projectors):
        idem = torch.linalg.norm(projector @ projector - projector)
        if float(idem) > _PROJ_ATOL:
            msg = f"projector {index} failed idempotence: ‖P² - P‖_F={float(idem)}"
            raise RuntimeError(msg)
        total = total + projector
    for i, left in enumerate(projectors):
        for j, right in enumerate(projectors):
            if i >= j:
                continue
            orth = torch.linalg.norm(left @ right)
            if float(orth) > _PROJ_ATOL:
                msg = (
                    f"projectors {i} and {j} failed orthogonality: "
                    f"‖P_i P_j‖_F={float(orth)}"
                )
                raise RuntimeError(msg)
    completeness = torch.linalg.norm(total - eye)
    if float(completeness) > _PROJ_ATOL:
        msg = f"projectors do not sum to identity: ‖ΣP - I‖_F={float(completeness)}"
        raise RuntimeError(msg)
