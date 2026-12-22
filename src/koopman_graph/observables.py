"""Known observables computed from a snapshot, to combine with learned ones.

Pass one of these functions, its preset name, or your own function to
:class:`~koopman_graph.model.GraphKoopmanModel` as ``physics_lifting_fn`` or
``physics_preset``. Presets are ``"graph_laplacian"``, ``"graph_gradient"``,
``"graph_curvature"``, ``"hodge_gradient"``, ``"simplicial_one_laplacian"``, and
``"polynomial(n)"`` for a number ``n``.

The first three use the adjacency matrix normalized by node degree and expect every edge
in both directions. The two simplicial ones use the plain graph Laplacian and expect
every edge once.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Literal, get_args

import torch
from torch import Tensor
from torch_geometric.data import Data

from koopman_graph.graph_utils import (
    snapshot_edge_weight,
    symmetric_normalized_adjacency_edge_weights,
    symmetric_normalized_laplacian_matvec,
)

PhysicsLiftingFn = Callable[[Data], Tensor]
PhysicsPosition = Literal["prepend"]
PhysicsPresetName = Literal[
    "graph_curvature",
    "graph_gradient",
    "graph_laplacian",
    "hodge_gradient",
    "simplicial_one_laplacian",
]

PHYSICS_POSITION: PhysicsPosition = "prepend"
_ALLOWED_PHYSICS_POSITIONS = get_args(PhysicsPosition)

PHYSICS_PRESETS: dict[str, PhysicsLiftingFn] = {}
_POLYNOMIAL_PRESET = re.compile(r"polynomial\(([1-9][0-9]*)\)")


def graph_laplacian_features(data: Data) -> Tensor:
    """Apply the normalized graph Laplacian to the node features.

    The result measures how much a node differs from its neighbors. The matrix is

    .. math::

        L_{\\mathrm{sym}} = I - D^{-1/2} A D^{-1/2},

    with the adjacency matrix ``A`` and the diagonal matrix ``D`` of node degrees. Nodes
    without neighbors get zeros. Set ``physics_dim`` to the number of node features.

    Parameters
    ----------
    data : Data
        Snapshot with ``x`` and ``edge_index``. Edge weights are used if present.

    Returns
    -------
    Tensor
        Array with the shape of ``data.x``.

    Raises
    ------
    ValueError
        If ``data.x`` is missing or not two-dimensional.
    """
    if data.x is None:
        msg = "data.x is required for graph_laplacian_features"
        raise ValueError(msg)

    x = data.x
    return symmetric_normalized_laplacian_matvec(
        data.edge_index,
        x,
        edge_weight=snapshot_edge_weight(data),
        num_nodes=x.size(0),
    )


def graph_gradient_features(data: Data) -> Tensor:
    r"""Return how strongly each feature changes from a node to its neighbors.

    For each node and feature this is

    .. math::

        g_i(x) = \left(\sum_j \widehat{A}_{ij}
        (x_j - x_i)^2\right)^{1/2},

    with the adjacency matrix normalized by node degree. Nodes without neighbors get
    zeros. Edge weights must not be negative.

    Parameters
    ----------
    data : Data
        Snapshot with ``x`` and ``edge_index``.

    Returns
    -------
    Tensor
        Values of at least zero, with the shape of ``data.x``.

    Raises
    ------
    ValueError
        If ``data.x`` is missing or not two-dimensional.
    """
    if data.x is None:
        msg = "data.x is required for graph_gradient_features"
        raise ValueError(msg)
    if data.x.dim() != 2:
        msg = f"data.x must be 2D, got shape {tuple(data.x.shape)}"
        raise ValueError(msg)

    x = data.x
    row, col = data.edge_index
    weights = symmetric_normalized_adjacency_edge_weights(
        data.edge_index,
        num_nodes=x.size(0),
        edge_weight=snapshot_edge_weight(data),
        dtype=x.dtype,
        device=x.device,
    )
    squared_differences = (x[col] - x[row]).square()
    energy = torch.zeros_like(x)
    energy.index_add_(0, row, squared_differences * weights.unsqueeze(-1))
    return energy.clamp_min(0).sqrt()


def graph_curvature_features(data: Data) -> Tensor:
    """Apply the normalized graph Laplacian twice to the node features.

    Nodes without neighbors get zeros.

    Parameters
    ----------
    data : Data
        Snapshot with ``x`` and ``edge_index``. Edge weights are used if present.

    Returns
    -------
    Tensor
        Array with the shape of ``data.x``.

    Raises
    ------
    ValueError
        If ``data.x`` is missing or not two-dimensional.
    """
    laplacian = graph_laplacian_features(data)
    return symmetric_normalized_laplacian_matvec(
        data.edge_index,
        laplacian,
        edge_weight=snapshot_edge_weight(data),
        num_nodes=laplacian.size(0),
    )


def polynomial_features(data: Data, *, degree: int) -> Tensor:
    """Return the powers ``x, x², …, x^degree`` of each node feature.

    Parameters
    ----------
    data : Data
        Snapshot with ``x``.
    degree : int
        Highest power, at least 1.

    Returns
    -------
    Tensor
        Array with shape ``(num_nodes, in_channels * degree)``.

    Raises
    ------
    ValueError
        If ``degree < 1`` or ``data.x`` is missing or not a matrix.
    """
    if degree < 1:
        msg = f"degree must be >= 1, got {degree}"
        raise ValueError(msg)
    if data.x is None:
        msg = "data.x is required for polynomial_features"
        raise ValueError(msg)
    if data.x.dim() != 2:
        msg = f"data.x must be 2D, got shape {tuple(data.x.shape)}"
        raise ValueError(msg)
    return torch.cat([data.x.pow(power) for power in range(1, degree + 1)], dim=-1)


def make_polynomial_features(degree: int) -> PhysicsLiftingFn:
    """Return a function that computes powers of the node features.

    Parameters
    ----------
    degree : int
        Highest power, at least 1.

    Returns
    -------
    callable
        Function from a snapshot to :func:`polynomial_features`.

    Raises
    ------
    ValueError
        If ``degree`` is below 1.
    """
    if degree < 1:
        msg = f"degree must be >= 1, got {degree}"
        raise ValueError(msg)

    def lift(data: Data) -> Tensor:
        """Compute the powers for a snapshot.

        Parameters
        ----------
        data : Data
            Snapshot with ``x``.

        Returns
        -------
        Tensor
            The powers up to the chosen degree.
        """
        return polynomial_features(data, degree=degree)

    lift.__name__ = f"polynomial_features_degree_{degree}"
    return lift


def coerce_face_index(face_index: Tensor, *, num_nodes: int) -> Tensor:
    """Check a tensor of triangles and return a copy.

    Parameters
    ----------
    face_index : Tensor
        Triangles with shape ``(3, num_faces)``. Each column holds three nodes.
    num_nodes : int
        Number of nodes.

    Returns
    -------
    Tensor
        Copy with integer entries.

    Raises
    ------
    ValueError
        If the shape is wrong, the entries are not integers, or a node does not exist.
    """
    if num_nodes < 1:
        msg = f"num_nodes must be >= 1, got {num_nodes}"
        raise ValueError(msg)
    if face_index.ndim != 2 or face_index.shape[0] != 3:
        msg = (
            f"face_index must have shape (3, num_faces), got {tuple(face_index.shape)}"
        )
        raise ValueError(msg)
    if face_index.numel() == 0:
        return face_index.to(dtype=torch.long).detach().clone()
    if not face_index.dtype.is_floating_point and face_index.dtype != torch.bool:
        coerced = face_index.to(dtype=torch.long)
    else:
        msg = f"face_index must be an integer tensor, got dtype {face_index.dtype}"
        raise ValueError(msg)
    if bool((coerced < 0).any()) or bool((coerced >= num_nodes).any()):
        msg = (
            f"face_index node ids must lie in [0, {num_nodes}), "
            f"got min={int(coerced.min())} max={int(coerced.max())}"
        )
        raise ValueError(msg)
    return coerced.detach().clone()


def boundary_incidence_b1(edge_index: Tensor, *, num_nodes: int) -> Tensor:
    """Return the matrix ``B_1`` that maps edges to their end nodes.

    The column of edge ``(i, j)`` has ``+1`` at ``i`` and ``-1`` at ``j``. If every
    undirected edge is listed once, ``B_1 B_1^T`` is the graph Laplacian. The column of
    a self-loop is zero.

    Parameters
    ----------
    edge_index : Tensor
        Edges with shape ``(2, num_edges)``.
    num_nodes : int
        Number of nodes.

    Returns
    -------
    Tensor
        Dense ``float32`` matrix with shape ``(num_nodes, num_edges)``.

    Raises
    ------
    ValueError
        If the shape is wrong or a node does not exist.
    """
    if num_nodes < 1:
        msg = f"num_nodes must be >= 1, got {num_nodes}"
        raise ValueError(msg)
    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        msg = (
            f"edge_index must have shape (2, num_edges), got {tuple(edge_index.shape)}"
        )
        raise ValueError(msg)
    edges = edge_index.to(dtype=torch.long)
    if edges.numel() > 0 and (
        bool((edges < 0).any()) or bool((edges >= num_nodes).any())
    ):
        msg = (
            f"edge_index node ids must lie in [0, {num_nodes}), "
            f"got min={int(edges.min())} max={int(edges.max())}"
        )
        raise ValueError(msg)
    num_edges = int(edges.shape[1])
    incidence = torch.zeros(
        num_nodes,
        num_edges,
        dtype=torch.float32,
        device=edges.device,
    )
    if num_edges == 0:
        return incidence
    tails = edges[0]
    heads = edges[1]
    edge_ids = torch.arange(num_edges, device=edges.device)
    incidence[tails, edge_ids] = 1.0
    incidence[heads, edge_ids] = -1.0
    # The two entries of a self-loop cancel.
    self_loop = tails == heads
    if bool(self_loop.any()):
        incidence[:, self_loop] = 0.0
    return incidence


def _maybe_validate_face_index(data: Data, *, num_nodes: int) -> None:
    """Check ``data.face_index`` if the snapshot has one.

    Parameters
    ----------
    data : Data
        The snapshot.
    num_nodes : int
        Number of nodes.
    """
    face_index = getattr(data, "face_index", None)
    if face_index is None:
        return
    coerce_face_index(face_index, num_nodes=num_nodes)


def diagonal_sheaf_laplacian_matvec(
    edge_index: Tensor,
    x: Tensor,
    source_diag: Tensor,
    target_diag: Tensor,
    *,
    num_nodes: int | None = None,
) -> Tensor:
    """Apply a sheaf Laplacian whose maps scale each feature.

    For an edge from ``s`` to ``t`` with learned vectors ``r_s`` and ``r_t``, the
    difference is::

        (δx)_e = r_t ⊙ x_t - r_s ⊙ x_s

    and the Laplacian is ``δᵀ δ``. With vectors of ones it is the graph Laplacian. List
    every undirected edge once.

    Parameters
    ----------
    edge_index : Tensor
        Edges ``(2, E)``.
    x : Tensor
        Node features ``(num_nodes, channels)``.
    source_diag : Tensor
        Scale ``r_s`` of each feature at the source, with shape ``(channels,)``.
    target_diag : Tensor
        Scale ``r_t`` of each feature at the target, with shape ``(channels,)``.
    num_nodes : int or None, optional
        Number of nodes. Defaults to ``x.size(0)``.

    Returns
    -------
    Tensor
        Array with the shape of ``x``.

    Raises
    ------
    ValueError
        If the shapes do not match.
    """
    if x.ndim != 2:
        msg = f"x must be 2D, got shape {tuple(x.shape)}"
        raise ValueError(msg)
    channels = int(x.size(1))
    if source_diag.shape != (channels,) or target_diag.shape != (channels,):
        msg = (
            f"source_diag/target_diag must have shape ({channels},), "
            f"got {tuple(source_diag.shape)} / {tuple(target_diag.shape)}"
        )
        raise ValueError(msg)
    resolved_nodes = x.size(0) if num_nodes is None else int(num_nodes)
    if resolved_nodes != x.size(0):
        msg = f"num_nodes={resolved_nodes} does not match x.size(0)={x.size(0)}"
        raise ValueError(msg)
    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        msg = (
            f"edge_index must have shape (2, num_edges), got {tuple(edge_index.shape)}"
        )
        raise ValueError(msg)

    src = edge_index[0].to(dtype=torch.long)
    tgt = edge_index[1].to(dtype=torch.long)
    source_diag = source_diag.to(dtype=x.dtype, device=x.device)
    target_diag = target_diag.to(dtype=x.dtype, device=x.device)
    # From nodes to edges, and back with the transposed maps.
    edge_signal = target_diag * x[tgt] - source_diag * x[src]
    out = torch.zeros_like(x)
    out.index_add_(0, tgt, target_diag * edge_signal)
    out.index_add_(0, src, -source_diag * edge_signal)
    return out


def general_sheaf_laplacian_matvec(
    edge_index: Tensor,
    x: Tensor,
    source_map: Tensor,
    target_map: Tensor,
    *,
    num_nodes: int | None = None,
) -> Tensor:
    """Apply a sheaf Laplacian whose maps are full matrices.

    For an edge from ``s`` to ``t`` with matrices ``R_s`` and ``R_t``, the difference
    is::

        (δx)_e = R_t x_t - R_s x_s

    and the Laplacian is ``δᵀ δ``. With identity matrices it is the graph Laplacian.
    List every undirected edge once.

    Parameters
    ----------
    edge_index : Tensor
        Edges ``(2, E)``.
    x : Tensor
        Node features ``(num_nodes, channels)``.
    source_map : Tensor
        Matrix ``R_s`` at the source, with shape ``(channels, channels)``.
    target_map : Tensor
        Matrix ``R_t`` at the target, with shape ``(channels, channels)``.
    num_nodes : int or None, optional
        Number of nodes. Defaults to ``x.size(0)``.

    Returns
    -------
    Tensor
        Array with the shape of ``x``.

    Raises
    ------
    ValueError
        If the shapes do not match.
    """
    if x.ndim != 2:
        msg = f"x must be 2D, got shape {tuple(x.shape)}"
        raise ValueError(msg)
    channels = int(x.size(1))
    expected = (channels, channels)
    if source_map.shape != expected or target_map.shape != expected:
        msg = (
            f"source_map/target_map must have shape {expected}, "
            f"got {tuple(source_map.shape)} / {tuple(target_map.shape)}"
        )
        raise ValueError(msg)
    resolved_nodes = x.size(0) if num_nodes is None else int(num_nodes)
    if resolved_nodes != x.size(0):
        msg = f"num_nodes={resolved_nodes} does not match x.size(0)={x.size(0)}"
        raise ValueError(msg)
    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        msg = (
            f"edge_index must have shape (2, num_edges), got {tuple(edge_index.shape)}"
        )
        raise ValueError(msg)

    src = edge_index[0].to(dtype=torch.long)
    tgt = edge_index[1].to(dtype=torch.long)
    source_map = source_map.to(dtype=x.dtype, device=x.device)
    target_map = target_map.to(dtype=x.dtype, device=x.device)
    # Rows are nodes: R @ x_i becomes x @ R.T.
    edge_signal = x[tgt] @ target_map.transpose(0, 1) - x[src] @ source_map.transpose(
        0, 1
    )
    out = torch.zeros_like(x)
    out.index_add_(0, tgt, edge_signal @ target_map)
    out.index_add_(0, src, -(edge_signal @ source_map))
    return out


def simplicial_one_laplacian_matvec(
    edge_index: Tensor,
    x: Tensor,
    *,
    num_nodes: int | None = None,
) -> Tensor:
    """Apply the graph Laplacian ``B_1 B_1^T``, without normalization.

    This is the Laplacian of degree 0 of a simplicial complex. Its size grows with the
    node degree. For the normalized one use :func:`graph_laplacian_features`.

    Parameters
    ----------
    edge_index : Tensor
        Edges ``(2, E)``, each undirected edge listed once.
    x : Tensor
        Node features with shape ``(num_nodes, in_channels)``.
    num_nodes : int or None, optional
        Number of nodes. Defaults to ``x.size(0)``.

    Returns
    -------
    Tensor
        Array with the shape of ``x``.

    Raises
    ------
    ValueError
        If ``x`` is not two-dimensional or does not have ``num_nodes`` rows, or if
        ``edge_index`` has the wrong shape or names a node that does not exist.
    """
    if x.ndim != 2:
        msg = f"x must be 2D, got shape {tuple(x.shape)}"
        raise ValueError(msg)
    resolved_nodes = x.size(0) if num_nodes is None else int(num_nodes)
    if resolved_nodes != x.size(0):
        msg = f"num_nodes={resolved_nodes} does not match x.size(0)={x.size(0)}"
        raise ValueError(msg)
    incidence = boundary_incidence_b1(edge_index, num_nodes=resolved_nodes).to(
        dtype=x.dtype,
        device=x.device,
    )
    edge_signal = incidence.T @ x
    return incidence @ edge_signal


def simplicial_one_laplacian_features(data: Data) -> Tensor:
    """Apply the graph Laplacian ``B_1 B_1^T`` to the node features.

    Set ``physics_dim`` to the number of node features. Triangles in ``data.face_index``
    are checked but not used.

    Parameters
    ----------
    data : Data
        Snapshot with ``x`` and ``edge_index``, each undirected edge listed once.

    Returns
    -------
    Tensor
        Array with the shape of ``data.x``.

    Raises
    ------
    ValueError
        If ``data.x`` is missing or not two-dimensional, or ``data.edge_index`` is
        missing.
    """
    if data.x is None:
        msg = "data.x is required for simplicial_one_laplacian_features"
        raise ValueError(msg)
    if data.x.dim() != 2:
        msg = f"data.x must be 2D, got shape {tuple(data.x.shape)}"
        raise ValueError(msg)
    if data.edge_index is None:
        msg = "data.edge_index is required for simplicial_one_laplacian_features"
        raise ValueError(msg)
    _maybe_validate_face_index(data, num_nodes=int(data.x.size(0)))
    return simplicial_one_laplacian_matvec(
        data.edge_index,
        data.x,
        num_nodes=int(data.x.size(0)),
    )


def hodge_gradient_features(data: Data) -> Tensor:
    r"""Return the size of the differences along the edges of each node.

    This is the square root of the sum of ``(x_i - x_j)^2`` over the edges at a node. It
    is not divided by the number of edges, so it grows with the node degree. Nodes
    without edges get zeros.

    Parameters
    ----------
    data : Data
        Snapshot with ``x`` and ``edge_index``, each undirected edge listed once.

    Returns
    -------
    Tensor
        Values of at least zero, with the shape of ``data.x``.

    Raises
    ------
    ValueError
        If ``data.x`` is missing or not two-dimensional, or ``data.edge_index`` is
        missing.
    """
    if data.x is None:
        msg = "data.x is required for hodge_gradient_features"
        raise ValueError(msg)
    if data.x.dim() != 2:
        msg = f"data.x must be 2D, got shape {tuple(data.x.shape)}"
        raise ValueError(msg)
    if data.edge_index is None:
        msg = "data.edge_index is required for hodge_gradient_features"
        raise ValueError(msg)
    x = data.x
    num_nodes = int(x.size(0))
    _maybe_validate_face_index(data, num_nodes=num_nodes)
    incidence = boundary_incidence_b1(data.edge_index, num_nodes=num_nodes).to(
        dtype=x.dtype,
        device=x.device,
    )
    edge_signal = incidence.T @ x
    energy = incidence.abs() @ edge_signal.square()
    return energy.clamp_min(0).sqrt()


PHYSICS_PRESETS["graph_gradient"] = graph_gradient_features
PHYSICS_PRESETS["graph_curvature"] = graph_curvature_features
PHYSICS_PRESETS["graph_laplacian"] = graph_laplacian_features
PHYSICS_PRESETS["hodge_gradient"] = hodge_gradient_features
PHYSICS_PRESETS["simplicial_one_laplacian"] = simplicial_one_laplacian_features


def resolve_physics_lifting_fn(
    *,
    physics_preset: str | None = None,
    physics_lifting_fn: PhysicsLiftingFn | None = None,
) -> PhysicsLiftingFn | None:
    """Return the lifting function for a preset name or a custom function.

    Parameters
    ----------
    physics_preset : str or None, optional
        Name of a preset, for example ``"graph_laplacian"`` or ``"polynomial(3)"``. The
        module docstring lists them all.
    physics_lifting_fn : callable or None, optional
        Custom function. It takes precedence over a preset.

    Returns
    -------
    callable or None
        The function, or ``None`` if neither is given.

    Raises
    ------
    ValueError
        If the preset does not exist.
    """
    if physics_lifting_fn is not None:
        return physics_lifting_fn
    if physics_preset is None:
        return None
    polynomial_match = _POLYNOMIAL_PRESET.fullmatch(physics_preset)
    if polynomial_match is not None:
        return make_polynomial_features(int(polynomial_match.group(1)))
    if physics_preset not in PHYSICS_PRESETS:
        registered = ", ".join(sorted(PHYSICS_PRESETS))
        msg = (
            f"Unknown physics_preset {physics_preset!r}; "
            f"registered presets: {registered}, polynomial(degree)"
        )
        raise ValueError(msg)
    return PHYSICS_PRESETS[physics_preset]


def resolve_physics_position(
    position: str | None = None,
) -> PhysicsPosition:
    """Check where physics observables are placed in the latent vector.

    Parameters
    ----------
    position : str or None, optional
        Requested place. ``None`` means ``"prepend"``.

    Returns
    -------
    {"prepend"}
        The place.

    Raises
    ------
    ValueError
        If it is not ``"prepend"``.
    """
    resolved = PHYSICS_POSITION if position is None else position
    if resolved not in _ALLOWED_PHYSICS_POSITIONS:
        allowed = ", ".join(repr(value) for value in _ALLOWED_PHYSICS_POSITIONS)
        msg = f"Unsupported physics position {resolved!r}; expected one of: {allowed}"
        raise ValueError(msg)
    return resolved  # type: ignore[return-value]


def concatenate_observables(
    physics_features: Tensor,
    gnn_features: Tensor,
    *,
    position: PhysicsPosition = PHYSICS_POSITION,
) -> Tensor:
    """Join physics observables and learned coordinates.

    Parameters
    ----------
    physics_features : Tensor
        Physics observables with shape ``(num_nodes, physics_dim)``.
    gnn_features : Tensor
        Learned coordinates with shape ``(num_nodes, gnn_dim)``.
    position : {"prepend"}, optional
        ``"prepend"`` puts the physics observables first.

    Returns
    -------
    Tensor
        Array with shape ``(num_nodes, physics_dim + gnn_dim)``.

    Raises
    ------
    ValueError
        If ``physics_features`` and ``gnn_features`` have different numbers of rows, or
        ``position`` is not ``"prepend"``.
    """
    resolve_physics_position(position)
    if physics_features.size(0) != gnn_features.size(0):
        msg = (
            "physics and GNN features must share num_nodes, got "
            f"{physics_features.size(0)} and {gnn_features.size(0)}"
        )
        raise ValueError(msg)
    return torch.cat([physics_features, gnn_features], dim=-1)


def validate_physics_output(
    physics_features: Tensor,
    *,
    physics_dim: int,
    num_nodes: int,
) -> None:
    """Check the shape of the output of a lifting function.

    Parameters
    ----------
    physics_features : Tensor
        Output of the function.
    physics_dim : int
        Expected number of observables per node.
    num_nodes : int
        Number of nodes.

    Raises
    ------
    ValueError
        If the shape does not match.
    """
    expected_shape = (num_nodes, physics_dim)
    if physics_features.shape != expected_shape:
        msg = (
            f"physics lifting output must have shape {expected_shape}, "
            f"got {tuple(physics_features.shape)}"
        )
        raise ValueError(msg)
