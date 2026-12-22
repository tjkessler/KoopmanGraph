"""Cell complexes: graphs with triangles and tetrahedra.

:class:`~koopman_graph.nn.CellComplex` stores the cells.
:func:`~koopman_graph.nn.boundary_operator` and
:func:`~koopman_graph.nn.hodge_laplacian` return the matrices ``B_k`` and ``L_k`` of
degree 0 to 3. :class:`~koopman_graph.nn.CellComplexGNNEncoder` and
:class:`~koopman_graph.nn.CellComplexGNNDecoder` work on node features. For larger
complexes use a dedicated library such as TopologicX (``TopoX2024``).

Orientation:

* An edge ``(i, j)`` has ``+1`` at ``i`` and ``-1`` at ``j``. Each undirected edge
  is listed once.
* A triangle ``(a, b, c)`` in ``face_index`` runs ``a → b → c → a``. Its three edges
  must exist; an edge stored in the opposite direction counts as ``-1``.
* A tetrahedron ``(a, b, c, d)`` in ``tetra_index`` has four triangles, which must
  exist.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn
from torch_geometric.data import Data

from koopman_graph.nn.gnn import (
    ActivationName,
    BaseGNNModule,
    laplacian_scale,
    layer_channels,
    validate_positive_dims,
)
from koopman_graph.observables import (
    boundary_incidence_b1,
    coerce_face_index,
    simplicial_one_laplacian_matvec,
)

if TYPE_CHECKING:
    from koopman_graph.operators.cochain import (
        BoundaryNilpotencyReport,
        CochainKoopmanOperator,
    )

DecoderFn = Callable[[Tensor, Tensor, Tensor | None], Tensor]

# Vertices, edges, triangles, and tetrahedra.
MAX_CELL_COMPLEX_DEGREE = 3


def _validate_degree(k: int) -> None:
    """Raise an error unless a cell degree is between 0 and 3.

    Parameters
    ----------
    k : int
        Degree to check.

    Raises
    ------
    ValueError
        If ``k`` is out of range.
    """
    if k < 0 or k > MAX_CELL_COMPLEX_DEGREE:
        msg = (
            f"cell-complex degree k must be in [0, {MAX_CELL_COMPLEX_DEGREE}], got {k}"
        )
        raise ValueError(msg)


@dataclass
class CellComplex:
    """Nodes, oriented edges, triangles, and optional tetrahedra.

    Parameters
    ----------
    num_nodes : int
        Number of nodes.
    edge_index : Tensor
        Edges with shape ``(2, num_edges)``, each listed once.
    face_index : Tensor or None, optional
        Triangles with shape ``(3, num_faces)``. ``None`` means that there are none.
    tetra_index : Tensor or None, optional
        Tetrahedra with shape ``(4, num_tets)``. ``None`` means that there are none.
    """

    num_nodes: int
    edge_index: Tensor
    face_index: Tensor | None = None
    tetra_index: Tensor | None = None

    def __post_init__(self) -> None:
        """Check the cells and store copies of the tensors.

        Raises
        ------
        ValueError
            If ``num_nodes`` is below 1, ``edge_index`` or ``tetra_index`` has the wrong
            shape, or an edge uses a node that does not exist.
        """
        if self.num_nodes < 1:
            msg = f"num_nodes must be >= 1, got {self.num_nodes}"
            raise ValueError(msg)
        if self.edge_index.ndim != 2 or self.edge_index.shape[0] != 2:
            msg = (
                "edge_index must have shape (2, num_edges), "
                f"got {tuple(self.edge_index.shape)}"
            )
            raise ValueError(msg)
        edges = self.edge_index.to(dtype=torch.long).detach().clone()
        if edges.numel() > 0 and (
            bool((edges < 0).any()) or bool((edges >= self.num_nodes).any())
        ):
            msg = (
                f"edge_index node ids must lie in [0, {self.num_nodes}), "
                f"got min={int(edges.min())} max={int(edges.max())}"
            )
            raise ValueError(msg)
        object.__setattr__(self, "edge_index", edges)
        if self.face_index is None:
            faces = torch.empty((3, 0), dtype=torch.long, device=edges.device)
        else:
            faces = coerce_face_index(self.face_index, num_nodes=self.num_nodes)
        object.__setattr__(self, "face_index", faces)
        if self.tetra_index is None:
            tets = torch.empty((4, 0), dtype=torch.long, device=edges.device)
        else:
            tets = self.tetra_index.to(dtype=torch.long).detach().clone()
            if tets.ndim != 2 or tets.shape[0] != 4:
                msg = (
                    "tetra_index must have shape (4, num_tets), "
                    f"got {tuple(tets.shape)}"
                )
                raise ValueError(msg)
        object.__setattr__(self, "tetra_index", tets)
        _validate_undirected_edges_unique(self.edge_index)

    @property
    def num_edges(self) -> int:
        """Number of edges.

        Returns
        -------
        int
            Number of columns of ``edge_index``.
        """
        return int(self.edge_index.shape[1])

    @property
    def num_faces(self) -> int:
        """Number of triangles.

        Returns
        -------
        int
            Number of columns of ``face_index``.
        """
        assert self.face_index is not None
        return int(self.face_index.shape[1])

    @property
    def num_tets(self) -> int:
        """Number of tetrahedra.

        Returns
        -------
        int
            Number of columns of ``tetra_index``.
        """
        if self.tetra_index is None:
            return 0
        return int(self.tetra_index.shape[1])

    def num_cells(self, k: int) -> int:
        """Return the number of cells of degree ``k``.

        Parameters
        ----------
        k : int
            Degree: 0 for nodes, 1 for edges, 2 for triangles, 3 for tetrahedra.

        Returns
        -------
        int
            Number of cells.
        """
        _validate_degree(k)
        if k == 0:
            return self.num_nodes
        if k == 1:
            return self.num_edges
        if k == 2:
            return self.num_faces
        return self.num_tets


def _validate_undirected_edges_unique(edge_index: Tensor) -> None:
    """Raise an error if an undirected edge is listed twice.

    Parameters
    ----------
    edge_index : Tensor
        Edges with shape ``(2, num_edges)``.

    Raises
    ------
    ValueError
        If ``edge_index`` lists an edge twice, in the same or in opposite directions.
    """
    num_edges = int(edge_index.shape[1])
    seen: set[tuple[int, int]] = set()
    for e in range(num_edges):
        i = int(edge_index[0, e])
        j = int(edge_index[1, e])
        key = (i, j) if i <= j else (j, i)
        if key in seen:
            msg = (
                f"duplicate undirected edge {{{i}, {j}}} in edge_index; "
                f"pass one oriented column per undirected edge"
            )
            raise ValueError(msg)
        seen.add(key)


def _oriented_edge_lookup(
    edge_index: Tensor,
) -> dict[tuple[int, int], tuple[int, float]]:
    """Map node pairs to the edge that joins them and its orientation.

    Parameters
    ----------
    edge_index : Tensor
        Edges with shape ``(2, num_edges)``.

    Returns
    -------
    dict
        From ``(i, j)`` to the column of the edge and ``+1`` or ``-1``.
    """
    lookup: dict[tuple[int, int], tuple[int, float]] = {}
    for e in range(int(edge_index.shape[1])):
        i = int(edge_index[0, e])
        j = int(edge_index[1, e])
        lookup[(i, j)] = (e, 1.0)
        lookup[(j, i)] = (e, -1.0)
    return lookup


def boundary_incidence_b2(
    edge_index: Tensor,
    face_index: Tensor,
    *,
    num_nodes: int,
) -> Tensor:
    """Return the matrix ``B_2`` that maps triangles to their edges.

    Column ``f`` has ``+1`` or ``-1`` for the three edges of triangle ``f``, depending
    on whether the edge is stored in the direction in which the triangle runs.

    Parameters
    ----------
    edge_index : Tensor
        Edges with shape ``(2, E)``, each listed once.
    face_index : Tensor
        Triangles with shape ``(3, F)``.
    num_nodes : int
        Number of nodes, used to check the triangles.

    Returns
    -------
    Tensor
        Matrix with shape ``(num_edges, num_faces)``.

    Raises
    ------
    ValueError
        If the cells are invalid or an edge of a triangle is missing.
    """
    complex_ = CellComplex(
        num_nodes=num_nodes,
        edge_index=edge_index,
        face_index=face_index,
    )
    return boundary_operator(complex_, 2)


def boundary_operator(complex_: CellComplex, k: int) -> Tensor:
    """Return the boundary matrix ``B_k``, which maps cells to their boundary cells.

    Parameters
    ----------
    complex_ : CellComplex
        The complex.
    k : int
        Degree of the cells. ``B_1`` maps edges to nodes, ``B_2`` triangles to edges,
        and ``B_3`` tetrahedra to triangles. ``B_0`` has no rows.

    Returns
    -------
    Tensor
        ``float32`` matrix with shape ``(n_{k-1}, n_k)``.

    Raises
    ------
    ValueError
        If ``k`` is not in 0 to 3.
    """
    _validate_degree(k)
    device = complex_.edge_index.device
    if k == 0:
        return torch.zeros(
            0,
            complex_.num_nodes,
            dtype=torch.float32,
            device=device,
        )
    if k == 1:
        # The same signs as everywhere else in the package.
        return boundary_incidence_b1(
            complex_.edge_index,
            num_nodes=complex_.num_nodes,
        )
    if k == 3:
        return _boundary_b3(complex_)
    assert complex_.face_index is not None
    num_edges = complex_.num_edges
    num_faces = complex_.num_faces
    incidence = torch.zeros(
        num_edges,
        num_faces,
        dtype=torch.float32,
        device=device,
    )
    if num_faces == 0:
        return incidence
    lookup = _oriented_edge_lookup(complex_.edge_index)
    faces = complex_.face_index
    for f in range(num_faces):
        a = int(faces[0, f])
        b = int(faces[1, f])
        c = int(faces[2, f])
        for u, v in ((a, b), (b, c), (c, a)):
            key = (u, v)
            if key not in lookup:
                msg = (
                    f"face {f} edge ({u} → {v}) is missing from edge_index; "
                    f"2-cells require their 1-skeleton edges"
                )
                raise ValueError(msg)
            edge_col, sign = lookup[key]
            incidence[edge_col, f] += sign
    return incidence


def _boundary_b3(complex_: CellComplex) -> Tensor:
    """Return the matrix ``B_3`` that maps tetrahedra to their triangles.

    Tetrahedron ``(a, b, c, d)`` has the triangles ``(a,b,c)``, ``(a,b,d)``,
    ``(a,c,d)``, and ``(b,c,d)`` with alternating signs. A missing triangle is an error.

    Parameters
    ----------
    complex_ : CellComplex
        The complex.

    Returns
    -------
    Tensor
        Matrix with shape ``(n_faces, n_tets)``.

    Raises
    ------
    ValueError
        If a side of a tetrahedron is not listed in ``face_index``.
    """
    device = complex_.edge_index.device
    num_faces = complex_.num_faces
    num_tets = complex_.num_tets
    incidence = torch.zeros(num_faces, num_tets, dtype=torch.float32, device=device)
    if num_tets == 0 or complex_.tetra_index is None:
        return incidence
    faces = complex_.face_index
    assert faces is not None
    lookup: dict[tuple[int, int, int], int] = {}
    for f in range(num_faces):
        key = tuple(sorted((int(faces[0, f]), int(faces[1, f]), int(faces[2, f]))))
        lookup[key] = f  # type: ignore[assignment]
    tets = complex_.tetra_index
    face_sets = (
        (0, 1, 2, 1.0),
        (0, 1, 3, -1.0),
        (0, 2, 3, 1.0),
        (1, 2, 3, -1.0),
    )
    for t in range(num_tets):
        verts = [int(tets[i, t]) for i in range(4)]
        for i, j, k, sign in face_sets:
            key = tuple(sorted((verts[i], verts[j], verts[k])))
            if key not in lookup:
                msg = f"tetra {t} face {key} is missing from face_index"
                raise ValueError(msg)
            incidence[lookup[key], t] += sign  # type: ignore[index]
    return incidence


def hodge_laplacian(complex_: CellComplex, k: int) -> Tensor:
    """Return the Hodge Laplacian ``L_k`` on cells of degree ``k``.

    The definition is::

        L_k = B_k^T B_k + B_{k+1} B_{k+1}^T

    with ``B_4 = 0``. Its kernel counts holes: for ``k = 0`` connected components, for
    ``k = 1`` loops that are not filled by triangles.

    Parameters
    ----------
    complex_ : CellComplex
        The complex.
    k : int
        Degree, from 0 to 3.

    Returns
    -------
    Tensor
        ``float32`` matrix with shape ``(n_k, n_k)``.

    Raises
    ------
    ValueError
        If ``k`` is not in 0 to 3.
    """
    _validate_degree(k)
    b_k = boundary_operator(complex_, k)
    down = b_k.transpose(0, 1) @ b_k
    if k == MAX_CELL_COMPLEX_DEGREE:
        # Without tetrahedra the second term is zero.
        return down
    b_next = boundary_operator(complex_, k + 1)
    up = b_next @ b_next.transpose(0, 1)
    return down + up


def hodge_laplacian_matvec(
    complex_: CellComplex,
    k: int,
    x: Tensor,
) -> Tensor:
    """Multiply the Hodge Laplacian ``L_k`` by a vector or matrix.

    For ``k = 0`` the matrix is not built, so large graphs are possible. Other degrees
    build the dense matrix.

    Parameters
    ----------
    complex_ : CellComplex
        The complex.
    k : int
        Degree, from 0 to 3.
    x : Tensor
        Values on the cells, with shape ``(n_k, channels)`` or ``(n_k,)``.

    Returns
    -------
    Tensor
        ``L_k @ x`` with the same shape as ``x``.

    Raises
    ------
    ValueError
        If ``x`` is not one- or two-dimensional, or does not have one row per cell of
        dimension ``k``.
    """
    _validate_degree(k)
    if x.ndim == 1:
        x_mat = x.unsqueeze(-1)
        squeeze = True
    elif x.ndim == 2:
        x_mat = x
        squeeze = False
    else:
        msg = f"x must be 1D or 2D, got shape {tuple(x.shape)}"
        raise ValueError(msg)
    n_k = complex_.num_cells(k)
    if x_mat.shape[0] != n_k:
        msg = f"Expected x with leading dim n_{k}={n_k}, got {x_mat.shape[0]}"
        raise ValueError(msg)
    if k == 0:
        # On nodes this function, despite its name, applies L_0 = B_1 B_1^T.
        out = simplicial_one_laplacian_matvec(
            complex_.edge_index,
            x_mat,
            num_nodes=complex_.num_nodes,
        )
    else:
        lap = hodge_laplacian(complex_, k).to(dtype=x_mat.dtype, device=x_mat.device)
        out = lap @ x_mat
    return out.squeeze(-1) if squeeze else out


class CellComplexConv(nn.Module):
    """Graph layer ``Linear(L_0 x)`` with the graph Laplacian ``L_0``.

    Parameters
    ----------
    in_channels : int
        Number of input features per node.
    out_channels : int
        Number of output features per node.
    residual : bool, optional
        Add the input to the output if both have the same width. Default is ``False``.
    normalized : bool, optional
        Divide by an upper bound on the largest eigenvalue of ``L_0``, so that stacked
        layers do not amplify the signal. Default is ``False``.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        residual: bool = False,
        normalized: bool = False,
    ) -> None:
        """Create the layer.

        Parameters
        ----------
        in_channels : int
            Number of input features per node.
        out_channels : int
            Number of output features per node.
        residual : bool, optional
            Add the input to the output if both have the same width. Default is
            ``False``.
        normalized : bool, optional
            Divide by an upper bound on the largest eigenvalue of ``L_0``. Default is
            ``False``.
        """
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.residual = bool(residual) and in_channels == out_channels
        self.normalized = normalized
        self.lin = nn.Linear(in_channels, out_channels)

    def forward(self, x: Tensor, edge_index: Tensor) -> Tensor:
        """Apply the Laplacian and the linear map.

        Parameters
        ----------
        x : Tensor
            Node features ``(num_nodes, in_channels)``.
        edge_index : Tensor
            Edges ``(2, num_edges)``, each listed once.

        Returns
        -------
        Tensor
            Node features ``(num_nodes, out_channels)``.
        """
        mixed = simplicial_one_laplacian_matvec(
            edge_index,
            x,
            num_nodes=int(x.size(0)),
        )
        if self.normalized:
            mixed = mixed / laplacian_scale(edge_index)
        out = self.lin(mixed)
        if self.residual:
            out = out + x
        return out


def build_cell_complex_convs(
    in_channels: int,
    hidden_channels: int,
    out_channels: int,
    num_layers: int,
    *,
    residual: bool = False,
    normalized: bool = False,
) -> nn.ModuleList:
    """Create a stack of :class:`CellComplexConv` layers.

    Parameters
    ----------
    in_channels : int
        Number of input features per node.
    hidden_channels : int
        Width between layers. Not used with one layer.
    out_channels : int
        Number of output features per node.
    num_layers : int
        Number of layers, at least 1.
    normalized : bool, optional
        Divide each Laplacian by an upper bound on its largest eigenvalue.
    residual : bool, optional
        Add the input of a layer to its output where the widths match, except on the
        last of several layers.

    Returns
    -------
    nn.ModuleList
        The layers, in order.
    """
    if num_layers == 1:
        return nn.ModuleList(
            [
                CellComplexConv(
                    in_channels, out_channels, residual=residual, normalized=normalized
                )
            ]
        )
    layers: list[nn.Module] = [
        CellComplexConv(
            in_channels, hidden_channels, residual=residual, normalized=normalized
        )
    ]
    for _ in range(num_layers - 2):
        layers.append(
            CellComplexConv(
                hidden_channels,
                hidden_channels,
                residual=residual,
                normalized=normalized,
            )
        )
    layers.append(
        CellComplexConv(
            hidden_channels, out_channels, residual=False, normalized=normalized
        )
    )
    return nn.ModuleList(layers)


def _require_face_index(face_index: Tensor | None, *, num_nodes: int) -> Tensor:
    """Check ``face_index`` and raise an error if it has no triangles.

    Parameters
    ----------
    face_index : Tensor or None
        Triangles with shape ``(3, num_faces)``.
    num_nodes : int
        Number of nodes.

    Returns
    -------
    Tensor
        The checked triangles.

    Raises
    ------
    ValueError
        If ``face_index`` is ``None`` or has no triangles.
    """
    if face_index is None:
        msg = (
            "data.face_index is required for CellComplexGNNEncoder / "
            "CellComplexGNNDecoder (cell-complex identity); refusing silent "
            "fallback to a plain GNN encode/decode path"
        )
        raise ValueError(msg)
    faces = coerce_face_index(face_index, num_nodes=num_nodes)
    if int(faces.shape[1]) < 1:
        msg = (
            "data.face_index must contain at least one 2-cell for "
            "CellComplexGNNEncoder / CellComplexGNNDecoder"
        )
        raise ValueError(msg)
    return faces


def _resolve_cell_complex_forward_inputs(
    x_or_data: Tensor | Data,
    edge_index: Tensor | None,
    edge_weight: Tensor | None,
    *,
    require_faces: bool,
) -> tuple[Tensor, Tensor]:
    """Return node features and edges, and check the triangles.

    Parameters
    ----------
    x_or_data : Tensor or Data
        Snapshot or node features.
    edge_index : Tensor or None
        Edges, for tensor input.
    edge_weight : Tensor or None
        Ignored.
    require_faces : bool
        Whether a snapshot must have triangles.

    Returns
    -------
    tuple of Tensor
        Node features and edges.

    Raises
    ------
    ValueError
        If the node features or the edges are missing.
    """
    del edge_weight  # The Laplacian has no weights.
    if isinstance(x_or_data, Data):
        if x_or_data.x is None:
            msg = "data.x is required for CellComplexGNNEncoder / CellComplexGNNDecoder"
            raise ValueError(msg)
        if x_or_data.edge_index is None:
            msg = (
                "data.edge_index is required for CellComplexGNNEncoder / "
                "CellComplexGNNDecoder"
            )
            raise ValueError(msg)
        num_nodes = int(x_or_data.x.size(0))
        if require_faces:
            faces = _require_face_index(
                getattr(x_or_data, "face_index", None),
                num_nodes=num_nodes,
            )
            # Raises an error if triangles and edges do not fit together.
            CellComplex(
                num_nodes=num_nodes,
                edge_index=x_or_data.edge_index,
                face_index=faces,
            )
        return x_or_data.x, x_or_data.edge_index
    if edge_index is None:
        msg = (
            "edge_index is required when x_or_data is a tensor for "
            "CellComplexGNNEncoder / CellComplexGNNDecoder"
        )
        raise ValueError(msg)
    return x_or_data, edge_index


def _cell_complex_message_passing(
    module: BaseGNNModule,
    x: Tensor,
    edge_index: Tensor,
) -> Tensor:
    """Apply the Laplacian layers of an encoder or decoder.

    Parameters
    ----------
    module : BaseGNNModule
        Encoder or decoder that owns the layers.
    x : Tensor
        Node features ``(num_nodes, channels)``.
    edge_index : Tensor
        Edges ``(2, num_edges)``, each listed once.

    Returns
    -------
    Tensor
        Node features after the last layer.

    Raises
    ------
    ValueError
        If ``x`` is not two-dimensional, or does not have the number of columns that
        ``module`` expects.
    TypeError
        If ``module`` contains another kind of layer.
    """
    if x.ndim != 2:
        msg = (
            f"Expected x with shape (num_nodes, {module.input_dim_name}), "
            f"got {tuple(x.shape)}"
        )
        raise ValueError(msg)
    if x.shape[1] != module.input_channels:
        msg = (
            f"Expected {module.input_dim_name}={module.input_channels}, "
            f"got feature dimension {x.shape[1]}"
        )
        raise ValueError(msg)
    for layer_idx, conv in enumerate(module.convs):
        if not isinstance(conv, CellComplexConv):
            msg = (
                f"expected CellComplexConv in cell-complex stack, "
                f"got {type(conv).__name__}"
            )
            raise TypeError(msg)
        x = module.add_root_term(layer_idx, x, conv(x, edge_index))
        if layer_idx < len(module.convs) - 1:
            x = module.activation(x)
    return x


class CellComplexGNNEncoder(BaseGNNModule):
    """Encoder with graph Laplacian layers, for snapshots that carry triangles.

    The layers are those of :class:`~koopman_graph.nn.SimplicialEncoder`: they act on
    node features through ``L_0``. Snapshots need a non-empty ``face_index`` and must
    list each undirected edge once. ``koopman="graph"`` expects both directions by
    default, so use this encoder with ``koopman="pernode"``. The triangles are checked
    but do not change the result. For operators on edges and triangles see
    :func:`~koopman_graph.nn.hodge_laplacian`.

    Attributes
    ----------
    in_channels : int
        Number of features per node.
    hidden_channels : int
        Width between layers.
    latent_dim : int
        Number of latent coordinates per node.
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        latent_dim: int,
        *,
        num_layers: int = 2,
        activation: ActivationName = "relu",
        residual: bool = False,
        root_weight: bool = True,
    ) -> None:
        """Create the encoder.

        Parameters
        ----------
        in_channels : int
            Number of features per node.
        hidden_channels : int
            Width between layers.
        latent_dim : int
            Number of latent coordinates per node.
        num_layers : int, optional
            Number of layers. Default is ``2``.
        activation : {"relu", "sigmoid", "tanh"}, optional
            Activation between layers. Default is ``"relu"``.
        residual : bool, optional
            Add the input of a layer to its output where the widths match, except on the
            last of several layers. Default is ``False``.
        root_weight : bool, optional
            Whether each layer adds a learned linear map of the node's own features and
            divides the Laplacian by a bound on its largest eigenvalue. Default is
            ``True``. The Laplacian alone maps constant signals to zero, so the mean of
            the state would be lost; ``False`` rebuilds models trained with release 0.16
            or earlier.
        """
        validate_positive_dims(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            latent_dim=latent_dim,
            num_layers=num_layers,
        )
        self.in_channels = in_channels
        self.root_weight = root_weight
        self.hidden_channels = hidden_channels
        self.latent_dim = latent_dim
        self.residual = bool(residual)
        super().__init__(
            input_channels=in_channels,
            input_dim_name="in_channels",
            num_layers=num_layers,
            activation=activation,
            convs=build_cell_complex_convs(
                in_channels,
                hidden_channels,
                latent_dim,
                num_layers,
                residual=residual,
                normalized=root_weight,
            ),
            root_channels=(
                layer_channels(in_channels, hidden_channels, latent_dim, num_layers)
                if root_weight
                else None
            ),
        )

    def forward(
        self,
        x_or_data: Tensor | Data,
        edge_index: Tensor | None = None,
        edge_weight: Tensor | None = None,
    ) -> Tensor:
        """Map node features to latent coordinates.

        Parameters
        ----------
        x_or_data : Tensor or Data
            Snapshot with a non-empty ``face_index``, or node features ``(num_nodes,
            in_channels)``.
        edge_index : Tensor or None, optional
            Edges ``(2, num_edges)``, each listed once. Required for tensor input,
            ignored for ``Data``.
        edge_weight : Tensor or None, optional
            Ignored.

        Returns
        -------
        Tensor
            Latent coordinates ``(num_nodes, latent_dim)``.
        """
        x, resolved_edges = _resolve_cell_complex_forward_inputs(
            x_or_data,
            edge_index,
            edge_weight,
            require_faces=isinstance(x_or_data, Data),
        )
        return _cell_complex_message_passing(self, x, resolved_edges)


class CellComplexGNNDecoder(BaseGNNModule):
    """Decoder with graph Laplacian layers, for snapshots that carry triangles.

    Counterpart of :class:`~koopman_graph.nn.CellComplexGNNEncoder`.

    Attributes
    ----------
    latent_dim : int
        Number of latent coordinates per node.
    hidden_channels : int
        Width between layers.
    out_channels : int
        Number of features per node.
    """

    def __init__(
        self,
        latent_dim: int,
        hidden_channels: int,
        out_channels: int,
        *,
        num_layers: int = 2,
        activation: ActivationName = "relu",
        residual: bool = False,
        root_weight: bool = True,
    ) -> None:
        """Create the decoder.

        Parameters
        ----------
        latent_dim : int
            Number of latent coordinates per node.
        hidden_channels : int
            Width between layers.
        out_channels : int
            Number of features per node.
        num_layers : int, optional
            Number of layers. Default is ``2``.
        activation : {"relu", "sigmoid", "tanh"}, optional
            Activation between layers. Default is ``"relu"``.
        residual : bool, optional
            Add the input of a layer to its output where the widths match, except on the
            last of several layers. Default is ``False``.
        root_weight : bool, optional
            Whether each layer adds a learned linear map of the node's own features and
            divides the Laplacian by a bound on its largest eigenvalue. Default is
            ``True``. The Laplacian alone maps constant signals to zero, so the mean of
            the state would be lost; ``False`` rebuilds models trained with release 0.16
            or earlier.
        """
        validate_positive_dims(
            latent_dim=latent_dim,
            hidden_channels=hidden_channels,
            out_channels=out_channels,
            num_layers=num_layers,
        )
        self.latent_dim = latent_dim
        self.root_weight = root_weight
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels
        self.residual = bool(residual)
        super().__init__(
            input_channels=latent_dim,
            input_dim_name="latent_dim",
            num_layers=num_layers,
            activation=activation,
            convs=build_cell_complex_convs(
                latent_dim,
                hidden_channels,
                out_channels,
                num_layers,
                residual=residual,
                normalized=root_weight,
            ),
            root_channels=(
                layer_channels(latent_dim, hidden_channels, out_channels, num_layers)
                if root_weight
                else None
            ),
        )

    def forward(
        self,
        x_or_data: Tensor | Data,
        edge_index: Tensor | None = None,
        edge_weight: Tensor | None = None,
    ) -> Tensor:
        """Map latent coordinates back to node features.

        Parameters
        ----------
        x_or_data : Tensor or Data
            Latent coordinates ``(num_nodes, latent_dim)``, or a snapshot that holds
            them in ``x`` and has a non-empty ``face_index``.
        edge_index : Tensor or None, optional
            Edges ``(2, num_edges)``, each listed once. Required for tensor input,
            ignored for ``Data``.
        edge_weight : Tensor or None, optional
            Ignored.

        Returns
        -------
        Tensor
            Node features ``(num_nodes, out_channels)``.
        """
        x, resolved_edges = _resolve_cell_complex_forward_inputs(
            x_or_data,
            edge_index,
            edge_weight,
            require_faces=isinstance(x_or_data, Data),
        )
        return _cell_complex_message_passing(self, x, resolved_edges)


def bind_cell_complex_decoder(
    decoder: CellComplexGNNDecoder,
    edge_index: Tensor,
    face_index: Tensor,
) -> DecoderFn:
    """Return a decoder function with fixed edges, after checking the triangles.

    Parameters
    ----------
    decoder : CellComplexGNNDecoder
        The decoder.
    edge_index : Tensor
        Edges ``(2, num_edges)``, each listed once.
    face_index : Tensor
        Triangles ``(3, num_faces)``, at least one.

    Returns
    -------
    callable
        ``decode(z, edge_index, edge_weight) -> Tensor``, for forecasts.

    Raises
    ------
    ValueError
        If ``edge_index`` does not have shape ``(2, num_edges)``.
    """
    edges = edge_index.to(dtype=torch.long)
    if edges.ndim != 2 or edges.shape[0] != 2:
        msg = f"edge_index must have shape (2, num_edges), got {tuple(edges.shape)}"
        raise ValueError(msg)
    maxima: list[int] = []
    if edges.numel() > 0:
        maxima.append(int(edges.max().item()))
    if face_index is not None and face_index.numel() > 0:
        maxima.append(int(face_index.max().item()))
    num_nodes = max(maxima) + 1 if maxima else 1
    faces = _require_face_index(face_index, num_nodes=num_nodes)
    CellComplex(num_nodes=num_nodes, edge_index=edges, face_index=faces)
    return lambda z, _edge_index, _edge_weight: decoder(z, edges, None)


@dataclass(frozen=True)
class Order2CochainTeaching:
    """A filled triangle with an operator on its nodes and edges.

    Attributes
    ----------
    complex : CellComplex
        Three nodes, three edges, and one triangle.
    operator : CochainKoopmanOperator
        Operator that advances values on nodes and edges.
    nilpotency : BoundaryNilpotencyReport
        Check that :math:`B_1 B_2 = 0` (``Lim2020Hodge``).
    max_cell_degree : int
        Highest supported degree, :data:`MAX_CELL_COMPLEX_DEGREE` (3).
    """

    complex: CellComplex
    operator: CochainKoopmanOperator
    nilpotency: BoundaryNilpotencyReport
    max_cell_degree: int

    def __post_init__(self) -> None:
        """Check ``max_cell_degree``.

        Raises
        ------
        ValueError
            If it is not 3.
        """
        if int(self.max_cell_degree) != int(MAX_CELL_COMPLEX_DEGREE):
            msg = (
                "max_cell_degree must equal MAX_CELL_COMPLEX_DEGREE "
                f"{MAX_CELL_COMPLEX_DEGREE}, got {self.max_cell_degree}"
            )
            raise ValueError(msg)


def teaching_order2_triangle() -> CellComplex:
    """Return a small example complex: one filled triangle.

    Returns
    -------
    CellComplex
        Three nodes, three edges, and one triangle.
    """
    edge_index = torch.tensor([[0, 1, 0], [1, 2, 2]], dtype=torch.long)
    face_index = torch.tensor([[0], [1], [2]], dtype=torch.long)
    return CellComplex(num_nodes=3, edge_index=edge_index, face_index=face_index)


def teaching_order3_tetrahedron() -> CellComplex:
    """Return a small example complex: one filled tetrahedron.

    Returns
    -------
    CellComplex
        Four nodes, six edges, four triangles, and one tetrahedron.
    """
    edge_index = torch.tensor(
        [[0, 1, 0, 0, 1, 2], [1, 2, 2, 3, 3, 3]],
        dtype=torch.long,
    )
    face_index = torch.tensor(
        [[0, 0, 0, 1], [1, 1, 2, 2], [2, 3, 3, 3]],
        dtype=torch.long,
    )
    tetra_index = torch.tensor([[0], [1], [2], [3]], dtype=torch.long)
    return CellComplex(
        num_nodes=4,
        edge_index=edge_index,
        face_index=face_index,
        tetra_index=tetra_index,
    )


def bind_cochain_operator(
    complex_: CellComplex,
    *,
    latent_dim: int,
    use_cross_degree: bool = False,
) -> CochainKoopmanOperator:
    """Create an operator that advances values on the nodes and edges of a complex.

    Triangles and tetrahedra stay on the complex but do not enter the operator.

    Parameters
    ----------
    complex_ : CellComplex
        The complex.
    latent_dim : int
        Number of coordinates per node and per edge.
    use_cross_degree : bool, optional
        Let nodes and edges influence each other through ``B_1``. Default is ``False``.

    Returns
    -------
    CochainKoopmanOperator
        The operator, with the edges of the complex set.

    Raises
    ------
    TypeError
        If ``complex_`` is not a :class:`~koopman_graph.nn.CellComplex`.
    ValueError
        If ``latent_dim`` or the edges are invalid.
    """
    if not isinstance(complex_, CellComplex):
        msg = f"complex_ must be a CellComplex, got {type(complex_).__name__}"
        raise TypeError(msg)
    from koopman_graph.operators.cochain import CochainKoopmanOperator

    return CochainKoopmanOperator(
        int(latent_dim),
        complex_.edge_index,
        num_nodes=int(complex_.num_nodes),
        use_cross_degree=use_cross_degree,
    )


def cell_complex_boundary_nilpotency(
    complex_: CellComplex,
    *,
    atol: float | None = None,
) -> BoundaryNilpotencyReport:
    """Check that the boundary of a boundary vanishes: :math:`B_1 B_2 = 0`.

    A large value means that triangles and edges are oriented inconsistently.

    Parameters
    ----------
    complex_ : CellComplex
        Complex with at least one triangle.
    atol : float or None, optional
        Largest entry that still counts as zero. Default is ``1e-6``.

    Returns
    -------
    BoundaryNilpotencyReport
        The product, its largest entry, and whether it counts as zero.

    Raises
    ------
    TypeError
        If ``complex_`` is not a :class:`~koopman_graph.nn.CellComplex`.
    ValueError
        If the complex has no triangles.
    """
    if not isinstance(complex_, CellComplex):
        msg = f"complex_ must be a CellComplex, got {type(complex_).__name__}"
        raise TypeError(msg)
    if int(complex_.num_faces) < 1:
        raise ValueError(
            "cell_complex_boundary_nilpotency requires at least one 2-cell"
        )
    from koopman_graph.operators.cochain import (
        DEFAULT_NILPOTENCY_ATOL,
        boundary_nilpotency,
    )

    tolerance = DEFAULT_NILPOTENCY_ATOL if atol is None else float(atol)
    return boundary_nilpotency(
        boundary_operator(complex_, 1),
        boundary_operator(complex_, 2),
        atol=tolerance,
    )


def order2_cochain_teaching(
    *,
    latent_dim: int = 2,
    use_cross_degree: bool = False,
) -> Order2CochainTeaching:
    """Return a small working example of an operator on nodes and edges.

    It consists of a filled triangle and a
    :class:`~koopman_graph.operators.CochainKoopmanOperator` for it.

    Parameters
    ----------
    latent_dim : int, optional
        Number of coordinates per node and per edge. Default is ``2``.
    use_cross_degree : bool, optional
        Let nodes and edges influence each other through ``B_1``. Default is ``False``.

    Returns
    -------
    Order2CochainTeaching
        The triangle, the operator, and the check of :math:`B_1 B_2 = 0`.

    Raises
    ------
    ValueError
        If ``latent_dim`` is invalid.
    """
    complex_ = teaching_order2_triangle()
    operator = bind_cochain_operator(
        complex_,
        latent_dim=latent_dim,
        use_cross_degree=use_cross_degree,
    )
    return Order2CochainTeaching(
        complex=complex_,
        operator=operator,
        nilpotency=cell_complex_boundary_nilpotency(complex_),
        max_cell_degree=MAX_CELL_COMPLEX_DEGREE,
    )
