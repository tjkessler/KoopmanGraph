"""Encoders for nodes with positions in space (``Data.pos``).

:class:`~koopman_graph.nn.InvariantGeometryEncoder` adds distances and angles to the
node features. :class:`~koopman_graph.nn.E3EquivariantEncoder` uses layers that rotate
with the coordinates and needs ``e3nn``.

References
----------
Thomas, N. et al. Tensor field networks: Rotation- and translation-equivariant neural
networks for 3D point clouds. arXiv:1802.08219 (2018) (``Thomas2018TFN``).

Geiger, M. & Smidt, T. e3nn: Euclidean Neural Networks. arXiv:2207.09453 (2022)
(``Geiger2022e3nn``).
"""

from __future__ import annotations

import importlib
import math
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv
from torch_geometric.utils import scatter

from koopman_graph.nn.gnn import (
    ActivationName,
    BaseGNNModule,
    build_gcn_convs,
    layer_channels,
    validate_positive_dims,
)

GEOM_CHANNELS = 4
_ANGLE_EPS = 1e-8
_EQUIVARIANCE_INSTALL_HINT = 'pip install "koopman-graph[equivariance]"'
_EDGE_LENGTH_EPS = 1e-6


def _import_e3nn_modules() -> tuple[Any, Any]:
    """Import ``e3nn``, or explain how to install it.

    Returns
    -------
    tuple
        The modules ``e3nn.o3`` and ``e3nn.nn``.

    Raises
    ------
    ImportError
        If ``e3nn`` is not installed.
    """
    try:
        o3 = importlib.import_module("e3nn.o3")
        enn = importlib.import_module("e3nn.nn")
    except ImportError as exc:
        msg = (
            "e3nn is required for E3EquivariantEncoder; "
            f"install with: {_EQUIVARIANCE_INSTALL_HINT}"
        )
        raise ImportError(msg) from exc
    return o3, enn


def invariant_geometry_features(
    pos: Tensor,
    edge_index: Tensor,
    *,
    num_nodes: int | None = None,
) -> Tensor:
    """Compute distances and angles between each node and its neighbors.

    There are ``GEOM_CHANNELS = 4`` features per node, which do not change when all
    positions are rotated, reflected, or shifted:

    0. mean distance to the neighbors;
    1. largest distance to a neighbor;
    2. mean cosine of the angles between pairs of neighbors (0 with fewer than two);
    3. ``log(1 + degree)``.

    A node without neighbors has four zeros. Edge directions are ignored.

    Parameters
    ----------
    pos : Tensor
        Positions with shape ``(num_nodes, D)``, where ``D`` is 2 or 3.
    edge_index : Tensor
        Edges with shape ``(2, num_edges)``. Repeated and reversed edges count once.
    num_nodes : int or None, optional
        Number of nodes. Defaults to the number of positions.

    Returns
    -------
    Tensor
        Features with shape ``(num_nodes, GEOM_CHANNELS)``.

    Raises
    ------
    ValueError
        If a shape is wrong or a value is not finite.
    """
    if pos.ndim != 2 or pos.size(1) not in (2, 3):
        msg = (
            f"pos must have shape (num_nodes, 2) or (num_nodes, 3), "
            f"got {tuple(pos.shape)}"
        )
        raise ValueError(msg)
    if not torch.isfinite(pos).all():
        msg = "pos must contain only finite values"
        raise ValueError(msg)
    if edge_index.ndim != 2 or edge_index.size(0) != 2:
        msg = (
            f"edge_index must have shape (2, num_edges), got {tuple(edge_index.shape)}"
        )
        raise ValueError(msg)

    resolved_nodes = int(pos.size(0) if num_nodes is None else num_nodes)
    if resolved_nodes != pos.size(0):
        msg = f"num_nodes={resolved_nodes} does not match pos.size(0)={pos.size(0)}"
        raise ValueError(msg)

    features = pos.new_zeros((resolved_nodes, GEOM_CHANNELS))
    if edge_index.numel() == 0:
        return features

    # Neighbors of each node, regardless of direction.
    neighbors: list[set[int]] = [set() for _ in range(resolved_nodes)]
    src = edge_index[0].tolist()
    dst = edge_index[1].tolist()
    for a, b in zip(src, dst, strict=True):
        a_i, b_i = int(a), int(b)
        if a_i == b_i:
            continue
        if not (0 <= a_i < resolved_nodes and 0 <= b_i < resolved_nodes):
            msg = (
                f"edge_index node ids must lie in [0, {resolved_nodes}), "
                f"got edge ({a_i}, {b_i})"
            )
            raise ValueError(msg)
        neighbors[a_i].add(b_i)
        neighbors[b_i].add(a_i)

    for node, neigh in enumerate(neighbors):
        degree = len(neigh)
        features[node, 3] = math.log1p(float(degree))
        if degree == 0:
            continue
        neigh_list = sorted(neigh)
        dists = torch.stack([(pos[node] - pos[j]).norm(p=2) for j in neigh_list])
        features[node, 0] = dists.mean()
        features[node, 1] = dists.max()
        if degree < 2:
            continue
        cosines: list[Tensor] = []
        for i_idx in range(degree):
            for j_idx in range(i_idx + 1, degree):
                v1 = pos[neigh_list[i_idx]] - pos[node]
                v2 = pos[neigh_list[j_idx]] - pos[node]
                denom = v1.norm(p=2) * v2.norm(p=2)
                cos = (v1 * v2).sum() / denom.clamp_min(_ANGLE_EPS)
                cosines.append(cos.clamp(-1.0, 1.0))
        features[node, 2] = torch.stack(cosines).mean()
    return features


class InvariantGeometryEncoder(BaseGNNModule):
    """Encoder that uses distances and angles between nodes.

    It adds the features of :func:`~koopman_graph.nn.invariant_geometry_features` to the
    node features and applies graph convolutions. The latent coordinates do not change
    when all positions are rotated or shifted. Snapshots must have ``pos``. Combine it
    with :class:`~koopman_graph.nn.GNNDecoder`.

    Attributes
    ----------
    in_channels : int
        Number of features per node, without the added ones.
    hidden_channels : int
        Width between layers.
    latent_dim : int
        Number of latent coordinates per node.
    geom_channels : int
        Number of added features (4).
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        latent_dim: int,
        *,
        num_layers: int = 2,
        activation: ActivationName = "relu",
        root_weight: bool = True,
    ) -> None:
        """Create the encoder.

        Parameters
        ----------
        in_channels : int
            Number of features per node, without the added ones.
        hidden_channels : int
            Width between layers.
        latent_dim : int
            Number of latent coordinates per node.
        num_layers : int, optional
            Number of layers. Default is ``2``.
        activation : {"relu", "sigmoid", "tanh"}, optional
            Activation between layers. Default is ``"relu"``.
        root_weight : bool, optional
            Whether each layer adds a learned linear map of the node's own features.
            Default is ``True``; ``False`` rebuilds models trained with release 0.16 or
            earlier.

        Raises
        ------
        ValueError
            If a size is not positive.
        """
        validate_positive_dims(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            latent_dim=latent_dim,
            num_layers=num_layers,
        )
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.latent_dim = latent_dim
        self.root_weight = root_weight
        self.geom_channels = GEOM_CHANNELS
        total_in = in_channels + GEOM_CHANNELS
        super().__init__(
            input_channels=total_in,
            input_dim_name="in_channels+geom",
            num_layers=num_layers,
            activation=activation,
            convs=build_gcn_convs(
                total_in,
                hidden_channels,
                latent_dim,
                num_layers,
            ),
            root_channels=(
                layer_channels(total_in, hidden_channels, latent_dim, num_layers)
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
        """Map a snapshot to latent coordinates.

        Parameters
        ----------
        x_or_data : Data
            Snapshot with ``x``, ``pos``, and ``edge_index``. Tensors are refused.
        edge_index : Tensor or None, optional
            Ignored. The edges of the snapshot are used.
        edge_weight : Tensor or None, optional
            Edge weights. Defaults to those of the snapshot.

        Returns
        -------
        Tensor
            Latent coordinates ``(num_nodes, latent_dim)``.

        Raises
        ------
        ValueError
            If the input is not a ``Data`` object or a field is missing.
        TypeError
            If a layer is not a ``GCNConv``.
        """
        del edge_index  # The snapshot supplies the edges.
        if not isinstance(x_or_data, Data):
            msg = (
                "InvariantGeometryEncoder requires a torch_geometric.data.Data "
                "input with x, pos, and edge_index (tensor-only forward is "
                "unsupported)"
            )
            raise ValueError(msg)
        data = x_or_data
        if data.x is None:
            msg = "data.x is required for InvariantGeometryEncoder"
            raise ValueError(msg)
        if data.edge_index is None:
            msg = "data.edge_index is required for InvariantGeometryEncoder"
            raise ValueError(msg)
        pos = getattr(data, "pos", None)
        if pos is None:
            msg = "data.pos is required for InvariantGeometryEncoder"
            raise ValueError(msg)
        if data.x.ndim != 2 or data.x.size(1) != self.in_channels:
            msg = (
                f"Expected data.x with shape (num_nodes, {self.in_channels}), "
                f"got {tuple(data.x.shape)}"
            )
            raise ValueError(msg)

        geom = invariant_geometry_features(
            pos,
            data.edge_index,
            num_nodes=int(data.x.size(0)),
        )
        x = torch.cat([data.x, geom], dim=-1)
        resolved_weight = edge_weight
        if resolved_weight is None:
            resolved_weight = getattr(data, "edge_weight", None)

        for layer_idx, conv in enumerate(self.convs):
            if not isinstance(conv, GCNConv):
                msg = (
                    f"expected GCNConv in InvariantGeometryEncoder stack, "
                    f"got {type(conv).__name__}"
                )
                raise TypeError(msg)
            mixed = conv(x, data.edge_index, edge_weight=resolved_weight)
            x = mixed + self.root_lins[layer_idx](x) if self.root_weight else mixed
            if layer_idx < len(self.convs) - 1:
                x = self.activation(x)
        return x


class _E3MessagePassingLayer(nn.Module):
    """Message-passing layer whose vector features rotate with the coordinates."""

    def __init__(
        self,
        *,
        o3: Any,
        fully_connected_net: Any,
        irreps_in: Any,
        irreps_out: Any,
        irreps_sh: Any,
        edge_mlp_hidden: int,
    ) -> None:
        """Create the layer.

        Parameters
        ----------
        o3 : module
            ``e3nn.o3``.
        fully_connected_net : type
            ``e3nn.nn.FullyConnectedNet``.
        irreps_in, irreps_out : Irreps
            Types of the input and output features.
        irreps_sh : Irreps
            Types of the spherical harmonics of the edge directions.
        edge_mlp_hidden : int
            Hidden width of the network that maps edge lengths to weights.
        """
        super().__init__()
        self.tp = o3.FullyConnectedTensorProduct(
            irreps_in,
            irreps_sh,
            irreps_out,
            shared_weights=False,
        )
        self.fc = fully_connected_net(
            [1, edge_mlp_hidden, self.tp.weight_numel],
            torch.nn.functional.silu,
        )
        self.sc = o3.Linear(irreps_in, irreps_out)
        self.irreps_sh = irreps_sh
        self._o3 = o3

    def forward(self, features: Tensor, pos: Tensor, edge_index: Tensor) -> Tensor:
        """Sum the messages of the neighbors and add a linear map of the node itself.

        Parameters
        ----------
        features : Tensor
            Node features of type ``irreps_in``.
        pos : Tensor
            Positions with shape ``(N, 3)``.
        edge_index : Tensor
            Edges with shape ``(2, E)``.

        Returns
        -------
        Tensor
            Node features of type ``irreps_out``.
        """
        skip = self.sc(features)
        if edge_index.numel() == 0:
            return skip
        src, dst = edge_index[0], edge_index[1]
        edge_vec = pos[src] - pos[dst]
        edge_sh = self._o3.spherical_harmonics(
            self.irreps_sh,
            edge_vec,
            normalize=True,
            normalization="component",
        )
        edge_len = edge_vec.norm(dim=1, keepdim=True).clamp_min(_EDGE_LENGTH_EPS)
        messages = self.tp(features[src], edge_sh, self.fc(edge_len))
        aggregated = scatter(
            messages,
            dst,
            dim=0,
            dim_size=features.size(0),
            reduce="mean",
        )
        return aggregated + skip


class E3EquivariantEncoder(nn.Module):
    """Encoder whose hidden features rotate with the coordinates (needs ``e3nn``).

    Install the ``equivariance`` extra. Hidden features are scalars and vectors,
    combined by tensor products as in tensor field networks (``Thomas2018TFN``). By
    default the last layer returns scalars, so the latent coordinates do not change when
    all positions are rotated or shifted, and any operator can be used. Snapshots must
    have 3-D ``pos``.

    Attributes
    ----------
    in_channels : int
        Number of features per node, treated as scalars.
    hidden_channels : int
        Number of scalars and of vectors in the hidden layers.
    latent_dim : int
        Number of scalar latent coordinates per node.
    num_layers : int
        Number of message-passing layers.
    lmax : int
        Highest degree of the spherical harmonics of the edge directions.
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        latent_dim: int,
        *,
        num_layers: int = 2,
        lmax: int = 1,
        edge_mlp_hidden: int = 16,
        project_invariants: bool = True,
        n_vectors: int = 0,
    ) -> None:
        """Create the encoder.

        Parameters
        ----------
        in_channels : int
            Number of features per node, treated as scalars.
        hidden_channels : int
            Number of scalars and of vectors in the hidden layers.
        latent_dim : int
            Number of scalar latent coordinates per node.
        num_layers : int, optional
            Number of message-passing layers. Default is ``2``.
        lmax : int, optional
            Highest degree of the spherical harmonics of the edge directions. Default is
            ``1``.
        edge_mlp_hidden : int, optional
            Hidden width of the network that maps edge lengths to weights. Default is
            ``16``.
        project_invariants : bool, optional
            ``True`` (default) returns ``latent_dim`` scalars. ``False`` appends
            ``n_vectors`` vectors, for an operator that rotates with the coordinates.
        n_vectors : int, optional
            Number of vectors to append if ``project_invariants`` is ``False``. Default
            is ``0``.

        Raises
        ------
        ValueError
            If a size is not positive, ``lmax < 0``, or ``n_vectors < 0``.
        ImportError
            If ``e3nn`` is not installed.
        """
        validate_positive_dims(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            latent_dim=latent_dim,
            num_layers=num_layers,
            edge_mlp_hidden=edge_mlp_hidden,
        )
        if lmax < 0:
            msg = f"lmax must be >= 0, got {lmax}"
            raise ValueError(msg)

        o3, enn = _import_e3nn_modules()
        fully_connected_net = enn.FullyConnectedNet

        super().__init__()
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.latent_dim = latent_dim
        self.num_layers = num_layers
        self.lmax = lmax
        self.edge_mlp_hidden = edge_mlp_hidden

        irreps_in = o3.Irreps(f"{in_channels}x0e")
        irreps_hidden = o3.Irreps(f"{hidden_channels}x0e+{hidden_channels}x1o")
        self.project_invariants = bool(project_invariants)
        self.n_vectors = int(n_vectors)
        if self.n_vectors < 0:
            raise ValueError(f"n_vectors must be >= 0, got {n_vectors}")
        if self.project_invariants:
            irreps_out = o3.Irreps(f"{latent_dim}x0e")
            self.output_dim = latent_dim
        else:
            irreps_out = o3.Irreps(f"{latent_dim}x0e+{self.n_vectors}x1o")
            self.output_dim = latent_dim + 3 * self.n_vectors
        irreps_sh = o3.Irreps.spherical_harmonics(lmax)

        layers: list[nn.Module] = []
        for layer_idx in range(num_layers):
            layer_in = irreps_in if layer_idx == 0 else irreps_hidden
            layers.append(
                _E3MessagePassingLayer(
                    o3=o3,
                    fully_connected_net=fully_connected_net,
                    irreps_in=layer_in,
                    irreps_out=irreps_hidden,
                    irreps_sh=irreps_sh,
                    edge_mlp_hidden=edge_mlp_hidden,
                )
            )
        self.layers = nn.ModuleList(layers)
        self.project = o3.Linear(irreps_hidden, irreps_out)

    def forward(
        self,
        x_or_data: Tensor | Data,
        edge_index: Tensor | None = None,
        edge_weight: Tensor | None = None,
    ) -> Tensor:
        """Map a snapshot to latent coordinates.

        Parameters
        ----------
        x_or_data : Data
            Snapshot with ``x``, ``pos`` of shape ``(N, 3)``, and ``edge_index``.
            Tensors are refused.
        edge_index : Tensor or None, optional
            Ignored. The edges of the snapshot are used.
        edge_weight : Tensor or None, optional
            Ignored.

        Returns
        -------
        Tensor
            Latent coordinates ``(num_nodes, latent_dim)``. With
            ``project_invariants=False`` there are ``3 * n_vectors`` more columns.

        Raises
        ------
        ValueError
            If the input is not a ``Data`` object, or a field is missing or has the
            wrong type.
        RuntimeError
            If the computed latent states do not have ``output_dim`` coordinates.
        """
        del edge_index, edge_weight  # The snapshot supplies edges and positions.
        if not isinstance(x_or_data, Data):
            msg = (
                "E3EquivariantEncoder requires a torch_geometric.data.Data "
                "input with x, pos, and edge_index (tensor-only forward is "
                "unsupported)"
            )
            raise ValueError(msg)
        data = x_or_data
        if data.x is None:
            msg = "data.x is required for E3EquivariantEncoder"
            raise ValueError(msg)
        if data.edge_index is None:
            msg = "data.edge_index is required for E3EquivariantEncoder"
            raise ValueError(msg)
        pos = getattr(data, "pos", None)
        if pos is None:
            msg = "data.pos is required for E3EquivariantEncoder"
            raise ValueError(msg)
        if pos.ndim != 2 or pos.size(1) != 3:
            msg = (
                f"E3EquivariantEncoder requires data.pos with shape "
                f"(num_nodes, 3), got {tuple(pos.shape)}"
            )
            raise ValueError(msg)
        if not torch.isfinite(pos).all():
            msg = "data.pos must contain only finite values"
            raise ValueError(msg)
        if data.x.ndim != 2 or data.x.size(1) != self.in_channels:
            msg = (
                f"Expected data.x with shape (num_nodes, {self.in_channels}), "
                f"got {tuple(data.x.shape)}"
            )
            raise ValueError(msg)
        if data.x.size(0) != pos.size(0):
            msg = (
                f"data.x and data.pos node counts differ: "
                f"{data.x.size(0)} vs {pos.size(0)}"
            )
            raise ValueError(msg)

        features = data.x
        for layer in self.layers:
            features = layer(features, pos, data.edge_index)
        latents = self.project(features)
        if latents.size(-1) != self.output_dim:
            msg = (
                f"internal latent width {latents.size(-1)} != "
                f"output_dim={self.output_dim}"
            )
            raise RuntimeError(msg)
        return latents
