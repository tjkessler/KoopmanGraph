"""Encoder and decoder that learn how to compare the features of two neighbors.

Instead of the difference ``x_i - x_j`` along an edge, a sheaf Laplacian uses ``S x_i -
T x_j`` with learned maps ``S`` and ``T``. An undirected edge may be listed in one or
both directions.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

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
    diagonal_sheaf_laplacian_matvec,
    general_sheaf_laplacian_matvec,
)

DecoderFn = Callable[[Tensor, Tensor, Tensor | None], Tensor]
RestrictionMaps = Literal["diagonal", "general"]

# Full maps cost 2 C² parameters per layer, so C is limited.
MAX_GENERAL_SHEAF_CHANNELS = 32


def _validate_restriction_maps(restriction_maps: str) -> RestrictionMaps:
    """Check the name of a map type.

    Parameters
    ----------
    restriction_maps : str
        Requested map type.

    Returns
    -------
    RestrictionMaps
        ``\"diagonal\"`` or ``\"general\"``.

    Raises
    ------
    ValueError
        If the name is unknown.
    """
    if restriction_maps not in ("diagonal", "general"):
        msg = (
            f"restriction_maps must be 'diagonal' or 'general', "
            f"got {restriction_maps!r}"
        )
        raise ValueError(msg)
    return restriction_maps  # type: ignore[return-value]


def _check_general_channel_ceiling(channels: int) -> None:
    """Raise an error if full maps are requested for too many features.

    Parameters
    ----------
    channels : int
        Number of features per node. The limit is :data:`MAX_GENERAL_SHEAF_CHANNELS`.

    Raises
    ------
    ValueError
        If ``channels`` is above ``MAX_GENERAL_SHEAF_CHANNELS``.
    """
    if channels > MAX_GENERAL_SHEAF_CHANNELS:
        msg = (
            f"restriction_maps='general' requires channels ≤ "
            f"{MAX_GENERAL_SHEAF_CHANNELS} (got {channels}); "
            f"parameter cost is 2·C² per SheafConv layer — use "
            f"restriction_maps='diagonal' or reduce width"
        )
        raise ValueError(msg)


class SheafConv(nn.Module):
    """Graph layer ``Linear(L_F x)`` with a sheaf Laplacian ``L_F``.

    Parameters
    ----------
    in_channels : int
        Number of input features per node.
    out_channels : int
        Number of output features per node.
    residual : bool, optional
        Add the input to the output if both have the same width. Default is ``False``.
    normalized : bool, optional
        Divide by an upper bound on the largest eigenvalue of the graph Laplacian, so
        that stacked layers do not amplify the signal. Default is ``False``.
    restriction_maps : {"diagonal", "general"}, optional
        ``\"diagonal\"`` (default) learns one factor per feature at each end of an edge.
        ``\"general\"`` learns full matrices, for at most 32 features
        (:data:`MAX_GENERAL_SHEAF_CHANNELS`).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        residual: bool = False,
        normalized: bool = False,
        restriction_maps: RestrictionMaps = "diagonal",
    ) -> None:
        """Create the layer.

        Parameters
        ----------
        in_channels : int
            Number of input features per node.
        out_channels : int
            Number of output features per node.
        residual : bool, optional
            Add the input to the output if both have the same width.
        normalized : bool, optional
            Divide by an upper bound on the largest eigenvalue of the graph Laplacian.
        restriction_maps : {"diagonal", "general"}, optional
            Type of the learned maps.
        """
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.residual = bool(residual) and in_channels == out_channels
        self.normalized = normalized
        self.restriction_maps = _validate_restriction_maps(restriction_maps)
        if self.restriction_maps == "general":
            _check_general_channel_ceiling(in_channels)
            # Starts as the ordinary graph Laplacian.
            self.source_map = nn.Parameter(torch.eye(in_channels))
            self.target_map = nn.Parameter(torch.eye(in_channels))
            self.source_diag = None
            self.target_diag = None
        else:
            self.source_diag = nn.Parameter(torch.ones(in_channels))
            self.target_diag = nn.Parameter(torch.ones(in_channels))
            self.source_map = None
            self.target_map = None
        self.lin = nn.Linear(in_channels, out_channels)

    def reset_parameters(self) -> None:
        """Return to the ordinary graph Laplacian and draw new weights."""
        for matrix in (self.source_map, self.target_map):
            if matrix is not None:
                nn.init.eye_(matrix)
        for diagonal in (self.source_diag, self.target_diag):
            if diagonal is not None:
                nn.init.ones_(diagonal)
        self.lin.reset_parameters()

    def forward(self, x: Tensor, edge_index: Tensor) -> Tensor:
        """Apply the sheaf Laplacian and the linear map.

        Parameters
        ----------
        x : Tensor
            Node features ``(num_nodes, in_channels)``.
        edge_index : Tensor
            Edges ``(2, num_edges)``.

        Returns
        -------
        Tensor
            Node features ``(num_nodes, out_channels)``.
        """
        if self.restriction_maps == "general":
            assert self.source_map is not None and self.target_map is not None
            mixed = general_sheaf_laplacian_matvec(
                edge_index,
                x,
                self.source_map,
                self.target_map,
                num_nodes=int(x.size(0)),
            )
        else:
            assert self.source_diag is not None and self.target_diag is not None
            mixed = diagonal_sheaf_laplacian_matvec(
                edge_index,
                x,
                self.source_diag,
                self.target_diag,
                num_nodes=int(x.size(0)),
            )
        if self.normalized:
            mixed = mixed / laplacian_scale(edge_index)
        out = self.lin(mixed)
        if self.residual:
            out = out + x
        return out


def build_sheaf_convs(
    in_channels: int,
    hidden_channels: int,
    out_channels: int,
    num_layers: int,
    *,
    residual: bool = False,
    normalized: bool = False,
    restriction_maps: RestrictionMaps = "diagonal",
) -> nn.ModuleList:
    """Create a stack of :class:`SheafConv` layers.

    Parameters
    ----------
    in_channels : int
        Number of input features per node.
    hidden_channels : int
        Width between layers.
    out_channels : int
        Number of output features per node.
    num_layers : int
        Number of layers.
    residual : bool, optional
        Add the input of a layer to its output where the widths match.
    normalized : bool, optional
        Divide each Laplacian by an upper bound on its largest eigenvalue. Default is
        ``False``.
    restriction_maps : {"diagonal", "general"}, optional
        Type of the learned maps.

    Returns
    -------
    nn.ModuleList
        The layers, in order.
    """
    kind = _validate_restriction_maps(restriction_maps)
    if num_layers == 1:
        return nn.ModuleList(
            [
                SheafConv(
                    in_channels,
                    out_channels,
                    residual=residual,
                    normalized=normalized,
                    restriction_maps=kind,
                )
            ]
        )
    layers: list[nn.Module] = [
        SheafConv(
            in_channels,
            hidden_channels,
            residual=residual,
            normalized=normalized,
            restriction_maps=kind,
        )
    ]
    for _ in range(num_layers - 2):
        layers.append(
            SheafConv(
                hidden_channels,
                hidden_channels,
                residual=residual,
                normalized=normalized,
                restriction_maps=kind,
            )
        )
    layers.append(
        SheafConv(
            hidden_channels,
            out_channels,
            residual=False,
            normalized=normalized,
            restriction_maps=kind,
        )
    )
    return nn.ModuleList(layers)


def _resolve_sheaf_forward_inputs(
    x_or_data: Tensor | Data,
    edge_index: Tensor | None,
    edge_weight: Tensor | None,
) -> tuple[Tensor, Tensor]:
    """Return node features and edges.

    Parameters
    ----------
    x_or_data : Tensor or Data
        Snapshot or node features.
    edge_index : Tensor or None
        Edges, for tensor input.
    edge_weight : Tensor or None
        Ignored.

    Returns
    -------
    tuple of Tensor
        Node features and edges.

    Raises
    ------
    ValueError
        If the node features or the edges are missing.
    """
    del edge_weight  # The learned maps take the place of weights.
    if isinstance(x_or_data, Data):
        if x_or_data.x is None:
            msg = "data.x is required for SheafGNNEncoder / SheafGNNDecoder"
            raise ValueError(msg)
        if x_or_data.edge_index is None:
            msg = "data.edge_index is required for SheafGNNEncoder / SheafGNNDecoder"
            raise ValueError(msg)
        return x_or_data.x, x_or_data.edge_index
    if edge_index is None:
        msg = (
            "edge_index is required when x_or_data is a tensor for "
            "SheafGNNEncoder / SheafGNNDecoder"
        )
        raise ValueError(msg)
    return x_or_data, edge_index


def _sheaf_message_passing(
    module: BaseGNNModule,
    x: Tensor,
    edge_index: Tensor,
) -> Tensor:
    """Apply the sheaf layers of an encoder or decoder.

    Parameters
    ----------
    module : BaseGNNModule
        Encoder or decoder that owns the layers.
    x : Tensor
        Node features ``(num_nodes, channels)``.
    edge_index : Tensor
        Edges ``(2, num_edges)``.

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
        if not isinstance(conv, SheafConv):
            msg = f"expected SheafConv in sheaf stack, got {type(conv).__name__}"
            raise TypeError(msg)
        x = module.add_root_term(layer_idx, x, conv(x, edge_index))
        if layer_idx < len(module.convs) - 1:
            x = module.activation(x)
    return x


class SheafGNNEncoder(BaseGNNModule):
    """Encoder with sheaf Laplacian layers.

    Along each edge a layer compares ``S x_i`` with ``T x_j``, where ``S`` and ``T`` are
    learned and shared by all edges. Use it when features of neighbors are not directly
    comparable, for example when one side has to be rescaled. Edge weights are ignored.

    Attributes
    ----------
    in_channels : int
        Number of features per node.
    hidden_channels : int
        Width between layers.
    latent_dim : int
        Number of latent coordinates per node.
    restriction_maps : {"diagonal", "general"}
        Type of the learned maps.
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
        restriction_maps: RestrictionMaps = "diagonal",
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
        activation : str, optional
            Activation between layers. Default is ``\"relu\"``.
        residual : bool, optional
            Add the input of a layer to its output where the widths match, except on the
            last of several layers. Default is ``False``.
        restriction_maps : {"diagonal", "general"}, optional
            ``\"diagonal\"`` (default) learns one factor per feature at each end of an
            edge. ``\"general\"`` learns full matrices and allows at most 32 features in
            every layer.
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
        kind = _validate_restriction_maps(restriction_maps)
        self.in_channels = in_channels
        self.root_weight = root_weight
        self.hidden_channels = hidden_channels
        self.latent_dim = latent_dim
        self.residual = bool(residual)
        self.restriction_maps = kind
        super().__init__(
            input_channels=in_channels,
            input_dim_name="in_channels",
            num_layers=num_layers,
            activation=activation,
            convs=build_sheaf_convs(
                in_channels,
                hidden_channels,
                latent_dim,
                num_layers,
                residual=residual,
                normalized=root_weight,
                restriction_maps=kind,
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
            Snapshot, or node features ``(num_nodes, in_channels)``.
        edge_index : Tensor or None, optional
            Edges ``(2, num_edges)``. Required for tensor input.
        edge_weight : Tensor or None, optional
            Ignored.

        Returns
        -------
        Tensor
            Latent coordinates ``(num_nodes, latent_dim)``.
        """
        x, resolved_edges = _resolve_sheaf_forward_inputs(
            x_or_data,
            edge_index,
            edge_weight,
        )
        return _sheaf_message_passing(self, x, resolved_edges)


class SheafGNNDecoder(BaseGNNModule):
    """Decoder with sheaf Laplacian layers.

    Counterpart of :class:`~koopman_graph.nn.SheafGNNEncoder`.

    Attributes
    ----------
    latent_dim : int
        Number of latent coordinates per node.
    hidden_channels : int
        Width between layers.
    out_channels : int
        Number of features per node.
    restriction_maps : {"diagonal", "general"}
        Type of the learned maps.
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
        restriction_maps: RestrictionMaps = "diagonal",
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
        activation : str, optional
            Activation between layers. Default is ``\"relu\"``.
        residual : bool, optional
            Add the input of a layer to its output where the widths match, except on the
            last of several layers. Default is ``False``.
        restriction_maps : {"diagonal", "general"}, optional
            ``\"diagonal\"`` (default) learns one factor per feature at each end of an
            edge. ``\"general\"`` learns full matrices and allows at most 32 features in
            every layer.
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
        kind = _validate_restriction_maps(restriction_maps)
        self.latent_dim = latent_dim
        self.root_weight = root_weight
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels
        self.residual = bool(residual)
        self.restriction_maps = kind
        super().__init__(
            input_channels=latent_dim,
            input_dim_name="latent_dim",
            num_layers=num_layers,
            activation=activation,
            convs=build_sheaf_convs(
                latent_dim,
                hidden_channels,
                out_channels,
                num_layers,
                residual=residual,
                normalized=root_weight,
                restriction_maps=kind,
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
            them in ``x``.
        edge_index : Tensor or None, optional
            Edges ``(2, num_edges)``. Required for tensor input.
        edge_weight : Tensor or None, optional
            Ignored.

        Returns
        -------
        Tensor
            Node features ``(num_nodes, out_channels)``.
        """
        x, resolved_edges = _resolve_sheaf_forward_inputs(
            x_or_data,
            edge_index,
            edge_weight,
        )
        return _sheaf_message_passing(self, x, resolved_edges)


def bind_sheaf_decoder(
    decoder: SheafGNNDecoder,
    edge_index: Tensor,
) -> DecoderFn:
    """Return a decoder function with fixed edges.

    Parameters
    ----------
    decoder : SheafGNNDecoder
        The decoder.
    edge_index : Tensor
        Edges ``(2, num_edges)``.

    Returns
    -------
    callable
        ``decode(z, edge_index, edge_weight) -> Tensor``, for forecasts.
    """
    return lambda z, _edge_index, _edge_weight: decoder(z, edge_index, None)
