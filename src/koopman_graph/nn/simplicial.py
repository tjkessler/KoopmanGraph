"""Encoder and decoder built on the graph Laplacian, for simplicial complexes.

Each layer applies the simplicial Laplacian of degree 0, ``L_0 = B_1 B_1^T`` (named
``L_1`` up to release 0.16), which measures how much a node differs from its neighbors.
Triangles in ``face_index`` are checked but do not change the result. For learned maps
along edges see :class:`~koopman_graph.nn.SheafGNNEncoder`, and for Laplacians on edges
and faces see :func:`~koopman_graph.nn.hodge_laplacian` of cell complexes.

An undirected edge may be listed in one or both directions.
"""

from __future__ import annotations

from collections.abc import Callable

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
    coerce_face_index,
    simplicial_one_laplacian_matvec,
)

DecoderFn = Callable[[Tensor, Tensor, Tensor | None], Tensor]


class SimplicialConv(nn.Module):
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
            Add the input to the output if both have the same width.
        normalized : bool, optional
            Divide by an upper bound on the largest eigenvalue of ``L_0``.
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
            Edges with shape ``(2, num_edges)``.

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


def build_simplicial_convs(
    in_channels: int,
    hidden_channels: int,
    out_channels: int,
    num_layers: int,
    *,
    residual: bool = False,
    normalized: bool = False,
) -> nn.ModuleList:
    """Create a stack of :class:`SimplicialConv` layers.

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
        Add each layer's input to its output when the widths match.
    normalized : bool, optional
        Divide each Laplacian by an upper bound on its largest eigenvalue.

    Returns
    -------
    nn.ModuleList
        The layers, in order.
    """
    if num_layers == 1:
        return nn.ModuleList(
            [
                SimplicialConv(
                    in_channels, out_channels, residual=residual, normalized=normalized
                )
            ]
        )
    layers: list[nn.Module] = [
        SimplicialConv(
            in_channels, hidden_channels, residual=residual, normalized=normalized
        )
    ]
    for _ in range(num_layers - 2):
        layers.append(
            SimplicialConv(
                hidden_channels,
                hidden_channels,
                residual=residual,
                normalized=normalized,
            )
        )
    layers.append(
        SimplicialConv(
            hidden_channels, out_channels, residual=False, normalized=normalized
        )
    )
    return nn.ModuleList(layers)


def _resolve_simplicial_forward_inputs(
    x_or_data: Tensor | Data,
    edge_index: Tensor | None,
    edge_weight: Tensor | None,
) -> tuple[Tensor, Tensor, Tensor | None]:
    """Return node features, edges, and triangles.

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
    tuple
        Node features, edges, and ``face_index`` or ``None``.

    Raises
    ------
    ValueError
        If the node features or the edges are missing.
    """
    del edge_weight  # The Laplacian has no weights.
    if isinstance(x_or_data, Data):
        if x_or_data.x is None:
            msg = "data.x is required for SimplicialEncoder / SimplicialDecoder"
            raise ValueError(msg)
        if x_or_data.edge_index is None:
            msg = (
                "data.edge_index is required for SimplicialEncoder / SimplicialDecoder"
            )
            raise ValueError(msg)
        face_index = getattr(x_or_data, "face_index", None)
        if face_index is not None:
            face_index = coerce_face_index(
                face_index,
                num_nodes=int(x_or_data.x.size(0)),
            )
        return x_or_data.x, x_or_data.edge_index, face_index
    if edge_index is None:
        msg = (
            "edge_index is required when x_or_data is a tensor for "
            "SimplicialEncoder / SimplicialDecoder"
        )
        raise ValueError(msg)
    return x_or_data, edge_index, None


def _simplicial_message_passing(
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
        if not isinstance(conv, SimplicialConv):
            msg = (
                f"expected SimplicialConv in simplicial stack, "
                f"got {type(conv).__name__}"
            )
            raise TypeError(msg)
        x = module.add_root_term(layer_idx, x, conv(x, edge_index))
        if layer_idx < len(module.convs) - 1:
            x = module.activation(x)
    return x


class SimplicialEncoder(BaseGNNModule):
    """Encoder with graph Laplacian layers.

    Each layer uses the differences between a node and its neighbors, where
    :class:`~koopman_graph.nn.GNNEncoder` uses averages, and adds a linear map of the
    node's own features. Edge weights are ignored.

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
            convs=build_simplicial_convs(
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
            Snapshot, or node features ``(num_nodes, in_channels)``.
        edge_index : Tensor or None, optional
            Edges ``(2, num_edges)``. Required for tensor input, ignored for ``Data``.
        edge_weight : Tensor or None, optional
            Ignored.

        Returns
        -------
        Tensor
            Latent coordinates ``(num_nodes, latent_dim)``.
        """
        x, resolved_edges, _face = _resolve_simplicial_forward_inputs(
            x_or_data,
            edge_index,
            edge_weight,
        )
        return _simplicial_message_passing(self, x, resolved_edges)


class SimplicialDecoder(BaseGNNModule):
    """Decoder with graph Laplacian layers.

    Counterpart of :class:`~koopman_graph.nn.SimplicialEncoder`.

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
            convs=build_simplicial_convs(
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
            them in ``x``.
        edge_index : Tensor or None, optional
            Edges ``(2, num_edges)``. Required for tensor input, ignored for ``Data``.
        edge_weight : Tensor or None, optional
            Ignored.

        Returns
        -------
        Tensor
            Node features ``(num_nodes, out_channels)``.
        """
        x, resolved_edges, _face = _resolve_simplicial_forward_inputs(
            x_or_data,
            edge_index,
            edge_weight,
        )
        return _simplicial_message_passing(self, x, resolved_edges)


def bind_simplicial_decoder(
    decoder: SimplicialDecoder,
    edge_index: Tensor,
    face_index: Tensor | None = None,
) -> DecoderFn:
    """Return a decoder function with fixed edges.

    Parameters
    ----------
    decoder : SimplicialDecoder
        The decoder.
    edge_index : Tensor
        Edges ``(2, num_edges)``.
    face_index : Tensor or None, optional
        Not used by the decoder.

    Returns
    -------
    callable
        ``decode(z, edge_index, edge_weight) -> Tensor``, for forecasts.
    """
    del face_index  # Accepted so that callers can pass the whole complex.

    return lambda z, _edge_index, _edge_weight: decoder(z, edge_index, None)
