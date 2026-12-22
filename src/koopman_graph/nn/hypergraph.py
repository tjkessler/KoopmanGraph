"""Encoder and decoder for hypergraphs, where one edge can join many nodes."""

from __future__ import annotations

from collections.abc import Callable

from torch import Tensor
from torch_geometric.data import Data
from torch_geometric.nn import HypergraphConv

from koopman_graph.graph_utils import (
    snapshot_hyperedge_index,
    snapshot_hyperedge_weight,
)
from koopman_graph.nn.gnn import (
    ActivationName,
    BaseGNNModule,
    build_hypergraph_convs,
    layer_channels,
    validate_positive_dims,
)

DecoderFn = Callable[[Tensor, Tensor, Tensor | None], Tensor]


def _resolve_hypergraph_forward_inputs(
    x_or_data: Tensor | Data,
    edge_index: Tensor | None,
    edge_weight: Tensor | None,
) -> tuple[Tensor, Tensor, Tensor | None]:
    """Return node features, hyperedges, and hyperedge weights.

    A ``Data`` snapshot supplies all three, and the other arguments are ignored. With a
    tensor, ``edge_index`` and ``edge_weight`` hold the hyperedges and their weights.

    Parameters
    ----------
    x_or_data : Tensor or Data
        Snapshot with ``hyperedge_index``, or node features.
    edge_index : Tensor or None
        Hyperedges, for tensor input.
    edge_weight : Tensor or None
        Hyperedge weights, for tensor input.

    Returns
    -------
    tuple
        Node features, hyperedges, and weights or ``None``.

    Raises
    ------
    ValueError
        If the hyperedges are missing.
    """
    if isinstance(x_or_data, Data):
        hyperedge_index = snapshot_hyperedge_index(x_or_data)
        if hyperedge_index is None:
            msg = (
                "hyperedge_index is required on Data input for "
                "HypergraphEncoder / HypergraphDecoder"
            )
            raise ValueError(msg)
        return (
            x_or_data.x,
            hyperedge_index,
            snapshot_hyperedge_weight(x_or_data),
        )
    if edge_index is None:
        msg = (
            "hyperedge_index is required when x_or_data is a tensor for "
            "HypergraphEncoder / HypergraphDecoder"
        )
        raise ValueError(msg)
    return x_or_data, edge_index, edge_weight


def _hypergraph_message_passing(
    module: BaseGNNModule,
    x: Tensor,
    hyperedge_index: Tensor,
    hyperedge_weight: Tensor | None,
) -> Tensor:
    """Apply the hypergraph layers of an encoder or decoder.

    Parameters
    ----------
    module : BaseGNNModule
        Encoder or decoder that owns the layers.
    x : Tensor
        Node features with shape ``(num_nodes, channels)``.
    hyperedge_index : Tensor
        Pairs ``(node, hyperedge)`` with shape ``(2, nnz)``.
    hyperedge_weight : Tensor or None
        Hyperedge weights with shape ``(num_hyperedges,)``.

    Returns
    -------
    Tensor
        Node features after the last layer.

    Raises
    ------
    ValueError
        If ``x`` has the wrong shape.
    TypeError
        If a layer is not a ``HypergraphConv``.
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
        if not isinstance(conv, HypergraphConv):
            msg = (
                f"expected HypergraphConv in hypergraph stack, "
                f"got {type(conv).__name__}"
            )
            raise TypeError(msg)
        mixed = conv(x, hyperedge_index, hyperedge_weight=hyperedge_weight)
        x = module.add_root_term(layer_idx, x, mixed)
        if layer_idx < len(module.convs) - 1:
            x = module.activation(x)
    return x


class HypergraphEncoder(BaseGNNModule):
    """Encoder for hypergraphs.

    Each layer averages over the members of a hyperedge and then over the hyperedges of
    a node (:class:`~torch_geometric.nn.HypergraphConv`), and adds a linear map of the
    node's own features. Snapshots must have ``hyperedge_index``; pairwise
    ``edge_index`` is ignored. Hyperedges are treated as undirected here, also when the
    operator uses directed ones.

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
        root_weight : bool, optional
            Whether each layer adds a learned linear map of the node's own features.
            Default is ``True``. Without it, the layers only average and cannot pass on
            every node signal; ``False`` rebuilds models trained with release 0.16 or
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
        self.root_weight = root_weight
        self.hidden_channels = hidden_channels
        self.latent_dim = latent_dim

        super().__init__(
            input_channels=in_channels,
            input_dim_name="in_channels",
            num_layers=num_layers,
            activation=activation,
            convs=build_hypergraph_convs(
                in_channels,
                hidden_channels,
                latent_dim,
                num_layers,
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
            Snapshot with ``hyperedge_index``, or node features.
        edge_index : Tensor or None, optional
            Hyperedges as pairs ``(node, hyperedge)`` with shape ``(2, nnz)``, for
            tensor input. Ignored for ``Data``.
        edge_weight : Tensor or None, optional
            Hyperedge weights ``(num_hyperedges,)``, for tensor input. Ignored for
            ``Data``.

        Returns
        -------
        Tensor
            Latent coordinates with shape ``(num_nodes, latent_dim)``.
        """
        x, hyperedge_index, hyperedge_weight = _resolve_hypergraph_forward_inputs(
            x_or_data,
            edge_index,
            edge_weight,
        )
        return _hypergraph_message_passing(
            self,
            x,
            hyperedge_index,
            hyperedge_weight,
        )


class HypergraphDecoder(BaseGNNModule):
    """Decoder for hypergraphs.

    Counterpart of :class:`~koopman_graph.nn.HypergraphEncoder`, with the same layers.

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
        root_weight : bool, optional
            Whether each layer adds a learned linear map of the node's own features.
            Default is ``True``. Without it, the layers only average and cannot pass on
            every node signal; ``False`` rebuilds models trained with release 0.16 or
            earlier.

        Raises
        ------
        ValueError
            If a size is not positive.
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

        super().__init__(
            input_channels=latent_dim,
            input_dim_name="latent_dim",
            num_layers=num_layers,
            activation=activation,
            convs=build_hypergraph_convs(
                latent_dim,
                hidden_channels,
                out_channels,
                num_layers,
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
            Latent coordinates, or a snapshot that holds them in ``x`` and has
            ``hyperedge_index``.
        edge_index : Tensor or None, optional
            Hyperedges with shape ``(2, nnz)``, for tensor input. Ignored for ``Data``.
        edge_weight : Tensor or None, optional
            Hyperedge weights, for tensor input. Ignored for ``Data``.

        Returns
        -------
        Tensor
            Node features with shape ``(num_nodes, out_channels)``.
        """
        x, hyperedge_index, hyperedge_weight = _resolve_hypergraph_forward_inputs(
            x_or_data,
            edge_index,
            edge_weight,
        )
        return _hypergraph_message_passing(
            self,
            x,
            hyperedge_index,
            hyperedge_weight,
        )


def bind_hypergraph_decoder(
    decoder: HypergraphDecoder,
    hyperedge_index: Tensor,
    hyperedge_weight: Tensor | None = None,
) -> DecoderFn:
    """Return a decoder function with fixed hyperedges.

    Forecast helpers call decoders with pairwise edges. The returned function ignores
    those and uses the given hyperedges.

    Parameters
    ----------
    decoder : HypergraphDecoder
        The decoder.
    hyperedge_index : Tensor
        Hyperedges with shape ``(2, nnz)``.
    hyperedge_weight : Tensor or None, optional
        Hyperedge weights with shape ``(num_hyperedges,)``.

    Returns
    -------
    callable
        ``decode(z, edge_index, edge_weight) -> Tensor``.
    """

    return lambda z, _edge_index, _edge_weight: decoder(
        z,
        hyperedge_index,
        hyperedge_weight,
    )
