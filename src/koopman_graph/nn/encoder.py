"""Encoders: graph neural networks from node features to latent coordinates."""

from __future__ import annotations

from koopman_graph.nn.gnn import (
    ActivationName,
    BaseGNNModule,
    build_diff_convs,
    build_gat_convs,
    build_gcn_convs,
    build_sage_convs,
    build_transformer_convs,
    clear_diff_conv_support_caches,
    layer_channels,
    validate_diffusion_steps,
    validate_gat_attention,
    validate_optional_edge_dim,
    validate_positive_dims,
)


class GNNEncoder(BaseGNNModule):
    """Encoder with graph convolutions (GCN), the usual first choice.

    Each layer averages over a node and its neighbors, weighted by edge weights if
    given, and adds a linear map of the node's own features. The activation is applied
    between layers, not after the last one.

    Attributes
    ----------
    in_channels : int
        Number of features per node.
    hidden_channels : int
        Width between layers.
    latent_dim : int
        Number of latent coordinates per node.
    root_weight : bool
        Whether each layer adds a linear map of the node's own features.

    Examples
    --------
    >>> import torch
    >>> from koopman_graph import GNNEncoder
    >>> edge_index = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])
    >>> encoder = GNNEncoder(in_channels=3, hidden_channels=16, latent_dim=8)
    >>> encoder(torch.randn(3, 3), edge_index).shape
    torch.Size([3, 8])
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
            Number of layers. Each one reaches one edge further. Default is ``2``.
        activation : {"relu", "sigmoid", "tanh"}, optional
            Activation between layers. Default is ``"relu"``.
        root_weight : bool, optional
            Whether each layer adds a learned linear map of the node's own features.
            Default is ``True``. Without it, the layers only average over neighbors and
            cannot pass on every node signal; ``False`` rebuilds models trained with
            release 0.16 or earlier.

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
            convs=build_gcn_convs(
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


class GATEncoder(BaseGNNModule):
    """Encoder with graph attention (GAT), which learns a weight for each neighbor.

    Use it when neighbors differ in importance and the edge weights do not say how. Edge
    weights are accepted but ignored. The activation is applied between layers, not
    after the last one.

    Attributes
    ----------
    in_channels : int
        Number of features per node.
    hidden_channels : int
        Width between layers.
    latent_dim : int
        Number of latent coordinates per node.
    heads : int
        Number of attention heads per layer.
    dropout : float
        Probability of dropping an attention weight.

    Examples
    --------
    >>> import torch
    >>> from koopman_graph import GATEncoder
    >>> edge_index = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])
    >>> encoder = GATEncoder(
    ...     in_channels=3, hidden_channels=16, latent_dim=8, heads=2
    ... )
    >>> encoder(torch.randn(3, 3), edge_index).shape
    torch.Size([3, 8])
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        latent_dim: int,
        *,
        num_layers: int = 2,
        activation: ActivationName = "relu",
        heads: int = 1,
        dropout: float = 0.0,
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
        heads : int, optional
            Number of attention heads per layer. Default is ``1``.
        dropout : float, optional
            Probability of dropping an attention weight. Default is ``0.0``.
        root_weight : bool, optional
            Whether each layer adds a learned linear map of the node's own features.
            Default is ``True``. Without it, the layers only average over neighbors and
            cannot pass on every node signal; ``False`` rebuilds models trained with
            release 0.16 or earlier.

        Raises
        ------
        ValueError
            If a size is not positive, ``heads < 1``, or ``dropout`` is outside ``[0,
            1]``.
        """
        validate_positive_dims(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            latent_dim=latent_dim,
            num_layers=num_layers,
        )
        validate_gat_attention(heads=heads, dropout=dropout)

        self.in_channels = in_channels
        self.root_weight = root_weight
        self.hidden_channels = hidden_channels
        self.latent_dim = latent_dim
        self.heads = heads
        self.dropout = dropout

        super().__init__(
            input_channels=in_channels,
            input_dim_name="in_channels",
            num_layers=num_layers,
            activation=activation,
            convs=build_gat_convs(
                in_channels,
                hidden_channels,
                latent_dim,
                num_layers,
                heads=heads,
                dropout=dropout,
            ),
            root_channels=(
                layer_channels(in_channels, hidden_channels, latent_dim, num_layers)
                if root_weight
                else None
            ),
        )


class SAGEEncoder(BaseGNNModule):
    """Encoder with GraphSAGE layers.

    Each layer combines a node's own features with the mean over its neighbors (Hamilton
    et al., NeurIPS 2017). Edge weights are accepted but ignored.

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

        super().__init__(
            input_channels=in_channels,
            input_dim_name="in_channels",
            num_layers=num_layers,
            activation=activation,
            convs=build_sage_convs(
                in_channels,
                hidden_channels,
                latent_dim,
                num_layers,
            ),
        )


class DiffConvEncoder(BaseGNNModule):
    """Encoder with diffusion convolutions, for directed graphs.

    Each layer mixes a node's own features with averages over the nodes that are one to
    ``diffusion_steps`` edges away, separately for the two edge directions (DCRNN; Li et
    al., ICLR 2018). Use it for roads, rivers, or flows. It builds dense ``N × N``
    matrices, so memory grows with the square of the number of nodes.

    Attributes
    ----------
    in_channels : int
        Number of features per node.
    hidden_channels : int
        Width between layers.
    latent_dim : int
        Number of latent coordinates per node.
    diffusion_steps : int
        Number of hops in each direction per layer.
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        latent_dim: int,
        *,
        num_layers: int = 2,
        activation: ActivationName = "relu",
        diffusion_steps: int = 2,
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
        diffusion_steps : int, optional
            Number of hops in each direction per layer. Default is ``2``.

        Raises
        ------
        ValueError
            If a size is not positive or ``diffusion_steps < 1``.
        """
        validate_positive_dims(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            latent_dim=latent_dim,
            num_layers=num_layers,
        )
        validate_diffusion_steps(diffusion_steps)

        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.latent_dim = latent_dim
        self.diffusion_steps = diffusion_steps

        super().__init__(
            input_channels=in_channels,
            input_dim_name="in_channels",
            num_layers=num_layers,
            activation=activation,
            convs=build_diff_convs(
                in_channels,
                hidden_channels,
                latent_dim,
                num_layers,
                diffusion_steps=diffusion_steps,
            ),
        )

    def clear_support_cache(self) -> None:
        """Free the stored diffusion matrices of every layer.

        Only needed to release memory. A changed graph is noticed on every call.
        """
        clear_diff_conv_support_caches(self.convs)

    def receptive_field_hops(self) -> int:
        """Return how many edges away a node can influence the output.

        This is ``num_layers * diffusion_steps``.

        Returns
        -------
        int
            Number of hops.
        """
        return int(self.num_layers) * int(self.diffusion_steps)


class GraphTransformerEncoder(BaseGNNModule):
    """Encoder with transformer attention between neighbors.

    Attention runs along the edges, not between all pairs of nodes, and can use edge
    features. It costs more than graph convolutions, so try
    :class:`~koopman_graph.nn.GNNEncoder` first. The layers are
    :class:`~torch_geometric.nn.TransformerConv` (Shi et al., IJCAI 2021).

    With ``edge_dim`` set, every call needs edge weights of shape ``(num_edges,)`` (for
    ``edge_dim=1``) or ``(num_edges, edge_dim)``. Without it, edge weights are ignored.

    Attributes
    ----------
    in_channels : int
        Number of features per node.
    hidden_channels : int
        Width between layers.
    latent_dim : int
        Number of latent coordinates per node.
    heads : int
        Number of attention heads per layer.
    dropout : float
        Probability of dropping an attention weight.
    edge_dim : int or None
        Number of features per edge, or ``None``.
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        latent_dim: int,
        *,
        num_layers: int = 2,
        activation: ActivationName = "relu",
        heads: int = 1,
        dropout: float = 0.0,
        edge_dim: int | None = None,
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
        heads : int, optional
            Number of attention heads per layer. Default is ``1``.
        dropout : float, optional
            Probability of dropping an attention weight. Default is ``0.0``.
        edge_dim : int or None, optional
            Number of features per edge. Default is ``None``, which ignores them.

        Raises
        ------
        ValueError
            If a size is not positive, ``heads < 1``, or ``dropout`` is outside ``[0,
            1]``.
        """
        validate_positive_dims(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            latent_dim=latent_dim,
            num_layers=num_layers,
        )
        validate_gat_attention(heads=heads, dropout=dropout)
        validate_optional_edge_dim(edge_dim)

        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.latent_dim = latent_dim
        self.heads = heads
        self.dropout = dropout
        self.edge_dim = edge_dim

        super().__init__(
            input_channels=in_channels,
            input_dim_name="in_channels",
            num_layers=num_layers,
            activation=activation,
            convs=build_transformer_convs(
                in_channels,
                hidden_channels,
                latent_dim,
                num_layers,
                heads=heads,
                dropout=dropout,
                edge_dim=edge_dim,
            ),
        )
