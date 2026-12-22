"""Decoders: graph neural networks from latent coordinates to node features."""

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


class GNNDecoder(BaseGNNModule):
    """Decoder with graph convolutions (GCN).

    Counterpart of :class:`~koopman_graph.nn.GNNEncoder`, with the same layers. The
    activation is applied between layers, not after the last one.

    Attributes
    ----------
    latent_dim : int
        Number of latent coordinates per node.
    hidden_channels : int
        Width between layers.
    out_channels : int
        Number of features per node.

    Examples
    --------
    >>> import torch
    >>> from koopman_graph import GNNDecoder
    >>> edge_index = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])
    >>> decoder = GNNDecoder(latent_dim=8, hidden_channels=16, out_channels=3)
    >>> decoder(torch.randn(3, 8), edge_index).shape
    torch.Size([3, 3])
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
            Default is ``True``. Without it, the layers only average over neighbors and
            cannot pass on every node signal; ``False`` rebuilds models trained with
            release 0.16 or earlier.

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
            convs=build_gcn_convs(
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


class GATDecoder(BaseGNNModule):
    """Decoder with graph attention (GAT).

    Counterpart of :class:`~koopman_graph.nn.GATEncoder`, with the same options and
    defaults. Edge weights are accepted but ignored.

    Attributes
    ----------
    latent_dim : int
        Number of latent coordinates per node.
    hidden_channels : int
        Width between layers.
    out_channels : int
        Number of features per node.
    heads : int
        Number of attention heads per layer.
    dropout : float
        Probability of dropping an attention weight.
    """

    def __init__(
        self,
        latent_dim: int,
        hidden_channels: int,
        out_channels: int,
        *,
        num_layers: int = 2,
        activation: ActivationName = "relu",
        heads: int = 1,
        dropout: float = 0.0,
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
            latent_dim=latent_dim,
            hidden_channels=hidden_channels,
            out_channels=out_channels,
            num_layers=num_layers,
        )
        validate_gat_attention(heads=heads, dropout=dropout)

        self.latent_dim = latent_dim
        self.root_weight = root_weight
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels
        self.heads = heads
        self.dropout = dropout

        super().__init__(
            input_channels=latent_dim,
            input_dim_name="latent_dim",
            num_layers=num_layers,
            activation=activation,
            convs=build_gat_convs(
                latent_dim,
                hidden_channels,
                out_channels,
                num_layers,
                heads=heads,
                dropout=dropout,
            ),
            root_channels=(
                layer_channels(latent_dim, hidden_channels, out_channels, num_layers)
                if root_weight
                else None
            ),
        )


class SAGEDecoder(BaseGNNModule):
    """Decoder with GraphSAGE layers.

    Counterpart of :class:`~koopman_graph.nn.SAGEEncoder`. Edge weights are accepted but
    ignored.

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
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels

        super().__init__(
            input_channels=latent_dim,
            input_dim_name="latent_dim",
            num_layers=num_layers,
            activation=activation,
            convs=build_sage_convs(
                latent_dim,
                hidden_channels,
                out_channels,
                num_layers,
            ),
        )


class DiffConvDecoder(BaseGNNModule):
    """Decoder with diffusion convolutions, for directed graphs.

    Counterpart of :class:`~koopman_graph.nn.DiffConvEncoder`. It uses edge weights and
    directions, and builds dense ``N × N`` matrices.

    Attributes
    ----------
    latent_dim : int
        Number of latent coordinates per node.
    hidden_channels : int
        Width between layers.
    out_channels : int
        Number of features per node.
    diffusion_steps : int
        Number of hops in each direction per layer.
    """

    def __init__(
        self,
        latent_dim: int,
        hidden_channels: int,
        out_channels: int,
        *,
        num_layers: int = 2,
        activation: ActivationName = "relu",
        diffusion_steps: int = 2,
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
        diffusion_steps : int, optional
            Number of hops in each direction per layer. Default is ``2``.

        Raises
        ------
        ValueError
            If a size is not positive or ``diffusion_steps < 1``.
        """
        validate_positive_dims(
            latent_dim=latent_dim,
            hidden_channels=hidden_channels,
            out_channels=out_channels,
            num_layers=num_layers,
        )
        validate_diffusion_steps(diffusion_steps)

        self.latent_dim = latent_dim
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels
        self.diffusion_steps = diffusion_steps

        super().__init__(
            input_channels=latent_dim,
            input_dim_name="latent_dim",
            num_layers=num_layers,
            activation=activation,
            convs=build_diff_convs(
                latent_dim,
                hidden_channels,
                out_channels,
                num_layers,
                diffusion_steps=diffusion_steps,
            ),
        )

    def clear_support_cache(self) -> None:
        """Free the stored diffusion matrices of every layer.

        Only needed to release memory. A changed graph is noticed on every call.
        """
        clear_diff_conv_support_caches(self.convs)


class GraphTransformerDecoder(BaseGNNModule):
    """Decoder with transformer attention between neighbors.

    Counterpart of :class:`~koopman_graph.nn.GraphTransformerEncoder`. With ``edge_dim``
    set, every call needs edge weights.

    Attributes
    ----------
    latent_dim : int
        Number of latent coordinates per node.
    hidden_channels : int
        Width between layers.
    out_channels : int
        Number of features per node.
    heads : int
        Number of attention heads per layer.
    dropout : float
        Probability of dropping an attention weight.
    edge_dim : int or None
        Number of features per edge, or ``None``.
    """

    def __init__(
        self,
        latent_dim: int,
        hidden_channels: int,
        out_channels: int,
        *,
        num_layers: int = 2,
        activation: ActivationName = "relu",
        heads: int = 1,
        dropout: float = 0.0,
        edge_dim: int | None = None,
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
            latent_dim=latent_dim,
            hidden_channels=hidden_channels,
            out_channels=out_channels,
            num_layers=num_layers,
        )
        validate_gat_attention(heads=heads, dropout=dropout)
        validate_optional_edge_dim(edge_dim)

        self.latent_dim = latent_dim
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels
        self.heads = heads
        self.dropout = dropout
        self.edge_dim = edge_dim

        super().__init__(
            input_channels=latent_dim,
            input_dim_name="latent_dim",
            num_layers=num_layers,
            activation=activation,
            convs=build_transformer_convs(
                latent_dim,
                hidden_channels,
                out_channels,
                num_layers,
                heads=heads,
                dropout=dropout,
                edge_dim=edge_dim,
            ),
        )
