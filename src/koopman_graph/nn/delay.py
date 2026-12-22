"""Encoder that sees several past snapshots at once.

Use delays when one snapshot does not determine the state, for example when positions
are measured but velocities are not.
"""

from __future__ import annotations

from torch import Tensor, nn
from torch_geometric.data import Data

from koopman_graph.data.delay_windows import (
    apply_observation_mask_to_features,
    flatten_delay_window,
    history_from_snapshots,
    stack_delay_features,
)
from koopman_graph.graph_utils import resolve_edge_index, resolve_edge_weight

__all__ = [
    "DelayEmbeddingEncoder",
    "apply_observation_mask_to_features",
    "flatten_delay_window",
    "history_from_snapshots",
    "resolve_delay_encoder",
    "stack_delay_features",
]


def _feature_dim_from_base(base_encoder: nn.Module, n_delays: int) -> int:
    """Return the number of features per snapshot that a base encoder expects.

    Parameters
    ----------
    base_encoder : nn.Module
        Encoder with ``in_channels = n_delays * feature_dim``.
    n_delays : int
        Number of snapshots, at least 1.

    Returns
    -------
    int
        Number of features per node in one snapshot.

    Raises
    ------
    ValueError
        If ``n_delays < 1``, or if ``in_channels`` is missing or not a multiple of
        ``n_delays``.
    """
    if n_delays < 1:
        msg = f"n_delays must be >= 1, got {n_delays}"
        raise ValueError(msg)
    in_channels = getattr(base_encoder, "in_channels", None)
    if in_channels is None:
        msg = "base_encoder must expose in_channels for delay embedding"
        raise ValueError(msg)
    if in_channels % n_delays != 0:
        msg = (
            f"base_encoder.in_channels ({in_channels}) must be divisible by "
            f"n_delays ({n_delays}); size the encoder as "
            f"in_channels = n_delays * feature_dim"
        )
        raise ValueError(msg)
    return int(in_channels) // int(n_delays)


class DelayEmbeddingEncoder(nn.Module):
    """Feed the last ``n_delays`` snapshots of each node to another encoder.

    The features of these snapshots are stacked along the feature axis, so the inner
    encoder must be created with ``in_channels = n_delays * feature_dim``.
    :class:`~koopman_graph.model.GraphKoopmanModel` creates this wrapper itself when you
    pass ``n_delays`` with a GNN, GAT, SAGE, diffusion-convolution, or graph transformer
    encoder. The inner encoder gets node features and pairwise edges, so encoders that
    need hyperedges, faces, positions, or typed edges cannot be wrapped.

    Attributes
    ----------
    base_encoder : nn.Module
        The inner encoder.
    n_delays : int
        Number of snapshots, the current one included.
    feature_dim : int
        Number of features per node in one snapshot.
    in_channels : int
        ``n_delays * feature_dim``.
    latent_dim : int
        Number of latent coordinates per node.

    Examples
    --------
    The base encoder sees ``n_delays`` snapshots, so it needs that many times the
    channels:

    >>> import torch
    >>> from koopman_graph import DelayEmbeddingEncoder, GNNEncoder
    >>> edge_index = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])
    >>> encoder = DelayEmbeddingEncoder(GNNEncoder(6, 16, 8), n_delays=3)
    >>> encoder(torch.randn(3, 6), edge_index).shape
    torch.Size([3, 8])
    """

    def __init__(self, base_encoder: nn.Module, n_delays: int = 3) -> None:
        """Wrap an encoder.

        Parameters
        ----------
        base_encoder : nn.Module
            Encoder with ``in_channels = n_delays * feature_dim``.
        n_delays : int, optional
            Number of snapshots, the current one included. Default is ``3``.

        Raises
        ------
        ValueError
            If ``n_delays < 1`` or ``in_channels`` is not a multiple of it.
        TypeError
            If the encoder needs more than node features and pairwise edges.
        """
        from koopman_graph.nn import (
            CellComplexGNNEncoder,
            E3EquivariantEncoder,
            HGTEncoder,
            HypergraphEncoder,
            InvariantGeometryEncoder,
            RelGraphEncoder,
            SimplicialEncoder,
        )

        super().__init__()
        needs_other_inputs = (
            CellComplexGNNEncoder,
            E3EquivariantEncoder,
            HGTEncoder,
            HypergraphEncoder,
            InvariantGeometryEncoder,
            RelGraphEncoder,
            SimplicialEncoder,
        )
        if isinstance(base_encoder, needs_other_inputs):
            msg = (
                "DelayEmbeddingEncoder passes on node features and pairwise edges, so "
                f"it cannot wrap {type(base_encoder).__name__}, which needs "
                "hyperedges, faces, positions, or typed edges"
            )
            raise TypeError(msg)
        feature_dim = _feature_dim_from_base(base_encoder, n_delays)
        self.base_encoder = base_encoder
        self.n_delays = int(n_delays)
        self.feature_dim = feature_dim
        self.in_channels = int(base_encoder.in_channels)
        self.latent_dim = int(base_encoder.latent_dim)
        # Copy the attributes that checkpoints read from the inner encoder.
        for attr in (
            "hidden_channels",
            "num_layers",
            "activation_name",
            "heads",
            "dropout",
        ):
            if hasattr(base_encoder, attr):
                setattr(self, attr, getattr(base_encoder, attr))

    def receptive_field_hops(self) -> int:
        """Return how many edges away a node can influence the output.

        Delays look back in time and do not add hops.

        Returns
        -------
        int
            Number of hops of the inner encoder.

        Raises
        ------
        AttributeError
            If the inner encoder does not report its hops.
        """
        getter = getattr(self.base_encoder, "receptive_field_hops", None)
        if callable(getter):
            return int(getter())
        num_layers = getattr(self.base_encoder, "num_layers", None)
        if isinstance(num_layers, int) and not isinstance(num_layers, bool):
            return int(num_layers)
        msg = "DelayEmbeddingEncoder.base_encoder does not expose a hop radius"
        raise AttributeError(msg)

    def forward(
        self,
        x_or_data: Tensor | Data,
        edge_index: Tensor | None = None,
        edge_weight: Tensor | None = None,
    ) -> Tensor:
        """Map a window of snapshots to latent coordinates.

        Parameters
        ----------
        x_or_data : Tensor or Data
            One of:

            * Delay window ``(n_delays, num_nodes, feature_dim)``
            * Stacked features ``(num_nodes, n_delays * feature_dim)``
            * ``Data`` whose ``x`` is already stacked
        edge_index : Tensor or None, optional
            Edges. Required for tensor input.
        edge_weight : Tensor or None, optional
            Edge weights.

        Returns
        -------
        Tensor
            Latent coordinates with shape ``(num_nodes, latent_dim)``.

        Raises
        ------
        ValueError
            If ``x_or_data`` is a tensor and ``edge_index`` is missing, or if the number
            of snapshots or features does not match the encoder.
        """
        if isinstance(x_or_data, Data):
            x = x_or_data.x
            edge_index = resolve_edge_index(x_or_data, edge_index)
            edge_weight = resolve_edge_weight(x_or_data, edge_weight)
        else:
            x = x_or_data
            if edge_index is None:
                msg = "edge_index is required when x_or_data is a tensor"
                raise ValueError(msg)

        if x.ndim == 3:
            if x.size(0) != self.n_delays:
                msg = (
                    f"delay window leading dim must equal n_delays="
                    f"{self.n_delays}, got {x.size(0)}"
                )
                raise ValueError(msg)
            if x.size(-1) != self.feature_dim:
                msg = (
                    f"delay window feature_dim must equal {self.feature_dim}, "
                    f"got {x.size(-1)}"
                )
                raise ValueError(msg)
            x = flatten_delay_window(x)
        elif x.ndim == 2:
            if x.size(-1) != self.in_channels:
                msg = (
                    f"stacked features must have in_channels={self.in_channels}, "
                    f"got {x.size(-1)}"
                )
                raise ValueError(msg)
        else:
            msg = (
                "expected delay window (n_delays, N, F) or stacked (N, n_delays*F), "
                f"got shape {tuple(x.shape)}"
            )
            raise ValueError(msg)

        return self.base_encoder(x, edge_index, edge_weight)


def resolve_delay_encoder(
    encoder: nn.Module,
    n_delays: int,
) -> tuple[nn.Module, int]:
    """Wrap an encoder for ``n_delays`` snapshots, if it is not wrapped yet.

    Parameters
    ----------
    encoder : nn.Module
        Encoder, or a :class:`~koopman_graph.nn.DelayEmbeddingEncoder`.
    n_delays : int
        Number of snapshots. ``1`` leaves a plain encoder unchanged.

    Returns
    -------
    encoder : nn.Module
        The encoder to use.
    n_delays : int
        Its number of snapshots.

    Raises
    ------
    ValueError
        If ``n_delays`` disagrees with an existing wrapper or with ``in_channels``.
    TypeError
        If this type of encoder cannot be wrapped.
    """
    from koopman_graph.nn.encoder import (
        DiffConvEncoder,
        GATEncoder,
        GNNEncoder,
        GraphTransformerEncoder,
        SAGEEncoder,
    )

    if n_delays < 1:
        msg = f"n_delays must be >= 1, got {n_delays}"
        raise ValueError(msg)

    if isinstance(encoder, DelayEmbeddingEncoder):
        if n_delays != encoder.n_delays and n_delays != 1:
            msg = (
                f"n_delays={n_delays} conflicts with DelayEmbeddingEncoder."
                f"n_delays={encoder.n_delays}"
            )
            raise ValueError(msg)
        return encoder, encoder.n_delays

    if n_delays == 1:
        return encoder, 1

    if not isinstance(
        encoder,
        (
            GNNEncoder,
            GATEncoder,
            SAGEEncoder,
            DiffConvEncoder,
            GraphTransformerEncoder,
        ),
    ):
        msg = (
            "n_delays > 1 requires a GNNEncoder/GATEncoder/SAGEEncoder/"
            "DiffConvEncoder/GraphTransformerEncoder (to wrap) or an existing "
            "DelayEmbeddingEncoder; "
            f"got {type(encoder).__name__}"
        )
        raise TypeError(msg)

    _feature_dim_from_base(encoder, n_delays)
    return DelayEmbeddingEncoder(encoder, n_delays=n_delays), n_delays
