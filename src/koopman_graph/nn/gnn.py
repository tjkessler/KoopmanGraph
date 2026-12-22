"""Building blocks shared by the graph encoders and decoders."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor, nn
from torch_geometric.data import Data
from torch_geometric.nn import (
    GATConv,
    GCNConv,
    HypergraphConv,
    SAGEConv,
    TransformerConv,
)

from koopman_graph.graph_utils.topology import (
    dense_random_walk_normalized_adjacency,
    resolve_graph_inputs,
)

ActivationName = Literal["relu", "sigmoid", "tanh"]


def validate_positive_dims(**dims: int) -> None:
    """Raise an error unless every given size is a positive integer.

    Parameters
    ----------
    **dims
        Sizes by name, for example ``in_channels=3``.

    Raises
    ------
    ValueError
        If a value is less than ``1``.
    """
    for name, value in dims.items():
        if value < 1:
            msg = f"{name} must be positive, got {value}"
            raise ValueError(msg)


def validate_optional_edge_dim(edge_dim: int | None) -> None:
    """Raise an error unless the edge feature width is ``None`` or positive.

    Parameters
    ----------
    edge_dim : int or None
        Number of features per edge. ``None`` means that edges have none.

    Raises
    ------
    ValueError
        If ``edge_dim`` is less than ``1``.
    """
    if edge_dim is not None and edge_dim < 1:
        msg = f"edge_dim must be positive when set, got {edge_dim}"
        raise ValueError(msg)


def _edge_weight_as_attr(edge_weight: Tensor, edge_dim: int) -> Tensor:
    """Return edge features with one row per edge for ``TransformerConv``.

    Parameters
    ----------
    edge_weight : Tensor
        Shape ``(num_edges,)`` if ``edge_dim`` is 1, or ``(num_edges, edge_dim)``.
    edge_dim : int
        Number of features per edge.

    Returns
    -------
    Tensor
        Edge features with shape ``(num_edges, edge_dim)``.

    Raises
    ------
    ValueError
        If the shape does not match ``edge_dim``.
    """
    if edge_weight.ndim == 1:
        if edge_dim != 1:
            msg = f"1-D edge_weight requires edge_dim=1, got edge_dim={edge_dim}"
            raise ValueError(msg)
        return edge_weight.unsqueeze(-1)
    if edge_weight.ndim == 2 and edge_weight.shape[1] == edge_dim:
        return edge_weight
    msg = (
        "edge_weight for TransformerConv must have shape (num_edges,) "
        f"when edge_dim=1 or (num_edges, {edge_dim}), got {tuple(edge_weight.shape)}"
    )
    raise ValueError(msg)


def validate_gat_attention(*, heads: int, dropout: float) -> None:
    """Raise an error unless ``heads`` and ``dropout`` are in range.

    Parameters
    ----------
    heads : int
        Number of attention heads per layer.
    dropout : float
        Probability of dropping an attention weight.

    Raises
    ------
    ValueError
        If ``heads < 1`` or ``dropout`` is outside ``[0, 1]``.
    """
    if heads < 1:
        msg = f"heads must be positive, got {heads}"
        raise ValueError(msg)
    if not 0.0 <= dropout <= 1.0:
        msg = f"dropout must be in [0, 1], got {dropout}"
        raise ValueError(msg)


def validate_diffusion_steps(diffusion_steps: int) -> None:
    """Raise an error unless ``diffusion_steps`` is at least 1.

    Parameters
    ----------
    diffusion_steps : int
        Number of hops in each direction.

    Raises
    ------
    ValueError
        If ``diffusion_steps < 1``.
    """
    if diffusion_steps < 1:
        msg = f"diffusion_steps must be positive, got {diffusion_steps}"
        raise ValueError(msg)


def _resolve_activation(name: ActivationName) -> nn.Module:
    """Return the activation layer with the given name.

    Parameters
    ----------
    name : {"relu", "sigmoid", "tanh"}
        Name of the activation function.

    Returns
    -------
    nn.Module
        The layer.

    Raises
    ------
    ValueError
        If the name is unknown.
    """
    if name == "relu":
        return nn.ReLU()
    if name == "sigmoid":
        return nn.Sigmoid()
    if name == "tanh":
        return nn.Tanh()
    msg = f"Unknown activation: {name!r}"
    raise ValueError(msg)


def _validate_node_features(
    x: Tensor,
    expected_channels: int,
    dim_name: str,
) -> None:
    """Raise an error unless ``x`` has shape ``(num_nodes, expected_channels)``.

    Parameters
    ----------
    x : Tensor
        Node features.
    expected_channels : int
        Expected number of features per node.
    dim_name : str
        Name of this number in the error message.

    Raises
    ------
    ValueError
        If the shape does not match.
    """
    if x.ndim != 2:
        msg = f"Expected x with shape (num_nodes, {dim_name}), got {tuple(x.shape)}"
        raise ValueError(msg)
    if x.shape[1] != expected_channels:
        msg = (
            f"Expected {dim_name}={expected_channels}, "
            f"got feature dimension {x.shape[1]}"
        )
        raise ValueError(msg)


def build_gcn_convs(
    in_channels: int,
    hidden_channels: int,
    out_channels: int,
    num_layers: int,
) -> nn.ModuleList:
    """Create a stack of graph convolutions (GCN).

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

    Returns
    -------
    nn.ModuleList
        The layers, in order.
    """
    convs: list[GCNConv] = []
    if num_layers == 1:
        convs.append(GCNConv(in_channels, out_channels))
    else:
        convs.append(GCNConv(in_channels, hidden_channels))
        for _ in range(num_layers - 2):
            convs.append(GCNConv(hidden_channels, hidden_channels))
        convs.append(GCNConv(hidden_channels, out_channels))
    return nn.ModuleList(convs)


def build_gat_convs(
    in_channels: int,
    hidden_channels: int,
    out_channels: int,
    num_layers: int,
    *,
    heads: int,
    dropout: float,
) -> nn.ModuleList:
    """Create a stack of graph attention layers (GAT).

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
    heads : int
        Number of attention heads per layer.
    dropout : float
        Probability of dropping an attention weight.

    Returns
    -------
    nn.ModuleList
        The layers, in order.
    """
    convs: list[GATConv] = []
    if num_layers == 1:
        convs.append(
            GATConv(
                in_channels,
                out_channels,
                heads=heads,
                concat=False,
                dropout=dropout,
            )
        )
    else:
        convs.append(
            GATConv(
                in_channels,
                hidden_channels,
                heads=heads,
                concat=False,
                dropout=dropout,
            )
        )
        for _ in range(num_layers - 2):
            convs.append(
                GATConv(
                    hidden_channels,
                    hidden_channels,
                    heads=heads,
                    concat=False,
                    dropout=dropout,
                )
            )
        convs.append(
            GATConv(
                hidden_channels,
                out_channels,
                heads=heads,
                concat=False,
                dropout=dropout,
            )
        )
    return nn.ModuleList(convs)


def build_sage_convs(
    in_channels: int,
    hidden_channels: int,
    out_channels: int,
    num_layers: int,
) -> nn.ModuleList:
    """Create a stack of GraphSAGE layers.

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

    Returns
    -------
    nn.ModuleList
        The layers, in order.
    """
    convs: list[SAGEConv] = []
    if num_layers == 1:
        convs.append(SAGEConv(in_channels, out_channels))
    else:
        convs.append(SAGEConv(in_channels, hidden_channels))
        for _ in range(num_layers - 2):
            convs.append(SAGEConv(hidden_channels, hidden_channels))
        convs.append(SAGEConv(hidden_channels, out_channels))
    return nn.ModuleList(convs)


def build_transformer_convs(
    in_channels: int,
    hidden_channels: int,
    out_channels: int,
    num_layers: int,
    *,
    heads: int,
    dropout: float,
    edge_dim: int | None = None,
) -> nn.ModuleList:
    """Create a stack of graph transformer layers.

    Attention heads are averaged, so the widths do not depend on ``heads``.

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
    heads : int
        Number of attention heads per layer.
    dropout : float
        Probability of dropping an attention weight.
    edge_dim : int or None, optional
        Number of features per edge. Default is ``None``, which uses no edge features.

    Returns
    -------
    nn.ModuleList
        The layers, in order.
    """

    def _layer(in_ch: int, out_ch: int) -> TransformerConv:
        """Create one layer.

        Parameters
        ----------
        in_ch : int
            Input width.
        out_ch : int
            Output width.

        Returns
        -------
        TransformerConv
            The layer.
        """
        return TransformerConv(
            in_ch,
            out_ch,
            heads=heads,
            concat=False,
            dropout=dropout,
            edge_dim=edge_dim,
        )

    convs: list[TransformerConv] = []
    if num_layers == 1:
        convs.append(_layer(in_channels, out_channels))
    else:
        convs.append(_layer(in_channels, hidden_channels))
        for _ in range(num_layers - 2):
            convs.append(_layer(hidden_channels, hidden_channels))
        convs.append(_layer(hidden_channels, out_channels))
    return nn.ModuleList(convs)


def _diffusion_supports(
    edge_index: Tensor,
    edge_weight: Tensor | None,
    num_nodes: int,
    diffusion_steps: int,
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> list[Tensor]:
    """Return the matrices that move features along the edges in both directions.

    These are the identity and the powers up to ``diffusion_steps`` of the two
    row-normalized adjacency matrices, one per direction, as in DCRNN (Li et al., ICLR
    2018).

    Parameters
    ----------
    edge_index : Tensor
        Edges with shape ``(2, num_edges)``.
    edge_weight : Tensor or None
        Edge weights with shape ``(num_edges,)``.
    num_nodes : int
        Number of nodes.
    diffusion_steps : int
        Number of hops in each direction.
    dtype : torch.dtype
        Data type of the matrices.
    device : torch.device
        Device of the matrices.

    Returns
    -------
    list of Tensor
        ``1 + 2 * diffusion_steps`` matrices with shape ``(num_nodes, num_nodes)``.
    """
    edges = edge_index.to(device=device)
    weights = None if edge_weight is None else edge_weight.to(device=device)
    forward = dense_random_walk_normalized_adjacency(
        edges,
        num_nodes,
        edge_weight=weights,
        dtype=dtype,
        direction="forward",
    )
    backward = dense_random_walk_normalized_adjacency(
        edges,
        num_nodes,
        edge_weight=weights,
        dtype=dtype,
        direction="backward",
    )
    supports: list[Tensor] = [torch.eye(num_nodes, dtype=dtype, device=device)]
    support = forward
    for _ in range(diffusion_steps):
        supports.append(support)
        support = support @ forward
    support = backward
    for _ in range(diffusion_steps):
        supports.append(support)
        support = support @ backward
    return supports


@dataclass(frozen=True)
class _SupportCache:
    """Diffusion matrices together with a copy of the graph they belong to.

    Attributes
    ----------
    edge_index : Tensor
        Copy of the edges.
    edge_weight : Tensor or None
        Copy of the edge weights.
    num_nodes : int
        Number of nodes.
    supports : list of Tensor
        The matrices.
    """

    edge_index: Tensor
    edge_weight: Tensor | None
    num_nodes: int
    supports: list[Tensor]

    def matches(
        self,
        edge_index: Tensor,
        edge_weight: Tensor | None,
        num_nodes: int,
        dtype: torch.dtype,
    ) -> bool:
        """Return whether the matrices belong to exactly this graph.

        Contents are compared, because a new tensor can reuse the memory address of a
        freed one.

        Parameters
        ----------
        edge_index : Tensor
            Edges of the current call.
        edge_weight : Tensor or None
            Edge weights of the current call.
        num_nodes : int
            Number of nodes in the current call.
        dtype : torch.dtype
            Data type of the current call.

        Returns
        -------
        bool
            ``True`` if the matrices can be reused.
        """
        if self.num_nodes != num_nodes or self.supports[0].dtype != dtype:
            return False
        if self.edge_index.device != edge_index.device:
            return False
        if not torch.equal(self.edge_index, edge_index):
            return False
        if self.edge_weight is None or edge_weight is None:
            return self.edge_weight is None and edge_weight is None
        return torch.equal(self.edge_weight, edge_weight)


class DiffusionConv(nn.Module):
    """Graph convolution that follows edges forward and backward.

    The output is a learned combination of the node's own features and of averages over
    the nodes one to ``diffusion_steps`` hops away, separately for each direction. Edge
    weights enter the averages, so the layer can represent transport in one direction
    (DCRNN; Li et al., ICLR 2018).

    The layer builds dense ``N × N`` matrices and reuses them while the graph stays the
    same.

    Attributes
    ----------
    in_channels : int
        Number of input features per node.
    out_channels : int
        Number of output features per node.
    diffusion_steps : int
        Number of hops in each direction.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        diffusion_steps: int = 2,
    ) -> None:
        """Create the layer.

        Parameters
        ----------
        in_channels : int
            Number of input features per node.
        out_channels : int
            Number of output features per node.
        diffusion_steps : int, optional
            Number of hops in each direction. Default is ``2``.
        """
        super().__init__()
        validate_positive_dims(
            in_channels=in_channels,
            out_channels=out_channels,
        )
        validate_diffusion_steps(diffusion_steps)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.diffusion_steps = int(diffusion_steps)
        num_supports = 1 + 2 * self.diffusion_steps
        self.weights = nn.Parameter(
            torch.empty(num_supports, in_channels, out_channels)
        )
        self.bias = nn.Parameter(torch.zeros(out_channels))
        self.reset_parameters()
        # Kept out of the buffers so that it is not saved in checkpoints.
        self._support_cache: _SupportCache | None = None

    def reset_parameters(self) -> None:
        """Draw new weights and set the bias to zero."""
        nn.init.xavier_uniform_(self.weights)
        nn.init.zeros_(self.bias)

    def clear_support_cache(self) -> None:
        """Free the stored diffusion matrices.

        Only needed to release memory. A changed graph is noticed on every call.
        """
        self._support_cache = None

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_weight: Tensor | None = None,
    ) -> Tensor:
        """Apply the convolution.

        Parameters
        ----------
        x : Tensor
            Node features with shape ``(num_nodes, in_channels)``.
        edge_index : Tensor
            Edges with shape ``(2, num_edges)``.
        edge_weight : Tensor or None, optional
            Edge weights with shape ``(num_edges,)``.

        Returns
        -------
        Tensor
            Features with shape ``(num_nodes, out_channels)``.
        """
        num_nodes = x.shape[0]
        cache = self._support_cache
        if cache is not None and cache.matches(
            edge_index, edge_weight, num_nodes, x.dtype
        ):
            supports = cache.supports
        else:
            supports = _diffusion_supports(
                edge_index,
                edge_weight,
                num_nodes,
                self.diffusion_steps,
                dtype=x.dtype,
                device=x.device,
            )
            # Learned edge weights need new matrices on every call.
            if edge_weight is None or not edge_weight.requires_grad:
                self._support_cache = _SupportCache(
                    edge_index=edge_index.clone(),
                    edge_weight=None if edge_weight is None else edge_weight.clone(),
                    num_nodes=num_nodes,
                    supports=supports,
                )
        out = x.new_zeros(num_nodes, self.out_channels)
        for support, weight in zip(supports, self.weights, strict=True):
            out = out + (support @ x) @ weight
        return out + self.bias


def clear_diff_conv_support_caches(convs: nn.ModuleList) -> None:
    """Free the stored matrices of every diffusion layer in a stack.

    Parameters
    ----------
    convs : nn.ModuleList
        Layers. Those of other types are skipped.
    """
    for conv in convs:
        if isinstance(conv, DiffusionConv):
            conv.clear_support_cache()


def build_diff_convs(
    in_channels: int,
    hidden_channels: int,
    out_channels: int,
    num_layers: int,
    *,
    diffusion_steps: int,
) -> nn.ModuleList:
    """Create a stack of diffusion convolutions.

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
    diffusion_steps : int
        Number of hops in each direction per layer.

    Returns
    -------
    nn.ModuleList
        The layers, in order.
    """
    convs: list[DiffusionConv] = []
    if num_layers == 1:
        convs.append(
            DiffusionConv(
                in_channels,
                out_channels,
                diffusion_steps=diffusion_steps,
            )
        )
    else:
        convs.append(
            DiffusionConv(
                in_channels,
                hidden_channels,
                diffusion_steps=diffusion_steps,
            )
        )
        for _ in range(num_layers - 2):
            convs.append(
                DiffusionConv(
                    hidden_channels,
                    hidden_channels,
                    diffusion_steps=diffusion_steps,
                )
            )
        convs.append(
            DiffusionConv(
                hidden_channels,
                out_channels,
                diffusion_steps=diffusion_steps,
            )
        )
    return nn.ModuleList(convs)


def build_hypergraph_convs(
    in_channels: int,
    hidden_channels: int,
    out_channels: int,
    num_layers: int,
) -> nn.ModuleList:
    """Create a stack of hypergraph convolutions.

    Parameters
    ----------
    in_channels : int
        Number of input features per node.
    hidden_channels : int
        Width between layers.
    out_channels : int
        Number of output features per node.
    num_layers : int
        Number of :class:`~torch_geometric.nn.HypergraphConv` layers.

    Returns
    -------
    nn.ModuleList
        The layers, in order.
    """
    convs: list[HypergraphConv] = []
    if num_layers == 1:
        convs.append(HypergraphConv(in_channels, out_channels))
    else:
        convs.append(HypergraphConv(in_channels, hidden_channels))
        for _ in range(num_layers - 2):
            convs.append(HypergraphConv(hidden_channels, hidden_channels))
        convs.append(HypergraphConv(hidden_channels, out_channels))
    return nn.ModuleList(convs)


def laplacian_scale(edge_index: Tensor) -> float:
    """Return an upper bound on the largest eigenvalue of the graph Laplacian.

    Parameters
    ----------
    edge_index : Tensor
        Edges, with one column per term of the Laplacian.

    Returns
    -------
    float
        Twice the largest node degree, and at least one.
    """
    if edge_index.numel() == 0:
        return 1.0
    return max(1.0, 2.0 * float(torch.bincount(edge_index.reshape(-1)).max()))


def layer_channels(
    in_channels: int,
    hidden_channels: int,
    out_channels: int,
    num_layers: int,
) -> list[int]:
    """Return the width before each layer and after the last one.

    Parameters
    ----------
    in_channels : int
        Input width.
    hidden_channels : int
        Width between layers.
    out_channels : int
        Output width.
    num_layers : int
        Number of layers.

    Returns
    -------
    list of int
        ``num_layers + 1`` widths.
    """
    return [in_channels, *[hidden_channels] * (num_layers - 1), out_channels]


class BaseGNNModule(nn.Module):
    """Stack of graph layers, the base of the encoders and decoders.

    Attributes
    ----------
    input_channels : int
        Number of input features per node.
    input_dim_name : str
        Name of this number in error messages.
    num_layers : int
        Number of layers.
    activation_name : str
        Name of the activation function between layers.
    activation : nn.Module
        The activation function.
    convs : nn.ModuleList
        The graph layers.
    adds_root_term : bool
        Whether each layer adds a learned linear map of the node's own features.
    """

    def __init__(
        self,
        *,
        input_channels: int,
        input_dim_name: str,
        num_layers: int,
        activation: ActivationName,
        convs: nn.ModuleList,
        root_channels: list[int] | None = None,
    ) -> None:
        """Create the stack.

        Parameters
        ----------
        input_channels : int
            Number of input features per node.
        input_dim_name : str
            Name of this number in error messages.
        num_layers : int
            Number of layers.
        activation : {"relu", "sigmoid", "tanh"}
            Activation function between layers.
        convs : nn.ModuleList
            The graph layers.
        root_channels : list of int or None, optional
            Widths from :func:`layer_channels`. If given, layer ``l`` returns
            ``conv_l(x) + W_l x``. Default is ``None``, for layers that contain such a
            term already.
        """
        super().__init__()
        self.input_channels = input_channels
        self.input_dim_name = input_dim_name
        self.num_layers = num_layers
        self.activation_name = activation
        self.activation = _resolve_activation(activation)
        self.convs = convs
        self.adds_root_term = root_channels is not None
        if root_channels is not None:
            self.root_lins = nn.ModuleList(
                nn.Linear(width_in, width_out, bias=False)
                for width_in, width_out in zip(
                    root_channels[:-1], root_channels[1:], strict=True
                )
            )

    def add_root_term(self, layer_idx: int, x: Tensor, mixed: Tensor) -> Tensor:
        """Add the linear map of the node's own features, if the stack has one.

        Parameters
        ----------
        layer_idx : int
            Index of the layer.
        x : Tensor
            Input of the layer.
        mixed : Tensor
            Output of the graph layer.

        Returns
        -------
        Tensor
            ``mixed + W x``, or ``mixed`` if the stack has no such map.
        """
        if not self.adds_root_term:
            return mixed
        return mixed + self.root_lins[layer_idx](x)

    def forward(
        self,
        x_or_data: Tensor | Data,
        edge_index: Tensor | None = None,
        edge_weight: Tensor | None = None,
    ) -> Tensor:
        """Apply all layers to the node features of a graph.

        Parameters
        ----------
        x_or_data : Tensor or Data
            A ``Data`` snapshot, or node features ``(num_nodes, input_channels)``.
        edge_index : Tensor or None, optional
            Edges ``(2, num_edges)``. Required for tensor input.
        edge_weight : Tensor or None, optional
            Edge weights ``(num_edges,)``. Used by GCN and diffusion layers, ignored by
            GAT and SAGE layers. Transformer layers with ``edge_dim`` require them, with
            shape ``(num_edges,)`` or ``(num_edges, edge_dim)``; without ``edge_dim``
            they ignore them.

        Returns
        -------
        Tensor
            Node features with shape ``(num_nodes, out_channels)``.

        Raises
        ------
        ValueError
            If tensor input comes without ``edge_index``, the number of features is
            wrong, or a transformer layer was built with ``edge_dim`` and the edge
            weights are missing or have another width.
        """
        x, edge_index, edge_weight = resolve_graph_inputs(
            x_or_data,
            edge_index,
            edge_weight,
        )
        _validate_node_features(x, self.input_channels, self.input_dim_name)

        for layer_idx, conv in enumerate(self.convs):
            if isinstance(conv, TransformerConv) and conv.edge_dim is not None:
                if edge_weight is None:
                    msg = (
                        "TransformerConv with edge_dim requires edge_weight "
                        "(or Data.edge_weight) as edge features"
                    )
                    raise ValueError(msg)
                edge_attr = _edge_weight_as_attr(edge_weight, conv.edge_dim)
                mixed = conv(x, edge_index, edge_attr=edge_attr)
            elif edge_weight is not None and isinstance(conv, (GCNConv, DiffusionConv)):
                mixed = conv(x, edge_index, edge_weight=edge_weight)
            else:
                mixed = conv(x, edge_index)
            x = self.add_root_term(layer_idx, x, mixed)
            if layer_idx < len(self.convs) - 1:
                x = self.activation(x)
        return x

    def receptive_field_hops(self) -> int:
        """Return how many edges away a node can influence the output.

        One per layer. Diffusion layers count ``diffusion_steps`` each.

        Returns
        -------
        int
            Number of hops.
        """
        return sum(int(getattr(conv, "diffusion_steps", 1)) for conv in self.convs)
