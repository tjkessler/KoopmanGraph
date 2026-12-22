"""Encoders and decoders for graphs with several node or edge types.

:class:`~koopman_graph.nn.RelGraphEncoder` and
:class:`~koopman_graph.nn.RelGraphDecoder` are the pair for ``koopman="hetero_graph"``.
:class:`~koopman_graph.nn.HGTEncoder` and :class:`~koopman_graph.nn.HGTDecoder` use
attention and are meant for your own encoding and decoding code.

With one node type, pass the number of features as an integer. Inputs and outputs are
then plain tensors ``(num_nodes, num_features)``. With several node types, pass a
mapping from node type to number of features, together with ``node_types`` and
``edge_types``. The latent states of all types are stacked in the order of
``node_types``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import pairwise

import torch
from torch import Tensor, nn
from torch_geometric.data import HeteroData
from torch_geometric.nn import HGTConv

from koopman_graph.data.hetero_layout import (
    global_relation_edge_indices,
    latent_type_slices_from_dims,
    node_type_slices,
    snapshot_num_nodes_dict,
    stacked_latent_numel,
    validate_latent_dims,
)
from koopman_graph.graph_utils.topology import (
    RELATION_NORMALIZATION_MODES,
    RelationNormalization,
    relation_normalized_adjacency_matvec,
)
from koopman_graph.nn.gnn import (
    ActivationName,
    BaseGNNModule,
    layer_channels,
    validate_positive_dims,
)

EdgeIndexBank = Sequence[Tensor] | Mapping[object, Tensor]
EdgeWeightBank = Sequence[Tensor | None] | Mapping[object, Tensor | None]
EdgeTypeTriple = tuple[str, str, str]
TypedChannels = int | Mapping[str, int]


def _validate_normalization(normalization: RelationNormalization) -> None:
    """Raise an error unless the normalization is known.

    Parameters
    ----------
    normalization : {"rgcn_in_degree", "random_walk"}
        Normalization per relation.

    Raises
    ------
    ValueError
        If it is unknown.
    """
    if normalization not in RELATION_NORMALIZATION_MODES:
        msg = (
            "normalization must be one of "
            f"{sorted(RELATION_NORMALIZATION_MODES)}, got {normalization!r}"
        )
        raise ValueError(msg)


def _resolve_relgraph_latent_dims(
    node_types: Sequence[str] | None,
    latent_dims: Mapping[str, int] | None,
    *,
    latent_dim: int,
    is_typed: bool,
) -> tuple[dict[str, int] | None, bool]:
    """Check the latent widths per node type.

    Parameters
    ----------
    node_types : sequence of str or None
        Node types, in order.
    latent_dims : mapping of str to int or None
        Latent width per node type.
    latent_dim : int
        Common latent width.
    is_typed : bool
        Whether there are several node types.

    Returns
    -------
    latent_dims : dict of str to int or None
        The checked mapping, or ``None`` if all types have the same width.
    is_rectangular : bool
        ``True`` if some type has another width than ``latent_dim``.

    Raises
    ------
    ValueError
        If the mapping does not fit the node types.
    """
    if latent_dims is None:
        return None, False
    if not is_typed:
        if node_types is None:
            names: Sequence[str] = ("node",)
        else:
            names = tuple(str(name) for name in node_types)
            if len(names) != 1:
                msg = (
                    "multiplex RelGraph latent_dims requires a single node "
                    f"type; got {list(names)!r}"
                )
                raise ValueError(msg)
        resolved = validate_latent_dims(
            names, latent_dims, shared_latent_dim=latent_dim
        )
        assert resolved is not None
        if resolved[names[0]] != latent_dim:
            msg = (
                "multiplex RelGraph latent_dims must equal latent_dim "
                f"({latent_dim}); got {resolved!r}"
            )
            raise ValueError(msg)
        return resolved, False
    assert node_types is not None
    resolved = validate_latent_dims(
        node_types,
        latent_dims,
        shared_latent_dim=latent_dim,
    )
    assert resolved is not None
    is_rectangular = any(width != latent_dim for width in resolved.values())
    return resolved, is_rectangular


def _pack_relgraph_latents(
    node_types: Sequence[str],
    z_by_type: Mapping[str, Tensor],
    num_nodes_dict: Mapping[str, int],
    latent_dims: Mapping[str, int],
) -> Tensor:
    """Join latent matrices of different widths into one vector.

    Parameters
    ----------
    node_types : sequence of str
        Node types, in order.
    z_by_type : mapping of str to Tensor
        Latent matrix ``(N_τ, d_τ)`` of each type.
    num_nodes_dict : mapping of str to int
        Number of nodes per type.
    latent_dims : mapping of str to int
        Latent width per type.

    Returns
    -------
    Tensor
        Vector of length ``Σ_τ N_τ·d_τ``.

    Raises
    ------
    ValueError
        If a matrix in ``z_by_type`` has the wrong shape for its node type.
    """
    blocks: list[Tensor] = []
    for name in node_types:
        width = int(latent_dims[name])
        count = int(num_nodes_dict[name])
        block = z_by_type[name]
        if tuple(block.shape) != (count, width):
            msg = (
                f"latent block for {name!r} must have shape {(count, width)}, "
                f"got {tuple(block.shape)}"
            )
            raise ValueError(msg)
        blocks.append(block.reshape(-1))
    return torch.cat(blocks, dim=0)


def _unpack_relgraph_latents(
    z_flat: Tensor,
    node_types: Sequence[str],
    num_nodes_dict: Mapping[str, int],
    latent_dims: Mapping[str, int],
) -> dict[str, Tensor]:
    """Split a latent vector into one matrix per node type.

    Parameters
    ----------
    z_flat : Tensor
        Vector of length ``Σ_τ N_τ·d_τ``.
    node_types : sequence of str
        Node types, in order.
    num_nodes_dict : mapping of str to int
        Number of nodes per type.
    latent_dims : mapping of str to int
        Latent width per type.

    Returns
    -------
    dict of str to Tensor
        Latent matrix ``(N_τ, d_τ)`` of each type.

    Raises
    ------
    ValueError
        If ``z_flat`` is not a vector of the length given by ``num_nodes_dict`` and
        ``latent_dims``.
    """
    expected = stacked_latent_numel(node_types, num_nodes_dict, latent_dims)
    if z_flat.ndim != 1 or int(z_flat.numel()) != expected:
        msg = f"z_flat must have shape ({expected},), got {tuple(z_flat.shape)}"
        raise ValueError(msg)
    slices = latent_type_slices_from_dims(node_types, num_nodes_dict, latent_dims)
    return {
        name: z_flat[slices[name]].reshape(
            int(num_nodes_dict[name]),
            int(latent_dims[name]),
        )
        for name in node_types
    }


def build_relgraph_convs(
    in_channels: int,
    hidden_channels: int,
    out_channels: int,
    num_layers: int,
    num_relations: int,
    *,
    normalization: RelationNormalization = "rgcn_in_degree",
    root_weight: bool = True,
) -> nn.ModuleList:
    """Create a stack of :class:`RelGraphConv` layers.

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
    num_relations : int
        Number of relations.
    normalization : {"rgcn_in_degree", "random_walk"}, optional
        Normalization per relation. Default is ``"rgcn_in_degree"``.
    root_weight : bool, optional
        Whether each layer adds a linear map of the node's own features. Default is
        ``True``.

    Returns
    -------
    nn.ModuleList
        The layers, in order.
    """
    convs: list[RelGraphConv] = []
    for layer_idx in range(num_layers):
        layer_in = in_channels if layer_idx == 0 else hidden_channels
        layer_out = out_channels if layer_idx == num_layers - 1 else hidden_channels
        convs.append(
            RelGraphConv(
                layer_in,
                layer_out,
                num_relations,
                normalization=normalization,
                root_weight=root_weight,
            )
        )
    return nn.ModuleList(convs)


class RelGraphConv(nn.Module):
    """Graph layer with one weight matrix per relation.

    Each relation averages over its own neighbors and applies its own matrix, as in
    R-GCN (Schlichtkrull et al., 2018, without weight sharing between relations). A
    linear map of the node's own features is added.

    Attributes
    ----------
    in_channels : int
        Number of input features per node.
    out_channels : int
        Number of output features per node.
    num_relations : int
        Number of relations.
    normalization : {"rgcn_in_degree", "random_walk"}
        How messages of a relation are divided by node degrees.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_relations: int,
        *,
        normalization: RelationNormalization = "rgcn_in_degree",
        root_weight: bool = True,
        bias: bool = True,
    ) -> None:
        """Create the layer.

        Parameters
        ----------
        in_channels : int
            Number of input features per node.
        out_channels : int
            Number of output features per node.
        num_relations : int
            Number of relations, at least 1.
        normalization : {"rgcn_in_degree", "random_walk"}, optional
            Normalization per relation. Default is ``"rgcn_in_degree"``, which divides
            by the number of incoming edges.
        root_weight : bool, optional
            Whether to add a linear map of the node's own features. Default is ``True``.
        bias : bool, optional
            Whether to add a learned constant. Default is ``True``.

        Raises
        ------
        ValueError
            If a size is not positive or ``normalization`` is unknown.
        """
        super().__init__()
        validate_positive_dims(
            in_channels=in_channels,
            out_channels=out_channels,
            num_relations=num_relations,
        )
        _validate_normalization(normalization)

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_relations = num_relations
        self.normalization: RelationNormalization = normalization
        self.root_weight = root_weight

        self.weight = nn.Parameter(
            torch.empty(num_relations, in_channels, out_channels)
        )
        if root_weight:
            self.root = nn.Linear(in_channels, out_channels, bias=False)
        else:
            self.root = None
        if bias:
            self.bias = nn.Parameter(torch.empty(out_channels))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Draw new initial weights."""
        for relation_idx in range(self.num_relations):
            nn.init.xavier_uniform_(self.weight[relation_idx])
        if self.root is not None:
            self.root.reset_parameters()
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(
        self,
        x: Tensor,
        edge_indices: Sequence[Tensor],
        edge_weights: Sequence[Tensor | None] | None = None,
    ) -> Tensor:
        """Apply the layer.

        Parameters
        ----------
        x : Tensor
            Node features with shape ``(num_nodes, in_channels)``.
        edge_indices : sequence of Tensor
            One edge tensor ``(2, num_edges_r)`` per relation.
        edge_weights : sequence of Tensor or None, optional
            Weights per relation. ``None`` means no weights.

        Returns
        -------
        Tensor
            Features with shape ``(num_nodes, out_channels)``.

        Raises
        ------
        ValueError
            If ``x`` has the wrong shape or the number of relations does not match.
        """
        if x.ndim != 2:
            msg = (
                f"Expected x with shape (num_nodes, {self.in_channels}), "
                f"got {tuple(x.shape)}"
            )
            raise ValueError(msg)
        if x.shape[1] != self.in_channels:
            msg = (
                f"Expected in_channels={self.in_channels}, "
                f"got feature dimension {x.shape[1]}"
            )
            raise ValueError(msg)
        if len(edge_indices) != self.num_relations:
            msg = (
                f"Expected {self.num_relations} relation edge banks, "
                f"got {len(edge_indices)}"
            )
            raise ValueError(msg)
        if edge_weights is None:
            resolved_weights: list[Tensor | None] = [None] * self.num_relations
        else:
            if len(edge_weights) != self.num_relations:
                msg = (
                    f"Expected {self.num_relations} relation weight banks, "
                    f"got {len(edge_weights)}"
                )
                raise ValueError(msg)
            resolved_weights = list(edge_weights)

        if self.root is not None:
            out = self.root(x)
        else:
            out = x.new_zeros((x.size(0), self.out_channels))

        for relation_idx, edge_index in enumerate(edge_indices):
            transformed = x @ self.weight[relation_idx]
            out = out + relation_normalized_adjacency_matvec(
                edge_index,
                transformed,
                edge_weight=resolved_weights[relation_idx],
                num_nodes=x.size(0),
                normalization=self.normalization,
            )

        if self.bias is not None:
            out = out + self.bias
        return out


def _as_ordered_banks(
    bank: EdgeIndexBank | EdgeWeightBank,
    *,
    num_relations: int,
    kind: str,
) -> list:
    """Return the values of all relations as a list in a fixed order.

    Parameters
    ----------
    bank : sequence or mapping
        One tensor, or ``None``, per relation.
    num_relations : int
        Expected number of relations.
    kind : str
        Name used in error messages.

    Returns
    -------
    list
        List with ``num_relations`` entries.

    Raises
    ------
    ValueError
        If their number does not match.
    """
    if isinstance(bank, Mapping):
        keys = sorted(bank.keys(), key=repr)
        values = [bank[key] for key in keys]
    else:
        values = list(bank)
    if len(values) != num_relations:
        msg = f"Expected {num_relations} {kind} relation banks, got {len(values)}"
        raise ValueError(msg)
    return values


def resolve_multiplex_relation_inputs(
    x_or_data: Tensor | HeteroData,
    edge_index: EdgeIndexBank | None = None,
    edge_weight: EdgeWeightBank | None = None,
    *,
    num_relations: int,
) -> tuple[Tensor, list[Tensor], list[Tensor | None]]:
    """Return node features and the edges of each relation, for one node type.

    ``HeteroData`` must have exactly one node type. Its edge types are sorted by name,
    and the other arguments are ignored.

    Parameters
    ----------
    x_or_data : Tensor or HeteroData
        Snapshot or node features.
    edge_index : sequence/mapping of Tensor or None
        Edges per relation, for tensor input.
    edge_weight : sequence/mapping of Tensor or None, optional
        Weights per relation, for tensor input.
    num_relations : int
        Expected number of relations.

    Returns
    -------
    tuple
        Node features, a list of edge tensors, and a list of weights or ``None``.

    Raises
    ------
    ValueError
        If there are several node types, the number of relations does not match, or
        edges are missing.
    TypeError
        If ``x_or_data`` is neither a tensor nor ``HeteroData``.
    """
    if isinstance(x_or_data, HeteroData):
        node_types = tuple(x_or_data.node_types)
        if len(node_types) != 1:
            msg = (
                "RelGraphEncoder / RelGraphDecoder accept multiplex "
                f"HeteroData with exactly one node type; got {len(node_types)} "
                f"types {node_types!r}"
            )
            raise ValueError(msg)
        node_type = node_types[0]
        x = x_or_data[node_type].x
        if x is None:
            msg = f"HeteroData node type {node_type!r} is missing feature matrix x"
            raise ValueError(msg)
        edge_types = tuple(sorted(x_or_data.edge_types, key=repr))
        if len(edge_types) != num_relations:
            msg = (
                f"Expected {num_relations} edge types on HeteroData, "
                f"got {len(edge_types)}: {edge_types!r}"
            )
            raise ValueError(msg)
        edge_indices = [x_or_data[edge_type].edge_index for edge_type in edge_types]
        edge_weights: list[Tensor | None] = []
        for edge_type in edge_types:
            store = x_or_data[edge_type]
            edge_weights.append(store.get("edge_weight", None))
        return x, edge_indices, edge_weights

    if not isinstance(x_or_data, Tensor):
        msg = (
            "RelGraphEncoder / RelGraphDecoder expect Tensor or HeteroData "
            f"input, got {type(x_or_data).__name__}"
        )
        raise TypeError(msg)
    if edge_index is None:
        msg = (
            "edge_index relation banks are required when x_or_data is a tensor "
            "for RelGraphEncoder / RelGraphDecoder"
        )
        raise ValueError(msg)
    edge_indices = _as_ordered_banks(
        edge_index,
        num_relations=num_relations,
        kind="edge_index",
    )
    if edge_weight is None:
        edge_weights = [None] * num_relations
    else:
        edge_weights = _as_ordered_banks(
            edge_weight,
            num_relations=num_relations,
            kind="edge_weight",
        )
    return x_or_data, edge_indices, edge_weights


def _normalize_typed_channels(
    channels: TypedChannels,
    node_types: Sequence[str] | None,
    *,
    argument: str,
) -> tuple[dict[str, int], tuple[str, ...]]:
    """Check the number of features per node type.

    Parameters
    ----------
    channels : mapping of str to int
        Number of features per node type.
    node_types : sequence of str or None
        Node types, in order. Required.
    argument : str
        Argument name used in error messages.

    Returns
    -------
    tuple
        The checked mapping and the node types.

    Raises
    ------
    ValueError
        If ``node_types`` is missing or does not match the mapping, or a number is not
        positive.
    """
    assert isinstance(channels, Mapping)
    if node_types is None:
        msg = (
            f"node_types is required when {argument} is a mapping so the "
            "stacked type order is explicit; got "
            f"{argument} keys {sorted(channels)!r}"
        )
        raise ValueError(msg)
    resolved_types = tuple(str(name) for name in node_types)
    if len(set(resolved_types)) != len(resolved_types):
        msg = f"node_types must be unique; got {resolved_types!r}"
        raise ValueError(msg)
    if set(resolved_types) != set(channels):
        msg = (
            f"{argument} keys must match node_types "
            f"{list(resolved_types)!r}; got {sorted(channels)!r}"
        )
        raise ValueError(msg)
    widths = {name: int(channels[name]) for name in resolved_types}
    validate_positive_dims(**{f"{argument}[{name!r}]": widths[name] for name in widths})
    return widths, resolved_types


def _normalize_edge_type_order(
    edge_types: Sequence[Sequence[str]] | None,
    *,
    num_relations: int,
    required: bool = False,
) -> tuple[EdgeTypeTriple, ...] | None:
    """Check a list of edge types.

    Parameters
    ----------
    edge_types : sequence of sequence of str or None
        ``(source, relation, target)`` triples. ``None`` sorts the edge types of each
        snapshot by name.
    num_relations : int
        Expected number of relations.
    required : bool, optional
        Whether ``None`` is an error. Default is ``False``.

    Returns
    -------
    tuple of tuple of str, or None
        The checked triples.

    Raises
    ------
    ValueError
        If a triple is malformed or repeated, the number does not match, or the list is
        required and missing.
    """
    if edge_types is None:
        if required:
            msg = (
                "edge_types is required for typed relational modules so the "
                "relation-bank order matches the paired operator"
            )
            raise ValueError(msg)
        return None
    resolved: list[EdgeTypeTriple] = []
    for entry in edge_types:
        triple = tuple(str(part) for part in entry)
        if len(triple) != 3:
            msg = (
                "edge_types entries must be (src, rel, dst) triples; "
                f"got {tuple(entry)!r}"
            )
            raise ValueError(msg)
        if any(not part for part in triple):
            msg = "edge_types entries must use non-empty strings"
            raise ValueError(msg)
        resolved.append((triple[0], triple[1], triple[2]))
    if len(resolved) != num_relations:
        msg = (
            f"edge_types length ({len(resolved)}) must match "
            f"num_relations ({num_relations})"
        )
        raise ValueError(msg)
    if len(set(resolved)) != len(resolved):
        msg = f"edge_types must be unique; got {resolved!r}"
        raise ValueError(msg)
    return tuple(resolved)


def resolve_typed_relation_inputs(
    x_or_data: HeteroData | Mapping[str, Tensor],
    edge_index: EdgeIndexBank | None = None,
    edge_weight: EdgeWeightBank | None = None,
    *,
    node_types: Sequence[str],
    edge_types: Sequence[Sequence[str]] | None = None,
    num_relations: int,
) -> tuple[dict[str, Tensor], list[Tensor], list[Tensor | None], dict[str, int]]:
    """Return features and edges for several node types.

    Parameters
    ----------
    x_or_data : HeteroData or mapping of str to Tensor
        Snapshot, or features per node type. In the second case ``edge_index`` must
        number the nodes over all types.
    edge_index : sequence/mapping of Tensor or None, optional
        Edges per relation, for a mapping. Ignored for ``HeteroData``.
    edge_weight : sequence/mapping of Tensor or None, optional
        Weights per relation, for a mapping. Ignored for ``HeteroData``.
    node_types : sequence of str
        Node types, in the order in which they are stacked.
    edge_types : sequence of sequence of str or None, optional
        Edge types, in order. ``None`` sorts those of the snapshot by name.
    num_relations : int
        Expected number of relations.

    Returns
    -------
    tuple
        ``(features, edge_indices, edge_weights, num_nodes_dict)``. Edges number the
        nodes over all types.

    Raises
    ------
    ValueError
        If a type is missing, the number of relations does not match, or edges are
        missing.
    TypeError
        If ``x_or_data`` is neither ``HeteroData`` nor a mapping of tensors.
    """
    resolved_types = tuple(str(name) for name in node_types)
    if isinstance(x_or_data, HeteroData):
        num_nodes_dict = snapshot_num_nodes_dict(x_or_data, resolved_types)
        present = tuple(x_or_data.node_types)
        if len(present) != len(resolved_types):
            msg = (
                f"HeteroData has node types {sorted(present)!r} but the typed "
                f"module expects exactly {list(resolved_types)!r}"
            )
            raise ValueError(msg)
        ordered_edge_types = _normalize_edge_type_order(
            edge_types,
            num_relations=num_relations,
        )
        if ordered_edge_types is None:
            ordered_edge_types = tuple(sorted(x_or_data.edge_types, key=repr))
            if len(ordered_edge_types) != num_relations:
                msg = (
                    f"Expected {num_relations} edge types on HeteroData, "
                    f"got {len(ordered_edge_types)}: {ordered_edge_types!r}"
                )
                raise ValueError(msg)
        features = {name: x_or_data[name].x for name in resolved_types}
        edge_indices = global_relation_edge_indices(
            x_or_data,
            ordered_edge_types,
            resolved_types,
            num_nodes_dict,
        )
        edge_weights: list[Tensor | None] = [
            x_or_data[edge_type].get("edge_weight", None)
            for edge_type in ordered_edge_types
        ]
        return features, edge_indices, edge_weights, num_nodes_dict

    if not isinstance(x_or_data, Mapping):
        msg = (
            "typed RelGraphEncoder / RelGraphDecoder expect HeteroData or a "
            f"mapping of per-type tensors, got {type(x_or_data).__name__}"
        )
        raise TypeError(msg)
    features = {}
    num_nodes_dict = {}
    for name in resolved_types:
        if name not in x_or_data:
            msg = (
                f"typed feature mapping is missing node type {name!r}; "
                f"expected keys {list(resolved_types)!r}, "
                f"got {sorted(x_or_data)!r}"
            )
            raise ValueError(msg)
        block = x_or_data[name]
        if block.ndim != 2:
            msg = (
                f"typed feature mapping[{name!r}] must have shape "
                f"(num_nodes, width), got {tuple(block.shape)}"
            )
            raise ValueError(msg)
        features[name] = block
        num_nodes_dict[name] = int(block.shape[0])
    if edge_index is None:
        msg = (
            "edge_index relation banks are required when typed input is a "
            "feature mapping (banks must already use stacked global numbering)"
        )
        raise ValueError(msg)
    edge_indices = _as_ordered_banks(
        edge_index,
        num_relations=num_relations,
        kind="edge_index",
    )
    if edge_weight is None:
        edge_weights = [None] * num_relations
    else:
        edge_weights = _as_ordered_banks(
            edge_weight,
            num_relations=num_relations,
            kind="edge_weight",
        )
    return features, edge_indices, edge_weights, num_nodes_dict


def _resolve_relgraph_forward_inputs(
    x_or_data: Tensor | HeteroData,
    edge_index: EdgeIndexBank | None,
    edge_weight: EdgeWeightBank | None,
    *,
    num_relations: int,
) -> tuple[Tensor, list[Tensor], list[Tensor | None]]:
    """Return node features and the edges of each relation, for one node type.

    Parameters
    ----------
    x_or_data : Tensor or HeteroData
        Snapshot or node features.
    edge_index : sequence/mapping of Tensor or None
        Edges per relation, for tensor input.
    edge_weight : sequence/mapping of Tensor or None, optional
        Weights per relation, for tensor input.
    num_relations : int
        Expected number of relations.

    Returns
    -------
    tuple
        Node features, a list of edge tensors, and a list of weights or ``None``.
    """
    return resolve_multiplex_relation_inputs(
        x_or_data,
        edge_index,
        edge_weight,
        num_relations=num_relations,
    )


def _relgraph_message_passing(
    module: BaseGNNModule,
    x: Tensor,
    edge_indices: Sequence[Tensor],
    edge_weights: Sequence[Tensor | None],
) -> Tensor:
    """Apply the relational layers of an encoder or decoder.

    Parameters
    ----------
    module : BaseGNNModule
        Encoder or decoder that owns the layers.
    x : Tensor
        Node features with shape ``(num_nodes, channels)``.
    edge_indices : sequence of Tensor
        Edges per relation, in order.
    edge_weights : sequence of Tensor or None
        Weights per relation, in order.

    Returns
    -------
    Tensor
        Node features after the last layer.

    Raises
    ------
    ValueError
        If ``x`` has the wrong shape.
    TypeError
        If a layer is not a ``RelGraphConv``.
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
        if not isinstance(conv, RelGraphConv):
            msg = f"expected RelGraphConv in relgraph stack, got {type(conv).__name__}"
            raise TypeError(msg)
        x = conv(x, edge_indices, edge_weights)
        if layer_idx < len(module.convs) - 1:
            x = module.activation(x)
    return x


class RelGraphEncoder(BaseGNNModule):
    """Encoder for graphs with several edge types, and optionally several node types.

    Each layer has one weight matrix per edge type
    (:class:`~koopman_graph.nn.RelGraphConv`). Use it with
    :class:`~koopman_graph.nn.RelGraphDecoder` and ``koopman="hetero_graph"``.

    With several node types, a linear layer per type first maps the features to
    ``hidden_channels``. The graph layers that follow are shared by all types.

    Attributes
    ----------
    in_channels : int or dict of str to int
        Number of features per node, per type if there are several.
    in_channels_dict : dict of str to int or None
        Number of features per node type, or ``None`` with one type.
    hidden_channels : int
        Width between layers.
    latent_dim : int
        Number of latent coordinates per node.
    latent_dims : dict of str to int or None
        Number of latent coordinates per node type, if given.
    is_rectangular : bool
        ``True`` if node types have different latent widths.
    num_relations : int
        Number of edge types.
    node_types : tuple of str or None
        Node types in order, or ``None`` with one type.
    is_typed : bool
        ``True`` with several node types.
    edge_types : tuple of tuple of str or None
        Edge types in order. ``None`` sorts those of a snapshot by name.
    normalization : {"rgcn_in_degree", "random_walk"}
        How messages of a relation are divided by node degrees.
    root_weight : bool
        Whether each layer adds a linear map of the node's own features.
    """

    def __init__(
        self,
        in_channels: TypedChannels,
        hidden_channels: int,
        latent_dim: int,
        num_relations: int,
        *,
        num_layers: int = 2,
        activation: ActivationName = "relu",
        normalization: RelationNormalization = "rgcn_in_degree",
        root_weight: bool = True,
        node_types: Sequence[str] | None = None,
        edge_types: Sequence[Sequence[str]] | None = None,
        latent_dims: Mapping[str, int] | None = None,
    ) -> None:
        """Create the encoder.

        Parameters
        ----------
        in_channels : int or mapping of str to int
            Number of features per node. With several node types, a mapping from type to
            number.
        hidden_channels : int
            Width between layers.
        latent_dim : int
            Number of latent coordinates per node.
        num_relations : int
            Number of edge types, at least 1.
        num_layers : int, optional
            Number of layers. Default is ``2``.
        activation : {"relu", "sigmoid", "tanh"}, optional
            Activation between layers. Default is ``"relu"``.
        normalization : {"rgcn_in_degree", "random_walk"}, optional
            Normalization per relation. Default is ``"rgcn_in_degree"``, which divides
            by the number of incoming edges.
        root_weight : bool, optional
            Whether each layer adds a linear map of the node's own features. Default is
            ``True``.
        node_types : sequence of str or None, optional
            Node types, in order. Required if ``in_channels`` is a mapping.
        edge_types : sequence of sequence of str or None, optional
            ``(source, relation, target)`` triples, in order. Required with several node
            types, and the same as for the decoder and the operator. Otherwise ``None``
            sorts the edge types of the snapshot by name.
        latent_dims : mapping of str to int or None, optional
            Number of latent coordinates per node type, if the types differ.

        Raises
        ------
        ValueError
            If a size is not positive, ``normalization`` is unknown, or node and edge
            types are missing or inconsistent.
        """
        typed = isinstance(in_channels, Mapping)
        if typed:
            in_channels_dict, resolved_node_types = _normalize_typed_channels(
                in_channels,
                node_types,
                argument="in_channels",
            )
            first_layer_in = hidden_channels
        else:
            assert isinstance(in_channels, int)
            in_channels_dict = None
            resolved_node_types = (
                None if node_types is None else tuple(str(n) for n in node_types)
            )
            validate_positive_dims(in_channels=in_channels)
            first_layer_in = int(in_channels)
        validate_positive_dims(
            hidden_channels=hidden_channels,
            latent_dim=latent_dim,
            num_relations=num_relations,
            num_layers=num_layers,
        )
        _validate_normalization(normalization)
        resolved_edge_types = _normalize_edge_type_order(
            edge_types,
            num_relations=num_relations,
            required=typed,
        )
        resolved_latent_dims, is_rectangular = _resolve_relgraph_latent_dims(
            resolved_node_types,
            latent_dims,
            latent_dim=latent_dim,
            is_typed=typed,
        )
        conv_out = hidden_channels if is_rectangular else latent_dim

        self.in_channels = dict(in_channels) if typed else in_channels
        self.in_channels_dict = in_channels_dict
        self.hidden_channels = hidden_channels
        self.latent_dim = latent_dim
        self.latent_dims = resolved_latent_dims
        self.is_rectangular = is_rectangular
        self.num_relations = num_relations
        self.is_typed = typed
        self.node_types = resolved_node_types
        self.edge_types = resolved_edge_types
        self.normalization: RelationNormalization = normalization
        self.root_weight = root_weight

        super().__init__(
            input_channels=first_layer_in,
            input_dim_name="hidden_channels" if typed else "in_channels",
            num_layers=num_layers,
            activation=activation,
            convs=build_relgraph_convs(
                first_layer_in,
                hidden_channels,
                conv_out,
                num_layers,
                num_relations,
                normalization=normalization,
                root_weight=root_weight,
            ),
        )
        if in_channels_dict is not None:
            self.type_input = nn.ModuleDict(
                {
                    name: nn.Linear(width, hidden_channels)
                    for name, width in in_channels_dict.items()
                }
            )
        if is_rectangular:
            assert resolved_latent_dims is not None
            self.type_latent = nn.ModuleDict(
                {
                    name: nn.Linear(hidden_channels, width)
                    for name, width in resolved_latent_dims.items()
                }
            )

    def forward(
        self,
        x_or_data: Tensor | HeteroData | Mapping[str, Tensor],
        edge_index: EdgeIndexBank | None = None,
        edge_weight: EdgeWeightBank | None = None,
    ) -> Tensor:
        """Map node features to latent coordinates.

        Parameters
        ----------
        x_or_data : Tensor, HeteroData, or mapping of str to Tensor
            Snapshot, node features ``(num_nodes, in_channels)``, or features per node
            type.
        edge_index : sequence/mapping of Tensor or None, optional
            Edges per relation. Required for tensor input and ignored for
            ``HeteroData``. With several node types, nodes are numbered over all types.
        edge_weight : sequence/mapping of Tensor or None, optional
            Weights per relation. Ignored for ``HeteroData``.

        Returns
        -------
        Tensor
            Latent coordinates ``(num_nodes, latent_dim)``, in the order of
            :attr:`node_types`. If types have different widths, a vector of length ``Σ
            N_τ·d_τ``.
        """
        if self.is_typed:
            assert self.node_types is not None
            features, edge_indices, edge_weights, counts = (
                resolve_typed_relation_inputs(
                    x_or_data,  # type: ignore[arg-type]
                    edge_index,
                    edge_weight,
                    node_types=self.node_types,
                    edge_types=self.edge_types,
                    num_relations=self.num_relations,
                )
            )
            projected = [
                self.activation(self.type_input[name](features[name]))
                for name in self.node_types
            ]
            x = torch.cat(projected, dim=0)
            hidden = _relgraph_message_passing(
                self,
                x,
                edge_indices,
                edge_weights,
            )
            if not self.is_rectangular:
                return hidden
            assert self.latent_dims is not None
            slices = node_type_slices(self.node_types, counts)
            activated = self.activation(hidden)
            z_by_type = {
                name: self.type_latent[name](activated[slices[name]])
                for name in self.node_types
            }
            return _pack_relgraph_latents(
                self.node_types,
                z_by_type,
                counts,
                self.latent_dims,
            )

        x, edge_indices, edge_weights = _resolve_relgraph_forward_inputs(
            x_or_data,  # type: ignore[arg-type]
            edge_index,
            edge_weight,
            num_relations=self.num_relations,
        )
        return _relgraph_message_passing(self, x, edge_indices, edge_weights)


class RelGraphDecoder(BaseGNNModule):
    """Decoder for graphs with several edge types, and optionally several node types.

    Counterpart of :class:`~koopman_graph.nn.RelGraphEncoder`. With several node types,
    the graph layers are shared and a linear layer per type produces its features.

    Attributes
    ----------
    latent_dim : int
        Number of latent coordinates per node.
    latent_dims : dict of str to int or None
        Number of latent coordinates per node type, if given.
    is_rectangular : bool
        ``True`` if node types have different latent widths.
    hidden_channels : int
        Width between layers.
    out_channels : int or dict of str to int
        Number of features per node, per type if there are several.
    out_channels_dict : dict of str to int or None
        Number of features per node type, or ``None`` with one type.
    num_relations : int
        Number of edge types.
    node_types : tuple of str or None
        Node types in order, or ``None`` with one type.
    is_typed : bool
        ``True`` with several node types.
    edge_types : tuple of tuple of str or None
        Edge types in order, if given.
    normalization : {"rgcn_in_degree", "random_walk"}
        How messages of a relation are divided by node degrees.
    root_weight : bool
        Whether each layer adds a linear map of the node's own features.
    """

    def __init__(
        self,
        latent_dim: int,
        hidden_channels: int,
        out_channels: TypedChannels,
        num_relations: int,
        *,
        num_layers: int = 2,
        activation: ActivationName = "relu",
        normalization: RelationNormalization = "rgcn_in_degree",
        root_weight: bool = True,
        node_types: Sequence[str] | None = None,
        edge_types: Sequence[Sequence[str]] | None = None,
        latent_dims: Mapping[str, int] | None = None,
    ) -> None:
        """Create the decoder.

        Parameters
        ----------
        latent_dim : int
            Number of latent coordinates per node.
        hidden_channels : int
            Width between layers.
        out_channels : int or mapping of str to int
            Number of features per node. With several node types, a mapping from type to
            number.
        num_relations : int
            Number of edge types, at least 1.
        num_layers : int, optional
            Number of layers. Default is ``2``.
        activation : {"relu", "sigmoid", "tanh"}, optional
            Activation between layers. Default is ``"relu"``.
        normalization : {"rgcn_in_degree", "random_walk"}, optional
            Normalization per relation. Default is ``"rgcn_in_degree"``, which divides
            by the number of incoming edges.
        root_weight : bool, optional
            Whether each layer adds a linear map of the node's own features. Default is
            ``True``.
        node_types : sequence of str or None, optional
            Node types, in order. Required if ``out_channels`` is a mapping.
        edge_types : sequence of sequence of str or None, optional
            ``(source, relation, target)`` triples, in order. Required with several node
            types, and the same as for the encoder and the operator.
        latent_dims : mapping of str to int or None, optional
            Number of latent coordinates per node type, if the types differ.

        Raises
        ------
        ValueError
            If a size is not positive, ``normalization`` is unknown, or node and edge
            types are missing or inconsistent.
        """
        typed = isinstance(out_channels, Mapping)
        if typed:
            out_channels_dict, resolved_node_types = _normalize_typed_channels(
                out_channels,
                node_types,
                argument="out_channels",
            )
            final_layer_out = hidden_channels
        else:
            assert isinstance(out_channels, int)
            out_channels_dict = None
            resolved_node_types = (
                None if node_types is None else tuple(str(n) for n in node_types)
            )
            validate_positive_dims(out_channels=out_channels)
            final_layer_out = int(out_channels)
        validate_positive_dims(
            latent_dim=latent_dim,
            hidden_channels=hidden_channels,
            num_relations=num_relations,
            num_layers=num_layers,
        )
        _validate_normalization(normalization)
        resolved_edge_types = _normalize_edge_type_order(
            edge_types,
            num_relations=num_relations,
            required=typed,
        )
        resolved_latent_dims, is_rectangular = _resolve_relgraph_latent_dims(
            resolved_node_types,
            latent_dims,
            latent_dim=latent_dim,
            is_typed=typed,
        )
        conv_in = hidden_channels if is_rectangular else latent_dim

        self.latent_dim = latent_dim
        self.latent_dims = resolved_latent_dims
        self.is_rectangular = is_rectangular
        self.hidden_channels = hidden_channels
        self.out_channels = dict(out_channels) if typed else out_channels
        self.out_channels_dict = out_channels_dict
        self.num_relations = num_relations
        self.is_typed = typed
        self.node_types = resolved_node_types
        self.edge_types = resolved_edge_types
        self.normalization: RelationNormalization = normalization
        self.root_weight = root_weight

        super().__init__(
            input_channels=conv_in,
            input_dim_name=("hidden_channels" if is_rectangular else "latent_dim"),
            num_layers=num_layers,
            activation=activation,
            convs=build_relgraph_convs(
                conv_in,
                hidden_channels,
                final_layer_out,
                num_layers,
                num_relations,
                normalization=normalization,
                root_weight=root_weight,
            ),
        )
        if is_rectangular:
            assert resolved_latent_dims is not None
            self.type_latent_in = nn.ModuleDict(
                {
                    name: nn.Linear(width, hidden_channels)
                    for name, width in resolved_latent_dims.items()
                }
            )
        if out_channels_dict is not None:
            self.type_output = nn.ModuleDict(
                {
                    name: nn.Linear(hidden_channels, width)
                    for name, width in out_channels_dict.items()
                }
            )

    def forward(
        self,
        x_or_data: Tensor | HeteroData,
        edge_index: EdgeIndexBank | None = None,
        edge_weight: EdgeWeightBank | None = None,
        *,
        num_nodes_dict: Mapping[str, int] | None = None,
    ) -> Tensor | dict[str, Tensor]:
        """Map latent coordinates back to node features.

        Parameters
        ----------
        x_or_data : Tensor or HeteroData
            Latent coordinates in the format that the encoder returns. ``HeteroData``
            with one node type may hold them in ``x``.
        edge_index : sequence/mapping of Tensor or None, optional
            Edges per relation. Required for tensor input. With several node types,
            nodes are numbered over all types.
        edge_weight : sequence/mapping of Tensor or None, optional
            Weights per relation, for tensor input.
        num_nodes_dict : mapping of str to int or None, optional
            Number of nodes per type. Required with several node types.

        Returns
        -------
        Tensor or dict of str to Tensor
            Node features ``(num_nodes, out_channels)``. With several node types, one
            tensor per type.

        Raises
        ------
        ValueError
            If ``num_nodes_dict`` is missing with several node types or does not match
            the number of latent states, or if ``edge_index`` is missing for latent
            states of different sizes.
        TypeError
            If the latent dimension differs between node types and ``x_or_data`` is not
            a tensor.
        """
        if self.is_rectangular:
            assert self.node_types is not None
            assert self.latent_dims is not None
            if num_nodes_dict is None:
                msg = (
                    "num_nodes_dict is required for rectangular RelGraphDecoder "
                    f"(node_types={list(self.node_types)!r})"
                )
                raise ValueError(msg)
            if not isinstance(x_or_data, Tensor):
                msg = (
                    "rectangular RelGraphDecoder expects a flat latent Tensor; "
                    f"got {type(x_or_data).__name__}"
                )
                raise TypeError(msg)
            if edge_index is None:
                msg = "edge_index relation banks are required for rectangular decode"
                raise ValueError(msg)
            z_by_type = _unpack_relgraph_latents(
                x_or_data,
                self.node_types,
                num_nodes_dict,
                self.latent_dims,
            )
            projected = [
                self.activation(self.type_latent_in[name](z_by_type[name]))
                for name in self.node_types
            ]
            x = torch.cat(projected, dim=0)
            edge_indices = _as_ordered_banks(
                edge_index,
                num_relations=self.num_relations,
                kind="edge_index",
            )
            if edge_weight is None:
                edge_weights: list[Tensor | None] = [None] * self.num_relations
            else:
                edge_weights = _as_ordered_banks(
                    edge_weight,
                    num_relations=self.num_relations,
                    kind="edge_weight",
                )
            hidden = _relgraph_message_passing(
                self,
                x,
                edge_indices,
                edge_weights,
            )
            slices = node_type_slices(self.node_types, num_nodes_dict)
            activated = self.activation(hidden)
            return {
                name: self.type_output[name](activated[slices[name]])
                for name in self.node_types
            }

        x, edge_indices, edge_weights = _resolve_relgraph_forward_inputs(
            x_or_data,
            edge_index,
            edge_weight,
            num_relations=self.num_relations,
        )
        hidden = _relgraph_message_passing(self, x, edge_indices, edge_weights)
        if not self.is_typed:
            return hidden
        assert self.node_types is not None
        if num_nodes_dict is None:
            msg = (
                "num_nodes_dict is required for typed RelGraphDecoder "
                f"(node_types={list(self.node_types)!r}) so stacked latent rows "
                "can be routed to per-type output heads"
            )
            raise ValueError(msg)
        slices = node_type_slices(self.node_types, num_nodes_dict)
        total = sum(int(num_nodes_dict[name]) for name in self.node_types)
        if total != int(hidden.shape[0]):
            msg = (
                f"num_nodes_dict sums to {total} but the stacked latent block "
                f"has {int(hidden.shape[0])} rows"
            )
            raise ValueError(msg)
        activated = self.activation(hidden)
        return {
            name: self.type_output[name](activated[slices[name]])
            for name in self.node_types
        }


def _resolve_hgt_activation(name: ActivationName) -> nn.Module:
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


def _validate_heads_divisible(channels: int, heads: int, *, argument: str) -> None:
    """Raise an error unless a width is a multiple of the number of heads.

    Parameters
    ----------
    channels : int
        Width to check.
    heads : int
        Number of attention heads.
    argument : str
        Name used in the error message.

    Raises
    ------
    ValueError
        If ``heads`` is not positive or does not divide ``channels``.
    """
    validate_positive_dims(heads=heads)
    if channels % heads != 0:
        msg = (
            f"{argument} ({channels}) must be divisible by heads ({heads}) for HGTConv"
        )
        raise ValueError(msg)


def _validate_edge_types_cover_nodes(
    edge_types: Sequence[EdgeTypeTriple],
    node_types: Sequence[str],
) -> None:
    """Raise an error if an edge type refers to an unknown node type.

    Parameters
    ----------
    edge_types : sequence of (src, rel, dst)
        Edge types.
    node_types : sequence of str
        Known node types.

    Raises
    ------
    ValueError
        If a source or target is not in ``node_types``.
    """
    node_set = set(node_types)
    for src, rel, dst in edge_types:
        if src not in node_set or dst not in node_set:
            msg = (
                f"edge type {(src, rel, dst)!r} references a node type outside "
                f"node_types={list(node_types)!r}"
            )
            raise ValueError(msg)


def build_hgt_convs(
    in_channels: int,
    hidden_channels: int,
    out_channels: int,
    num_layers: int,
    metadata: tuple[list[str], list[EdgeTypeTriple]],
    *,
    heads: int = 1,
) -> nn.ModuleList:
    """Create a stack of attention layers for several node and edge types.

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
    metadata : tuple
        Pair of the list of node types and the list of edge types.
    heads : int, optional
        Number of attention heads per layer. Default is ``1``.

    Returns
    -------
    nn.ModuleList
        The :class:`~torch_geometric.nn.HGTConv` layers, in order.

    Raises
    ------
    ValueError
        If a size is invalid or not a multiple of ``heads``.
    """
    validate_positive_dims(
        in_channels=in_channels,
        hidden_channels=hidden_channels,
        out_channels=out_channels,
        num_layers=num_layers,
    )
    _validate_heads_divisible(in_channels, heads, argument="in_channels")
    _validate_heads_divisible(hidden_channels, heads, argument="hidden_channels")
    _validate_heads_divisible(out_channels, heads, argument="out_channels")
    convs: list[HGTConv] = []
    for layer_idx in range(num_layers):
        layer_in = in_channels if layer_idx == 0 else hidden_channels
        layer_out = out_channels if layer_idx == num_layers - 1 else hidden_channels
        convs.append(HGTConv(layer_in, layer_out, metadata, heads=heads))
    return nn.ModuleList(convs)


def resolve_hgt_typed_inputs(
    x_or_data: HeteroData | Mapping[str, Tensor],
    edge_index: Mapping[object, Tensor] | None = None,
    *,
    node_types: Sequence[str],
    edge_types: Sequence[EdgeTypeTriple],
) -> tuple[dict[str, Tensor], dict[EdgeTypeTriple, Tensor], dict[str, int]]:
    """Return features and edges for attention layers.

    Edges number the nodes within each type, as PyTorch Geometric does.

    Parameters
    ----------
    x_or_data : HeteroData or mapping of str to Tensor
        Snapshot, or features per node type.
    edge_index : mapping or None, optional
        Edges per ``(source, relation, target)``, for a mapping. Ignored for
        ``HeteroData``.
    node_types : sequence of str
        Node types, in the order in which they are stacked.
    edge_types : sequence of (src, rel, dst)
        Edge types.

    Returns
    -------
    tuple
        ``(features, edges, num_nodes_dict)``.

    Raises
    ------
    ValueError
        If a type is missing or a tensor has the wrong shape.
    TypeError
        If ``x_or_data`` is neither ``HeteroData`` nor a mapping.
    """
    resolved_types = tuple(str(name) for name in node_types)
    ordered_edges = tuple(
        (str(src), str(rel), str(dst)) for src, rel, dst in edge_types
    )
    if isinstance(x_or_data, HeteroData):
        num_nodes_dict = snapshot_num_nodes_dict(x_or_data, resolved_types)
        present = tuple(x_or_data.node_types)
        if set(present) != set(resolved_types):
            msg = (
                f"HeteroData has node types {sorted(present)!r} but the HGT "
                f"module expects exactly {list(resolved_types)!r}"
            )
            raise ValueError(msg)
        features = {name: x_or_data[name].x for name in resolved_types}
        for name, block in features.items():
            if block is None:
                msg = f"HeteroData node type {name!r} is missing feature matrix x"
                raise ValueError(msg)
        edge_index_dict: dict[EdgeTypeTriple, Tensor] = {}
        for edge_type in ordered_edges:
            if edge_type not in x_or_data.edge_types:
                msg = (
                    f"HeteroData is missing edge type {edge_type!r}; "
                    f"present={sorted(x_or_data.edge_types, key=repr)!r}"
                )
                raise ValueError(msg)
            edge_index_dict[edge_type] = x_or_data[edge_type].edge_index
        return features, edge_index_dict, num_nodes_dict

    if not isinstance(x_or_data, Mapping):
        msg = (
            "typed HGTEncoder / HGTDecoder expect HeteroData or a mapping of "
            f"per-type tensors, got {type(x_or_data).__name__}"
        )
        raise TypeError(msg)
    features = {}
    num_nodes_dict = {}
    for name in resolved_types:
        if name not in x_or_data:
            msg = (
                f"typed feature mapping is missing node type {name!r}; "
                f"expected keys {list(resolved_types)!r}, "
                f"got {sorted(x_or_data)!r}"
            )
            raise ValueError(msg)
        block = x_or_data[name]
        if block.ndim != 2:
            msg = (
                f"typed feature mapping[{name!r}] must have shape "
                f"(num_nodes, width), got {tuple(block.shape)}"
            )
            raise ValueError(msg)
        features[name] = block
        num_nodes_dict[name] = int(block.shape[0])
    if edge_index is None:
        msg = (
            "edge_index relation mapping is required when typed HGT input is a "
            "feature mapping (values must use type-local numbering)"
        )
        raise ValueError(msg)
    edge_index_dict = {}
    for edge_type in ordered_edges:
        edge_index_dict[edge_type] = _lookup_typed_edge_index(
            edge_index,
            edge_type,
            expected_keys=ordered_edges,
        )
    return features, edge_index_dict, num_nodes_dict


def _lookup_typed_edge_index(
    edge_index: Mapping[object, Tensor],
    edge_type: EdgeTypeTriple,
    *,
    expected_keys: Sequence[EdgeTypeTriple],
) -> Tensor:
    """Return the edges of one edge type from a mapping.

    Parameters
    ----------
    edge_index : mapping
        Edges per edge type.
    edge_type : (src, rel, dst)
        Edge type to look up.
    expected_keys : sequence of (src, rel, dst)
        All edge types, for the error message.

    Returns
    -------
    Tensor
        Edges with shape ``(2, num_edges)``.

    Raises
    ------
    ValueError
        If the edge type is missing.
    """
    if edge_type in edge_index:
        return edge_index[edge_type]
    for key, value in edge_index.items():
        try:
            key_triple = tuple(str(part) for part in key)  # type: ignore[arg-type]
        except TypeError:
            continue
        if len(key_triple) == 3 and key_triple == edge_type:
            return value
    msg = (
        f"edge_index mapping is missing edge type {edge_type!r}; "
        f"expected keys {list(expected_keys)!r}"
    )
    raise ValueError(msg)


def _stack_typed_latents(
    x_dict: Mapping[str, Tensor | None],
    node_types: Sequence[str],
) -> Tensor:
    """Stack the states of all node types into one matrix.

    Parameters
    ----------
    x_dict : mapping of str to Tensor or None
        State per node type, as returned by ``HGTConv``.
    node_types : sequence of str
        Node types, in order.

    Returns
    -------
    Tensor
        Matrix ``(N, d)`` in the order of ``node_types``.

    Raises
    ------
    ValueError
        If a type has no state, which happens when it receives no messages.
    """
    blocks: list[Tensor] = []
    for name in node_types:
        block = x_dict.get(name)
        if block is None:
            msg = (
                f"HGTConv produced no embedding for node type {name!r}; "
                "ensure the typed schema includes edges that deliver messages "
                "to every node type"
            )
            raise ValueError(msg)
        blocks.append(block)
    return torch.cat(blocks, dim=0)


def _hgt_root_lins(node_types: Sequence[str], widths: Sequence[int]) -> nn.ModuleList:
    """Create the linear maps of the nodes' own features, per layer and type.

    Parameters
    ----------
    node_types : sequence of str
        Node types.
    widths : sequence of int
        Width before each layer and after the last one.

    Returns
    -------
    nn.ModuleList
        One ``ModuleDict`` per layer.
    """
    return nn.ModuleList(
        nn.ModuleDict(
            {name: nn.Linear(width_in, width_out, bias=False) for name in node_types}
        )
        for width_in, width_out in pairwise(widths)
    )


def _hgt_message_passing(
    module: nn.Module,
    x_dict: dict[str, Tensor],
    edge_index_dict: dict[EdgeTypeTriple, Tensor],
) -> dict[str, Tensor]:
    """Apply the attention layers of an encoder or decoder.

    Parameters
    ----------
    module : nn.Module
        Encoder or decoder that owns the layers.
    x_dict : dict of str to Tensor
        Features per node type.
    edge_index_dict : dict of (src, rel, dst) to Tensor
        Edges per edge type, numbered within each type.

    Returns
    -------
    dict of str to Tensor
        Features per node type after the last layer.

    Raises
    ------
    ValueError
        If a layer returns nothing for one of the node types.
    """
    hidden = x_dict
    for layer_idx, conv in enumerate(module.convs):
        previous = hidden
        hidden = conv(previous, edge_index_dict)
        # Stop early with a clear message if a type received no messages.
        for name in module.node_types:
            if hidden.get(name) is None:
                msg = (
                    f"HGTConv layer {layer_idx} produced no embedding for "
                    f"node type {name!r}"
                )
                raise ValueError(msg)
        if module.root_weight:
            roots = module.root_lins[layer_idx]
            hidden = {
                name: hidden[name] + roots[name](previous[name])
                for name in module.node_types
            }
        if layer_idx < module.num_layers - 1:
            hidden = {
                name: module.activation(hidden[name]) for name in module.node_types
            }
    return {name: hidden[name] for name in module.node_types}


class HGTEncoder(nn.Module):
    """Encoder with attention for graphs with several node and edge types.

    Attention weights depend on the types of the two nodes and of the edge
    (Heterogeneous Graph Transformer; Hu et al., 2020;
    :class:`~torch_geometric.nn.HGTConv`). The output has the format of
    :class:`~koopman_graph.nn.RelGraphEncoder`: latent states of all types, stacked in
    the order of ``node_types``.

    :class:`~koopman_graph.model.GraphKoopmanModel` accepts only the ``RelGraph`` pair
    with ``koopman="hetero_graph"``, so use this class in your own encoding and decoding
    code.

    Attributes
    ----------
    in_channels : dict of str to int
        Number of features per node type.
    hidden_channels : int
        Width between layers.
    latent_dim : int
        Number of latent coordinates per node.
    node_types : tuple of str
        Node types, in order.
    edge_types : tuple of tuple of str
        ``(source, relation, target)`` triples, in order.
    num_relations : int
        Number of edge types.
    heads : int
        Number of attention heads per layer.
    """

    def __init__(
        self,
        in_channels: Mapping[str, int],
        hidden_channels: int,
        latent_dim: int,
        *,
        node_types: Sequence[str],
        edge_types: Sequence[Sequence[str]],
        num_layers: int = 2,
        heads: int = 1,
        activation: ActivationName = "relu",
        root_weight: bool = True,
    ) -> None:
        """Create the encoder.

        Parameters
        ----------
        in_channels : mapping of str to int
            Number of features per node type.
        hidden_channels : int
            Width between layers.
        latent_dim : int
            Number of latent coordinates per node.
        node_types : sequence of str
            Node types, in order.
        edge_types : sequence of sequence of str
            ``(source, relation, target)`` triples, in order.
        num_layers : int, optional
            Number of layers. Default is ``2``.
        heads : int, optional
            Number of attention heads. It must divide ``hidden_channels`` and
            ``latent_dim``. Default is ``1``.
        activation : {"relu", "sigmoid", "tanh"}, optional
            Activation between layers. Default is ``"relu"``.
        root_weight : bool, optional
            Whether each layer adds a linear map of the node's own features. Default is
            ``True``. ``HGTConv`` alone returns only what comes from the neighbors, so
            most of a node's own signal would be lost.

        Raises
        ------
        ValueError
            If node and edge types are inconsistent, or a width is not a multiple of
            ``heads``.
        """
        super().__init__()
        in_channels_dict, resolved_node_types = _normalize_typed_channels(
            in_channels,
            node_types,
            argument="in_channels",
        )
        validate_positive_dims(
            hidden_channels=hidden_channels,
            latent_dim=latent_dim,
            num_layers=num_layers,
        )
        resolved_edge_types = _normalize_edge_type_order(
            edge_types,
            num_relations=len(tuple(edge_types)),
            required=True,
        )
        assert resolved_edge_types is not None
        _validate_edge_types_cover_nodes(resolved_edge_types, resolved_node_types)
        _validate_heads_divisible(hidden_channels, heads, argument="hidden_channels")
        _validate_heads_divisible(latent_dim, heads, argument="latent_dim")

        self.in_channels = dict(in_channels_dict)
        self.in_channels_dict = in_channels_dict
        self.hidden_channels = hidden_channels
        self.latent_dim = latent_dim
        self.node_types = resolved_node_types
        self.edge_types = resolved_edge_types
        self.num_relations = len(resolved_edge_types)
        self.heads = heads
        self.num_layers = num_layers
        self.activation_name = activation
        self.activation = _resolve_hgt_activation(activation)
        self.is_typed = True
        self.root_weight = bool(root_weight)

        metadata = (
            list(resolved_node_types),
            list(resolved_edge_types),
        )
        self.type_input = nn.ModuleDict(
            {
                name: nn.Linear(width, hidden_channels)
                for name, width in in_channels_dict.items()
            }
        )
        self.convs = build_hgt_convs(
            hidden_channels,
            hidden_channels,
            latent_dim,
            num_layers,
            metadata,
            heads=heads,
        )
        if self.root_weight:
            self.root_lins = _hgt_root_lins(
                self.node_types,
                layer_channels(
                    hidden_channels, hidden_channels, latent_dim, num_layers
                ),
            )

    def forward(
        self,
        x_or_data: HeteroData | Mapping[str, Tensor],
        edge_index: Mapping[object, Tensor] | None = None,
        edge_weight: Mapping[object, Tensor | None] | None = None,
    ) -> Tensor:
        """Map node features to latent coordinates.

        Parameters
        ----------
        x_or_data : HeteroData or mapping of str to Tensor
            Snapshot, or features per node type.
        edge_index : mapping or None, optional
            Edges per edge type, numbered within each type. Ignored for ``HeteroData``.
        edge_weight : mapping or None, optional
            Ignored.

        Returns
        -------
        Tensor
            Latent coordinates ``(N, latent_dim)`` of all types, in the order of
            :attr:`node_types`.
        """
        del edge_weight  # HGTConv has no edge weights.
        features, edge_index_dict, _ = resolve_hgt_typed_inputs(
            x_or_data,
            edge_index,
            node_types=self.node_types,
            edge_types=self.edge_types,
        )
        projected = {
            name: self.activation(self.type_input[name](features[name]))
            for name in self.node_types
        }
        encoded = _hgt_message_passing(self, projected, edge_index_dict)
        return _stack_typed_latents(encoded, self.node_types)


class HGTDecoder(nn.Module):
    """Decoder with attention for graphs with several node and edge types.

    Counterpart of :class:`~koopman_graph.nn.HGTEncoder`. A linear layer per node type
    produces its features.

    Attributes
    ----------
    latent_dim : int
        Number of latent coordinates per node.
    hidden_channels : int
        Width between layers.
    out_channels : dict of str to int
        Number of features per node type.
    node_types : tuple of str
        Node types, in order.
    edge_types : tuple of tuple of str
        ``(source, relation, target)`` triples, in order.
    num_relations : int
        Number of edge types.
    heads : int
        Number of attention heads per layer.
    """

    def __init__(
        self,
        latent_dim: int,
        hidden_channels: int,
        out_channels: Mapping[str, int],
        *,
        node_types: Sequence[str],
        edge_types: Sequence[Sequence[str]],
        num_layers: int = 2,
        heads: int = 1,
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
        out_channels : mapping of str to int
            Number of features per node type.
        node_types : sequence of str
            Node types, in order.
        edge_types : sequence of sequence of str
            ``(source, relation, target)`` triples, in order.
        num_layers : int, optional
            Number of layers. Default is ``2``.
        heads : int, optional
            Number of attention heads. It must divide ``latent_dim`` and
            ``hidden_channels``. Default is ``1``.
        activation : {"relu", "sigmoid", "tanh"}, optional
            Activation after each layer. Default is ``"relu"``.
        root_weight : bool, optional
            Whether each layer adds a linear map of the node's own features. Default is
            ``True``. ``HGTConv`` alone returns only what comes from the neighbors, so
            most of a node's own signal would be lost.

        Raises
        ------
        ValueError
            If node and edge types are inconsistent, or a width is not a multiple of
            ``heads``.
        """
        super().__init__()
        out_channels_dict, resolved_node_types = _normalize_typed_channels(
            out_channels,
            node_types,
            argument="out_channels",
        )
        validate_positive_dims(
            latent_dim=latent_dim,
            hidden_channels=hidden_channels,
            num_layers=num_layers,
        )
        resolved_edge_types = _normalize_edge_type_order(
            edge_types,
            num_relations=len(tuple(edge_types)),
            required=True,
        )
        assert resolved_edge_types is not None
        _validate_edge_types_cover_nodes(resolved_edge_types, resolved_node_types)
        _validate_heads_divisible(latent_dim, heads, argument="latent_dim")
        _validate_heads_divisible(hidden_channels, heads, argument="hidden_channels")

        self.latent_dim = latent_dim
        self.hidden_channels = hidden_channels
        self.out_channels = dict(out_channels_dict)
        self.out_channels_dict = out_channels_dict
        self.node_types = resolved_node_types
        self.edge_types = resolved_edge_types
        self.num_relations = len(resolved_edge_types)
        self.heads = heads
        self.num_layers = num_layers
        self.activation_name = activation
        self.activation = _resolve_hgt_activation(activation)
        self.is_typed = True
        self.root_weight = bool(root_weight)

        metadata = (
            list(resolved_node_types),
            list(resolved_edge_types),
        )
        self.convs = build_hgt_convs(
            latent_dim,
            hidden_channels,
            hidden_channels,
            num_layers,
            metadata,
            heads=heads,
        )
        if self.root_weight:
            self.root_lins = _hgt_root_lins(
                self.node_types,
                layer_channels(
                    latent_dim, hidden_channels, hidden_channels, num_layers
                ),
            )
        self.type_output = nn.ModuleDict(
            {
                name: nn.Linear(hidden_channels, width)
                for name, width in out_channels_dict.items()
            }
        )

    def forward(
        self,
        z: Tensor,
        edge_index_or_data: HeteroData | Mapping[object, Tensor],
        edge_weight: Mapping[object, Tensor | None] | None = None,
        *,
        num_nodes_dict: Mapping[str, int] | None = None,
    ) -> dict[str, Tensor]:
        """Map latent coordinates back to node features.

        Parameters
        ----------
        z : Tensor
            Latent coordinates ``(N, latent_dim)`` of all types, in the order of
            :attr:`node_types`.
        edge_index_or_data : HeteroData or mapping
            Snapshot that supplies the edges, or edges per edge type, numbered within
            each type.
        edge_weight : mapping or None, optional
            Ignored.
        num_nodes_dict : mapping of str to int or None, optional
            Number of nodes per type. Required if the second argument is a mapping.

        Returns
        -------
        dict of str to Tensor
            Features ``(N_τ, F_τ)`` of each node type.

        Raises
        ------
        ValueError
            If ``num_nodes_dict`` is missing or does not match ``z``.
        """
        del edge_weight
        if isinstance(edge_index_or_data, HeteroData):
            resolved_counts = snapshot_num_nodes_dict(
                edge_index_or_data,
                self.node_types,
            )
            if num_nodes_dict is not None and dict(num_nodes_dict) != resolved_counts:
                msg = (
                    f"num_nodes_dict {dict(num_nodes_dict)!r} does not match "
                    f"HeteroData counts {resolved_counts!r}"
                )
                raise ValueError(msg)
            num_nodes_dict = resolved_counts
            _, edge_index_dict, _ = resolve_hgt_typed_inputs(
                edge_index_or_data,
                node_types=self.node_types,
                edge_types=self.edge_types,
            )
        else:
            if num_nodes_dict is None:
                msg = (
                    "num_nodes_dict is required for typed HGTDecoder when "
                    "topology is supplied as an edge_index mapping"
                )
                raise ValueError(msg)
            num_nodes_dict = {str(k): int(v) for k, v in num_nodes_dict.items()}
            dummy_features = {
                name: torch.zeros(
                    int(num_nodes_dict[name]),
                    self.latent_dim,
                    dtype=z.dtype,
                    device=z.device,
                )
                for name in self.node_types
            }
            _, edge_index_dict, _ = resolve_hgt_typed_inputs(
                dummy_features,
                edge_index_or_data,
                node_types=self.node_types,
                edge_types=self.edge_types,
            )

        slices = node_type_slices(self.node_types, num_nodes_dict)
        total = sum(int(num_nodes_dict[name]) for name in self.node_types)
        if z.ndim != 2 or z.shape[1] != self.latent_dim:
            msg = (
                f"z must have shape (num_nodes, latent_dim={self.latent_dim}); "
                f"got {tuple(z.shape)}"
            )
            raise ValueError(msg)
        if total != int(z.shape[0]):
            msg = (
                f"num_nodes_dict sums to {total} but the stacked latent block "
                f"has {int(z.shape[0])} rows"
            )
            raise ValueError(msg)
        x_dict = {name: z[slices[name]] for name in self.node_types}
        hidden = _hgt_message_passing(self, x_dict, edge_index_dict)
        activated = {name: self.activation(hidden[name]) for name in self.node_types}
        return {
            name: self.type_output[name](activated[name]) for name in self.node_types
        }
