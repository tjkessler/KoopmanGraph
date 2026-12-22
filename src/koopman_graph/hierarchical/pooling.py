"""Selection of nodes for a coarse graph, and interpolation back to the full graph.

The kept nodes have their original features and order. They are ranked by the pooling
layers of PyTorch Geometric with random weights that are not trained. With several edge
types, all edges count for the ranking; with several node types, each type is ranked on
its own.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor, nn
from torch_geometric.data import Data, HeteroData
from torch_geometric.nn import SAGPooling, TopKPooling
from torch_geometric.utils import subgraph

from koopman_graph.graph_utils import snapshot_edge_weight

PoolingKind = Literal["topk", "sag"]
PoolSchedule = Literal["per_snapshot", "hold_perm"]
EdgeTypeTriple = tuple[str, str, str]


@dataclass(frozen=True)
class PoolStep:
    """Result of one pooling step: the kept nodes and the coarse graph.

    Attributes
    ----------
    perm : Tensor
        Indices of the kept nodes in the finer graph, with shape ``(n_coarse,)``. With
        several node types, those of the first type; ``typed_perms`` has all.
    num_fine : int
        Number of nodes of the finer graph. With several node types, of the first type.
    edge_index : Tensor
        Edges of the coarse graph. With several edge types, all of them together. With
        several node types use ``relation_edge_indices``; this is then the finer graph
        within the first type.
    edge_weight : Tensor or None
        Weights of these edges.
    relation_edge_indices : tuple of Tensor or None
        Coarse edges per relation. ``None`` with a single edge type.
    relation_edge_weights : tuple of Tensor or None, or None
        Their weights.
    typed_node_types : tuple of str or None
        Node types in order. ``None`` with a single type.
    typed_perms : tuple of Tensor or None
        Indices of the kept nodes per type.
    typed_num_fine : tuple of int or None
        Number of nodes of the finer graph per type.
    fine_edge_index : Tensor or None
        Edges of the finer graph, used to interpolate dropped nodes. With several edge
        types, all of them together.
    fine_edge_weight : Tensor or None
        Weights of these edges.
    typed_fine_edge_indices : tuple of Tensor or None
        Edges of the finer graph within each node type.
    """

    perm: Tensor
    num_fine: int
    edge_index: Tensor
    edge_weight: Tensor | None
    relation_edge_indices: tuple[Tensor, ...] | None = None
    relation_edge_weights: tuple[Tensor | None, ...] | None = None
    typed_node_types: tuple[str, ...] | None = None
    typed_perms: tuple[Tensor, ...] | None = None
    typed_num_fine: tuple[int, ...] | None = None
    fine_edge_index: Tensor | None = None
    fine_edge_weight: Tensor | None = None
    typed_fine_edge_indices: tuple[Tensor, ...] | None = None


def build_pool_layer(
    in_channels: int,
    ratio: float,
    *,
    pooling: PoolingKind = "topk",
) -> TopKPooling | SAGPooling:
    """Create a pooling layer.

    Parameters
    ----------
    in_channels : int
        Number of features per node, for the ranking.
    ratio : float
        Fraction of nodes to keep, in ``(0, 1]``. The number of nodes is rounded up.
    pooling : {"topk", "sag"}, optional
        Ranking by the node features (``"topk"``, default) or by a graph convolution
        (``"sag"``).

    Returns
    -------
    TopKPooling or SAGPooling
        The layer.

    Raises
    ------
    ValueError
        If ``ratio`` or ``pooling`` is invalid.

    Notes
    -----
    Called directly, a layer with ``ratio=1.0`` keeps one node, because PyTorch
    Geometric reads ratios from ``1`` up as a number of nodes.
    :func:`~koopman_graph.hierarchical.pooling.apply_pool_layer` keeps all nodes.
    """
    if not 0.0 < ratio <= 1.0:
        msg = f"pool ratio must be in (0, 1], got {ratio}"
        raise ValueError(msg)
    if pooling == "topk":
        return TopKPooling(in_channels, ratio=ratio)
    if pooling == "sag":
        return SAGPooling(in_channels, ratio=ratio)
    msg = f"pooling must be 'topk' or 'sag', got {pooling!r}"
    raise ValueError(msg)


def _is_identity_ratio(ratio: float | int) -> bool:
    """Return whether a ratio keeps every node.

    PyTorch Geometric reads the float ``1.0`` as one node, so this case is handled
    separately.

    Parameters
    ----------
    ratio : float or int
        Fraction of nodes to keep.

    Returns
    -------
    bool
        ``True`` if all nodes are kept.
    """
    return float(ratio) >= 1.0


def apply_pool_layer(
    layer: TopKPooling | SAGPooling,
    x: Tensor,
    edge_index: Tensor,
    edge_weight: Tensor | None = None,
    *,
    perm: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor | None, Tensor]:
    """Choose nodes with a pooling layer and return the coarse graph.

    Parameters
    ----------
    layer : TopKPooling or SAGPooling
        The pooling layer.
    x : Tensor
        Node features ``(N, F)``.
    edge_index : Tensor
        Edges ``(2, E)``.
    edge_weight : Tensor or None, optional
        Edge weights ``(E,)``.
    perm : Tensor or None, optional
        Nodes to keep. ``None`` (default) lets the layer choose.

    Returns
    -------
    tuple
        ``(x_coarse, edge_index_coarse, edge_weight_coarse, perm)``, where ``x_coarse =
        x[perm]`` and ``perm`` is ascending.

    Notes
    -----
    All nodes are kept if ``layer.ratio >= 1``. The scores of the layer are used for the
    choice only and do not scale the features.
    """
    ratio = getattr(layer, "ratio", None)
    if ratio is not None and _is_identity_ratio(ratio):
        perm = torch.arange(x.size(0), device=x.device, dtype=torch.long)
        return x, edge_index, edge_weight, perm

    if perm is None:
        # PyG returns ``perm`` in the order of the scores. Keep the node order instead.
        perm = layer(x, edge_index)[4].sort().values
    perm = perm.to(x.device)
    edge_c, weight_c = subgraph(
        perm,
        edge_index,
        edge_attr=edge_weight,
        relabel_nodes=True,
        num_nodes=x.size(0),
    )
    return x[perm], edge_c, weight_c, perm


def fill_dropped_nodes(
    features: Tensor,
    kept: Tensor,
    edge_index: Tensor,
    edge_weight: Tensor | None = None,
) -> Tensor:
    """Fill in the values of dropped nodes from the kept ones.

    A dropped node next to known nodes gets their mean, weighted by ``|edge weight|``.
    This is repeated, with filled nodes counted as known. Nodes without a path to a kept
    node get the mean of all kept nodes.

    Parameters
    ----------
    features : Tensor
        Features ``(N, F)``. Rows of dropped nodes are not read.
    kept : Tensor
        Boolean mask ``(N,)`` of the kept nodes.
    edge_index : Tensor
        Edges ``(2, E)``, used in both directions.
    edge_weight : Tensor or None, optional
        Edge weights ``(E,)``.

    Returns
    -------
    Tensor
        Features ``(N, F)`` without gaps.
    """
    source = torch.cat([edge_index[0], edge_index[1]])
    target = torch.cat([edge_index[1], edge_index[0]])
    if edge_weight is None:
        weight = features.new_ones(source.numel())
    else:
        weight = edge_weight.to(features.dtype).abs().repeat(2)
    known = kept
    filled = features
    while not bool(known.all()):
        use = known[source] & ~known[target]
        total = features.new_zeros(features.size(0))
        total = total.index_add(0, target[use], weight[use])
        reached = total > 0
        if not bool(reached.any()):
            break
        summed = torch.zeros_like(features).index_add(
            0, target[use], weight[use, None] * filled[source[use]]
        )
        mean = summed / total.where(reached, torch.ones_like(total)).unsqueeze(-1)
        filled = torch.where(reached.unsqueeze(-1), mean, filled)
        known = known | reached
    return torch.where(known.unsqueeze(-1), filled, features[kept].mean(dim=0))


def union_relation_edge_index(edge_indices: Sequence[Tensor]) -> Tensor:
    """Join the edges of all relations.

    Parameters
    ----------
    edge_indices : sequence of Tensor
        Edges ``(2, E_r)`` per relation.

    Returns
    -------
    Tensor
        Edges with shape ``(2, ΣE_r)``.
    """
    nonempty = [bank for bank in edge_indices if bank.numel() > 0]
    if not nonempty:
        device = edge_indices[0].device if edge_indices else torch.device("cpu")
        dtype = edge_indices[0].dtype if edge_indices else torch.long
        return torch.zeros(2, 0, dtype=dtype, device=device)
    return torch.cat(nonempty, dim=1)


def induce_relation_banks(
    perm: Tensor,
    num_fine: int,
    edge_indices: Sequence[Tensor],
    edge_weights: Sequence[Tensor | None] | None = None,
) -> tuple[tuple[Tensor, ...], tuple[Tensor | None, ...]]:
    """Return the edges of each relation among the kept nodes.

    Parameters
    ----------
    perm : Tensor
        Indices of the kept nodes ``(n_coarse,)``.
    num_fine : int
        Number of nodes before the selection.
    edge_indices : sequence of Tensor
        Edges per relation.
    edge_weights : sequence of Tensor or None, or None, optional
        Weights per relation.

    Returns
    -------
    tuple
        Edges and weights per relation of the coarse graph.
    """
    weights = (
        list(edge_weights) if edge_weights is not None else [None] * len(edge_indices)
    )
    coarse_indices: list[Tensor] = []
    coarse_weights: list[Tensor | None] = []
    for edge_index, edge_weight in zip(edge_indices, weights, strict=True):
        edge_c, edge_w = subgraph(
            perm,
            edge_index,
            edge_attr=edge_weight,
            relabel_nodes=True,
            num_nodes=num_fine,
        )
        coarse_indices.append(edge_c)
        coarse_weights.append(edge_w)
    return tuple(coarse_indices), tuple(coarse_weights)


def multiplex_snapshot_from_features(
    features: Tensor,
    *,
    node_type: str,
    edge_types: Sequence[EdgeTypeTriple],
    relation_edge_indices: Sequence[Tensor],
    relation_edge_weights: Sequence[Tensor | None] | None = None,
) -> HeteroData:
    """Create a snapshot with one node type and several edge types.

    Parameters
    ----------
    features : Tensor
        Node features ``(N, F)``.
    node_type : str
        Name of the node type, usually ``"node"``.
    edge_types : sequence of (src, rel, dst)
        Edge types, in order.
    relation_edge_indices : sequence of Tensor
        Edges per edge type, in the same order.
    relation_edge_weights : sequence of Tensor or None, or None, optional
        Weights per edge type.

    Returns
    -------
    HeteroData
        The snapshot.

    Raises
    ------
    ValueError
        If the numbers of edge types do not match.
    """
    if len(relation_edge_indices) != len(edge_types):
        msg = (
            f"expected {len(edge_types)} relation banks, "
            f"got {len(relation_edge_indices)}"
        )
        raise ValueError(msg)
    weights = (
        list(relation_edge_weights)
        if relation_edge_weights is not None
        else [None] * len(edge_types)
    )
    snap = HeteroData()
    snap[node_type].x = features
    for triple, edges, weight in zip(
        edge_types, relation_edge_indices, weights, strict=True
    ):
        snap[triple].edge_index = edges
        if weight is not None:
            snap[triple].edge_weight = weight
    return snap


def pool_features_with_steps(features: Tensor, steps: Sequence[PoolStep]) -> Data:
    """Reduce features to nodes that were chosen before.

    Parameters
    ----------
    features : Tensor
        Node features ``(N, F)``.
    steps : sequence of PoolStep
        Result of an earlier selection, from fine to coarse.

    Returns
    -------
    Data
        Coarse snapshot with the graph of the last step.

    Raises
    ------
    ValueError
        If ``steps`` is empty.
    """
    if len(steps) == 0:
        msg = "steps must contain at least one PoolStep"
        raise ValueError(msg)
    x = features
    for step in steps:
        x = x[step.perm]
    last = steps[-1]
    return snapshot_from_features(x, last.edge_index, last.edge_weight)


def pool_multiplex_features_with_steps(
    features: Tensor,
    steps: Sequence[PoolStep],
    *,
    node_type: str,
    edge_types: Sequence[EdgeTypeTriple],
) -> HeteroData:
    """Reduce features to nodes that were chosen before, with several edge types.

    Parameters
    ----------
    features : Tensor
        Node features ``(N, F)``.
    steps : sequence of PoolStep
        Result of an earlier selection, from fine to coarse, with edges per relation.
    node_type : str
        Name of the node type.
    edge_types : sequence of (src, rel, dst)
        Edge types, in order.

    Returns
    -------
    HeteroData
        Coarse snapshot.

    Raises
    ------
    ValueError
        If ``steps`` is empty or has no edges per relation.
    """
    if len(steps) == 0:
        msg = "steps must contain at least one PoolStep"
        raise ValueError(msg)
    x = features
    for step in steps:
        x = x[step.perm]
    last = steps[-1]
    if last.relation_edge_indices is None:
        msg = "hold_perm multiplex pooling requires relation banks on PoolStep"
        raise ValueError(msg)
    return multiplex_snapshot_from_features(
        x,
        node_type=node_type,
        edge_types=edge_types,
        relation_edge_indices=last.relation_edge_indices,
        relation_edge_weights=last.relation_edge_weights,
    )


def within_type_scoring_edge_index(
    edge_types: Sequence[EdgeTypeTriple],
    edge_indices: Sequence[Tensor],
    *,
    node_type: str,
) -> Tensor:
    """Join all edges that connect nodes of one type.

    Parameters
    ----------
    edge_types : sequence of (src, rel, dst)
        Edge types, in order.
    edge_indices : sequence of Tensor
        Edges per edge type.
    node_type : str
        The node type.

    Returns
    -------
    Tensor
        Edges with shape ``(2, E)``. There may be none.
    """
    banks = [
        bank
        for triple, bank in zip(edge_types, edge_indices, strict=True)
        if triple[0] == node_type and triple[2] == node_type
    ]
    return union_relation_edge_index(banks)


def _fine_to_coarse_map(perm: Tensor, num_fine: int) -> Tensor:
    """Return the position of each node after a selection.

    Parameters
    ----------
    perm : Tensor
        Indices of the kept nodes ``(n_coarse,)``.
    num_fine : int
        Number of nodes before the selection.

    Returns
    -------
    Tensor
        New index of each node, or ``-1`` for dropped ones.
    """
    mapping = torch.full(
        (num_fine,),
        -1,
        dtype=torch.long,
        device=perm.device,
    )
    mapping[perm] = torch.arange(perm.numel(), device=perm.device, dtype=torch.long)
    return mapping


def induce_typed_relation_banks(
    edge_types: Sequence[EdgeTypeTriple],
    edge_indices: Sequence[Tensor],
    edge_weights: Sequence[Tensor | None] | None,
    *,
    perms_by_type: dict[str, Tensor],
    num_fine_by_type: dict[str, int],
) -> tuple[tuple[Tensor, ...], tuple[Tensor | None, ...]]:
    """Return the edges of each relation among the kept nodes of several types.

    Sources and targets are renumbered with the selection of their own type.

    Parameters
    ----------
    edge_types : sequence of (src, rel, dst)
        Edge types, in order.
    edge_indices : sequence of Tensor
        Edges per edge type.
    edge_weights : sequence of Tensor or None, or None
        Weights per edge type.
    perms_by_type : dict of str to Tensor
        Indices of the kept nodes per type.
    num_fine_by_type : dict of str to int
        Number of nodes per type before the selection.

    Returns
    -------
    tuple
        Edges and weights per edge type of the coarse graph.

    Raises
    ------
    KeyError
        If a node type is missing.
    """
    weights = (
        list(edge_weights) if edge_weights is not None else [None] * len(edge_indices)
    )
    maps = {
        node_type: _fine_to_coarse_map(perm, num_fine_by_type[node_type])
        for node_type, perm in perms_by_type.items()
    }
    coarse_indices: list[Tensor] = []
    coarse_weights: list[Tensor | None] = []
    for triple, edge_index, edge_weight in zip(
        edge_types, edge_indices, weights, strict=True
    ):
        src_type, _rel, dst_type = triple
        src_map = maps[src_type]
        dst_map = maps[dst_type]
        if edge_index.numel() == 0:
            coarse_indices.append(edge_index)
            coarse_weights.append(edge_weight)
            continue
        src, dst = edge_index[0], edge_index[1]
        keep = (src_map[src] >= 0) & (dst_map[dst] >= 0)
        new_src = src_map[src[keep]]
        new_dst = dst_map[dst[keep]]
        coarse_indices.append(torch.stack([new_src, new_dst], dim=0))
        if edge_weight is None:
            coarse_weights.append(None)
        else:
            coarse_weights.append(edge_weight[keep])
    return tuple(coarse_indices), tuple(coarse_weights)


def typed_snapshot_from_features(
    features_by_type: dict[str, Tensor],
    *,
    node_types: Sequence[str],
    edge_types: Sequence[EdgeTypeTriple],
    relation_edge_indices: Sequence[Tensor],
    relation_edge_weights: Sequence[Tensor | None] | None = None,
) -> HeteroData:
    """Create a snapshot with several node types.

    Parameters
    ----------
    features_by_type : dict of str to Tensor
        Node features per type.
    node_types : sequence of str
        Node types, in order.
    edge_types : sequence of (src, rel, dst)
        Edge types, in order.
    relation_edge_indices : sequence of Tensor
        Edges per edge type, in the same order.
    relation_edge_weights : sequence of Tensor or None, or None, optional
        Weights per edge type.

    Returns
    -------
    HeteroData
        The snapshot.

    Raises
    ------
    ValueError
        If the numbers of edge types do not match.
    KeyError
        If the features of a type are missing.
    """
    if len(relation_edge_indices) != len(edge_types):
        msg = (
            f"expected {len(edge_types)} relation banks, "
            f"got {len(relation_edge_indices)}"
        )
        raise ValueError(msg)
    weights = (
        list(relation_edge_weights)
        if relation_edge_weights is not None
        else [None] * len(edge_types)
    )
    snap = HeteroData()
    for node_type in node_types:
        snap[node_type].x = features_by_type[node_type]
    for triple, edges, weight in zip(
        edge_types, relation_edge_indices, weights, strict=True
    ):
        snap[triple].edge_index = edges
        if weight is not None:
            snap[triple].edge_weight = weight
    return snap


def pool_typed_features_with_steps(
    features_by_type: dict[str, Tensor],
    steps: Sequence[PoolStep],
    *,
    node_types: Sequence[str],
    edge_types: Sequence[EdgeTypeTriple],
) -> HeteroData:
    """Reduce features to nodes that were chosen before, with several node types.

    Parameters
    ----------
    features_by_type : dict of str to Tensor
        Node features per type.
    steps : sequence of PoolStep
        Result of an earlier selection, from fine to coarse, with one selection per
        type.
    node_types : sequence of str
        Node types, in order.
    edge_types : sequence of (src, rel, dst)
        Edge types, in order.

    Returns
    -------
    HeteroData
        Coarse snapshot.

    Raises
    ------
    ValueError
        If ``steps`` is empty or was made for a single node type.
    """
    if len(steps) == 0:
        msg = "steps must contain at least one PoolStep"
        raise ValueError(msg)
    features = dict(features_by_type)
    for step in steps:
        if (
            step.typed_node_types is None
            or step.typed_perms is None
            or step.typed_num_fine is None
        ):
            msg = "hold_perm typed pooling requires typed perm fields on PoolStep"
            raise ValueError(msg)
        for node_type, perm in zip(
            step.typed_node_types, step.typed_perms, strict=True
        ):
            features[node_type] = features[node_type][perm]
    last = steps[-1]
    if last.relation_edge_indices is None:
        msg = "hold_perm typed pooling requires relation banks on PoolStep"
        raise ValueError(msg)
    return typed_snapshot_from_features(
        features,
        node_types=node_types,
        edge_types=edge_types,
        relation_edge_indices=last.relation_edge_indices,
        relation_edge_weights=last.relation_edge_weights,
    )


class ScatterUnpool(nn.Module):
    """Return from the coarse graph to the full graph.

    Kept nodes keep their values. Dropped nodes are interpolated with
    :func:`~koopman_graph.hierarchical.pooling.fill_dropped_nodes`, or set to zero
    without edges, and then pass through a linear map that starts as the identity.

    Attributes
    ----------
    channels : int
        Number of features per node.
    refine : nn.Linear or None
        The linear map for dropped nodes.
    """

    def __init__(self, channels: int, *, refine: bool = True) -> None:
        """Create the module.

        Parameters
        ----------
        channels : int
            Number of features per node.
        refine : bool, optional
            Whether to use the linear map for dropped nodes. Default is ``True``.
        """
        super().__init__()
        self.channels = channels
        if refine:
            linear = nn.Linear(channels, channels)
            nn.init.eye_(linear.weight)
            nn.init.zeros_(linear.bias)
            self.refine: nn.Linear | None = linear
        else:
            self.refine = None

    def forward(
        self,
        coarse_x: Tensor,
        perm: Tensor,
        num_fine: int,
        edge_index: Tensor | None = None,
        edge_weight: Tensor | None = None,
    ) -> Tensor:
        """Return the features of all nodes.

        Parameters
        ----------
        coarse_x : Tensor
            Features of the kept nodes ``(n_coarse, F)``.
        perm : Tensor
            Index of each of them in the full graph.
        num_fine : int
            Number of nodes of the full graph.
        edge_index : Tensor or None, optional
            Edges ``(2, E)`` of the full graph, for the interpolation.
        edge_weight : Tensor or None, optional
            Edge weights ``(E,)``.

        Returns
        -------
        Tensor
            Features ``(num_fine, F)``.
        """
        fine = coarse_x.new_zeros(num_fine, coarse_x.size(-1))
        fine[perm] = coarse_x
        kept = torch.zeros(num_fine, dtype=torch.bool, device=coarse_x.device)
        kept[perm] = True
        if bool(kept.all()):
            return fine
        if edge_index is not None:
            fine = fill_dropped_nodes(fine, kept, edge_index, edge_weight)
        if self.refine is not None:
            fine = torch.where(kept.unsqueeze(-1), fine, self.refine(fine))
        return fine


def pool_control(control: Tensor, perms: list[Tensor]) -> Tensor:
    """Reduce a control input to the kept nodes.

    Parameters
    ----------
    control : Tensor
        One input for the whole graph, ``(control_dim,)``, or one per node,
        ``(num_nodes, control_dim)``.
    perms : list of Tensor
        Indices of the kept nodes of every step, from fine to coarse.

    Returns
    -------
    Tensor
        The control input. An input for the whole graph is unchanged.

    Raises
    ------
    ValueError
        If ``control`` has another number of dimensions.
    """
    if control.ndim == 1:
        return control
    if control.ndim != 2:
        msg = (
            "control must have shape (control_dim,) or "
            f"(num_nodes, control_dim), got {tuple(control.shape)}"
        )
        raise ValueError(msg)
    out = control
    for perm in perms:
        out = out[perm]
    return out


def pool_control_sequence(
    control_inputs: Tensor,
    perms_per_step: list[list[Tensor]],
) -> Tensor:
    """Reduce the control inputs of a sequence to the kept nodes.

    Parameters
    ----------
    control_inputs : Tensor
        Inputs with shape ``(T, C)`` or ``(T, N, C)``.
    perms_per_step : list of list of Tensor
        Kept nodes for each of the ``T`` snapshots; see :func:`pool_control`.

    Returns
    -------
    Tensor
        Reduced inputs in the same format.

    Raises
    ------
    ValueError
        If ``control_inputs`` is not two- or three-dimensional, or if inputs per node
        come without one entry of ``perms_per_step`` per snapshot.
    """
    if control_inputs.ndim == 2:
        return control_inputs
    if control_inputs.ndim != 3:
        msg = (
            "control_inputs must have shape (T, C) or (T, N, C), "
            f"got {tuple(control_inputs.shape)}"
        )
        raise ValueError(msg)
    if len(perms_per_step) != control_inputs.shape[0]:
        msg = (
            f"expected {control_inputs.shape[0]} perm chains, got {len(perms_per_step)}"
        )
        raise ValueError(msg)
    pooled = [
        pool_control(control_inputs[t], perms_per_step[t])
        for t in range(control_inputs.shape[0])
    ]
    return torch.stack(pooled, dim=0)


def snapshot_from_features(
    features: Tensor,
    edge_index: Tensor,
    edge_weight: Tensor | None = None,
) -> Data:
    """Create a snapshot from tensors.

    Parameters
    ----------
    features : Tensor
        Node features.
    edge_index : Tensor
        Edges.
    edge_weight : Tensor or None, optional
        Edge weights.

    Returns
    -------
    Data
        The snapshot.
    """
    fields: dict[str, Tensor] = {"x": features, "edge_index": edge_index}
    if edge_weight is not None:
        fields["edge_weight"] = edge_weight
    return Data(**fields)


def filter_subgraph(
    edge_index: Tensor,
    node_mask: Tensor,
    edge_weight: Tensor | None = None,
) -> tuple[Tensor, Tensor | None]:
    """Return the edges among chosen nodes.

    Parameters
    ----------
    edge_index : Tensor
        Edges of the full graph.
    node_mask : Tensor
        Boolean mask of the chosen nodes.
    edge_weight : Tensor or None, optional
        Edge weights.

    Returns
    -------
    tuple
        Edges with new node numbers, and weights or ``None``.
    """
    edge_c, edge_w = subgraph(
        node_mask,
        edge_index,
        edge_attr=edge_weight,
        relabel_nodes=True,
        num_nodes=int(node_mask.numel()),
    )
    return edge_c, edge_w


def resolve_snapshot_inputs(
    graph: Tensor | Data,
    edge_index: Tensor | None = None,
    edge_weight: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor | None]:
    """Return features, edges, and weights of a snapshot or of tensors.

    Parameters
    ----------
    graph : Tensor or Data
        Snapshot or node features.
    edge_index : Tensor or None, optional
        Edges. Required for tensor input.
    edge_weight : Tensor or None, optional
        Edge weights, for tensor input.

    Returns
    -------
    tuple
        ``(x, edge_index, edge_weight)``.

    Raises
    ------
    ValueError
        If edges are missing for tensor input.
    """
    if isinstance(graph, Data):
        if graph.x is None:
            msg = "graph snapshot must define node features x"
            raise ValueError(msg)
        return graph.x, graph.edge_index, snapshot_edge_weight(graph)
    if edge_index is None:
        msg = "edge_index is required when graph is a tensor"
        raise ValueError(msg)
    return graph, edge_index, edge_weight
