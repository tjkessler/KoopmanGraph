"""A model that forecasts a large graph on a smaller one."""

from __future__ import annotations

import copy
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import torch
from torch import Tensor, nn
from torch_geometric.data import Data, HeteroData

from koopman_graph.data import (
    GraphSnapshotSequence,
    HeteroGraphSnapshotSequence,
    MultiTrajectory,
)
from koopman_graph.data.sampling import as_trajectory_list
from koopman_graph.hierarchical.pooling import (
    PoolingKind,
    PoolSchedule,
    PoolStep,
    ScatterUnpool,
    apply_pool_layer,
    build_pool_layer,
    induce_relation_banks,
    induce_typed_relation_banks,
    multiplex_snapshot_from_features,
    pool_control,
    pool_control_sequence,
    pool_features_with_steps,
    pool_multiplex_features_with_steps,
    pool_typed_features_with_steps,
    resolve_snapshot_inputs,
    snapshot_from_features,
    typed_snapshot_from_features,
    union_relation_edge_index,
    within_type_scoring_edge_index,
)
from koopman_graph.model import GraphKoopmanModel
from koopman_graph.training import FitHistory

SnapshotLike = Data | HeteroData
ReferenceSequence = GraphSnapshotSequence | HeteroGraphSnapshotSequence

ResolutionArg = Literal["fine", "coarse"] | int

_MANIFEST_NAME = "hierarchical_manifest.json"
_MODEL_NAME = "model.pt"
_WRAPPER_NAME = "wrapper.pt"


def _encoder_in_channels(model: GraphKoopmanModel) -> int:
    """Return the number of input features of the encoder.

    Parameters
    ----------
    model : GraphKoopmanModel
        Model with one node type.

    Returns
    -------
    int
        Number of features per node.

    Raises
    ------
    ValueError
        If the encoder does not state one positive number.
    """
    encoder = model.encoder
    in_channels = getattr(encoder, "in_channels", None)
    if isinstance(in_channels, int) and in_channels > 0:
        return in_channels
    msg = (
        "could not infer encoder.in_channels for hierarchical pooling; "
        "pass in_channels= explicitly"
    )
    raise ValueError(msg)


def _encoder_out_channels(model: GraphKoopmanModel) -> int:
    """Return the number of output features of the decoder.

    Parameters
    ----------
    model : GraphKoopmanModel
        Model with one node type.

    Returns
    -------
    int
        Number of features per node.

    Raises
    ------
    ValueError
        If the decoder does not state one positive number.
    """
    decoder = model.decoder
    out_channels = getattr(decoder, "out_channels", None)
    if isinstance(out_channels, int) and out_channels > 0:
        return out_channels
    msg = "could not infer decoder.out_channels for hierarchical unpooling"
    raise ValueError(msg)


def _channels_by_type(mapping: object, *, role: str) -> dict[str, int]:
    """Check a mapping from node type to number of features.

    Parameters
    ----------
    mapping : object
        Mapping to check.
    role : str
        Name used in the error message.

    Returns
    -------
    dict of str to int
        The checked mapping.

    Raises
    ------
    ValueError
        If the mapping is empty or has a number that is not positive.
    """
    if not isinstance(mapping, dict) or not mapping:
        msg = f"could not infer typed {role} for hierarchical pooling"
        raise ValueError(msg)
    out: dict[str, int] = {}
    for key, value in mapping.items():
        width = int(value)
        if width <= 0:
            msg = f"typed {role}[{key!r}] must be positive, got {width}"
            raise ValueError(msg)
        out[str(key)] = width
    return out


def _with_features_of(topology: SnapshotLike, template: SnapshotLike) -> SnapshotLike:
    """Return a graph with node features, taken from another snapshot if it has none.

    Only the edges of a future graph are used, but pooling needs features.

    Parameters
    ----------
    topology : Data or HeteroData
        Graph that may lack ``x``.
    template : Data or HeteroData
        Snapshot with the same nodes and with features.

    Returns
    -------
    Data or HeteroData
        ``topology`` itself, or a shallow copy with features.
    """
    if isinstance(topology, HeteroData):
        missing = [
            name
            for name in template.node_types
            if name not in topology.node_types or topology[name].get("x") is None
        ]
        if missing:
            topology = copy.copy(topology)
            for name in missing:
                topology[name].x = template[name].x
        return topology
    if topology.x is None:
        topology = copy.copy(topology)
        topology.x = template.x
    return topology


class HierarchicalGraphKoopmanModel(nn.Module):
    """Forecast a large graph from a fraction of its nodes.

    A fraction of the nodes is kept, together with the edges among them. The given model
    is trained on this coarse graph and forecasts it. Dropped nodes are then
    interpolated from kept neighbors, which can be much less accurate. The nodes are
    chosen by random weights that training does not change, so the choice does not adapt
    to your system.

    Before you use it, check that a :class:`~koopman_graph.model.GraphKoopmanModel` with
    sampled windows is really too slow, and compare the two on held-out data.

    Parameters
    ----------
    model : GraphKoopmanModel
        Model for the coarse graph.
    pool_ratios : sequence of float, optional
        Fraction of nodes to keep per level, each in ``(0, 1]``. Several values reduce
        the graph several times. Default is ``(0.5,)``.
    pooling : {"topk", "sag"}, optional
        How nodes are ranked: by their features (``"topk"``, default) or by a graph
        convolution (``"sag"``).
    in_channels : int or None, optional
        Number of features used for the ranking. Defaults to the input features of the
        encoder.
    refine_unpool : bool, optional
        Learn a linear correction of the interpolated values. It can fit an offset that
        holds only in the training data, so compare both settings on held-out data.
        Default is ``False``.
    pool_schedule : {"hold_perm", "per_snapshot"}, optional
        When nodes are chosen. ``"hold_perm"`` (default) chooses them once, from the
        first training snapshot, and uses them for every graph with the same number of
        nodes. ``"per_snapshot"`` chooses them for each forecast. :meth:`fit` then
        raises an error if the choice changes within a sequence, because a coarse node
        would stand for different nodes over time. Models with several edge types need
        ``"hold_perm"``.

    Notes
    -----
    ``pool_down(graph)[1]`` lists the kept nodes. :meth:`spectrum` refers to the coarse
    graph. A control input per node is reduced to the kept nodes.
    """

    def __init__(
        self,
        model: GraphKoopmanModel,
        *,
        pool_ratios: Sequence[float] = (0.5,),
        pooling: PoolingKind = "topk",
        in_channels: int | None = None,
        refine_unpool: bool = False,
        pool_schedule: PoolSchedule = "hold_perm",
    ) -> None:
        """Create the coarse selection around a model.

        Parameters
        ----------
        model : GraphKoopmanModel
            Model for the coarse graph.
        pool_ratios : sequence of float, optional
            Fraction of nodes to keep per level. Default is ``(0.5,)``.
        pooling : {"topk", "sag"}, optional
            How nodes are ranked. Default is ``"topk"``.
        in_channels : int or None, optional
            Number of features used for the ranking. ``None`` reads it from the encoder.
            Must be ``None`` with several node types.
        refine_unpool : bool, optional
            Learn a linear correction of the interpolated values. Default is ``False``.
        pool_schedule : {"hold_perm", "per_snapshot"}, optional
            When nodes are chosen. Default is ``"hold_perm"``.

        Raises
        ------
        ValueError
            If an option is invalid.
        TypeError
            If the node types of the model do not fit together.
        """
        super().__init__()
        uses_hetero = bool(getattr(model, "uses_hetero_koopman", False))
        uses_typed = uses_hetero and bool(getattr(model, "uses_typed_hetero", False))
        if len(pool_ratios) == 0:
            msg = "pool_ratios must contain at least one ratio"
            raise ValueError(msg)
        if pool_schedule not in ("per_snapshot", "hold_perm"):
            msg = (
                "pool_schedule must be 'per_snapshot' or 'hold_perm', "
                f"got {pool_schedule!r}"
            )
            raise ValueError(msg)
        self.model = model
        self._uses_hetero = uses_hetero
        self._uses_typed = uses_typed
        self._node_types: tuple[str, ...] = ()
        if uses_hetero:
            koopman = model.koopman
            node_types = tuple(str(t) for t in koopman.node_types)
            self._edge_types = tuple(
                (str(src), str(rel), str(dst)) for src, rel, dst in koopman.edge_types
            )
            if uses_typed:
                if len(node_types) < 2:
                    msg = (
                        "typed hierarchical pooling requires at least two node "
                        f"types; got {node_types!r}"
                    )
                    raise TypeError(msg)
                self._node_types = node_types
                self._node_type = ""
            else:
                if len(node_types) != 1:
                    msg = (
                        "multiplex hierarchical pooling requires exactly one "
                        f"node type; got {node_types!r}"
                    )
                    raise TypeError(msg)
                self._node_type = node_types[0]
                self._node_types = node_types
        else:
            self._node_type = ""
            self._edge_types = ()
        self.pool_ratios = tuple(float(r) for r in pool_ratios)
        self.pooling: PoolingKind = pooling
        self.pool_schedule: PoolSchedule = pool_schedule
        self.refine_unpool = bool(refine_unpool)
        # Selection made by fit: node counts per type, and one tuple of kept indices
        # (per type) for each level.
        self._held_num_nodes: tuple[int, ...] | None = None
        self._held_perms: tuple[tuple[Tensor, ...], ...] | None = None

        if uses_typed:
            if in_channels is not None:
                msg = (
                    "typed hierarchical pooling infers per-type channels from "
                    "the encoder; do not pass in_channels="
                )
                raise ValueError(msg)
            in_by_type = _channels_by_type(
                getattr(model.encoder, "in_channels", None),
                role="encoder.in_channels",
            )
            out_by_type = _channels_by_type(
                getattr(model.decoder, "out_channels", None),
                role="decoder.out_channels",
            )
            missing_in = set(self._node_types) - set(in_by_type)
            missing_out = set(self._node_types) - set(out_by_type)
            if missing_in or missing_out:
                msg = (
                    "typed encoder/decoder channels must cover all node types; "
                    f"missing in={sorted(missing_in)} out={sorted(missing_out)}"
                )
                raise ValueError(msg)
            self.in_channels_by_type = {
                node_type: in_by_type[node_type] for node_type in self._node_types
            }
            self.out_channels_by_type = {
                node_type: out_by_type[node_type] for node_type in self._node_types
            }
            # Not used with several node types, but saved with the model.
            self.in_channels = -1
            self.out_channels = -1
            self.pool_layers = nn.ModuleDict(
                {
                    node_type: nn.ModuleList(
                        [
                            build_pool_layer(
                                self.in_channels_by_type[node_type],
                                ratio,
                                pooling=pooling,
                            )
                            for ratio in self.pool_ratios
                        ]
                    )
                    for node_type in self._node_types
                }
            )
            self.unpool_layers = nn.ModuleDict(
                {
                    node_type: nn.ModuleList(
                        [
                            ScatterUnpool(
                                self.out_channels_by_type[node_type],
                                refine=refine_unpool,
                            )
                            for _ in self.pool_ratios
                        ]
                    )
                    for node_type in self._node_types
                }
            )
        else:
            self.in_channels_by_type = {}
            self.out_channels_by_type = {}
            channels = (
                _encoder_in_channels(model) if in_channels is None else in_channels
            )
            self.in_channels = channels
            out_channels = _encoder_out_channels(model)
            self.out_channels = out_channels
            self.pool_layers = nn.ModuleList(
                [
                    build_pool_layer(channels, ratio, pooling=pooling)
                    for ratio in self.pool_ratios
                ]
            )
            self.unpool_layers = nn.ModuleList(
                [
                    ScatterUnpool(out_channels, refine=refine_unpool)
                    for _ in self.pool_ratios
                ]
            )

    @property
    def n_levels(self) -> int:
        """Return how many times the graph is reduced.

        Returns
        -------
        int
            Length of ``pool_ratios``.
        """
        return len(self.pool_ratios)

    @property
    def control_dim(self) -> int:
        """Return the number of control inputs of the model.

        Returns
        -------
        int
            Number of control inputs.
        """
        return self.model.control_dim

    def pool_down(
        self,
        graph: Tensor | SnapshotLike,
        edge_index: Tensor | None = None,
        edge_weight: Tensor | None = None,
        *,
        selection: Sequence[PoolStep] | None = None,
    ) -> tuple[SnapshotLike, list[PoolStep]]:
        """Reduce a graph to the kept nodes.

        The kept nodes have their original features and order.

        Parameters
        ----------
        graph : Tensor, Data, or HeteroData
            Snapshot or node features. Models with several edge types need
            ``HeteroData``.
        edge_index, edge_weight : Tensor or None, optional
            Edges and weights, for tensor input.
        selection : sequence of PoolStep or None, optional
            Nodes to keep, from an earlier call. ``None`` uses those chosen in
            :meth:`fit` if the number of nodes is the same, and otherwise ranks the
            nodes of ``graph``.

        Returns
        -------
        tuple
            The coarse snapshot, and one :class:`PoolStep` per level, from fine to
            coarse.

        Raises
        ------
        TypeError
            If ``graph`` is ``HeteroData`` and the model has a single node and edge
            type, or the reverse.
        ValueError
            If ``selection`` was made for another number of nodes or levels, the graph
            lacks node features or a node or edge type of the model, or tensor input
            comes without ``edge_index``.
        """
        if self._uses_hetero:
            if not isinstance(graph, HeteroData):
                msg = (
                    "hetero hierarchical pool_down requires HeteroData; "
                    f"got {type(graph).__name__}"
                )
                raise TypeError(msg)
            if self._uses_typed:
                return self._pool_down_typed(graph, selection)
            return self._pool_down_multiplex(graph, selection)
        if isinstance(graph, HeteroData):
            msg = (
                "homogeneous HierarchicalGraphKoopmanModel cannot pool "
                "HeteroData snapshots"
            )
            raise TypeError(msg)
        assert isinstance(self.pool_layers, nn.ModuleList)
        x, edge_index, edge_weight = resolve_snapshot_inputs(
            graph, edge_index, edge_weight
        )
        perms = self._perms_to_keep((x.size(0),), selection)
        steps: list[PoolStep] = []
        for layer, (held,) in zip(self.pool_layers, perms, strict=True):
            num_fine, fine_index, fine_weight = x.size(0), edge_index, edge_weight
            x, edge_index, edge_weight, perm = apply_pool_layer(
                layer, x, edge_index, edge_weight, perm=held
            )
            steps.append(
                PoolStep(
                    perm=perm,
                    num_fine=num_fine,
                    edge_index=edge_index,
                    edge_weight=edge_weight,
                    fine_edge_index=fine_index,
                    fine_edge_weight=fine_weight,
                )
            )
        return snapshot_from_features(x, edge_index, edge_weight), steps

    def _perms_to_keep(
        self,
        num_nodes: tuple[int, ...],
        selection: Sequence[PoolStep] | None,
    ) -> Sequence[tuple[Tensor | None, ...]]:
        """Return the nodes to keep, if they are already decided.

        Parameters
        ----------
        num_nodes : tuple of int
            Number of nodes per type.
        selection : sequence of PoolStep or None
            Requested selection. ``None`` uses the stored one.

        Returns
        -------
        sequence of tuple
            For each level, the kept indices per type. ``None`` leaves the choice to the
            pooling layer.

        Raises
        ------
        ValueError
            If ``selection`` does not match the number of nodes or levels.
        """
        if selection is not None:
            if len(selection) != self.n_levels:
                msg = f"expected {self.n_levels} pool steps, got {len(selection)}"
                raise ValueError(msg)
            first = selection[0]
            selected_from = first.typed_num_fine or (first.num_fine,)
            if selected_from != num_nodes:
                msg = (
                    f"pool selection covers {selected_from} nodes but the graph "
                    f"has {num_nodes}"
                )
                raise ValueError(msg)
            return [step.typed_perms or (step.perm,) for step in selection]
        if (
            self.pool_schedule == "hold_perm"
            and self._held_perms is not None
            and self._held_num_nodes == num_nodes
        ):
            return self._held_perms
        return [(None,) * len(num_nodes)] * self.n_levels

    def _pool_down_multiplex(
        self,
        graph: HeteroData,
        selection: Sequence[PoolStep] | None = None,
    ) -> tuple[HeteroData, list[PoolStep]]:
        """Reduce a snapshot with several edge types.

        Parameters
        ----------
        graph : HeteroData
            Snapshot with one node type.
        selection : sequence of PoolStep or None, optional
            Nodes to keep; see :meth:`pool_down`.

        Returns
        -------
        tuple
            The coarse snapshot, and one :class:`PoolStep` per level.

        Raises
        ------
        ValueError
            If ``graph`` has several node types, lacks an edge type of the model, or has
            no node features.
        """
        if len(tuple(graph.node_types)) != 1:
            msg = (
                "multiplex hierarchical pooling requires exactly one node "
                f"type; got {tuple(graph.node_types)!r}"
            )
            raise ValueError(msg)
        present = {tuple(edge_type) for edge_type in graph.edge_types}
        edge_indices: list[Tensor] = []
        edge_weights: list[Tensor | None] = []
        for triple in self._edge_types:
            if triple not in present:
                msg = (
                    f"HeteroData snapshot is missing edge type {triple!r}; "
                    f"present edge types are {sorted(present)!r}"
                )
                raise ValueError(msg)
            edge_indices.append(graph[triple].edge_index)
            edge_weights.append(graph[triple].get("edge_weight", None))

        x = graph[self._node_type].x
        if x is None:
            msg = f"HeteroData node type {self._node_type!r} is missing features x"
            raise ValueError(msg)
        union_index = union_relation_edge_index(edge_indices)
        perms = self._perms_to_keep((x.size(0),), selection)
        steps: list[PoolStep] = []
        for layer, (held,) in zip(self.pool_layers, perms, strict=True):
            num_fine, fine_index = x.size(0), union_index
            x, union_index, _, perm = apply_pool_layer(layer, x, union_index, perm=held)
            rel_indices, rel_weights = induce_relation_banks(
                perm,
                num_fine,
                edge_indices,
                edge_weights,
            )
            edge_indices = list(rel_indices)
            edge_weights = list(rel_weights)
            steps.append(
                PoolStep(
                    perm=perm,
                    num_fine=num_fine,
                    edge_index=union_index,
                    edge_weight=None,
                    relation_edge_indices=rel_indices,
                    relation_edge_weights=rel_weights,
                    fine_edge_index=fine_index,
                )
            )
        coarse = multiplex_snapshot_from_features(
            x,
            node_type=self._node_type,
            edge_types=self._edge_types,
            relation_edge_indices=edge_indices,
            relation_edge_weights=edge_weights,
        )
        return coarse, steps

    def _pool_down_typed(
        self,
        graph: HeteroData,
        selection: Sequence[PoolStep] | None = None,
    ) -> tuple[HeteroData, list[PoolStep]]:
        """Reduce a snapshot with several node types.

        Parameters
        ----------
        graph : HeteroData
            Snapshot with several node types.
        selection : sequence of PoolStep or None, optional
            Nodes to keep; see :meth:`pool_down`.

        Returns
        -------
        tuple
            The coarse snapshot, and one :class:`PoolStep` per level.

        Raises
        ------
        ValueError
            If ``graph`` has other node types than the model, lacks one of its edge
            types, or has a node type without features.
        """
        present_nodes = {str(t) for t in graph.node_types}
        expected_nodes = set(self._node_types)
        if present_nodes != expected_nodes:
            msg = (
                "typed hierarchical pooling requires node types "
                f"{self._node_types!r}; snapshot has {sorted(present_nodes)!r}"
            )
            raise ValueError(msg)
        present_edges = {tuple(edge_type) for edge_type in graph.edge_types}
        edge_indices: list[Tensor] = []
        edge_weights: list[Tensor | None] = []
        for triple in self._edge_types:
            if triple not in present_edges:
                msg = (
                    f"HeteroData snapshot is missing edge type {triple!r}; "
                    f"present edge types are {sorted(present_edges)!r}"
                )
                raise ValueError(msg)
            edge_indices.append(graph[triple].edge_index)
            edge_weights.append(graph[triple].get("edge_weight", None))

        features: dict[str, Tensor] = {}
        for node_type in self._node_types:
            x = graph[node_type].x
            if x is None:
                msg = f"HeteroData node type {node_type!r} is missing features x"
                raise ValueError(msg)
            features[node_type] = x

        assert isinstance(self.pool_layers, nn.ModuleDict)
        perms = self._perms_to_keep(
            tuple(int(features[name].size(0)) for name in self._node_types), selection
        )
        steps: list[PoolStep] = []
        for level in range(self.n_levels):
            num_fine_by_type = {
                node_type: int(features[node_type].size(0))
                for node_type in self._node_types
            }
            perms_by_type: dict[str, Tensor] = {}
            fine_edges: list[Tensor] = []
            for node_type, held in zip(self._node_types, perms[level], strict=True):
                layer = self.pool_layers[node_type][level]
                scoring = within_type_scoring_edge_index(
                    self._edge_types,
                    edge_indices,
                    node_type=node_type,
                )
                fine_edges.append(scoring)
                x_c, _edge_c, _w_c, perm = apply_pool_layer(
                    layer, features[node_type], scoring, perm=held
                )
                features[node_type] = x_c
                perms_by_type[node_type] = perm
            rel_indices, rel_weights = induce_typed_relation_banks(
                self._edge_types,
                edge_indices,
                edge_weights,
                perms_by_type=perms_by_type,
                num_fine_by_type=num_fine_by_type,
            )
            edge_indices = list(rel_indices)
            edge_weights = list(rel_weights)
            first_type = self._node_types[0]
            steps.append(
                PoolStep(
                    perm=perms_by_type[first_type],
                    num_fine=num_fine_by_type[first_type],
                    edge_index=fine_edges[0],
                    edge_weight=None,
                    relation_edge_indices=rel_indices,
                    relation_edge_weights=rel_weights,
                    typed_node_types=self._node_types,
                    typed_perms=tuple(
                        perms_by_type[node_type] for node_type in self._node_types
                    ),
                    typed_num_fine=tuple(
                        num_fine_by_type[node_type] for node_type in self._node_types
                    ),
                    typed_fine_edge_indices=tuple(fine_edges),
                )
            )
        coarse = typed_snapshot_from_features(
            features,
            node_types=self._node_types,
            edge_types=self._edge_types,
            relation_edge_indices=edge_indices,
            relation_edge_weights=edge_weights,
        )
        return coarse, steps

    def unpool_up(
        self,
        coarse_x: Tensor | dict[str, Tensor],
        steps: Sequence[PoolStep],
        *,
        levels: int | None = None,
    ) -> Tensor | dict[str, Tensor]:
        """Return from the coarse graph toward the full graph.

        Parameters
        ----------
        coarse_x : Tensor or dict of str to Tensor
            Features on the coarse graph, per type if there are several.
        steps : sequence of PoolStep
            Result of :meth:`pool_down`, from fine to coarse.
        levels : int or None, optional
            Number of levels to undo. ``None`` returns to the full graph.

        Returns
        -------
        Tensor or dict of str to Tensor
            Features on the finer graph.

        Raises
        ------
        ValueError
            If ``steps`` does not have one entry per level, or ``levels`` is negative or
            above the number of levels.
        TypeError
            If ``coarse_x`` is not a dictionary for a model with several node types, or
            is a dictionary for another model.
        """
        if len(steps) != self.n_levels:
            msg = f"expected {self.n_levels} pool steps, got {len(steps)}"
            raise ValueError(msg)
        n_unpool = self.n_levels if levels is None else levels
        if n_unpool < 0 or n_unpool > self.n_levels:
            msg = f"levels must be in [0, {self.n_levels}], got {n_unpool}"
            raise ValueError(msg)
        if self._uses_typed:
            if not isinstance(coarse_x, dict):
                msg = (
                    "typed hierarchical unpool_up requires a "
                    "{node_type: features} mapping"
                )
                raise TypeError(msg)
            return self._unpool_up_typed(coarse_x, steps, levels=n_unpool)
        if isinstance(coarse_x, dict):
            msg = (
                "homogeneous/multiplex hierarchical unpool_up expects a "
                "feature Tensor, not a dict"
            )
            raise TypeError(msg)
        assert isinstance(self.unpool_layers, nn.ModuleList)
        x = coarse_x
        # Undo the last pooling step first.
        for offset in range(n_unpool):
            step = steps[-(offset + 1)]
            unpool = self.unpool_layers[-(offset + 1)]
            x = unpool(
                x,
                step.perm,
                step.num_fine,
                step.fine_edge_index,
                step.fine_edge_weight,
            )
        return x

    def _unpool_up_typed(
        self,
        coarse_by_type: dict[str, Tensor],
        steps: Sequence[PoolStep],
        *,
        levels: int,
    ) -> dict[str, Tensor]:
        """Return toward the full graph with several node types.

        Parameters
        ----------
        coarse_by_type : dict of str to Tensor
            Coarse features per type.
        steps : sequence of PoolStep
            Result of :meth:`pool_down`, from fine to coarse.
        levels : int
            Number of levels to undo.

        Returns
        -------
        dict of str to Tensor
            Features on the finer graph, per type.

        Raises
        ------
        ValueError
            If ``steps`` was made for a graph with one node type.
        """
        assert isinstance(self.unpool_layers, nn.ModuleDict)
        features = {
            node_type: coarse_by_type[node_type] for node_type in self._node_types
        }
        for offset in range(levels):
            step = steps[-(offset + 1)]
            if (
                step.typed_node_types is None
                or step.typed_perms is None
                or step.typed_num_fine is None
            ):
                msg = "typed unpool requires typed perm fields on PoolStep"
                raise ValueError(msg)
            fine_edges = step.typed_fine_edge_indices or (None,) * len(step.typed_perms)
            for node_type, perm, num_fine, edges in zip(
                step.typed_node_types,
                step.typed_perms,
                step.typed_num_fine,
                fine_edges,
                strict=True,
            ):
                unpool = self.unpool_layers[node_type][-(offset + 1)]
                features[node_type] = unpool(features[node_type], perm, num_fine, edges)
        return features

    def _perms(self, steps: Sequence[PoolStep]) -> list[Tensor]:
        """Return the kept nodes of every level.

        Parameters
        ----------
        steps : sequence of PoolStep
            Result of :meth:`pool_down`.

        Returns
        -------
        list of Tensor
            Kept indices per level.
        """
        return [step.perm for step in steps]

    def _pool_controls(
        self,
        controls: Sequence[Tensor] | None,
        steps: Sequence[PoolStep],
    ) -> list[Tensor] | None:
        """Reduce control inputs to the kept nodes.

        Parameters
        ----------
        controls : sequence of Tensor or None
            One control input per step, for the whole graph or per node.
        steps : sequence of PoolStep
            Result of :meth:`pool_down`.

        Returns
        -------
        list of Tensor or None
            Reduced inputs, or ``None`` without control.
        """
        if controls is None:
            return None
        perms = self._perms(steps)
        return [pool_control(control, perms) for control in controls]

    def _resolve_resolution(self, resolution: ResolutionArg) -> int:
        """Return how many levels to undo for a requested resolution.

        Parameters
        ----------
        resolution : {"fine", "coarse"} or int
            Requested resolution; see :meth:`predict`.

        Returns
        -------
        int
            Number of levels to undo.

        Raises
        ------
        ValueError
            If ``resolution`` is an unknown name or a number outside 0 to the number of
            levels.
        """
        if resolution == "coarse":
            return 0
        if resolution == "fine":
            return self.n_levels
        if isinstance(resolution, int):
            if resolution < 0 or resolution > self.n_levels:
                msg = (
                    f"resolution int must be in [0, {self.n_levels}] "
                    f"(0=coarse, {self.n_levels}=fine), got {resolution}"
                )
                raise ValueError(msg)
            return resolution
        msg = f"resolution must be 'fine', 'coarse', or int, got {resolution!r}"
        raise ValueError(msg)

    def spectrum(
        self,
        reference_graph: Tensor | Data,
        *,
        edge_index: Tensor | None = None,
        edge_weight: Tensor | None = None,
        delta_t: float | None = None,
    ) -> Any:
        """Return the spectrum of the model on the coarse graph.

        Parameters
        ----------
        reference_graph : Tensor, Data, or HeteroData
            Full graph, or node features ``(num_nodes, channels)``. It is reduced first.
        edge_index : Tensor or None, optional
            Edges ``(2, E)``. Required for tensor input.
        edge_weight : Tensor or None, optional
            Edge weights ``(E,)``.
        delta_t : float or None, optional
            For continuous models, the interval of the step map to analyze. ``None``
            analyzes the generator.

        Returns
        -------
        KoopmanSpectrum
            See :meth:`~koopman_graph.model.GraphKoopmanModel.spectrum`.
        """
        coarse, _steps = self.pool_down(
            reference_graph, edge_index=edge_index, edge_weight=edge_weight
        )
        if isinstance(coarse, HeteroData):
            counts = {name: int(coarse[name].x.size(0)) for name in self._node_types}
            banks = [coarse[triple] for triple in self._edge_types]
            return self.model.spectrum(
                delta_t=delta_t,
                num_nodes=sum(counts.values()),
                edge_indices=[bank.edge_index for bank in banks],
                edge_weights=[bank.get("edge_weight", None) for bank in banks],
                num_nodes_dict=counts if self._uses_typed else None,
            )
        return self.model.spectrum(
            delta_t=delta_t,
            edge_index=coarse.edge_index,
            num_nodes=int(coarse.x.size(0)),
            edge_weight=getattr(coarse, "edge_weight", None),
        )

    def predict(
        self,
        initial_graph: Tensor | SnapshotLike,
        steps: int,
        edge_index: Tensor | None = None,
        edge_weight: Tensor | None = None,
        controls: Sequence[Tensor] | None = None,
        future_topologies: Sequence[SnapshotLike] | None = None,
        future_presence: Tensor | None = None,
        history: Sequence[SnapshotLike] | None = None,
        *,
        resolution: ResolutionArg = "fine",
    ) -> list[SnapshotLike]:
        """Forecast on the coarse graph and return to the full graph.

        Parameters
        ----------
        initial_graph : Tensor, Data, or HeteroData
            Last observed snapshot of the full graph.
        steps : int
            Number of snapshots to forecast.
        edge_index, edge_weight : Tensor or None, optional
            Edges and weights, for tensor input.
        controls : sequence of Tensor or None, optional
            One control input per step, for the whole graph or per node of the full
            graph.
        future_topologies : sequence of Data or HeteroData or None, optional
            Known future edges of the full graph.
        future_presence : Tensor or None, optional
            Must be ``None``. Nodes that appear or disappear are not supported.
        history : sequence of Data or HeteroData or None, optional
            Snapshots before ``initial_graph``, for models with delays.
        resolution : {"fine", "coarse"} or int, optional
            ``"fine"`` (default) returns all nodes and ``"coarse"`` only the kept ones.
            A number undoes that many levels.

        Returns
        -------
        list of Data or HeteroData
            The forecasts. At ``"fine"`` resolution they have the edges of
            ``initial_graph``.

        Raises
        ------
        ValueError
            If ``future_presence`` is given, ``steps < 1``, ``resolution`` is unknown,
            or the graph does not fit the model; see :meth:`pool_down`.
        TypeError
            If the model has several edge types and the graph is not ``HeteroData``.
        """
        if future_presence is not None:
            msg = (
                "HierarchicalGraphKoopmanModel does not support future_presence; "
                "presence-mask hold is not defined across pool/unpool"
            )
            raise ValueError(msg)
        was_training = self.training
        self.eval()
        try:
            with torch.no_grad():
                if self._uses_hetero:
                    if self._uses_typed:
                        return self._predict_typed(
                            initial_graph,
                            steps,
                            controls=controls,
                            future_topologies=future_topologies,
                            history=history,
                            resolution=resolution,
                        )
                    return self._predict_multiplex(
                        initial_graph,
                        steps,
                        controls=controls,
                        future_topologies=future_topologies,
                        history=history,
                        resolution=resolution,
                    )
                fine_x, fine_edge, fine_weight = resolve_snapshot_inputs(
                    initial_graph,
                    edge_index,
                    edge_weight,  # type: ignore[arg-type]
                )
                fine_template = snapshot_from_features(fine_x, fine_edge, fine_weight)
                coarse, pool_steps = self.pool_down(fine_template)
                coarse_controls = self._pool_controls(controls, pool_steps)

                coarse_future: list[Data] | None = None
                if future_topologies is not None:
                    coarse_future = []
                    for topo in future_topologies:
                        pooled_topo, _ = self.pool_down(
                            _with_features_of(topo, fine_template),
                            selection=pool_steps,
                        )
                        assert isinstance(pooled_topo, Data)
                        coarse_future.append(
                            snapshot_from_features(
                                pooled_topo.x.new_zeros(pooled_topo.x.shape),
                                pooled_topo.edge_index,
                                getattr(pooled_topo, "edge_weight", None),
                            )
                        )

                coarse_history: list[Data] | None = None
                if history is not None:
                    coarse_history = []
                    for snap in history:
                        pooled, _ = self.pool_down(snap, selection=pool_steps)
                        assert isinstance(pooled, Data)
                        coarse_history.append(pooled)

                assert isinstance(coarse, Data)
                coarse_preds = self.model.predict(
                    coarse,
                    steps,
                    controls=coarse_controls,
                    future_topologies=coarse_future,
                    history=coarse_history,
                )

                n_unpool = self._resolve_resolution(resolution)
                if n_unpool == 0:
                    return list(coarse_preds)

                output: list[SnapshotLike] = []
                for pred in coarse_preds:
                    fine_feat = self.unpool_up(pred.x, pool_steps, levels=n_unpool)
                    if n_unpool == self.n_levels:
                        output.append(
                            snapshot_from_features(fine_feat, fine_edge, fine_weight)
                        )
                    else:
                        # The graph after ``n_levels - n_unpool`` pooling steps.
                        stop = self.n_levels - n_unpool
                        mid = pool_steps[stop - 1]
                        output.append(
                            snapshot_from_features(
                                fine_feat, mid.edge_index, mid.edge_weight
                            )
                        )
                return output
        finally:
            self.train(was_training)

    def _predict_multiplex(
        self,
        initial_graph: Tensor | SnapshotLike,
        steps: int,
        *,
        controls: Sequence[Tensor] | None,
        future_topologies: Sequence[SnapshotLike] | None,
        history: Sequence[SnapshotLike] | None,
        resolution: ResolutionArg,
    ) -> list[SnapshotLike]:
        """Forecast with several edge types.

        Parameters
        ----------
        initial_graph : HeteroData
            Last observed snapshot.
        steps : int
            Number of snapshots to forecast.
        controls : sequence of Tensor or None
            One control input per step.
        future_topologies : sequence of HeteroData or None
            Known future edges.
        history : sequence of HeteroData or None
            Earlier snapshots.
        resolution : {"fine", "coarse"} or int
            Requested resolution.

        Returns
        -------
        list of HeteroData
            The forecasts.

        Raises
        ------
        TypeError
            If ``initial_graph``, or an entry of ``future_topologies`` or ``history``,
            is not ``HeteroData``.
        RuntimeError
            If the edges of an intermediate level were not stored.
        """
        if not isinstance(initial_graph, HeteroData):
            msg = (
                "multiplex hierarchical predict requires a HeteroData origin; "
                f"got {type(initial_graph).__name__}"
            )
            raise TypeError(msg)
        fine_template = initial_graph
        coarse, pool_steps = self.pool_down(fine_template)
        coarse_controls = self._pool_controls(controls, pool_steps)

        coarse_future: list[HeteroData] | None = None
        if future_topologies is not None:
            coarse_future = []
            for topo in future_topologies:
                if not isinstance(topo, HeteroData):
                    msg = "future_topologies must be HeteroData for multiplex hetero"
                    raise TypeError(msg)
                pooled_topo, _ = self.pool_down(
                    _with_features_of(topo, fine_template), selection=pool_steps
                )
                assert isinstance(pooled_topo, HeteroData)
                zero = pooled_topo.clone()
                zero[self._node_type].x = pooled_topo[self._node_type].x.new_zeros(
                    pooled_topo[self._node_type].x.shape
                )
                coarse_future.append(zero)

        coarse_history: list[HeteroData] | None = None
        if history is not None:
            coarse_history = []
            for snap in history:
                if not isinstance(snap, HeteroData):
                    msg = "history must be HeteroData for multiplex hetero"
                    raise TypeError(msg)
                pooled, _ = self.pool_down(snap, selection=pool_steps)
                assert isinstance(pooled, HeteroData)
                coarse_history.append(pooled)

        assert isinstance(coarse, HeteroData)
        coarse_preds = self.model.predict(
            coarse,
            steps,
            controls=coarse_controls,
            future_topologies=coarse_future,
            history=coarse_history,
        )

        n_unpool = self._resolve_resolution(resolution)
        if n_unpool == 0:
            return list(coarse_preds)

        output: list[SnapshotLike] = []
        for pred in coarse_preds:
            assert isinstance(pred, HeteroData)
            fine_feat = self.unpool_up(
                pred[self._node_type].x,
                pool_steps,
                levels=n_unpool,
            )
            if n_unpool == self.n_levels:
                out = fine_template.clone()
                out[self._node_type].x = fine_feat
                output.append(out)
            else:
                stop = self.n_levels - n_unpool
                mid = pool_steps[stop - 1]
                if mid.relation_edge_indices is None:
                    msg = "intermediate multiplex unpool requires relation banks"
                    raise RuntimeError(msg)
                output.append(
                    multiplex_snapshot_from_features(
                        fine_feat,
                        node_type=self._node_type,
                        edge_types=self._edge_types,
                        relation_edge_indices=mid.relation_edge_indices,
                        relation_edge_weights=mid.relation_edge_weights,
                    )
                )
        return output

    def _predict_typed(
        self,
        initial_graph: Tensor | SnapshotLike,
        steps: int,
        *,
        controls: Sequence[Tensor] | None,
        future_topologies: Sequence[SnapshotLike] | None,
        history: Sequence[SnapshotLike] | None,
        resolution: ResolutionArg,
    ) -> list[SnapshotLike]:
        """Forecast with several node types.

        Parameters
        ----------
        initial_graph : HeteroData
            Last observed snapshot.
        steps : int
            Number of snapshots to forecast.
        controls : sequence of Tensor or None
            One control input per step.
        future_topologies : sequence of HeteroData or None
            Known future edges.
        history : sequence of HeteroData or None
            Earlier snapshots.
        resolution : {"fine", "coarse"} or int
            Requested resolution.

        Returns
        -------
        list of HeteroData
            The forecasts.

        Raises
        ------
        TypeError
            If ``initial_graph``, or an entry of ``future_topologies`` or ``history``,
            is not ``HeteroData``.
        RuntimeError
            If the edges of an intermediate level were not stored.
        """
        if not isinstance(initial_graph, HeteroData):
            msg = (
                "typed hierarchical predict requires a HeteroData origin; "
                f"got {type(initial_graph).__name__}"
            )
            raise TypeError(msg)
        fine_template = initial_graph
        coarse, pool_steps = self.pool_down(fine_template)
        coarse_controls = self._pool_controls(controls, pool_steps)

        coarse_future: list[HeteroData] | None = None
        if future_topologies is not None:
            coarse_future = []
            for topo in future_topologies:
                if not isinstance(topo, HeteroData):
                    msg = "future_topologies must be HeteroData for typed hetero"
                    raise TypeError(msg)
                pooled_topo, _ = self.pool_down(
                    _with_features_of(topo, fine_template), selection=pool_steps
                )
                assert isinstance(pooled_topo, HeteroData)
                zero = pooled_topo.clone()
                for node_type in self._node_types:
                    zero[node_type].x = pooled_topo[node_type].x.new_zeros(
                        pooled_topo[node_type].x.shape
                    )
                coarse_future.append(zero)

        coarse_history: list[HeteroData] | None = None
        if history is not None:
            coarse_history = []
            for snap in history:
                if not isinstance(snap, HeteroData):
                    msg = "history must be HeteroData for typed hetero"
                    raise TypeError(msg)
                pooled, _ = self.pool_down(snap, selection=pool_steps)
                assert isinstance(pooled, HeteroData)
                coarse_history.append(pooled)

        assert isinstance(coarse, HeteroData)
        coarse_preds = self.model.predict(
            coarse,
            steps,
            controls=coarse_controls,
            future_topologies=coarse_future,
            history=coarse_history,
        )

        n_unpool = self._resolve_resolution(resolution)
        if n_unpool == 0:
            return list(coarse_preds)

        output: list[SnapshotLike] = []
        for pred in coarse_preds:
            assert isinstance(pred, HeteroData)
            coarse_feats = {
                node_type: pred[node_type].x for node_type in self._node_types
            }
            fine_feats = self.unpool_up(coarse_feats, pool_steps, levels=n_unpool)
            assert isinstance(fine_feats, dict)
            if n_unpool == self.n_levels:
                out = fine_template.clone()
                for node_type in self._node_types:
                    out[node_type].x = fine_feats[node_type]
                output.append(out)
            else:
                stop = self.n_levels - n_unpool
                mid = pool_steps[stop - 1]
                if mid.relation_edge_indices is None:
                    msg = "intermediate typed unpool requires relation banks"
                    raise RuntimeError(msg)
                output.append(
                    typed_snapshot_from_features(
                        fine_feats,
                        node_types=self._node_types,
                        edge_types=self._edge_types,
                        relation_edge_indices=mid.relation_edge_indices,
                        relation_edge_weights=mid.relation_edge_weights,
                    )
                )
        return output

    def _snapshot_features(self, snap: SnapshotLike) -> Tensor:
        """Return the node features of a snapshot with one node type.

        Parameters
        ----------
        snap : Data or HeteroData
            The snapshot.

        Returns
        -------
        Tensor
            Node features.

        Raises
        ------
        ValueError
            If ``snap`` has no node features.
        """
        if isinstance(snap, HeteroData):
            features = snap[self._node_type].x
            if features is None:
                msg = (
                    f"HeteroData node type {self._node_type!r} is missing "
                    "feature matrix x"
                )
                raise ValueError(msg)
            return features
        if snap.x is None:
            msg = "hold_perm pooling requires snapshot.x"
            raise ValueError(msg)
        return snap.x

    def _typed_snapshot_features(self, snap: SnapshotLike) -> dict[str, Tensor]:
        """Return the node features per type.

        Parameters
        ----------
        snap : Data or HeteroData
            Snapshot with several node types.

        Returns
        -------
        dict of str to Tensor
            Features per node type.

        Raises
        ------
        TypeError
            If ``snap`` is not ``HeteroData``.
        ValueError
            If a node type has no features.
        """
        if not isinstance(snap, HeteroData):
            msg = "typed hierarchical fit requires HeteroData snapshots"
            raise TypeError(msg)
        features: dict[str, Tensor] = {}
        for node_type in self._node_types:
            x = snap[node_type].x
            if x is None:
                msg = f"HeteroData node type {node_type!r} is missing features x"
                raise ValueError(msg)
            features[node_type] = x
        return features

    def _pool_sequence(
        self,
        sequence: ReferenceSequence,
    ) -> tuple[ReferenceSequence, list[list[PoolStep]]]:
        """Reduce every snapshot of a sequence.

        With ``"hold_perm"`` the nodes chosen in the first snapshot are used throughout.
        Masks are reduced as well.

        Parameters
        ----------
        sequence : GraphSnapshotSequence or HeteroGraphSnapshotSequence
            Sequence on the full graph.

        Returns
        -------
        tuple
            The coarse sequence, and the pooling steps of every snapshot.

        Raises
        ------
        TypeError
            If ``sequence`` holds ``HeteroData`` and the model has a single node and
            edge type, or the reverse.
        ValueError
            If ``sequence`` is empty.
        """
        if self._uses_hetero and not isinstance(sequence, HeteroGraphSnapshotSequence):
            msg = "hetero hierarchical fit requires HeteroGraphSnapshotSequence"
            raise TypeError(msg)
        if not self._uses_hetero and isinstance(sequence, HeteroGraphSnapshotSequence):
            msg = "homogeneous hierarchical fit cannot use HeteroGraphSnapshotSequence"
            raise TypeError(msg)
        if sequence.num_timesteps < 1:
            msg = "sequence must contain at least one snapshot"
            raise ValueError(msg)

        coarse_snaps: list[SnapshotLike] = []
        all_steps: list[list[PoolStep]] = []
        if self.pool_schedule == "hold_perm":
            _, held_steps = self.pool_down(sequence[0])
            allow_dynamic_topology = sequence.allow_dynamic_topology
            for snap in sequence:
                if allow_dynamic_topology:
                    coarse, steps = self.pool_down(snap, selection=held_steps)
                    coarse_snaps.append(coarse)
                    all_steps.append(steps)
                    continue
                if self._uses_typed:
                    coarse_snaps.append(
                        pool_typed_features_with_steps(
                            self._typed_snapshot_features(snap),
                            held_steps,
                            node_types=self._node_types,
                            edge_types=self._edge_types,
                        )
                    )
                elif self._uses_hetero:
                    coarse_snaps.append(
                        pool_multiplex_features_with_steps(
                            self._snapshot_features(snap),
                            held_steps,
                            node_type=self._node_type,
                            edge_types=self._edge_types,
                        )
                    )
                else:
                    coarse_snaps.append(
                        pool_features_with_steps(
                            self._snapshot_features(snap), held_steps
                        )
                    )
                all_steps.append(held_steps)
        else:
            for snap in sequence:
                coarse, steps = self.pool_down(snap)
                coarse_snaps.append(coarse)
                all_steps.append(steps)
            # The chosen nodes, and with them the edges, can change over time.
            allow_dynamic_topology = True

        control_inputs = None
        if sequence.has_controls:
            assert sequence.control_inputs is not None
            perms = [self._perms(steps) for steps in all_steps]
            control_inputs = pool_control_sequence(sequence.control_inputs, perms)

        kwargs: dict[str, Any] = {
            "allow_dynamic_topology": allow_dynamic_topology,
        }
        if sequence.timestamps is not None:
            kwargs["timestamps"] = sequence.timestamps
        if getattr(sequence, "parameter_trajectory", None) is not None:
            kwargs["parameter_trajectory"] = sequence.parameter_trajectory
        for name in ("observation_masks", "presence_masks"):
            masks = getattr(sequence, name)
            if masks is not None:
                kwargs[name] = self._pool_masks(masks, all_steps)
        kwargs["allow_node_churn"] = sequence.allow_node_churn
        if self._uses_hetero:
            return (
                HeteroGraphSnapshotSequence(
                    coarse_snaps,  # type: ignore[arg-type]
                    control_inputs=control_inputs,
                    **kwargs,
                ),
                all_steps,
            )
        return (
            GraphSnapshotSequence(
                coarse_snaps,  # type: ignore[arg-type]
                control_inputs=control_inputs,
                **kwargs,
            ),
            all_steps,
        )

    def _pool_masks(
        self,
        masks: Tensor | dict[str, Tensor],
        all_steps: Sequence[Sequence[PoolStep]],
    ) -> Tensor | dict[str, Tensor]:
        """Reduce masks to the kept nodes.

        Parameters
        ----------
        masks : Tensor or dict of str to Tensor
            Masks ``(T, N)``, per node type if there are several.
        all_steps : sequence of sequence of PoolStep
            Pooling steps of every snapshot.

        Returns
        -------
        Tensor or dict of str to Tensor
            Reduced masks in the same format.
        """

        def reduce(mask: Tensor, position: int) -> Tensor:
            """Reduce the mask of one node type.

            Parameters
            ----------
            mask : Tensor
                Mask ``(T, N)``.
            position : int
                Position of the node type.

            Returns
            -------
            Tensor
                Reduced mask.
            """
            rows = []
            for row, steps in zip(mask, all_steps, strict=True):
                for step in steps:
                    row = row[(step.typed_perms or (step.perm,))[position]]
                rows.append(row)
            return torch.stack(rows)

        if isinstance(masks, Tensor):
            return reduce(masks, 0)
        return {
            node_type: reduce(masks[node_type], position)
            for position, node_type in enumerate(self._node_types)
        }

    def _fit_unpool(
        self,
        sequence: ReferenceSequence,
        all_steps: Sequence[Sequence[PoolStep]],
        *,
        epochs: int,
        lr: float,
    ) -> None:
        """Train the linear correction of dropped nodes.

        Parameters
        ----------
        sequence : GraphSnapshotSequence or HeteroGraphSnapshotSequence
            Training sequence on the full graph.
        all_steps : sequence of sequence of PoolStep
            Pooling steps of every snapshot.
        epochs : int
            Number of epochs.
        lr : float
            Learning rate.

        Raises
        ------
        ValueError
            If the model has several node types and ``all_steps`` was made for one.

        Notes
        -----
        Nothing happens if ``epochs`` is not positive or all nodes are kept.
        """
        if epochs <= 0 or len(self.unpool_layers) == 0:
            return
        if all(ratio >= 1.0 for ratio in self.pool_ratios):
            return
        params = list(self.unpool_layers.parameters())
        if not params:
            return
        opt = torch.optim.Adam(params, lr=lr)
        for _ in range(epochs):
            opt.zero_grad(set_to_none=True)
            if self._uses_typed:
                feats0 = self._typed_snapshot_features(sequence[0])
                loss = next(iter(feats0.values())).new_zeros(())
                for snap, steps in zip(sequence, all_steps, strict=True):
                    features = self._typed_snapshot_features(snap)
                    coarse = dict(features)
                    for step in steps:
                        if step.typed_node_types is None or step.typed_perms is None:
                            msg = (
                                "typed unpool fit requires typed perm fields "
                                "on PoolStep"
                            )
                            raise ValueError(msg)
                        for node_type, perm in zip(
                            step.typed_node_types, step.typed_perms, strict=True
                        ):
                            coarse[node_type] = coarse[node_type][perm]
                    recon = self.unpool_up(coarse, steps)
                    assert isinstance(recon, dict)
                    for node_type in self._node_types:
                        loss = loss + torch.mean(
                            (recon[node_type] - features[node_type]) ** 2
                        )
            else:
                loss = self._snapshot_features(sequence[0]).new_zeros(())
                for snap, steps in zip(sequence, all_steps, strict=True):
                    # Target: the features of all nodes, after reducing and restoring
                    # them.
                    x = self._snapshot_features(snap)
                    # The coarse features come from indexing, so no ranking is needed.
                    coarse_x = x
                    for step in steps:
                        coarse_x = coarse_x[step.perm]
                    recon = self.unpool_up(coarse_x, steps)
                    assert isinstance(recon, Tensor)
                    loss = loss + torch.mean((recon - x) ** 2)
            if not loss.requires_grad:
                return
            loss = loss / len(sequence)
            loss.backward()
            opt.step()

    def fit(
        self,
        sequence: ReferenceSequence,
        *,
        epochs: int = 100,
        lr: float = 1e-3,
        unpool_epochs: int | None = None,
        unpool_lr: float | None = None,
        **kwargs: Any,
    ) -> FitHistory:
        """Choose the nodes, train the model on them, and train the correction.

        The correction of dropped nodes is trained after the model, and only with
        ``refine_unpool=True``.

        Parameters
        ----------
        sequence : GraphSnapshotSequence or HeteroGraphSnapshotSequence
            Training sequence on the full graph.
        epochs : int, optional
            Epochs for the coarse model.
        lr : float, optional
            Learning rate for the coarse model. Default is ``1e-3``.
        unpool_epochs : int or None, optional
            Epochs for the correction. Defaults to ``max(5, epochs // 5)``.
        unpool_lr : float or None, optional
            Learning rate for the correction. Defaults to ``lr``.
        **kwargs
            More arguments of :meth:`~koopman_graph.model.GraphKoopmanModel.fit`. A
            ``validation_sequence`` is given on the full graph.

        Returns
        -------
        FitHistory
            Loss per epoch of the coarse model.

        Raises
        ------
        ValueError
            If ``pool_schedule="per_snapshot"`` chooses different nodes within a
            sequence or is used with several edge types, or if ``sampler`` is given.
        TypeError
            If ``sequence`` is heterogeneous and the model is not, or the reverse.
        """
        if kwargs.get("sampler") is not None:
            msg = (
                "hierarchical fit cannot use a sampler built on fine sequences; "
                "pass window_length= to window the pooled sequence"
            )
            raise ValueError(msg)
        if (
            self._uses_hetero
            and self.pool_schedule == "per_snapshot"
            and isinstance(sequence, HeteroGraphSnapshotSequence)
        ):
            msg = (
                "hetero hierarchical fit does not support "
                "pool_schedule='per_snapshot', which can select different nodes "
                "at every snapshot; use pool_schedule='hold_perm'"
            )
            raise ValueError(msg)

        was_training = self.training
        self.pool_layers.eval()
        self._held_num_nodes = self._held_perms = None
        try:
            with torch.no_grad():
                coarse_sequence, all_steps = self._pool_sequence(sequence)
                self._require_one_selection(all_steps)
                if self.pool_schedule == "hold_perm":
                    self._hold_selection(all_steps[0])
                for name in ("validation_sequence", "val_sequences"):
                    if kwargs.get(name) is None:
                        continue
                    pooled = []
                    for fine in as_trajectory_list(kwargs[name]):
                        coarse, val_steps = self._pool_sequence(fine)
                        self._require_one_selection(val_steps)
                        pooled.append(coarse)
                    if name == "val_sequences":
                        kwargs[name] = pooled
                    elif len(pooled) == 1:
                        kwargs[name] = pooled[0]
                    else:
                        kwargs[name] = MultiTrajectory(pooled)
            history = self.model.fit(coarse_sequence, epochs=epochs, lr=lr, **kwargs)
        finally:
            self.train(was_training)

        u_epochs = max(5, epochs // 5) if unpool_epochs is None else unpool_epochs
        u_lr = lr if unpool_lr is None else unpool_lr
        self._fit_unpool(sequence, all_steps, epochs=u_epochs, lr=u_lr)
        return history

    def _hold_selection(self, steps: Sequence[PoolStep]) -> None:
        """Store the chosen nodes for later calls.

        Parameters
        ----------
        steps : sequence of PoolStep
            Result of :meth:`pool_down`.
        """
        self._held_num_nodes = steps[0].typed_num_fine or (steps[0].num_fine,)
        self._held_perms = tuple(
            tuple(step.typed_perms or (step.perm,)) for step in steps
        )

    @staticmethod
    def _require_one_selection(all_steps: Sequence[Sequence[PoolStep]]) -> None:
        """Raise an error unless every snapshot keeps the same nodes.

        Parameters
        ----------
        all_steps : sequence of sequence of PoolStep
            Pooling steps of every snapshot.

        Raises
        ------
        ValueError
            If the kept nodes change.
        """
        for timestep, steps in enumerate(all_steps):
            for step, reference in zip(steps, all_steps[0], strict=True):
                if not torch.equal(step.perm, reference.perm):
                    msg = (
                        "pool_schedule='per_snapshot' keeps different nodes at "
                        f"snapshots 0 and {timestep}, so a coarse row does not "
                        "follow one node through time and cannot be fitted; use "
                        "pool_schedule='hold_perm'"
                    )
                    raise ValueError(msg)

    def save(self, directory: str | Path) -> None:
        """Save the model, the chosen nodes, and the correction.

        Parameters
        ----------
        directory : str or Path
            Directory to write to. It is created if missing.
        """
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)
        self.model.save(root / _MODEL_NAME)
        torch.save(
            {
                "pool_ratios": list(self.pool_ratios),
                "pooling": self.pooling,
                "pool_schedule": self.pool_schedule,
                "refine_unpool": self.refine_unpool,
                "held_num_nodes": self._held_num_nodes,
                "held_perms": self._held_perms,
                "in_channels": self.in_channels,
                "out_channels": self.out_channels,
                "pool_state_dict": self.pool_layers.state_dict(),
                "unpool_state_dict": self.unpool_layers.state_dict(),
            },
            root / _WRAPPER_NAME,
        )
        manifest: dict[str, Any] = {
            "kind": "HierarchicalGraphKoopmanModel",
            "model_file": _MODEL_NAME,
            "wrapper_file": _WRAPPER_NAME,
            "member_format": "GraphKoopmanModel.save",
            "pool_ratios": list(self.pool_ratios),
            "pooling": self.pooling,
            "pool_schedule": self.pool_schedule,
        }
        if self._uses_hetero:
            # All levels have the same edge types.
            manifest["node_types"] = list(self._node_types)
            manifest["edge_types"] = [list(triple) for triple in self._edge_types]
            manifest["hetero_mode"] = "typed" if self._uses_typed else "multiplex"
        (root / _MANIFEST_NAME).write_text(
            json.dumps(manifest, indent=2) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(
        cls,
        directory: str | Path,
        *,
        map_location: str | torch.device | None = None,
    ) -> HierarchicalGraphKoopmanModel:
        """Load a model written by :meth:`save`.

        Parameters
        ----------
        directory : str or Path
            The directory.
        map_location : str, device, or None, optional
            Device on which to place the weights.

        Returns
        -------
        HierarchicalGraphKoopmanModel
            The model.

        Raises
        ------
        FileNotFoundError
            If ``directory`` does not contain the manifest written by :meth:`save`.
        """
        root = Path(directory)
        manifest_path = root / _MANIFEST_NAME
        if not manifest_path.is_file():
            msg = f"hierarchical manifest not found: {manifest_path}"
            raise FileNotFoundError(msg)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        model = GraphKoopmanModel.load(
            root / manifest.get("model_file", _MODEL_NAME),
            map_location=map_location,
        )
        wrapper_path = root / manifest.get("wrapper_file", _WRAPPER_NAME)
        payload = torch.load(
            wrapper_path,
            map_location=map_location,
            weights_only=False,
        )
        in_channels = payload["in_channels"]
        # -1 marks models with several node types, whose widths follow from the model.
        if in_channels is not None and int(in_channels) < 0:
            in_channels = None
        inst = cls(
            model,
            pool_ratios=payload["pool_ratios"],
            pooling=payload["pooling"],
            in_channels=in_channels,
            refine_unpool=payload.get(
                "refine_unpool", bool(payload["unpool_state_dict"])
            ),
            pool_schedule=payload.get("pool_schedule", "per_snapshot"),
        )
        inst.pool_layers.load_state_dict(payload["pool_state_dict"])
        inst.unpool_layers.load_state_dict(payload["unpool_state_dict"])
        # Missing in older files. ``predict`` then chooses nodes at its start.
        inst._held_num_nodes = payload.get("held_num_nodes")
        inst._held_perms = payload.get("held_perms")
        return inst
