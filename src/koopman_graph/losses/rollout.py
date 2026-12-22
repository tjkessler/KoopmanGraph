"""Error of multi-step forecasts."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch import Tensor, nn
from torch_geometric.data import HeteroData

from koopman_graph.data import (
    GraphSnapshotSequence,
    HeteroGraphSnapshotSequence,
    SnapshotSequence,
    resolve_pair_delta_t,
)
from koopman_graph.data.construction import use_learned_graph
from koopman_graph.graph_utils import (
    autoregressive_hetero_latent_rollout,
    autoregressive_latent_rollout,
    snapshot_head_index,
    snapshot_tail_index,
    snapshot_topology_at,
)
from koopman_graph.losses.reconstruction import masked_mse_loss
from koopman_graph.nn import HypergraphDecoder, RelGraphDecoder, bind_hypergraph_decoder
from koopman_graph.nn.heterogeneous import (
    resolve_multiplex_relation_inputs,
    resolve_typed_relation_inputs,
)
from koopman_graph.nn.predicted_topology import (
    make_recursive_topology_at,
    recursive_training_enabled,
)
from koopman_graph.operators import HeteroGraphKoopmanOperator
from koopman_graph.protocols import TrainableKoopmanModel


def _multiplex_target_features(snapshot: HeteroData) -> Tensor:
    """Return the node features of a snapshot with one node type.

    Parameters
    ----------
    snapshot : HeteroData
        Snapshot with exactly one node type.

    Returns
    -------
    Tensor
        Node features ``(num_nodes, in_channels)``.

    Raises
    ------
    ValueError
        If there are several node types or ``x`` is missing.
    """
    node_types = tuple(snapshot.node_types)
    if len(node_types) != 1:
        msg = (
            "hetero rollout loss requires multiplex HeteroData with exactly "
            f"one node type; got {node_types!r}"
        )
        raise ValueError(msg)
    features = snapshot[node_types[0]].x
    if features is None:
        msg = f"HeteroData node type {node_types[0]!r} is missing feature matrix x"
        raise ValueError(msg)
    return features


def _relation_topology_at_from_targets(
    targets: Sequence[HeteroData],
    *,
    num_relations: int,
    node_types: Sequence[str] | None = None,
    edge_types: Sequence[Sequence[str]] | None = None,
):
    """Return a function that gives the edges of each forecast step.

    Parameters
    ----------
    targets : sequence of HeteroData
        Observed snapshots, one per step.
    num_relations : int
        Expected number of relations.
    node_types : sequence of str or None, optional
        Node types in order, if there are several.
    edge_types : sequence of sequence of str or None, optional
        Edge types in order.

    Returns
    -------
    callable
        ``topology_at(step) -> (edge_indices, edge_weights)``.
    """

    def topology_at(step: int) -> tuple[list[Tensor], list[Tensor | None]]:
        """Return the edges of one step.

        Parameters
        ----------
        step : int
            Step, counted from zero.

        Returns
        -------
        tuple of list
            Edges and weights per relation.
        """
        if node_types is not None:
            _, edge_indices, edge_weights, _ = resolve_typed_relation_inputs(
                targets[step],
                node_types=node_types,
                edge_types=edge_types,
                num_relations=num_relations,
            )
            return edge_indices, edge_weights
        _, edge_indices, edge_weights = resolve_multiplex_relation_inputs(
            targets[step],
            num_relations=num_relations,
        )
        return edge_indices, edge_weights

    return topology_at


def _bind_hetero_decoder(
    decoder: RelGraphDecoder,
    num_nodes_dict: Mapping[str, int] | None,
):
    """Return a relational decoder with the arguments that forecasts use.

    Parameters
    ----------
    decoder : RelGraphDecoder
        The decoder.
    num_nodes_dict : mapping of str to int or None
        Number of nodes per type, with several node types.

    Returns
    -------
    callable
        ``decode(z, edge_indices, edge_weights)``.
    """
    if not decoder.is_typed:
        return decoder

    def decode(
        latent: Tensor,
        edge_indices: Sequence[Tensor],
        edge_weights: Sequence[Tensor | None],
    ) -> Tensor | dict[str, Tensor]:
        """Decode the latent states of one step.

        Parameters
        ----------
        latent : Tensor
            Latent states of all node types, stacked.
        edge_indices : sequence of Tensor
            Edges per relation.
        edge_weights : sequence of Tensor or None
            Weights per relation.

        Returns
        -------
        Tensor or dict of str to Tensor
            Node features of this step.
        """
        return decoder(
            latent,
            edge_indices,
            edge_weights,
            num_nodes_dict=num_nodes_dict,
        )

    return decode


def _typed_target_features(
    snapshot: HeteroData,
    node_types: Sequence[str],
) -> dict[str, Tensor]:
    """Return the features of each node type.

    Parameters
    ----------
    snapshot : HeteroData
        Snapshot with several node types.
    node_types : sequence of str
        Node types to read.

    Returns
    -------
    dict of str to Tensor
        Features ``(N_τ, F_τ)`` of each type.

    Raises
    ------
    ValueError
        If a type or its features are missing.
    """
    features: dict[str, Tensor] = {}
    present = set(snapshot.node_types)
    for name in node_types:
        if name not in present:
            msg = (
                f"hetero rollout target is missing node type {name!r}; "
                f"present types are {sorted(present)!r}"
            )
            raise ValueError(msg)
        block = snapshot[name].x
        if block is None:
            msg = f"HeteroData node type {name!r} is missing feature matrix x"
            raise ValueError(msg)
        features[name] = block
    return features


def _hetero_rollout_step_loss(
    prediction: Tensor | Mapping[str, Tensor],
    target: HeteroData,
    *,
    node_types: Sequence[str] | None,
    masks: Mapping[str, Tensor] | None,
) -> Tensor:
    """Return the error of one forecast step with several edge types.

    Parameters
    ----------
    prediction : Tensor or mapping of str to Tensor
        Predicted features.
    target : HeteroData
        Observed snapshot.
    node_types : sequence of str or None
        Node types in order, or ``None`` with a single type.
    masks : mapping of str to Tensor or None
        Observed nodes per type.

    Returns
    -------
    Tensor
        Mean squared error, averaged over the node types.
    """
    if node_types is None or isinstance(prediction, Tensor):
        assert isinstance(prediction, Tensor)
        features = _multiplex_target_features(target)
        if masks is None:
            return nn.functional.mse_loss(prediction, features)
        sole = tuple(target.node_types)[0]
        return masked_mse_loss(prediction, features, masks[sole])
    targets = _typed_target_features(target, node_types)
    total = None
    for name in node_types:
        block = (
            nn.functional.mse_loss(prediction[name], targets[name])
            if masks is None
            else masked_mse_loss(prediction[name], targets[name], masks[name])
        )
        total = block if total is None else total + block
    assert total is not None
    return total / len(tuple(node_types))


def rollout_sequence_loss(
    model: TrainableKoopmanModel,
    sequence: SnapshotSequence,
    *,
    horizon: int,
    start: int = 0,
    cache: Any | None = None,
    origin_latent: Tensor | None = None,
) -> Tensor:
    """Return the error of one multi-step forecast.

    The starting snapshot is encoded, and the linear step is repeated ``horizon`` times.
    Every decoded state is compared with the observed snapshot, on the graph of that
    snapshot. :meth:`~koopman_graph.model.GraphKoopmanModel.predict` keeps the starting
    graph instead, unless it gets ``future_topologies``.

    Parameters
    ----------
    model : TrainableKoopmanModel
        The model, usually a :class:`~koopman_graph.model.GraphKoopmanModel`.
    sequence : GraphSnapshotSequence or HeteroGraphSnapshotSequence
        Trajectory to compare with.
    horizon : int
        Number of steps, at least 1.
    start : int, optional
        Position of the starting snapshot. Default is ``0``.
    cache : object or None, optional
        Object whose ``z[t]`` is the encoded snapshot ``t``. Used for the starting
        snapshot only.
    origin_latent : Tensor or None, optional
        Encoded starting snapshot, if already computed.

    Returns
    -------
    Tensor
        Mean squared error over all steps.

    Raises
    ------
    ValueError
        If ``horizon < 1``, ``start < 0``, or the sequence is too short. Also if a
        ``HeteroData`` sequence has control inputs, or if the model needs hyperedges or
        a predicted graph that is missing.
    TypeError
        If the sequence holds ``HeteroData`` and the decoder does not support it.
    """
    if horizon < 1:
        msg = f"horizon must be >= 1, got {horizon}"
        raise ValueError(msg)
    if start < 0:
        msg = f"start must be >= 0, got {start}"
        raise ValueError(msg)
    if start + horizon >= sequence.num_timesteps:
        msg = (
            f"sequence too short for rollout from start={start} "
            f"with horizon={horizon} (num_timesteps={sequence.num_timesteps})"
        )
        raise ValueError(msg)

    if origin_latent is not None:
        z = origin_latent
    elif cache is not None:
        z = cache.z[start]
    else:
        initial = sequence[start]
        encode_at = getattr(model, "encode_at", None)
        z = encode_at(sequence, start) if callable(encode_at) else model.encode(initial)

    # The step and the decoder use a learned graph, as in forecasts.
    sequence = use_learned_graph(model, sequence)  # type: ignore[arg-type]
    time_step = float(model.resolve_delta_t(None))
    targets = [sequence[start + step] for step in range(1, horizon + 1)]

    if isinstance(sequence, HeteroGraphSnapshotSequence):
        if sequence.has_controls:
            msg = (
                "hetero rollout loss requires an uncontrolled "
                "HeteroGraphSnapshotSequence"
            )
            raise ValueError(msg)
        decoder = model.decoder
        if not isinstance(decoder, RelGraphDecoder):
            msg = "hetero rollout loss requires RelGraphDecoder"
            raise TypeError(msg)
        koopman = model.koopman
        if isinstance(koopman, HeteroGraphKoopmanOperator):
            num_relations = int(koopman.num_relations)
        else:
            num_relations = int(decoder.num_relations)
        hetero_targets = [
            target for target in targets if isinstance(target, HeteroData)
        ]
        if len(hetero_targets) != len(targets):
            msg = "hetero rollout targets must all be HeteroData"
            raise TypeError(msg)
        node_types = tuple(decoder.node_types) if decoder.is_typed else None
        num_nodes_dict = sequence.num_nodes_dict if decoder.is_typed else None
        rollout = autoregressive_hetero_latent_rollout(
            model.koopman,
            _bind_hetero_decoder(decoder, num_nodes_dict),
            z,
            steps=horizon,
            topology_at=_relation_topology_at_from_targets(
                hetero_targets,
                num_relations=num_relations,
                node_types=node_types,
                edge_types=decoder.edge_types,
            ),
            control_at=None,
            delta_t_at=lambda step: resolve_pair_delta_t(
                sequence,
                start + step,
                default_time_step=time_step,
            ),
            default_delta_t=time_step,
            num_nodes_dict=num_nodes_dict,
        )
        total_loss = torch.zeros((), device=z.device)
        for step, (prediction, _, _) in enumerate(rollout):
            masks = (
                sequence.observation_mask_at(start + step + 1)
                if sequence.has_observation_masks
                else None
            )
            total_loss = total_loss + _hetero_rollout_step_loss(
                prediction,
                hetero_targets[step],
                node_types=node_types,
                masks=masks,
            )
        return total_loss / horizon

    decoder_fn = model.decoder
    if isinstance(model.decoder, HypergraphDecoder):
        hyperedge_index = sequence.hyperedge_index
        if hyperedge_index is None:
            msg = (
                "HypergraphDecoder rollout loss requires a hyperedge-carrying sequence"
            )
            raise ValueError(msg)
        decoder_fn = bind_hypergraph_decoder(
            model.decoder,
            hyperedge_index,
            sequence.hyperedge_weight,
        )
    origin = sequence[start]
    if recursive_training_enabled(model):
        head = getattr(model, "predicted_topology", None)
        if head is None:
            msg = "recursive graph-state training requires a predicted topology head"
            raise ValueError(msg)
        topology_at = make_recursive_topology_at(head, origin.edge_index)
    else:
        topology_at = snapshot_topology_at(targets)
    rollout = autoregressive_latent_rollout(
        model.koopman,
        decoder_fn,
        z,
        steps=horizon,
        topology_at=topology_at,
        control_at=(
            None
            if not sequence.has_controls
            else (lambda step: sequence.control_at(start + step))
        ),
        parameters_at=(
            None
            if getattr(sequence, "parameter_trajectory", None) is None
            else (lambda step: sequence.parameter_trajectory[start + step])
        ),
        delta_t_at=lambda step: resolve_pair_delta_t(
            sequence,
            start + step,
            default_time_step=time_step,
        ),
        default_delta_t=time_step,
        hyperedge_index=sequence.hyperedge_index,
        hyperedge_weight=sequence.hyperedge_weight,
        tail_index=snapshot_tail_index(origin),
        head_index=snapshot_head_index(origin),
    )

    total_loss = torch.zeros((), device=z.device)
    for step, (prediction, _, _) in enumerate(rollout):
        target = targets[step]
        node_mask = (
            sequence.loss_mask_at(start + step + 1)
            if isinstance(sequence, GraphSnapshotSequence)
            else (
                sequence.observation_mask_at(start + step + 1)
                if sequence.has_observation_masks
                else None
            )
        )
        if node_mask is None:
            step_loss = nn.functional.mse_loss(prediction, target.x)
        else:
            step_loss = masked_mse_loss(prediction, target.x, node_mask)
        total_loss = total_loss + step_loss
    return total_loss / horizon


def _encode_rollout_origin_latent(
    model: TrainableKoopmanModel,
    sequence: SnapshotSequence,
    start: int,
) -> Tensor:
    """Encode the starting snapshot of a forecast.

    Parameters
    ----------
    model : TrainableKoopmanModel
        Model with ``encode_at`` or ``encode``.
    sequence : GraphSnapshotSequence or HeteroGraphSnapshotSequence
        Trajectory.
    start : int
        Position of the snapshot.

    Returns
    -------
    Tensor
        Its latent coordinates.
    """
    encode_at = getattr(model, "encode_at", None)
    if callable(encode_at):
        return encode_at(sequence, start)
    return model.encode(sequence[start])


def rollout_multi_start_loss(
    model: TrainableKoopmanModel,
    sequence: SnapshotSequence,
    *,
    horizon: int,
    start_indices: Sequence[int],
    cache: Any | None = None,
) -> Tensor:
    """Average the error of multi-step forecasts over several starting points.

    Parameters
    ----------
    model : TrainableKoopmanModel
        The model, usually a :class:`~koopman_graph.model.GraphKoopmanModel`.
    sequence : GraphSnapshotSequence or HeteroGraphSnapshotSequence
        Trajectory to compare with.
    horizon : int
        Number of steps per forecast, at least 1.
    start_indices : sequence of int
        Positions of the starting snapshots, counted from zero.
    cache : object or None, optional
        Encoded trajectory; see :func:`rollout_sequence_loss`.

    Returns
    -------
    Tensor
        Mean loss.

    Raises
    ------
    ValueError
        If ``start_indices`` is empty or a position is invalid.
    """
    if not start_indices:
        msg = "start_indices must contain at least one origin"
        raise ValueError(msg)

    device = next(model.parameters()).device
    origin_latents: dict[int, Tensor] | None = None
    if cache is None:
        origin_latents = {}
        for start in start_indices:
            if start not in origin_latents:
                origin_latents[start] = _encode_rollout_origin_latent(
                    model, sequence, start
                )

    sequence = use_learned_graph(model, sequence)  # type: ignore[arg-type]
    total_loss = torch.zeros((), device=device)
    for start in start_indices:
        total_loss = total_loss + rollout_sequence_loss(
            model,
            sequence,
            horizon=horizon,
            start=start,
            cache=cache,
            origin_latent=(None if origin_latents is None else origin_latents[start]),
        )
    return total_loss / len(start_indices)
