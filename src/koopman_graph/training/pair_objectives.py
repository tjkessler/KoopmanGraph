"""Loss terms for one time step: prediction, consistency, and autoencoding."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from inspect import Parameter, signature
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn
from torch_geometric.data import Data, HeteroData

from koopman_graph.data import (
    GraphSnapshotSequence,
    HeteroGraphSnapshotSequence,
    SnapshotSequence,
    resolve_pair_delta_t,
)
from koopman_graph.graph_utils import (
    propagate_latent,
    snapshot_edge_weight,
    snapshot_head_index,
    snapshot_hyperedge_index,
    snapshot_hyperedge_weight,
    snapshot_tail_index,
)
from koopman_graph.losses import (
    BackwardConsistencyLoss,
    ForwardConsistencyLoss,
    masked_mse_loss,
)
from koopman_graph.nn import HypergraphDecoder, RelGraphDecoder, RelGraphEncoder
from koopman_graph.nn.heterogeneous import (
    resolve_multiplex_relation_inputs,
    resolve_typed_relation_inputs,
)
from koopman_graph.nn.predicted_topology import (
    decode_weighted_topology,
    recursive_training_enabled,
)
from koopman_graph.operators import (
    GlobalLocalKoopmanOperator,
    GraphKoopmanOperator,
    HeteroGraphKoopmanOperator,
    HypergraphKoopmanOperator,
)
from koopman_graph.operators.global_local import stack_latent_window
from koopman_graph.operators.stochastic import (
    process_noise_nll,
    suspend_process_noise,
)
from koopman_graph.protocols import TrainableKoopmanModel
from koopman_graph.training.latent_cache import (
    latent_window_from_cache,
    with_learned_graph,
)
from koopman_graph.training.timestep_encode import encode_at_timestep

if TYPE_CHECKING:
    from koopman_graph.training.latent_cache import SequenceLatentCache

_FORWARD_CONSISTENCY_LOSS = ForwardConsistencyLoss()
_BACKWARD_CONSISTENCY_LOSS = BackwardConsistencyLoss()

PairLossFn = Callable[[TrainableKoopmanModel, SnapshotSequence, int], Tensor]


def _is_hetero_sequence(sequence: SnapshotSequence) -> bool:
    """Return whether a sequence is heterogeneous.

    Parameters
    ----------
    sequence : GraphSnapshotSequence or HeteroGraphSnapshotSequence
        Sequence to check.

    Returns
    -------
    bool
        ``True`` for a :class:`~koopman_graph.data.HeteroGraphSnapshotSequence`.
    """
    return isinstance(sequence, HeteroGraphSnapshotSequence)


def multiplex_node_features(snapshot: HeteroData) -> Tensor:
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
            "multiplex training requires HeteroData with exactly one node "
            f"type; got {node_types!r}"
        )
        raise ValueError(msg)
    features = getattr(snapshot[node_types[0]], "x", None)
    if features is None:
        msg = f"HeteroData node type {node_types[0]!r} is missing feature matrix x"
        raise ValueError(msg)
    return features


def _relation_banks_from_snapshot(
    snapshot: HeteroData,
    *,
    num_relations: int,
) -> tuple[list[Tensor], list[Tensor | None]]:
    """Return the edges and weights of each relation, for one node type.

    Parameters
    ----------
    snapshot : HeteroData
        Snapshot with one node type.
    num_relations : int
        Expected number of relations.

    Returns
    -------
    tuple of list
        Edges and weights per relation, in order.
    """
    _, edge_indices, edge_weights = resolve_multiplex_relation_inputs(
        snapshot,
        num_relations=num_relations,
    )
    return edge_indices, edge_weights


def _hetero_num_relations(model: TrainableKoopmanModel) -> int:
    """Return the number of relations of a model.

    Parameters
    ----------
    model : TrainableKoopmanModel
        Model with a relational operator or decoder.

    Returns
    -------
    int
        Number of relations.

    Raises
    ------
    TypeError
        If the model has neither.
    """
    koopman = model.koopman
    if isinstance(koopman, HeteroGraphKoopmanOperator):
        return int(koopman.num_relations)
    decoder = getattr(model, "decoder", None)
    if isinstance(decoder, RelGraphDecoder):
        return int(decoder.num_relations)
    msg = (
        "hetero training requires HeteroGraphKoopmanOperator or RelGraphDecoder "
        "to resolve num_relations"
    )
    raise TypeError(msg)


def typed_hetero_node_types(model: TrainableKoopmanModel) -> tuple[str, ...] | None:
    """Return the node types of a model, if it has several.

    Parameters
    ----------
    model : TrainableKoopmanModel
        The model.

    Returns
    -------
    tuple of str or None
        Node types in order, or ``None`` with a single type.
    """
    for module in (getattr(model, "encoder", None), getattr(model, "decoder", None)):
        if (
            isinstance(module, (RelGraphEncoder, RelGraphDecoder))
            and module.is_typed
            and module.node_types is not None
        ):
            return tuple(module.node_types)
    return None


def _typed_hetero_edge_types(
    model: TrainableKoopmanModel,
) -> tuple[tuple[str, str, str], ...] | None:
    """Return the edge types of a model with several node types.

    Parameters
    ----------
    model : TrainableKoopmanModel
        The model.

    Returns
    -------
    tuple of tuple of str or None
        ``(source, relation, target)`` triples in order, or ``None``.
    """
    for module in (getattr(model, "encoder", None), getattr(model, "decoder", None)):
        declared = getattr(module, "edge_types", None)
        if declared is not None:
            return tuple(tuple(triple) for triple in declared)  # type: ignore[misc]
    koopman = model.koopman
    if isinstance(koopman, HeteroGraphKoopmanOperator):
        return tuple(tuple(triple) for triple in koopman.edge_types)  # type: ignore[misc]
    return None


def typed_node_features(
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
    available = set(snapshot.node_types)
    for name in node_types:
        if name not in available:
            msg = (
                f"HeteroData snapshot is missing node type {name!r}; "
                f"available types are {sorted(available)!r}"
            )
            raise ValueError(msg)
        block = snapshot[name].x
        if block is None:
            msg = f"HeteroData node type {name!r} is missing feature matrix x"
            raise ValueError(msg)
        features[name] = block
    return features


def _hetero_relation_banks(
    model: TrainableKoopmanModel,
    snapshot: HeteroData,
    *,
    num_relations: int,
) -> tuple[list[Tensor], list[Tensor | None], dict[str, int] | None]:
    """Return the edges and weights of each relation, and the nodes per type.

    Parameters
    ----------
    model : TrainableKoopmanModel
        Model that defines the order of types.
    snapshot : HeteroData
        Snapshot that supplies the edges.
    num_relations : int
        Expected number of relations.

    Returns
    -------
    tuple
        ``(edge_indices, edge_weights, num_nodes_dict)``. ``num_nodes_dict`` is ``None``
        with a single node type.
    """
    node_types = typed_hetero_node_types(model)
    if node_types is None:
        edge_indices, edge_weights = _relation_banks_from_snapshot(
            snapshot,
            num_relations=num_relations,
        )
        return edge_indices, edge_weights, None
    _, edge_indices, edge_weights, num_nodes_dict = resolve_typed_relation_inputs(
        snapshot,
        node_types=node_types,
        edge_types=_typed_hetero_edge_types(model),
        num_relations=num_relations,
    )
    return edge_indices, edge_weights, num_nodes_dict


def stack_typed_masks(
    masks: Mapping[str, Tensor],
    node_types: Sequence[str],
) -> Tensor:
    """Join the masks of all node types into one.

    Parameters
    ----------
    masks : mapping of str to Tensor
        Boolean mask ``(N_τ,)`` of each type.
    node_types : sequence of str
        Node types in the order in which they are stacked.

    Returns
    -------
    Tensor
        Boolean mask with one entry per node.

    Raises
    ------
    ValueError
        If a type has no mask.
    """
    blocks: list[Tensor] = []
    for name in node_types:
        if name not in masks:
            msg = f"observation masks are missing node type {name!r}"
            raise ValueError(msg)
        blocks.append(masks[name].reshape(-1))
    return torch.cat(blocks, dim=0)


def _model_is_rectangular_hetero(model: TrainableKoopmanModel) -> bool:
    """Return whether node types have different latent widths.

    Parameters
    ----------
    model : TrainableKoopmanModel
        The model.

    Returns
    -------
    bool
        ``True`` if some type has another width than ``latent_dim``.
    """
    koopman = getattr(model, "koopman", None)
    if koopman is not None and bool(getattr(koopman, "is_rectangular", False)):
        return True
    encoder = getattr(model, "encoder", None)
    return bool(getattr(encoder, "is_rectangular", False))


def _reject_rectangular_presence_stack(
    sequence: SnapshotSequence,
    model: TrainableKoopmanModel | None,
) -> None:
    """Raise an error if presence masks meet different latent widths.

    A stacked mask has one entry per node, which does not fit latent states of different
    widths.

    Parameters
    ----------
    sequence : HeteroGraphSnapshotSequence
        Sequence that may have presence masks.
    model : TrainableKoopmanModel or None
        The model, if known.

    Raises
    ------
    ValueError
        If the sequence has presence masks and node types have different latent widths.
    """
    if model is None or not sequence.has_presence_masks:
        return
    if not _model_is_rectangular_hetero(model):
        return
    msg = (
        "presence_masks cannot be used with rectangular latent_dims on the "
        "stacked latent consistency path (unequal per-type widths yield "
        "Σ_τ N_τ d_τ latent rows, not node-aligned masks); use shared "
        "latent_dim, omit presence_masks, or rely on per-type feature-space "
        "losses"
    )
    raise ValueError(msg)


def _hetero_pair_mask(
    sequence: SnapshotSequence,
    timestep: int,
    node_types: Sequence[str] | None,
    *,
    model: TrainableKoopmanModel | None = None,
) -> Tensor | None:
    """Return the mask of nodes that count in one step, for a heterogeneous sequence.

    A node counts if it is present and observed before and after the step.

    Parameters
    ----------
    sequence : HeteroGraphSnapshotSequence
        Training trajectory.
    timestep : int
        Position of the snapshot before the step.
    node_types : sequence of str or None
        Node types in order, or ``None`` with a single type.
    model : TrainableKoopmanModel or None, optional
        Model, to check its latent widths.

    Returns
    -------
    Tensor or None
        Boolean mask over all nodes, or ``None`` if the sequence has no masks.
    """
    assert isinstance(sequence, HeteroGraphSnapshotSequence)
    masks = sequence.pair_loss_mask(timestep)
    if masks is None:
        return None
    _reject_rectangular_presence_stack(sequence, model)
    order = tuple(masks) if node_types is None else tuple(node_types)
    return stack_typed_masks(masks, order)


def _hetero_target_masks(
    sequence: SnapshotSequence,
    timestep: int,
) -> dict[str, Tensor] | None:
    """Return the masks of present and observed nodes of one snapshot, per type.

    Parameters
    ----------
    sequence : HeteroGraphSnapshotSequence
        Training trajectory.
    timestep : int
        Position of the snapshot.

    Returns
    -------
    dict of str to Tensor or None
        Boolean mask per node type, or ``None`` if the sequence has no masks.
    """
    assert isinstance(sequence, HeteroGraphSnapshotSequence)
    masks = sequence.loss_mask_at(timestep)
    if masks is None:
        return None
    return dict(masks)


def _hetero_prediction_loss(
    prediction: Tensor | Mapping[str, Tensor],
    target_snapshot: HeteroData,
    *,
    node_types: Sequence[str] | None,
    target_masks: Mapping[str, Tensor] | None,
) -> Tensor:
    """Return the prediction error of a heterogeneous model.

    Parameters
    ----------
    prediction : Tensor or mapping of str to Tensor
        Predicted features, per type if there are several.
    target_snapshot : HeteroData
        Snapshot to compare with.
    node_types : sequence of str or None
        Node types in order, or ``None`` with a single type.
    target_masks : mapping of str to Tensor or None
        Observed nodes per type.

    Returns
    -------
    Tensor
        Mean squared error, averaged over the node types.
    """
    if node_types is None or isinstance(prediction, Tensor):
        target = multiplex_node_features(target_snapshot)
        assert isinstance(prediction, Tensor)
        if target_masks is None:
            return nn.functional.mse_loss(prediction, target)
        sole = tuple(target_snapshot.node_types)[0]
        return masked_mse_loss(prediction, target, target_masks[sole])
    targets = typed_node_features(target_snapshot, node_types)
    total = None
    for name in node_types:
        block = (
            nn.functional.mse_loss(prediction[name], targets[name])
            if target_masks is None
            else masked_mse_loss(prediction[name], targets[name], target_masks[name])
        )
        total = block if total is None else total + block
    assert total is not None
    return total / len(tuple(node_types))


def teacher_forced_latent_window(
    model: TrainableKoopmanModel,
    sequence: GraphSnapshotSequence,
    timestep: int,
) -> Tensor | None:
    """Encode the last snapshots for a ``"global_local"`` operator.

    If the trajectory is too short, its first state is repeated.

    Parameters
    ----------
    model : TrainableKoopmanModel
        Model that encodes.
    sequence : GraphSnapshotSequence
        Training trajectory.
    timestep : int
        Position of the last snapshot of the window.

    Returns
    -------
    Tensor or None
        Latent states ``(w, ..., d)``, or ``None`` for other operators.
    """
    koopman = model.koopman
    if not isinstance(koopman, GlobalLocalKoopmanOperator):
        return None
    window = koopman.local_window
    start = max(0, timestep - window + 1)
    frames = [
        _encode_at(model, sequence, index) for index in range(start, timestep + 1)
    ]
    return stack_latent_window(frames[:-1], window=window, current=frames[-1])


def _pair_latents(
    model: TrainableKoopmanModel,
    sequence: SnapshotSequence,
    timestep: int,
    *,
    cache: SequenceLatentCache | None,
) -> tuple[Tensor, Tensor]:
    """Return the latent states before and after one step.

    Parameters
    ----------
    model : TrainableKoopmanModel
        Model that encodes, if ``cache`` is missing.
    sequence : GraphSnapshotSequence or HeteroGraphSnapshotSequence
        Training trajectory.
    timestep : int
        Position of the snapshot before the step.
    cache : SequenceLatentCache or None
        Encoded trajectory, if already computed.

    Returns
    -------
    tuple of Tensor
        The two latent states.
    """
    if cache is not None:
        return cache.z[timestep], cache.z[timestep + 1]
    return (
        encode_at_timestep(model, sequence, timestep),
        encode_at_timestep(model, sequence, timestep + 1),
    )


def _pair_latent_window(
    model: TrainableKoopmanModel,
    sequence: SnapshotSequence,
    timestep: int,
    *,
    cache: SequenceLatentCache | None,
) -> Tensor | None:
    """Return the last latent states for a ``"global_local"`` operator.

    Parameters
    ----------
    model : TrainableKoopmanModel
        Model that encodes, if ``cache`` is missing.
    sequence : GraphSnapshotSequence or HeteroGraphSnapshotSequence
        Training trajectory.
    timestep : int
        Position of the last snapshot of the window.
    cache : SequenceLatentCache or None
        Encoded trajectory, if already computed.

    Returns
    -------
    Tensor or None
        Latent states, or ``None`` for other operators.
    """
    if cache is None:
        return teacher_forced_latent_window(model, sequence, timestep)
    koopman = model.koopman
    if not isinstance(koopman, GlobalLocalKoopmanOperator):
        return None
    return latent_window_from_cache(cache, timestep, koopman.local_window)


def model_default_delta_t(model: TrainableKoopmanModel) -> float:
    """Return the default time interval of a model.

    Parameters
    ----------
    model : TrainableKoopmanModel
        The model.

    Returns
    -------
    float
        Its interval.
    """
    return float(model.resolve_delta_t(None))


def pair_control(sequence: SnapshotSequence, timestep: int) -> Tensor | None:
    """Return the control input of one step.

    Parameters
    ----------
    sequence : GraphSnapshotSequence or HeteroGraphSnapshotSequence
        Training trajectory.
    timestep : int
        Position of the snapshot before the step.

    Returns
    -------
    Tensor or None
        Control input, or ``None`` if the sequence has none.

    Raises
    ------
    ValueError
        If a heterogeneous sequence has controls, which are not supported.
    """
    if not sequence.has_controls:
        return None
    control_at = getattr(sequence, "control_at", None)
    if not callable(control_at):
        msg = (
            "controlled HeteroGraphSnapshotSequence training is unsupported; "
            "omit control_inputs for multiplex fit"
        )
        raise ValueError(msg)
    return control_at(timestep)


def pair_parameters(sequence: SnapshotSequence, timestep: int) -> Tensor | None:
    """Return the operating condition of one step.

    Parameters
    ----------
    sequence : GraphSnapshotSequence or HeteroGraphSnapshotSequence
        Training trajectory.
    timestep : int
        Position of the snapshot before the step.

    Returns
    -------
    Tensor or None
        :math:`\\mu` with shape ``(d_mu,)``, or ``None`` if the sequence has none.
    """
    trajectory = getattr(sequence, "parameter_trajectory", None)
    if trajectory is None:
        return None
    return trajectory[timestep]


def mean_pair_sequence_loss(
    model: TrainableKoopmanModel,
    sequence: SnapshotSequence,
    pair_fn: PairLossFn,
) -> Tensor:
    """Average a loss over all steps of a trajectory.

    Parameters
    ----------
    model : TrainableKoopmanModel
        Model passed to ``pair_fn``.
    sequence : SnapshotSequence
        Trajectory with at least two snapshots.
    pair_fn : callable
        Function from ``(model, sequence, timestep)`` to a loss.

    Returns
    -------
    Tensor
        Mean loss.

    Raises
    ------
    ValueError
        If the sequence has fewer than two snapshots.
    """
    if sequence.num_timesteps < 2:
        msg = "GraphSnapshotSequence must contain at least 2 snapshots for training"
        raise ValueError(msg)

    total_loss = torch.zeros((), device=next(model.parameters()).device)
    num_pairs = sequence.num_timesteps - 1
    for t in range(num_pairs):
        total_loss = total_loss + pair_fn(model, sequence, t)
    return total_loss / num_pairs


# Shorter name used in this module and in tests.
_encode_at = encode_at_timestep


def one_step_loss(
    model: TrainableKoopmanModel,
    snapshot_t: Data | HeteroData,
    snapshot_t1: Data | HeteroData,
    *,
    control: Tensor | None = None,
    delta_t: float | Tensor | None = None,
    target_mask: Tensor | None = None,
) -> Tensor:
    """Return the mean squared error of a one-step prediction.

    Parameters
    ----------
    model : TrainableKoopmanModel
        The model.
    snapshot_t : Data or HeteroData
        Snapshot before the step.
    snapshot_t1 : Data or HeteroData
        Snapshot after the step.
    control : Tensor or None, optional
        Control input during the step.
    delta_t : float, Tensor, or None, optional
        Time between the snapshots, for continuous models.
    target_mask : Tensor or None, optional
        Observed nodes after the step, with shape ``(num_nodes,)``. Only they count. Not
        available for ``HeteroData``.

    Returns
    -------
    Tensor
        The error. With several node types, the mean of the errors of the types.

    Raises
    ------
    ValueError
        If ``target_mask`` is given for a ``HeteroData`` snapshot.
    """
    prediction = model(snapshot_t, control=control, delta_t=delta_t)
    if isinstance(snapshot_t1, HeteroData):
        if target_mask is not None:
            msg = "target_mask is unsupported for HeteroData one-step loss"
            raise ValueError(msg)
        return _hetero_prediction_loss(
            prediction,
            snapshot_t1,
            node_types=typed_hetero_node_types(model),
            target_masks=None,
        )
    target = snapshot_t1.x
    if target_mask is None:
        return nn.functional.mse_loss(prediction, target)
    return masked_mse_loss(prediction, target, target_mask)


def _forward_consistency_pair(
    model: TrainableKoopmanModel,
    sequence: SnapshotSequence,
    timestep: int,
    *,
    cache: SequenceLatentCache | None = None,
) -> Tensor:
    """Return the forward consistency loss of one step.

    Parameters
    ----------
    model : TrainableKoopmanModel
        The model.
    sequence : GraphSnapshotSequence or HeteroGraphSnapshotSequence
        Training trajectory.
    timestep : int
        Position of the snapshot before the step.
    cache : SequenceLatentCache or None, optional
        Encoded trajectory, if already computed.

    Returns
    -------
    Tensor
        The loss.
    """
    snapshot_t1 = sequence[timestep + 1]
    z_t, z_t1 = _pair_latents(model, sequence, timestep, cache=cache)
    default_delta_t = model_default_delta_t(model)
    delta_t = resolve_pair_delta_t(
        sequence,
        timestep,
        default_time_step=default_delta_t,
    )
    control = pair_control(sequence, timestep)
    if _is_hetero_sequence(sequence):
        assert isinstance(snapshot_t1, HeteroData)
        node_types = typed_hetero_node_types(model)
        edge_indices, edge_weights, num_nodes_dict = _hetero_relation_banks(
            model,
            snapshot_t1,
            num_relations=_hetero_num_relations(model),
        )
        return _FORWARD_CONSISTENCY_LOSS(
            z_t,
            z_t1,
            model.koopman,
            control=control,
            delta_t=delta_t,
            default_delta_t=default_delta_t,
            mask=_hetero_pair_mask(sequence, timestep, node_types, model=model),
            edge_indices=edge_indices,
            edge_weights=edge_weights,
            num_nodes_dict=num_nodes_dict,
            latent_window=_pair_latent_window(model, sequence, timestep, cache=cache),
        )

    assert isinstance(sequence, GraphSnapshotSequence)
    pair_mask = sequence.pair_loss_mask(timestep)
    # Use the graph after the step, as in forecasts.
    edge_index = snapshot_t1.edge_index
    edge_weight = getattr(snapshot_t1, "edge_weight", None)
    return _FORWARD_CONSISTENCY_LOSS(
        z_t,
        z_t1,
        model.koopman,
        control=control,
        delta_t=delta_t,
        default_delta_t=default_delta_t,
        mask=pair_mask,
        edge_index=edge_index,
        edge_weight=edge_weight,
        hyperedge_index=snapshot_hyperedge_index(snapshot_t1),
        hyperedge_weight=snapshot_hyperedge_weight(snapshot_t1),
        tail_index=snapshot_tail_index(snapshot_t1),
        head_index=snapshot_head_index(snapshot_t1),
        latent_window=_pair_latent_window(model, sequence, timestep, cache=cache),
        parameters=pair_parameters(sequence, timestep),
    )


def compute_process_noise_nll(
    model: TrainableKoopmanModel,
    sequence: SnapshotSequence,
    *,
    cache: SequenceLatentCache | None = None,
) -> Tensor:
    """Return the likelihood term that trains the noise of stochastic models.

    Only the noise scale receives a gradient.

    Parameters
    ----------
    model : TrainableKoopmanModel
        Model with ``dynamics_mode="stochastic"``.
    sequence : GraphSnapshotSequence or HeteroGraphSnapshotSequence
        Training trajectory.
    cache : SequenceLatentCache or None, optional
        Encoded trajectory, if already computed.

    Returns
    -------
    Tensor
        Mean negative log-likelihood of the one-step residuals, per latent coordinate.
    """
    koopman = model.koopman
    residuals: list[Tensor] = []
    with torch.no_grad(), suspend_process_noise(koopman):
        sequence, cache = with_learned_graph(model, sequence, cache)
        for timestep in range(sequence.num_timesteps - 1):
            target = sequence[timestep + 1]
            z_t, z_t1 = _pair_latents(model, sequence, timestep, cache=cache)
            topology: dict[str, object]
            if _is_hetero_sequence(sequence):
                edge_indices, edge_weights, num_nodes_dict = _hetero_relation_banks(
                    model, target, num_relations=_hetero_num_relations(model)
                )
                topology = {
                    "edge_indices": edge_indices,
                    "edge_weights": edge_weights,
                    "num_nodes_dict": num_nodes_dict,
                }
                mask = _hetero_pair_mask(
                    sequence, timestep, typed_hetero_node_types(model), model=model
                )
            else:
                topology = {
                    "edge_index": target.edge_index,
                    "edge_weight": getattr(target, "edge_weight", None),
                }
                mask = sequence.pair_loss_mask(timestep)
            mean = propagate_latent(
                koopman,
                z_t,
                control=pair_control(sequence, timestep),
                default_delta_t=model_default_delta_t(model),
                **topology,  # type: ignore[arg-type]
            )
            residual = (z_t1 - mean).reshape(-1, mean.shape[-1])
            residuals.append(residual if mask is None else residual[mask])
    stacked = torch.cat(residuals)
    if stacked.numel() == 0:
        return torch.zeros((), device=stacked.device)
    return process_noise_nll(stacked, koopman)


def _backward_consistency_pair(
    model: TrainableKoopmanModel,
    sequence: SnapshotSequence,
    timestep: int,
    *,
    inverse_matrix: Tensor | None = None,
    cache: SequenceLatentCache | None = None,
) -> Tensor:
    """Return the backward consistency loss of one step.

    Parameters
    ----------
    model : TrainableKoopmanModel
        The model.
    sequence : GraphSnapshotSequence or HeteroGraphSnapshotSequence
        Training trajectory.
    timestep : int
        Position of the snapshot before the step.
    inverse_matrix : Tensor or None, optional
        Inverse of the operator, if already computed.
    cache : SequenceLatentCache or None, optional
        Encoded trajectory, if already computed.

    Returns
    -------
    Tensor
        The loss.

    Raises
    ------
    ValueError
        If the sequence is heterogeneous.
    """
    if _is_hetero_sequence(sequence):
        msg = (
            "backward consistency is unsupported for HeteroGraphSnapshotSequence "
            "/ koopman='hetero_graph'; set loss_weights.backward=0"
        )
        raise ValueError(msg)
    snapshot_t1 = sequence[timestep + 1]
    z_t, z_t1 = _pair_latents(model, sequence, timestep, cache=cache)
    default_delta_t = model_default_delta_t(model)
    delta_t = resolve_pair_delta_t(
        sequence,
        timestep,
        default_time_step=default_delta_t,
    )
    control = pair_control(sequence, timestep)
    assert isinstance(sequence, GraphSnapshotSequence)
    pair_mask = sequence.pair_loss_mask(timestep)
    edge_index = snapshot_t1.edge_index
    edge_weight = getattr(snapshot_t1, "edge_weight", None)
    return _BACKWARD_CONSISTENCY_LOSS(
        z_t,
        z_t1,
        model.koopman,
        control=control,
        inverse_matrix=inverse_matrix,
        delta_t=delta_t,
        default_delta_t=default_delta_t,
        mask=pair_mask,
        edge_index=edge_index,
        edge_weight=edge_weight,
        hyperedge_index=snapshot_hyperedge_index(snapshot_t1),
        hyperedge_weight=snapshot_hyperedge_weight(snapshot_t1),
        tail_index=snapshot_tail_index(snapshot_t1),
        head_index=snapshot_head_index(snapshot_t1),
    )


def _homogeneous_operator_topology(
    model: TrainableKoopmanModel,
    z: Tensor,
    snapshot_t: Data,
    snapshot_t1: Data,
) -> tuple[Tensor, Tensor | None]:
    """Return the edges that the operator uses in one step.

    These are the predicted edges if the model is trained on them, and otherwise the
    edges after the step.

    Parameters
    ----------
    model : TrainableKoopmanModel
        The model.
    z : Tensor
        Latent state before the step.
    snapshot_t : Data
        Snapshot before the step.
    snapshot_t1 : Data
        Snapshot after the step.

    Returns
    -------
    tuple
        Edges, and weights or ``None``.

    Raises
    ------
    ValueError
        If the model trains on predicted edges but has no ``predicted_topology``.
    """
    if recursive_training_enabled(model):
        head = getattr(model, "predicted_topology", None)
        if head is None:
            msg = "recursive graph-state training requires a predicted topology head"
            raise ValueError(msg)
        return decode_weighted_topology(head, z, snapshot_t.edge_index)
    return snapshot_t1.edge_index, getattr(snapshot_t1, "edge_weight", None)


def one_step_prediction(
    model: TrainableKoopmanModel,
    sequence: SnapshotSequence,
    timestep: int,
    *,
    cache: SequenceLatentCache | None = None,
) -> Tensor | dict[str, Tensor]:
    """Predict the snapshot after one step.

    Parameters
    ----------
    model : TrainableKoopmanModel
        The model.
    sequence : GraphSnapshotSequence or HeteroGraphSnapshotSequence
        Training trajectory.
    timestep : int
        Position of the snapshot before the step.
    cache : SequenceLatentCache or None, optional
        Encoded trajectory, if already computed.

    Returns
    -------
    Tensor or dict of str to Tensor
        Predicted node features, per type if there are several.

    Raises
    ------
    TypeError
        If the sequence holds ``HeteroData`` and the decoder does not support it.
    ValueError
        If the decoder needs hyperedges and the snapshot has none.
    """
    if _is_hetero_sequence(sequence):
        snapshot_t = sequence[timestep]
        snapshot_t1 = sequence[timestep + 1]
        assert isinstance(snapshot_t, HeteroData)
        assert isinstance(snapshot_t1, HeteroData)
        if cache is not None:
            z = cache.z[timestep]
        else:
            z = encode_at_timestep(model, sequence, timestep)
        default_delta_t = model_default_delta_t(model)
        delta_t = resolve_pair_delta_t(
            sequence,
            timestep,
            default_time_step=default_delta_t,
        )
        num_relations = _hetero_num_relations(model)
        edge_indices_t1, edge_weights_t1, num_nodes_dict = _hetero_relation_banks(
            model,
            snapshot_t1,
            num_relations=num_relations,
        )
        z_next = propagate_latent(
            model.koopman,
            z,
            control=pair_control(sequence, timestep),
            delta_t=delta_t,
            default_delta_t=default_delta_t,
            edge_indices=edge_indices_t1,
            edge_weights=edge_weights_t1,
            num_nodes_dict=num_nodes_dict,
        )
        if not isinstance(model.decoder, RelGraphDecoder):
            msg = "hetero one-step prediction requires RelGraphDecoder"
            raise TypeError(msg)
        if model.decoder.is_typed:
            return model.decoder(
                z_next,
                edge_indices_t1,
                edge_weights_t1,
                num_nodes_dict=num_nodes_dict,
            )
        return model.decoder(z_next, edge_indices_t1, edge_weights_t1)

    n_delays = int(getattr(model, "n_delays", 1))
    uses_global_local = isinstance(model.koopman, GlobalLocalKoopmanOperator)
    use_encode_path = (
        cache is not None
        or uses_global_local
        or sequence.is_dynamic_topology
        or (n_delays > 1 and callable(getattr(model, "encode_at", None)))
        or recursive_training_enabled(model)
    )
    if use_encode_path:
        snapshot_t = sequence[timestep]
        snapshot_t1 = sequence[timestep + 1]
        if cache is not None:
            z = cache.z[timestep]
        else:
            z = encode_at_timestep(model, sequence, timestep)
        default_delta_t = model_default_delta_t(model)
        delta_t = resolve_pair_delta_t(
            sequence,
            timestep,
            default_time_step=default_delta_t,
        )
        op_index, op_weight = _homogeneous_operator_topology(
            model, z, snapshot_t, snapshot_t1
        )
        z_next = propagate_latent(
            model.koopman,
            z,
            control=pair_control(sequence, timestep),
            delta_t=delta_t,
            default_delta_t=default_delta_t,
            edge_index=op_index,
            edge_weight=op_weight,
            hyperedge_index=snapshot_hyperedge_index(snapshot_t1),
            hyperedge_weight=snapshot_hyperedge_weight(snapshot_t1),
            tail_index=snapshot_tail_index(snapshot_t1),
            head_index=snapshot_head_index(snapshot_t1),
            latent_window=_pair_latent_window(model, sequence, timestep, cache=cache),
            parameters=pair_parameters(sequence, timestep),
        )
        if isinstance(model.decoder, HypergraphDecoder):
            hyperedge_index = snapshot_hyperedge_index(snapshot_t1)
            if hyperedge_index is None:
                msg = "HypergraphDecoder requires hyperedge_index on training snapshots"
                raise ValueError(msg)
            return model.decoder(
                z_next,
                hyperedge_index,
                snapshot_hyperedge_weight(snapshot_t1),
            )
        # Decode on the graph after the step, as in forecasts.
        return model.decoder(z_next, op_index, op_weight)

    kwargs: dict[str, object] = {
        "control": pair_control(sequence, timestep),
        "delta_t": resolve_pair_delta_t(
            sequence,
            timestep,
            default_time_step=model_default_delta_t(model),
        ),
    }
    forward = getattr(model, "forward", model)
    try:
        params = signature(forward).parameters
    except (TypeError, ValueError):
        params = {}
    accepts_var_kw = any(item.kind == Parameter.VAR_KEYWORD for item in params.values())
    if accepts_var_kw or "parameters" in params:
        kwargs["parameters"] = pair_parameters(sequence, timestep)
    return model(sequence[timestep], **kwargs)  # type: ignore[arg-type]


def one_step_predictions(
    model: TrainableKoopmanModel,
    sequence: SnapshotSequence,
    *,
    cache: SequenceLatentCache,
) -> list[Tensor | dict[str, Tensor]]:
    """Predict the next snapshot at every step of a trajectory.

    Parameters
    ----------
    model : TrainableKoopmanModel
        The model.
    sequence : GraphSnapshotSequence or HeteroGraphSnapshotSequence
        Trajectory with at least two snapshots.
    cache : SequenceLatentCache
        Encoded trajectory.

    Returns
    -------
    list of Tensor or dict of str to Tensor
        ``num_timesteps - 1`` predictions. Entry ``t`` belongs to snapshot ``t + 1``.

    Raises
    ------
    ValueError
        If the sequence has fewer than two snapshots.
    """
    if sequence.num_timesteps < 2:
        msg = "snapshot sequence must contain at least 2 snapshots for training"
        raise ValueError(msg)
    return [
        one_step_prediction(model, sequence, timestep, cache=cache)
        for timestep in range(sequence.num_timesteps - 1)
    ]


def _reconstruction_from_predictions(
    model: TrainableKoopmanModel,
    sequence: SnapshotSequence,
    predictions: Sequence[Tensor | Mapping[str, Tensor]],
) -> Tensor:
    """Average the error of predictions that are already computed.

    Parameters
    ----------
    model : TrainableKoopmanModel
        The model.
    sequence : GraphSnapshotSequence or HeteroGraphSnapshotSequence
        Trajectory to compare with.
    predictions : sequence of Tensor
        ``num_timesteps - 1`` predictions.

    Returns
    -------
    Tensor
        Mean loss.

    Raises
    ------
    ValueError
        If the sequence has fewer than two snapshots, or the number of predictions does
        not match.
    """
    if sequence.num_timesteps < 2:
        msg = "snapshot sequence must contain at least 2 snapshots for training"
        raise ValueError(msg)
    num_pairs = sequence.num_timesteps - 1
    if len(predictions) != num_pairs:
        msg = (
            f"predictions length ({len(predictions)}) must equal "
            f"num_pairs ({num_pairs})"
        )
        raise ValueError(msg)

    total_loss = torch.zeros((), device=next(model.parameters()).device)
    node_types = (
        typed_hetero_node_types(model) if _is_hetero_sequence(sequence) else None
    )
    for timestep in range(num_pairs):
        target_snapshot = sequence[timestep + 1]
        prediction = predictions[timestep]
        if isinstance(target_snapshot, HeteroData):
            total_loss = total_loss + _hetero_prediction_loss(
                prediction,
                target_snapshot,
                node_types=node_types,
                target_masks=_hetero_target_masks(sequence, timestep + 1),
            )
            continue
        assert isinstance(prediction, Tensor)
        assert isinstance(sequence, GraphSnapshotSequence)
        target = target_snapshot.x
        target_mask = sequence.loss_mask_at(timestep + 1)
        if target_mask is None:
            total_loss = total_loss + nn.functional.mse_loss(prediction, target)
        else:
            total_loss = total_loss + masked_mse_loss(prediction, target, target_mask)
    return total_loss / num_pairs


def _one_step_pair(
    model: TrainableKoopmanModel,
    sequence: SnapshotSequence,
    timestep: int,
    *,
    cache: SequenceLatentCache | None = None,
) -> Tensor:
    """Return the prediction error of one step.

    Parameters
    ----------
    model : TrainableKoopmanModel
        The model.
    sequence : GraphSnapshotSequence or HeteroGraphSnapshotSequence
        Training trajectory.
    timestep : int
        Position of the snapshot before the step.
    cache : SequenceLatentCache or None, optional
        Encoded trajectory, if already computed.

    Returns
    -------
    Tensor
        Mean squared error.
    """
    if _is_hetero_sequence(sequence):
        target_masks = _hetero_target_masks(sequence, timestep + 1)
        if cache is None and target_masks is None and not sequence.is_dynamic_topology:
            return one_step_loss(
                model,
                sequence[timestep],
                sequence[timestep + 1],
                control=pair_control(sequence, timestep),
                delta_t=resolve_pair_delta_t(
                    sequence,
                    timestep,
                    default_time_step=model_default_delta_t(model),
                ),
            )
        prediction = one_step_prediction(model, sequence, timestep, cache=cache)
        return _hetero_prediction_loss(
            prediction,
            sequence[timestep + 1],
            node_types=typed_hetero_node_types(model),
            target_masks=target_masks,
        )

    assert isinstance(sequence, GraphSnapshotSequence)
    target_mask = sequence.loss_mask_at(timestep + 1)

    # ``one_step_loss`` is called through the module, so tests can replace it.
    n_delays = int(getattr(model, "n_delays", 1))
    uses_global_local = isinstance(model.koopman, GlobalLocalKoopmanOperator)
    use_encode_path = (
        cache is not None
        or uses_global_local
        or sequence.is_dynamic_topology
        or (n_delays > 1 and callable(getattr(model, "encode_at", None)))
    )
    if not use_encode_path:
        return one_step_loss(
            model,
            sequence[timestep],
            sequence[timestep + 1],
            control=pair_control(sequence, timestep),
            delta_t=resolve_pair_delta_t(
                sequence,
                timestep,
                default_time_step=model_default_delta_t(model),
            ),
            target_mask=target_mask,
        )

    prediction = one_step_prediction(model, sequence, timestep, cache=cache)
    target = sequence[timestep + 1].x
    if target_mask is None:
        return nn.functional.mse_loss(prediction, target)
    return masked_mse_loss(prediction, target, target_mask)


def compute_sequence_loss(
    model: TrainableKoopmanModel,
    sequence: SnapshotSequence,
    *,
    cache: SequenceLatentCache | None = None,
    predictions: Sequence[Tensor] | None = None,
) -> Tensor:
    """Average the one-step prediction error over a trajectory.

    Parameters
    ----------
    model : TrainableKoopmanModel
        The model.
    sequence : SnapshotSequence
        Trajectory with at least two snapshots.
    cache : SequenceLatentCache or None, optional
        Encoded trajectory, if already computed.
    predictions : sequence of Tensor or None, optional
        Predictions, if already computed.

    Returns
    -------
    Tensor
        Mean loss.

    Raises
    ------
    ValueError
        If the sequence has fewer than two snapshots.
    """
    if predictions is not None:
        return _reconstruction_from_predictions(model, sequence, predictions)
    sequence, cache = with_learned_graph(model, sequence, cache)
    if cache is None:
        return mean_pair_sequence_loss(model, sequence, _one_step_pair)
    return mean_pair_sequence_loss(
        model,
        sequence,
        lambda m, s, t: _one_step_pair(m, s, t, cache=cache),
    )


def compute_forward_consistency_sequence_loss(
    model: TrainableKoopmanModel,
    sequence: SnapshotSequence,
    *,
    cache: SequenceLatentCache | None = None,
) -> Tensor:
    """Average the forward consistency loss over a trajectory.

    Parameters
    ----------
    model : TrainableKoopmanModel
        The model.
    sequence : GraphSnapshotSequence or HeteroGraphSnapshotSequence
        Trajectory with at least two snapshots.
    cache : SequenceLatentCache or None, optional
        Encoded trajectory, if already computed.

    Returns
    -------
    Tensor
        Mean loss.

    Raises
    ------
    ValueError
        If the sequence has fewer than two snapshots.
    """
    sequence, cache = with_learned_graph(model, sequence, cache)
    if cache is None:
        return mean_pair_sequence_loss(
            model,
            sequence,
            _forward_consistency_pair,
        )
    return mean_pair_sequence_loss(
        model,
        sequence,
        lambda m, s, t: _forward_consistency_pair(m, s, t, cache=cache),
    )


def compute_autoencoding_sequence_loss(
    model: TrainableKoopmanModel,
    sequence: SnapshotSequence,
    *,
    cache: SequenceLatentCache | None = None,
) -> Tensor:
    """Average the autoencoding error over all snapshots.

    This compares ``dec(enc(x_t))`` with ``x_t``. The operator is not involved, so this
    term makes the encoder keep the whole state and not only the part that predicts the
    next step.

    Parameters
    ----------
    model : TrainableKoopmanModel
        The model.
    sequence : SnapshotSequence
        Trajectory or window.
    cache : SequenceLatentCache or None, optional
        Encoded trajectory, if already computed.

    Returns
    -------
    Tensor
        Mean squared error over the observed nodes.
    """
    sequence, cache = with_learned_graph(model, sequence, cache)
    total = torch.zeros((), device=next(model.parameters()).device)
    for timestep in range(sequence.num_timesteps):
        latent = (
            cache.z[timestep]
            if cache is not None
            else encode_at_timestep(model, sequence, timestep)
        )
        total = total + _autoencoding_step_loss(model, sequence, timestep, latent)
    return total / sequence.num_timesteps


def _autoencoding_step_loss(
    model: TrainableKoopmanModel,
    sequence: SnapshotSequence,
    timestep: int,
    latent: Tensor,
) -> Tensor:
    """Return the autoencoding error of one snapshot.

    Parameters
    ----------
    model : TrainableKoopmanModel
        The model.
    sequence : SnapshotSequence
        Training trajectory.
    timestep : int
        Position of the snapshot.
    latent : Tensor
        Its latent state.

    Returns
    -------
    Tensor
        Mean squared error.

    Raises
    ------
    TypeError
        If the snapshot is ``HeteroData`` and the decoder does not support it.
    ValueError
        If the decoder needs hyperedges and the snapshot has none.
    """
    snapshot = sequence[timestep]
    decoder = model.decoder
    if isinstance(snapshot, HeteroData):
        if not isinstance(decoder, RelGraphDecoder):
            msg = "hetero autoencoding loss requires RelGraphDecoder"
            raise TypeError(msg)
        edge_indices, edge_weights, num_nodes_dict = _hetero_relation_banks(
            model,
            snapshot,
            num_relations=_hetero_num_relations(model),
        )
        kwargs = {"num_nodes_dict": num_nodes_dict} if decoder.is_typed else {}
        return _hetero_prediction_loss(
            decoder(latent, edge_indices, edge_weights, **kwargs),
            snapshot,
            node_types=typed_hetero_node_types(model),
            target_masks=_hetero_target_masks(sequence, timestep),
        )
    assert isinstance(sequence, GraphSnapshotSequence)
    if isinstance(decoder, HypergraphDecoder):
        hyperedge_index = snapshot_hyperedge_index(snapshot)
        if hyperedge_index is None:
            msg = "HypergraphDecoder requires hyperedge_index on training snapshots"
            raise ValueError(msg)
        decoded = decoder(latent, hyperedge_index, snapshot_hyperedge_weight(snapshot))
    else:
        decoded = decoder(latent, snapshot.edge_index, snapshot_edge_weight(snapshot))
    mask = sequence.loss_mask_at(timestep)
    if mask is None:
        return nn.functional.mse_loss(decoded, snapshot.x)
    return masked_mse_loss(decoded, snapshot.x, mask)


def forward_normalization_scale(
    sequence: SnapshotSequence,
    cache: SequenceLatentCache,
) -> Tensor:
    """Return the factor that puts latent errors in the units of the features.

    The factor is ``var(x) / var(z)`` over the trajectory. The scaled loss does not
    change when the latent space is rescaled, and it changes with the units of the data
    as the decoded losses do.

    Parameters
    ----------
    sequence : SnapshotSequence
        Trajectory that supplies the variance of the features.
    cache : SequenceLatentCache
        Encoded trajectory. Gradients flow through its variance.

    Returns
    -------
    Tensor
        The factor.
    """
    latents = torch.stack(list(cache.z))
    if latents.ndim >= 3:
        latents = latents.reshape(-1, latents.shape[-1])
    latent_variance = latents.var(dim=0, unbiased=False).mean()
    variances = []
    for block in _feature_blocks(sequence):
        flat = block.reshape(-1, block.shape[-1])
        if flat.shape[0] > 0:
            variances.append(flat.var(dim=0, unbiased=False).mean())
    if not variances:  # nothing observed, so there is nothing to fit
        return latent_variance.new_zeros(())
    feature_variance = torch.stack(variances).mean().detach()
    return feature_variance / latent_variance.clamp_min(latent_variance_floor(latents))


def latent_variance_floor(latents: Tensor) -> Tensor:
    """Return the smallest latent variance by which a loss may be divided.

    Parameters
    ----------
    latents : Tensor
        Latent states of one trajectory.

    Returns
    -------
    Tensor
        ``1e-8`` of the mean square, and at least ``1e-12``. An encoder with constant
        output then still gives a finite loss and gradient.
    """
    return (1e-8 * latents.detach().square().mean()).clamp_min(1e-12)


def _feature_blocks(sequence: SnapshotSequence) -> list[Tensor]:
    """Return the observed feature values, one matrix per node type.

    Parameters
    ----------
    sequence : SnapshotSequence
        Training trajectory.

    Returns
    -------
    list of Tensor
        Matrices with shape ``(samples, features)``.
    """
    rows: dict[str, list[Tensor]] = {}
    for timestep in range(sequence.num_timesteps):
        snapshot = sequence[timestep]
        if isinstance(snapshot, HeteroData):
            masks = _hetero_target_masks(sequence, timestep) or {}
            for name in snapshot.node_types:
                block = snapshot[name].x
                mask = masks.get(name)
                rows.setdefault(name, []).append(block if mask is None else block[mask])
            continue
        assert isinstance(sequence, GraphSnapshotSequence)
        mask = sequence.loss_mask_at(timestep)
        rows.setdefault("", []).append(
            snapshot.x if mask is None else snapshot.x[mask.bool()]
        )
    return [torch.cat(blocks) for blocks in rows.values()]


def topologies_equal(
    edge_index_a: Tensor,
    edge_weight_a: Tensor | None,
    edge_index_b: Tensor,
    edge_weight_b: Tensor | None,
    *,
    hyperedge_index_a: Tensor | None = None,
    hyperedge_weight_a: Tensor | None = None,
    hyperedge_index_b: Tensor | None = None,
    hyperedge_weight_b: Tensor | None = None,
) -> bool:
    """Return whether two graphs have the same edges, hyperedges, and weights.

    Contents are compared, not memory addresses. The same edges in another order count
    as different.

    Parameters
    ----------
    edge_index_a, edge_index_b : Tensor
        Edges.
    edge_weight_a, edge_weight_b : Tensor or None
        Edge weights.
    hyperedge_index_a, hyperedge_index_b : Tensor or None, optional
        Hyperedges.
    hyperedge_weight_a, hyperedge_weight_b : Tensor or None, optional
        Hyperedge weights.

    Returns
    -------
    bool
        ``True`` if everything is equal.
    """
    if not torch.equal(edge_index_a, edge_index_b):
        return False
    if (edge_weight_a is None) != (edge_weight_b is None):
        return False
    if edge_weight_a is not None:
        assert edge_weight_b is not None
        if not torch.equal(edge_weight_a, edge_weight_b):
            return False
    if (hyperedge_index_a is None) != (hyperedge_index_b is None):
        return False
    if hyperedge_index_a is not None:
        assert hyperedge_index_b is not None
        if not torch.equal(hyperedge_index_a, hyperedge_index_b):
            return False
    if (hyperedge_weight_a is None) != (hyperedge_weight_b is None):
        return False
    if hyperedge_weight_a is not None:
        assert hyperedge_weight_b is not None
        if not torch.equal(hyperedge_weight_a, hyperedge_weight_b):
            return False
    return True


def _dense_networked_inverse_for_snapshot(
    koopman: GraphKoopmanOperator | HypergraphKoopmanOperator,
    snapshot: Data,
) -> Tensor | None:
    """Return the inverse of the network operator on the graph of a snapshot.

    Parameters
    ----------
    koopman : GraphKoopmanOperator or HypergraphKoopmanOperator
        Operator with ``sparsity="dense"``.
    snapshot : Data
        Snapshot after the step.

    Returns
    -------
    Tensor or None
        The inverse, or ``None`` if a hypergraph operator gets no hyperedges.
    """
    num_nodes = int(snapshot.x.shape[0])
    if isinstance(koopman, GraphKoopmanOperator):
        return koopman.dense_effective_inverse(
            snapshot.edge_index,
            num_nodes,
            edge_weight=snapshot_edge_weight(snapshot),
        )
    hyperedge_index = snapshot_hyperedge_index(snapshot)
    if hyperedge_index is None:
        return None
    return koopman.dense_effective_inverse(
        hyperedge_index,
        num_nodes,
        hyperedge_weight=snapshot_hyperedge_weight(snapshot),
    )


def _lookup_networked_inverse(
    koopman: GraphKoopmanOperator | HypergraphKoopmanOperator,
    snapshot: Data,
    cache: list[
        tuple[
            Tensor,
            Tensor | None,
            Tensor | None,
            Tensor | None,
            Tensor,
        ]
    ],
) -> Tensor | None:
    """Return the inverse for the graph of a snapshot, computing it if needed.

    Parameters
    ----------
    koopman : GraphKoopmanOperator or HypergraphKoopmanOperator
        The operator.
    snapshot : Data
        Snapshot after the step.
    cache : list of tuple
        Inverses computed so far, each with the graph it belongs to.

    Returns
    -------
    Tensor or None
        The inverse, or ``None`` if it cannot be computed.
    """
    edge_index = snapshot.edge_index
    edge_weight = snapshot_edge_weight(snapshot)
    hyperedge_index = snapshot_hyperedge_index(snapshot)
    hyperedge_weight = snapshot_hyperedge_weight(snapshot)
    for (
        cached_index,
        cached_weight,
        cached_hyper_index,
        cached_hyper_weight,
        cached_inverse,
    ) in cache:
        if topologies_equal(
            edge_index,
            edge_weight,
            cached_index,
            cached_weight,
            hyperedge_index_a=hyperedge_index,
            hyperedge_weight_a=hyperedge_weight,
            hyperedge_index_b=cached_hyper_index,
            hyperedge_weight_b=cached_hyper_weight,
        ):
            return cached_inverse
    inverse = _dense_networked_inverse_for_snapshot(koopman, snapshot)
    if inverse is not None:
        cache.append(
            (edge_index, edge_weight, hyperedge_index, hyperedge_weight, inverse)
        )
    return inverse


def compute_backward_consistency_sequence_loss(
    model: TrainableKoopmanModel,
    sequence: SnapshotSequence,
    *,
    cache: SequenceLatentCache | None = None,
) -> Tensor:
    """Average the backward consistency loss over a trajectory.

    For ``sparsity="dense"``, the inverse is computed once per distinct graph. With
    bilinear control it depends on the control and is computed in every step.

    Parameters
    ----------
    model : TrainableKoopmanModel
        The model.
    sequence : GraphSnapshotSequence or HeteroGraphSnapshotSequence
        Trajectory with at least two snapshots, not heterogeneous.
    cache : SequenceLatentCache or None, optional
        Encoded trajectory, if already computed.

    Returns
    -------
    Tensor
        Mean loss.

    Raises
    ------
    ValueError
        If the sequence has fewer than two snapshots.
    """
    if sequence.num_timesteps < 2:
        msg = "GraphSnapshotSequence must contain at least 2 snapshots for training"
        raise ValueError(msg)
    sequence, cache = with_learned_graph(model, sequence, cache)

    shared_inverse: Tensor | None = None
    networked_inverse_cache: (
        list[
            tuple[
                Tensor,
                Tensor | None,
                Tensor | None,
                Tensor | None,
                Tensor,
            ]
        ]
        | None
    ) = None
    koopman = model.koopman
    if model.dynamics_mode in {"discrete", "stochastic"}:
        if isinstance(koopman, (GraphKoopmanOperator, HypergraphKoopmanOperator)):
            # With bilinear control the operator differs in every step.
            if (
                koopman.sparsity == "dense"
                and getattr(koopman, "control_mode", "additive") != "bilinear"
            ):
                if sequence.is_dynamic_topology:
                    networked_inverse_cache = []
                else:
                    shared_inverse = _dense_networked_inverse_for_snapshot(
                        koopman, sequence[1]
                    )
        elif koopman.parameterization == "dense":
            dense_inverse = getattr(koopman, "dense_inverse_matrix", None)
            if callable(dense_inverse):
                shared_inverse = dense_inverse()

    total_loss = torch.zeros((), device=next(model.parameters()).device)
    num_pairs = sequence.num_timesteps - 1
    for t in range(num_pairs):
        inverse_matrix = shared_inverse
        if networked_inverse_cache is not None and isinstance(
            koopman, (GraphKoopmanOperator, HypergraphKoopmanOperator)
        ):
            inverse_matrix = _lookup_networked_inverse(
                koopman, sequence[t + 1], networked_inverse_cache
            )
        total_loss = total_loss + _backward_consistency_pair(
            model,
            sequence,
            t,
            inverse_matrix=inverse_matrix,
            cache=cache,
        )
    return total_loss / num_pairs
