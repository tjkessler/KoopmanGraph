"""The training loss: every active term and their weighted sum."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import Literal

import torch
from torch import Tensor

from koopman_graph.data import (
    GraphSnapshotSequence,
    HeteroGraphSnapshotSequence,
    SnapshotSequence,
)
from koopman_graph.data.construction import use_learned_graph
from koopman_graph.data.rollout import sequence_rollout_plan
from koopman_graph.graph_utils import snapshot_edge_weight
from koopman_graph.losses import (
    EigenvalueRegularizationLoss,
    rollout_multi_start_loss,
    rollout_sequence_loss,
)
from koopman_graph.nn.predicted_topology import (
    PredictedTopologyHead,
    SparseCandidateTopologyHead,
    build_supervision_index,
    candidate_edge_labels,
    dense_offdiag_index,
)
from koopman_graph.operators import (
    ContinuousGraphKoopmanOperator,
    ContinuousHeteroGraphKoopmanOperator,
    GraphKoopmanOperator,
    HeteroGraphKoopmanOperator,
    HypergraphKoopmanOperator,
)
from koopman_graph.operators.stochastic import suspend_process_noise
from koopman_graph.protocols import TrainableKoopmanModel
from koopman_graph.training.extra_objectives import (
    compute_lie_consistency_loss,
    compute_pde_residual_loss,
    compute_sparsity_loss,
    compute_vamp2_loss,
    compute_worst_case_reconstruction_loss,
)
from koopman_graph.training.history import (
    ExtraLosses,
    LossWeights,
    TrainingLossBreakdown,
)
from koopman_graph.training.latent_cache import (
    SequenceLatentCache,
    encode_sequence_latents,
)
from koopman_graph.training.pair_objectives import (
    compute_autoencoding_sequence_loss,
    compute_backward_consistency_sequence_loss,
    compute_forward_consistency_sequence_loss,
    compute_process_noise_nll,
    compute_sequence_loss,
    forward_normalization_scale,
    one_step_loss,
    one_step_predictions,
)
from koopman_graph.training.time_batching import StaticTopologyBatch

_EIGENVALUE_REGULARIZATION_LOSS = EigenvalueRegularizationLoss()


def _topologies_equal(
    edge_index_a: Tensor,
    edge_weight_a: Tensor | None,
    edge_index_b: Tensor,
    edge_weight_b: Tensor | None,
) -> bool:
    """Return whether two graphs have the same edges and weights.

    Parameters
    ----------
    edge_index_a : Tensor
        Edges of the first graph.
    edge_weight_a : Tensor or None
        Its weights.
    edge_index_b : Tensor
        Edges of the second graph.
    edge_weight_b : Tensor or None
        Its weights.

    Returns
    -------
    bool
        ``True`` if both are equal. Two missing weights count as equal.
    """
    if not torch.equal(edge_index_a, edge_index_b):
        return False
    if (edge_weight_a is None) != (edge_weight_b is None):
        return False
    if edge_weight_a is None:
        return True
    assert edge_weight_b is not None
    return torch.allclose(edge_weight_a, edge_weight_b, equal_nan=True)


def _graph_eigenvalue_regularization_over_sequence(
    model: TrainableKoopmanModel,
    sequence: GraphSnapshotSequence,
) -> Tensor:
    """Average the eigenvalue penalty of a graph operator over the graphs of a sequence.

    If the graph is fixed, the penalty is computed once. Otherwise it is averaged over
    the graphs of all target snapshots, and equal graphs are computed once.

    Parameters
    ----------
    model : TrainableKoopmanModel
        Model with a :class:`~koopman_graph.operators.GraphKoopmanOperator`.
    sequence : GraphSnapshotSequence
        Trajectory or window that supplies the graphs.

    Returns
    -------
    Tensor
        Mean penalty.

    Raises
    ------
    ValueError
        If ``sequence`` has fewer than two snapshots.
    """
    if sequence.num_timesteps < 2:
        msg = (
            "GraphSnapshotSequence must contain at least 2 snapshots for "
            "graph eigenvalue regularization"
        )
        raise ValueError(msg)

    num_nodes = sequence.num_nodes
    if not sequence.is_dynamic_topology:
        return _EIGENVALUE_REGULARIZATION_LOSS(
            model.koopman,
            dynamics_mode=model.dynamics_mode,
            edge_index=sequence.edge_index,
            num_nodes=num_nodes,
            edge_weight=sequence.edge_weight,
        )

    num_pairs = sequence.num_timesteps - 1
    device = next(model.parameters()).device
    total = torch.zeros((), device=device)
    cache: list[tuple[Tensor, Tensor | None, Tensor]] = []
    for t in range(num_pairs):
        snapshot = sequence[t + 1]
        edge_index = snapshot.edge_index
        edge_weight = snapshot_edge_weight(snapshot)
        cached: Tensor | None = None
        for cached_index, cached_weight, cached_penalty in cache:
            if _topologies_equal(
                edge_index,
                edge_weight,
                cached_index,
                cached_weight,
            ):
                cached = cached_penalty
                break
        if cached is None:
            penalty = _EIGENVALUE_REGULARIZATION_LOSS(
                model.koopman,
                dynamics_mode=model.dynamics_mode,
                edge_index=edge_index,
                num_nodes=num_nodes,
                edge_weight=edge_weight,
            )
            cache.append((edge_index, edge_weight, penalty))
        else:
            penalty = cached
        total = total + penalty
    return total / num_pairs


def _hetero_relation_banks(
    sequence: HeteroGraphSnapshotSequence,
) -> tuple[list[Tensor], list[Tensor | None]]:
    """Return the edges and weights of each relation of a sequence.

    Relations are sorted by the name of the edge type, as in
    :class:`~koopman_graph.nn.RelGraphEncoder`.

    Parameters
    ----------
    sequence : HeteroGraphSnapshotSequence
        Sequence with a fixed graph and one node type.

    Returns
    -------
    tuple
        List of edge tensors, and list of weights or ``None``.

    Raises
    ------
    ValueError
        If the graph changes over time.
    """
    if sequence.is_dynamic_topology:
        msg = (
            "dynamic-topology HeteroGraphSnapshotSequence eigenvalue "
            "regularization is not supported yet; use static relation banks"
        )
        raise ValueError(msg)
    edge_types = tuple(sorted(sequence.edge_types, key=repr))
    edge_index_dict = sequence.edge_index_dict
    edge_indices = [edge_index_dict[edge_type] for edge_type in edge_types]
    snapshot = sequence[0]
    edge_weights: list[Tensor | None] = [
        snapshot[edge_type].get("edge_weight", None) for edge_type in edge_types
    ]
    return edge_indices, edge_weights


def _hetero_eigenvalue_regularization_over_sequence(
    model: TrainableKoopmanModel,
    sequence: HeteroGraphSnapshotSequence,
) -> Tensor:
    """Return the eigenvalue penalty of an operator with several edge types.

    Parameters
    ----------
    model : TrainableKoopmanModel
        Model with such an operator, in discrete or continuous time.
    sequence : HeteroGraphSnapshotSequence
        Trajectory or window that supplies the edges.

    Returns
    -------
    Tensor
        The penalty. For large graphs it is skipped with a warning and is zero.

    Raises
    ------
    ValueError
        If the sequence has fewer than two snapshots, its graph changes over time, or
        the number of relations does not match.
    """
    if sequence.num_timesteps < 2:
        msg = (
            "HeteroGraphSnapshotSequence must contain at least 2 snapshots for "
            "hetero eigenvalue regularization"
        )
        raise ValueError(msg)
    koopman = model.koopman
    assert isinstance(
        koopman, (HeteroGraphKoopmanOperator, ContinuousHeteroGraphKoopmanOperator)
    )
    edge_indices, edge_weights = _hetero_relation_banks(sequence)
    if len(edge_indices) != koopman.num_relations:
        msg = (
            f"{type(koopman).__name__} has num_relations="
            f"{koopman.num_relations}, but sequence provides "
            f"{len(edge_indices)} edge types"
        )
        raise ValueError(msg)
    return _EIGENVALUE_REGULARIZATION_LOSS(
        koopman,
        dynamics_mode=model.dynamics_mode,
        edge_indices=edge_indices,
        num_nodes=sequence.num_nodes_total,
        edge_weights=edge_weights,
        num_nodes_dict=sequence.num_nodes_dict,
    )


def compute_eigenvalue_regularization_loss(
    model: TrainableKoopmanModel,
    sequence: GraphSnapshotSequence | HeteroGraphSnapshotSequence | None = None,
) -> Tensor:
    """Return the penalty on growing eigenvalues of the operator.

    For ``"dense"`` and ``"odo"`` operators that couple nodes, the eigenvalues are those
    of the whole network, so ``sequence`` must supply the graph. The other
    parameterizations use their own bound on the individual matrices.

    Parameters
    ----------
    model : TrainableKoopmanModel
        The model.
    sequence : GraphSnapshotSequence or HeteroGraphSnapshotSequence or None, optional
        Trajectory or window that supplies the graph. Required for ``"dense"`` and
        ``"odo"`` operators that couple nodes.

    Returns
    -------
    Tensor
        The penalty.

    Raises
    ------
    ValueError
        If the sequence is needed and missing, or is of the wrong type for the operator.
    """
    if sequence is not None:
        sequence = use_learned_graph(model, sequence)  # type: ignore[arg-type]
    koopman = model.koopman
    if isinstance(koopman, GraphKoopmanOperator) and koopman.parameterization in {
        "dense",
        "odo",
    }:
        if sequence is None:
            msg = (
                "sequence is required for eigenvalue regularization of "
                "GraphKoopmanOperator dense/odo modes (topology-coupled "
                "effective operator); pass the training sequence/window"
            )
            raise ValueError(msg)
        if isinstance(sequence, HeteroGraphSnapshotSequence):
            msg = (
                "GraphKoopmanOperator eigenvalue regularization requires a "
                "homogeneous GraphSnapshotSequence, not HeteroGraphSnapshotSequence"
            )
            raise ValueError(msg)
        return _graph_eigenvalue_regularization_over_sequence(model, sequence)

    if isinstance(
        koopman, ContinuousGraphKoopmanOperator
    ) and koopman.parameterization in {"dense", "odo"}:
        if sequence is None:
            msg = (
                "sequence is required for eigenvalue regularization of "
                "ContinuousGraphKoopmanOperator dense/odo modes "
                "(topology-coupled effective generator); pass the training "
                "sequence/window"
            )
            raise ValueError(msg)
        if isinstance(sequence, HeteroGraphSnapshotSequence):
            msg = (
                "ContinuousGraphKoopmanOperator eigenvalue regularization "
                "requires a homogeneous GraphSnapshotSequence"
            )
            raise ValueError(msg)
        return _graph_eigenvalue_regularization_over_sequence(model, sequence)

    if isinstance(koopman, HypergraphKoopmanOperator) and koopman.parameterization in {
        "dense",
        "odo",
    }:
        if sequence is None:
            msg = (
                "sequence is required for eigenvalue regularization of "
                "HypergraphKoopmanOperator dense/odo modes (topology-coupled "
                "effective operator); pass the training sequence/window"
            )
            raise ValueError(msg)
        if isinstance(sequence, HeteroGraphSnapshotSequence):
            msg = (
                "HypergraphKoopmanOperator eigenvalue regularization requires "
                "a homogeneous GraphSnapshotSequence with hyperedges"
            )
            raise ValueError(msg)
        if not sequence.has_hyperedges:
            msg = (
                "HypergraphKoopmanOperator eigenvalue regularization requires "
                "a hyperedge-carrying sequence"
            )
            raise ValueError(msg)
        return _EIGENVALUE_REGULARIZATION_LOSS(
            koopman,
            dynamics_mode=model.dynamics_mode,
            hyperedge_index=sequence.hyperedge_index,
            num_nodes=sequence.num_nodes,
            hyperedge_weight=sequence.hyperedge_weight,
        )

    if isinstance(koopman, HeteroGraphKoopmanOperator) and koopman.parameterization in {
        "dense",
        "odo",
    }:
        if sequence is None:
            msg = (
                "sequence is required for eigenvalue regularization of "
                "HeteroGraphKoopmanOperator dense/odo modes (topology-coupled "
                "effective operator); pass a HeteroGraphSnapshotSequence"
            )
            raise ValueError(msg)
        if not isinstance(sequence, HeteroGraphSnapshotSequence):
            msg = (
                "HeteroGraphKoopmanOperator eigenvalue regularization requires "
                "a HeteroGraphSnapshotSequence"
            )
            raise ValueError(msg)
        return _hetero_eigenvalue_regularization_over_sequence(model, sequence)

    if isinstance(
        koopman, ContinuousHeteroGraphKoopmanOperator
    ) and koopman.parameterization in {"dense", "odo"}:
        if sequence is None:
            msg = (
                "sequence is required for eigenvalue regularization of "
                "ContinuousHeteroGraphKoopmanOperator dense/odo modes "
                "(topology-coupled effective generator); pass a "
                "HeteroGraphSnapshotSequence"
            )
            raise ValueError(msg)
        if not isinstance(sequence, HeteroGraphSnapshotSequence):
            msg = (
                "ContinuousHeteroGraphKoopmanOperator eigenvalue "
                "regularization requires a HeteroGraphSnapshotSequence"
            )
            raise ValueError(msg)
        return _hetero_eigenvalue_regularization_over_sequence(model, sequence)

    return _EIGENVALUE_REGULARIZATION_LOSS(
        koopman,
        dynamics_mode=model.dynamics_mode,
    )


def _validate_hetero_fit_surface(
    sequence: HeteroGraphSnapshotSequence,
    loss_weights: LossWeights,
    *,
    extra_losses: ExtraLosses | None,
) -> None:
    """Raise an error for loss terms that do not support several edge types.

    Parameters
    ----------
    sequence : HeteroGraphSnapshotSequence
        Training trajectory.
    loss_weights : LossWeights
        Weights of the loss terms.
    extra_losses : ExtraLosses or None
        Known equations for the ``lie`` and ``pde`` terms.

    Raises
    ------
    ValueError
        If an unsupported option is used.
    """
    if sequence.is_dynamic_topology:
        msg = (
            "dynamic-topology HeteroGraphSnapshotSequence fit is unsupported; "
            "use static relation banks"
        )
        raise ValueError(msg)
    if sequence.has_controls:
        msg = (
            "controlled HeteroGraphSnapshotSequence fit is unsupported; "
            "omit control_inputs"
        )
        raise ValueError(msg)
    if sequence.has_timestamps:
        msg = (
            "timestamped HeteroGraphSnapshotSequence fit is unsupported; "
            "omit timestamps"
        )
        raise ValueError(msg)
    if loss_weights.backward != 0.0:
        msg = (
            "backward consistency is unsupported for koopman='hetero_graph'; "
            "set loss_weights.backward=0"
        )
        raise ValueError(msg)
    if (
        loss_weights.lie != 0.0
        or loss_weights.pde != 0.0
        or loss_weights.worst_case != 0.0
        or loss_weights.vamp2 != 0.0
    ):
        msg = (
            "lie / pde / worst_case / vamp2 losses are unsupported for "
            "HeteroGraphSnapshotSequence fit"
        )
        raise ValueError(msg)
    if extra_losses is not None and (
        extra_losses.lie_dynamics_fn is not None
        or extra_losses.pde_residual_fn is not None
    ):
        msg = (
            "extra_losses lie_dynamics_fn / pde_residual_fn are unsupported for "
            "HeteroGraphSnapshotSequence fit"
        )
        raise ValueError(msg)


def compute_graph_dynamics_losses(
    model: TrainableKoopmanModel,
    sequence: SnapshotSequence,
    *,
    cache: SequenceLatentCache | None,
    device: torch.device,
) -> tuple[Tensor, Tensor]:
    """Return the losses of predicted edges and predicted node presence.

    Their weights are in :class:`~koopman_graph.data.GraphDynamicsConfig`. The presence
    loss is zero if the sequence has no presence masks.

    Parameters
    ----------
    model : TrainableKoopmanModel
        Model with ``graph_dynamics``.
    sequence : GraphSnapshotSequence or HeteroGraphSnapshotSequence
        Training trajectory.
    cache : SequenceLatentCache or None
        Encoded trajectory. Required if edges or presence are predicted.
    device : torch.device
        Device of the result when a term is not active.

    Returns
    -------
    topology : Tensor
        Mean cross-entropy of the predicted edges.
    presence : Tensor
        Mean cross-entropy of the predicted presence.

    Raises
    ------
    ValueError
        If the model predicts edges or presence and ``cache`` is ``None``.
    """
    zero = torch.zeros((), device=device)
    config = getattr(model, "graph_dynamics", None)
    if config is None or not isinstance(sequence, GraphSnapshotSequence):
        return zero, zero
    head = getattr(model, "predicted_topology", None)
    presence_head = getattr(model, "presence_head", None)
    topology_weight = float(config.topology_loss_weight)
    presence_weight = float(config.presence_loss_weight)
    need_topology = head is not None and topology_weight > 0.0
    need_presence = (
        presence_head is not None
        and presence_weight > 0.0
        and sequence.has_presence_masks
    )
    if not need_topology and not need_presence:
        return zero, zero
    if cache is None:
        msg = "graph-state losses require a SequenceLatentCache of teacher latents"
        raise ValueError(msg)
    topology_terms: list[Tensor] = []
    presence_terms: list[Tensor] = []
    num_pairs = sequence.num_timesteps - 1
    for timestep in range(num_pairs):
        z_t = cache.z[timestep]
        snapshot_t = sequence[timestep]
        snapshot_t1 = sequence[timestep + 1]
        if need_topology:
            if isinstance(head, SparseCandidateTopologyHead):
                candidates = build_supervision_index(
                    int(z_t.shape[0]),
                    head.candidate_k,
                    snapshot_t.edge_index,
                    snapshot_t1.edge_index,
                    device=z_t.device,
                )
                logits = head.pair_logits(z_t, candidates)
                labels = candidate_edge_labels(
                    candidates,
                    snapshot_t1.edge_index,
                    int(z_t.shape[0]),
                )
                topology_terms.append(
                    torch.nn.functional.binary_cross_entropy_with_logits(logits, labels)
                )
            elif isinstance(head, PredictedTopologyHead):
                logits = head.pairwise_logits(z_t)
                index = dense_offdiag_index(int(z_t.shape[0]), device=z_t.device)
                labels = candidate_edge_labels(
                    index,
                    snapshot_t1.edge_index,
                    int(z_t.shape[0]),
                )
                topology_terms.append(
                    torch.nn.functional.binary_cross_entropy_with_logits(
                        logits[index[0], index[1]],
                        labels,
                    )
                )
        if need_presence:
            target = sequence.presence_mask_at(timestep + 1).to(
                dtype=z_t.dtype, device=z_t.device
            )
            logits = presence_head(z_t)
            presence_terms.append(
                torch.nn.functional.binary_cross_entropy_with_logits(logits, target)
            )
    topology = torch.stack(topology_terms).mean() if topology_terms else zero
    presence = torch.stack(presence_terms).mean() if presence_terms else zero
    return topology, presence


def compute_rollout_loss(
    model: TrainableKoopmanModel,
    sequence: SnapshotSequence,
    *,
    horizon: int,
    start_indices: Sequence[int],
    cache: SequenceLatentCache | None = None,
) -> Tensor:
    """Average the error of multi-step forecasts over several starting points.

    Models with ``learn_topology`` use their learned graph.

    Parameters
    ----------
    model : TrainableKoopmanModel
        The model.
    sequence : GraphSnapshotSequence or HeteroGraphSnapshotSequence
        Training trajectory.
    horizon : int
        Number of steps per forecast.
    start_indices : sequence of int
        Positions of the starting snapshots.
    cache : SequenceLatentCache or None, optional
        Encoded trajectory, to avoid encoding the starting snapshots again.

    Returns
    -------
    Tensor
        Mean loss.
    """
    if len(start_indices) == 1:
        return rollout_sequence_loss(
            model,
            sequence,
            horizon=horizon,
            start=start_indices[0],
            cache=cache,
        )
    return rollout_multi_start_loss(
        model,
        sequence,
        horizon=horizon,
        start_indices=start_indices,
        cache=cache,
    )


def clear_operator_caches(koopman: object) -> None:
    """Forget matrices that the operator computed before this loss evaluation.

    Parameters
    ----------
    koopman : object
        Operator of the model.
    """
    if isinstance(
        koopman, (ContinuousGraphKoopmanOperator, ContinuousHeteroGraphKoopmanOperator)
    ):
        koopman.clear_transition_cache()
    for module in koopman.modules() if isinstance(koopman, torch.nn.Module) else ():
        clear = getattr(module, "clear_assembled_cache", None)
        if callable(clear):
            clear()


def compute_training_loss(
    model: TrainableKoopmanModel,
    sequence: SnapshotSequence,
    loss_weights: LossWeights,
    *,
    extra_losses: ExtraLosses | None = None,
    rollout_horizon: int | None = None,
    rollout_start_indices: Sequence[int] | Literal["tiled"] | None = None,
) -> TrainingLossBreakdown:
    """Compute every active term of the training loss for one trajectory.

    Parameters
    ----------
    model : TrainableKoopmanModel
        Model being trained.
    sequence : SnapshotSequence
        Trajectory or window.
    loss_weights : LossWeights
        Weights of the terms. Terms with weight zero are not computed.
    extra_losses : ExtraLosses or None, optional
        Known equations for the ``lie`` and ``pde`` terms.
    rollout_horizon : int or None, optional
        Steps per forecast in the rollout term. ``None`` uses the whole sequence.
    rollout_start_indices : sequence of int, "tiled", or None, optional
        Where these forecasts start. ``None`` uses the first snapshot. ``"tiled"``
        places them one after another.

    Returns
    -------
    TrainingLossBreakdown
        The unweighted terms and the weighted sum.

    Notes
    -----
    With ``dynamics_mode="stochastic"``, the errors are those of the mean forecast,
    because random forecasts would favor zero noise. The noise scale is trained by its
    own likelihood, which is not included in the reported total. Early stopping
    therefore watches the errors.
    """
    koopman = model.koopman
    # Encoders with physics features and known equations keep the edges of the data.
    data = sequence
    sequence = use_learned_graph(model, sequence)
    with suspend_process_noise(koopman):
        breakdown = _compute_training_loss(
            model,
            sequence,
            loss_weights,
            extra_losses=extra_losses,
            rollout_horizon=rollout_horizon,
            rollout_start_indices=rollout_start_indices,
            data=data,
        )
    if not getattr(koopman, "stochastic", False):
        return breakdown
    likelihood = compute_process_noise_nll(model, data)
    return replace(breakdown, total=breakdown.total + likelihood - likelihood.detach())


def _compute_training_loss(
    model: TrainableKoopmanModel,
    sequence: SnapshotSequence,
    loss_weights: LossWeights,
    *,
    extra_losses: ExtraLosses | None = None,
    rollout_horizon: int | None = None,
    rollout_start_indices: Sequence[int] | Literal["tiled"] | None = None,
    data: SnapshotSequence | None = None,
) -> TrainingLossBreakdown:
    """Compute the loss terms, sharing encodings and forecasts between them.

    Parameters
    ----------
    model : TrainableKoopmanModel
        The model.
    sequence : GraphSnapshotSequence or HeteroGraphSnapshotSequence
        Trajectory or window with at least two snapshots.
    loss_weights : LossWeights
        Weights of the terms.
    extra_losses : ExtraLosses or None, optional
        Known equations. Required if the ``lie`` or ``pde`` weight is not zero.
    rollout_horizon : int or None, optional
        Steps per forecast in the rollout term. Defaults to ``num_timesteps - 1``.
    rollout_start_indices : sequence of int, "tiled", or None, optional
        Where these forecasts start. ``None`` means ``[0]``.
    data : SnapshotSequence or None, optional
        The trajectory with the edges of the data, for encoders and known equations, if
        ``sequence`` has the learned graph. Defaults to ``sequence``.

    Returns
    -------
    TrainingLossBreakdown
        The unweighted terms and the weighted sum.

    Raises
    ------
    ValueError
        If a loss term compares two snapshots and ``sequence`` has fewer than two.
    """
    data = sequence if data is None else data
    # Continuous operators keep matrices for one evaluation only.
    koopman = model.koopman
    clear_operator_caches(koopman)

    if isinstance(sequence, HeteroGraphSnapshotSequence):
        _validate_hetero_fit_surface(
            sequence,
            loss_weights,
            extra_losses=extra_losses,
        )

    device = next(model.parameters()).device
    needs_shared_predictions = (
        loss_weights.reconstruction != 0.0
        or loss_weights.pde != 0.0
        or loss_weights.worst_case != 0.0
    )
    needs_latent_cache = (
        needs_shared_predictions
        or loss_weights.forward != 0.0
        or loss_weights.backward != 0.0
        or loss_weights.rollout != 0.0
        or loss_weights.vamp2 != 0.0
        or loss_weights.autoencoding != 0.0
        or getattr(model, "graph_dynamics", None) is not None
    )
    batch = StaticTopologyBatch.build(model, sequence) if needs_latent_cache else None
    latents: Tensor | None = None
    advanced: Tensor | None = None
    predictions: list[Tensor | dict[str, Tensor]] | None = None
    if batch is None:
        cache = encode_sequence_latents(model, data) if needs_latent_cache else None
        if needs_shared_predictions and cache is not None:
            predictions = one_step_predictions(model, sequence, cache=cache)
    else:
        latents = batch.encode()
        cache = SequenceLatentCache(z=list(latents.unbind(0)))
        if needs_shared_predictions or loss_weights.forward != 0.0:
            if sequence.num_timesteps < 2:
                msg = "snapshot sequence must contain at least 2 snapshots for training"
                raise ValueError(msg)
            advanced = batch.advance(latents[:-1])
        if needs_shared_predictions:
            assert advanced is not None
            predictions = list(batch.decode(advanced).unbind(0))

    if loss_weights.reconstruction != 0.0:
        reconstruction = compute_sequence_loss(
            model,
            sequence,
            cache=cache,
            predictions=predictions,
        )
    else:
        reconstruction = torch.zeros((), device=device)

    if loss_weights.forward != 0.0:
        if advanced is not None and latents is not None:
            forward = torch.nn.functional.mse_loss(advanced, latents[1:])
        else:
            forward = compute_forward_consistency_sequence_loss(
                model, sequence, cache=cache
            )
        if loss_weights.normalize_forward:
            assert cache is not None
            forward = forward * forward_normalization_scale(sequence, cache)
    else:
        forward = torch.zeros((), device=device)

    if loss_weights.autoencoding != 0.0:
        if batch is not None and latents is not None:
            autoencoding = torch.nn.functional.mse_loss(
                batch.decode(latents), batch.features
            )
        else:
            autoencoding = compute_autoencoding_sequence_loss(
                model, sequence, cache=cache
            )
    else:
        autoencoding = torch.zeros((), device=device)

    if loss_weights.backward != 0.0:
        backward = compute_backward_consistency_sequence_loss(
            model, sequence, cache=cache
        )
    else:
        backward = torch.zeros((), device=device)

    if loss_weights.eigenvalue != 0.0:
        eigenvalue = compute_eigenvalue_regularization_loss(model, sequence)
    else:
        eigenvalue = torch.zeros((), device=device)

    lie = compute_lie_consistency_loss(
        model,
        data,
        weight=loss_weights.lie,
        extra_losses=extra_losses,
    )
    pde = compute_pde_residual_loss(
        model,
        data,
        weight=loss_weights.pde,
        extra_losses=extra_losses,
        predictions=predictions,
    )
    sparsity = compute_sparsity_loss(model, weight=loss_weights.sparsity)
    worst_case = compute_worst_case_reconstruction_loss(
        model,
        sequence,
        weight=loss_weights.worst_case,
        predictions=predictions,
    )
    if isinstance(sequence, GraphSnapshotSequence):
        vamp2 = compute_vamp2_loss(
            model,
            sequence,
            weight=loss_weights.vamp2,
            cache=cache,
        )
    else:
        vamp2 = torch.zeros((), device=device)

    if loss_weights.rollout != 0.0:
        horizon, starts = sequence_rollout_plan(
            sequence.num_timesteps, rollout_horizon, rollout_start_indices
        )
        if batch is not None and latents is not None:
            rollout = batch.rollout_loss(latents, horizon=horizon, start_indices=starts)
        else:
            rollout = compute_rollout_loss(
                model,
                sequence,
                horizon=horizon,
                start_indices=starts,
                cache=cache,
            )
    else:
        rollout = torch.zeros((), device=device)

    topology, presence = compute_graph_dynamics_losses(
        model,
        sequence,
        cache=cache,
        device=device,
    )
    config = getattr(model, "graph_dynamics", None)
    topology_weight = 0.0 if config is None else float(config.topology_loss_weight)
    presence_weight = 0.0 if config is None else float(config.presence_loss_weight)

    total = (
        loss_weights.reconstruction * reconstruction
        + loss_weights.forward * forward
        + loss_weights.backward * backward
        + loss_weights.rollout * rollout
        + loss_weights.eigenvalue * eigenvalue
        + loss_weights.lie * lie
        + loss_weights.pde * pde
        + loss_weights.sparsity * sparsity
        + loss_weights.worst_case * worst_case
        + loss_weights.vamp2 * vamp2
        + loss_weights.autoencoding * autoencoding
        + topology_weight * topology
        + presence_weight * presence
    )
    return TrainingLossBreakdown(
        reconstruction=reconstruction,
        forward=forward,
        backward=backward,
        rollout=rollout,
        eigenvalue=eigenvalue,
        lie=lie,
        pde=pde,
        sparsity=sparsity,
        worst_case=worst_case,
        vamp2=vamp2,
        topology=topology,
        presence=presence,
        autoencoding=autoencoding,
        total=total,
    )


__all__ = [
    "compute_autoencoding_sequence_loss",
    "compute_backward_consistency_sequence_loss",
    "compute_eigenvalue_regularization_loss",
    "compute_forward_consistency_sequence_loss",
    "compute_graph_dynamics_losses",
    "compute_rollout_loss",
    "compute_sequence_loss",
    "compute_training_loss",
    "one_step_loss",
]
