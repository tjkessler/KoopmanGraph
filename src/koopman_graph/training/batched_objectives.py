"""The training loss of several trajectories, partly computed in one batch.

The graphs of all trajectories are placed side by side as one large graph without edges
between them. The result equals the mean of the separate losses. Used by ``fit(...,
batch_graphs=True)``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import Literal

import torch
from torch import Tensor, nn
from torch_geometric.data import Batch

from koopman_graph.data import GraphSnapshotSequence
from koopman_graph.data.batching import collate_graph_trajectories
from koopman_graph.data.delay_windows import apply_observation_mask_to_features
from koopman_graph.graph_utils import propagate_latent, snapshot_edge_weight
from koopman_graph.losses import masked_mse_loss
from koopman_graph.nn import HypergraphEncoder, RelGraphEncoder
from koopman_graph.nn.constraint_decoders import (
    LinearConservingDecoder,
    MassConservingDecoder,
)
from koopman_graph.operators import (
    ContinuousGraphKoopmanOperator,
    ContinuousHeteroGraphKoopmanOperator,
    ContinuousKoopmanOperator,
    GlobalLocalKoopmanOperator,
    HeteroGraphKoopmanOperator,
    HypergraphKoopmanOperator,
    MixtureKoopmanOperator,
    ParametricKoopmanOperator,
    SwitchedKoopmanOperator,
)
from koopman_graph.protocols import TrainableKoopmanModel
from koopman_graph.training.history import (
    ExtraLosses,
    LossWeights,
    TrainingLossBreakdown,
    mean_training_loss_breakdown,
)
from koopman_graph.training.objectives import compute_training_loss
from koopman_graph.training.pair_objectives import model_default_delta_t

__all__ = [
    "compute_batched_training_loss",
    "validate_graph_batching_request",
]


def validate_graph_batching_request(
    model: TrainableKoopmanModel,
    sequences: Sequence[GraphSnapshotSequence],
) -> None:
    """Raise an error if trajectories cannot be computed in one batch.

    Parameters
    ----------
    model : TrainableKoopmanModel
        Model to train.
    sequences : sequence of GraphSnapshotSequence
        Trajectories to combine.

    Raises
    ------
    TypeError
        If a trajectory is not a :class:`~koopman_graph.data.GraphSnapshotSequence`.
    ValueError
        If the model or the data use several edge types, hyperedges, continuous time,
        controls, delays, node groups, a learned graph, or timestamps.
    """
    if not sequences:
        msg = "batch_graphs=True requires at least one GraphSnapshotSequence"
        raise ValueError(msg)
    for index, sequence in enumerate(sequences):
        if not isinstance(sequence, GraphSnapshotSequence):
            msg = (
                "batch_graphs=True requires homogeneous GraphSnapshotSequence "
                f"trajectories; index {index} has type {type(sequence).__name__}"
            )
            raise TypeError(msg)
        if sequence.has_controls:
            msg = (
                "batch_graphs=True is unsupported with control_inputs; "
                f"sequence {index} has controls"
            )
            raise ValueError(msg)
        if sequence.has_hyperedges:
            msg = (
                "batch_graphs=True is unsupported with hyperedge incidence; "
                f"sequence {index} has hyperedges"
            )
            raise ValueError(msg)
        if sequence.has_timestamps:
            msg = (
                "batch_graphs=True is unsupported with timestamps; "
                f"sequence {index} has timestamps"
            )
            raise ValueError(msg)

    if int(getattr(model, "n_delays", 1)) > 1:
        msg = "batch_graphs=True is unsupported with delay embeddings (n_delays>1)"
        raise ValueError(msg)
    if int(getattr(model, "control_dim", 0)) > 0:
        msg = "batch_graphs=True is unsupported when control_dim > 0"
        raise ValueError(msg)
    if getattr(model, "learns_pairwise_topology", False):
        msg = "batch_graphs=True is unsupported with learned pairwise topology"
        raise ValueError(msg)
    if getattr(model, "adaptive_topology", None) is not None:
        msg = "batch_graphs=True is unsupported with adaptive topology"
        raise ValueError(msg)
    if getattr(model, "predicted_topology", None) is not None:
        config = getattr(model, "graph_dynamics", None)
        if config is not None and bool(config.recursive_training):
            msg = (
                "batch_graphs=True is unsupported with recursive graph-state "
                "topology (predicted Â feeds the operator step)"
            )
            raise ValueError(msg)
    if getattr(model, "uses_hypergraph_koopman", False):
        msg = "batch_graphs=True is unsupported with hypergraph Koopman operators"
        raise ValueError(msg)

    encoder = model.encoder
    if isinstance(encoder, (RelGraphEncoder, HypergraphEncoder)):
        msg = (
            "batch_graphs=True is unsupported with RelGraph or hypergraph "
            f"encoders; got {type(encoder).__name__}"
        )
        raise ValueError(msg)

    koopman = model.koopman
    if isinstance(
        koopman,
        (
            ContinuousKoopmanOperator,
            ContinuousGraphKoopmanOperator,
            ContinuousHeteroGraphKoopmanOperator,
            HeteroGraphKoopmanOperator,
            HypergraphKoopmanOperator,
            GlobalLocalKoopmanOperator,
            # These operators choose one map for the whole graph, which several graphs
            # in a batch would have to share.
            MixtureKoopmanOperator,
            ParametricKoopmanOperator,
            SwitchedKoopmanOperator,
        ),
    ):
        msg = (
            "batch_graphs=True requires a discrete per-node or graph Koopman "
            f"operator; got {type(koopman).__name__}"
        )
        raise ValueError(msg)
    if getattr(koopman, "stochastic", False):
        msg = "batch_graphs=True is unsupported with dynamics_mode='stochastic'"
        raise ValueError(msg)
    if getattr(koopman, "auto_orbits", False) or getattr(
        koopman, "isotypic_symmetry", False
    ):
        msg = "batch_graphs=True is unsupported with orbit-tied or isotypic operators"
        raise ValueError(msg)
    if getattr(koopman, "orbit_partition", None) is not None:
        msg = "batch_graphs=True is unsupported with orbit-tied operators"
        raise ValueError(msg)
    if getattr(koopman, "uses_orbit_selves", False):
        msg = "batch_graphs=True is unsupported with orbit-tied operators"
        raise ValueError(msg)


def _per_graph_mse(
    prediction: Tensor,
    target: Tensor,
    time_batch: Batch,
    node_masks: Sequence[Tensor | None] | None,
) -> Tensor:
    """Return the mean squared error of each graph in a batch.

    The errors are averaged within each graph first, so large graphs do not weigh more
    than small ones.

    Parameters
    ----------
    prediction : Tensor
        Predictions of all graphs, stacked, with shape ``(sum_g N_g, F)``.
    target : Tensor
        Targets with the same shape.
    time_batch : Batch
        Batch whose ``ptr`` marks where each graph starts.
    node_masks : sequence of Tensor or None, or None
        Observed nodes per graph.

    Returns
    -------
    Tensor
        One error per graph.
    """
    ptr = time_batch.ptr
    num_graphs = int(time_batch.num_graphs)
    losses: list[Tensor] = []
    for graph_id in range(num_graphs):
        start = int(ptr[graph_id].item())
        stop = int(ptr[graph_id + 1].item())
        pred_g = prediction[start:stop]
        tgt_g = target[start:stop]
        mask_g = None if node_masks is None else node_masks[graph_id]
        if mask_g is None:
            losses.append(nn.functional.mse_loss(pred_g, tgt_g))
        else:
            losses.append(masked_mse_loss(pred_g, tgt_g, mask_g))
    return torch.stack(losses)


def _optional_edge_weight(snapshot: Batch) -> Tensor | None:
    """Return the edge weights of a batch, if it has any.

    Parameters
    ----------
    snapshot : Batch
        Snapshots of all graphs at one time.

    Returns
    -------
    Tensor or None
        Edge weights or ``None``.
    """
    return snapshot_edge_weight(snapshot)


def _needs_non_vectorized_terms(
    loss_weights: LossWeights,
    model: TrainableKoopmanModel | None = None,
) -> bool:
    """Return whether a loss term is active that is computed per trajectory.

    Parameters
    ----------
    loss_weights : LossWeights
        Weights of the loss terms.
    model : TrainableKoopmanModel or None, optional
        Model, to check for predicted edges.

    Returns
    -------
    bool
        ``True`` if any term other than one-step prediction and forward consistency
        without normalization is active.
    """
    if (
        loss_weights.backward != 0.0
        or loss_weights.rollout != 0.0
        or loss_weights.eigenvalue != 0.0
        or loss_weights.lie != 0.0
        or loss_weights.pde != 0.0
        or loss_weights.sparsity != 0.0
        or loss_weights.worst_case != 0.0
        or loss_weights.vamp2 != 0.0
        or loss_weights.autoencoding != 0.0
        or (loss_weights.forward != 0.0 and loss_weights.normalize_forward)
    ):
        return True
    config = None if model is None else getattr(model, "graph_dynamics", None)
    if config is None:
        return False
    return (
        float(config.topology_loss_weight) > 0.0
        or float(config.presence_loss_weight) > 0.0
    )


def compute_batched_training_loss(
    model: TrainableKoopmanModel,
    sequences: Sequence[GraphSnapshotSequence],
    loss_weights: LossWeights,
    *,
    extra_losses: ExtraLosses | None = None,
    rollout_horizon: int | None = None,
    rollout_start_indices: Sequence[int] | Literal["tiled"] | None = None,
) -> TrainingLossBreakdown:
    """Compute the training loss of several trajectories in one batch.

    One-step prediction, and forward consistency unless it is normalized, are computed
    together. The other terms are computed one trajectory at a time. The result equals
    the mean of the separate losses.

    Parameters
    ----------
    model : TrainableKoopmanModel
        Discrete model with ``koopman="pernode"`` or ``"graph"``.
    sequences : sequence of GraphSnapshotSequence
        Trajectories of the same length. Their graphs may differ in size.
    loss_weights : LossWeights
        Weights of the loss terms.
    extra_losses : ExtraLosses or None, optional
        Known equations for the ``lie`` and ``pde`` terms.
    rollout_horizon : int or None, optional
        Steps per forecast in the rollout term. ``None`` uses the whole trajectory.
    rollout_start_indices : sequence of int, "tiled", or None, optional
        Where these forecasts start. ``None`` uses the first snapshot. ``"tiled"``
        places them one after another.

    Returns
    -------
    TrainingLossBreakdown
        The unweighted terms and the weighted sum.

    Raises
    ------
    TypeError
        If a trajectory has an unsupported type.
    ValueError
        If the trajectories have different lengths or fewer than two snapshots, the
        decoder conserves a total, or the model cannot be batched; see
        :func:`validate_graph_batching_request`.
    """
    validate_graph_batching_request(model, sequences)
    if isinstance(model.decoder, (MassConservingDecoder, LinearConservingDecoder)):
        msg = (
            "batch_graphs=True decodes several graphs at once, so a conserving "
            "decoder would conserve their joint sum instead of each graph's; use "
            "batch_graphs=False"
        )
        raise ValueError(msg)
    if sequences[0].num_timesteps < 2:
        msg = "snapshot sequence must contain at least 2 snapshots for training"
        raise ValueError(msg)

    device = next(model.parameters()).device
    reconstruction = torch.zeros((), device=device)
    forward = torch.zeros((), device=device)
    vectorize_recon = loss_weights.reconstruction != 0.0
    # The variance is that of each trajectory, not of the batch.
    vectorize_forward = (
        loss_weights.forward != 0.0 and not loss_weights.normalize_forward
    )

    if vectorize_recon or vectorize_forward:
        batched = collate_graph_trajectories(sequences)
        num_times = batched.num_timesteps
        time_batches = [
            batched.graphs_at_time(timestep) for timestep in range(num_times)
        ]
        latents = []
        for timestep, time_batch in enumerate(time_batches):
            # As in ``encode_at``: features of nodes without a reading are zero.
            observed = [
                sequence.observation_mask_at(timestep)
                if sequence.has_observation_masks
                else torch.ones(sequence.num_nodes, dtype=torch.bool, device=device)
                for sequence in sequences
            ]
            inputs = time_batch.clone()
            inputs.x = apply_observation_mask_to_features(
                time_batch.x, torch.cat(observed)
            )
            latents.append(model.encode(inputs))
        default_delta_t = model_default_delta_t(model)
        num_pairs = num_times - 1
        recon_pairs: list[Tensor] = []
        forward_pairs: list[Tensor] = []
        for timestep in range(num_pairs):
            source = time_batches[timestep]
            target_batch = time_batches[timestep + 1]
            z_next = propagate_latent(
                model.koopman,
                latents[timestep],
                default_delta_t=default_delta_t,
                edge_index=target_batch.edge_index,
                edge_weight=_optional_edge_weight(target_batch),
            )
            if vectorize_recon:
                prediction = model.decoder(
                    z_next,
                    target_batch.edge_index,
                    _optional_edge_weight(target_batch),
                )
                recon_masks = [
                    sequence.loss_mask_at(timestep + 1) for sequence in sequences
                ]
                recon_pairs.append(
                    _per_graph_mse(
                        prediction,
                        target_batch.x,
                        source,
                        recon_masks,
                    )
                )
            if vectorize_forward:
                pair_masks = [
                    sequence.pair_loss_mask(timestep) for sequence in sequences
                ]
                forward_pairs.append(
                    _per_graph_mse(
                        z_next,
                        latents[timestep + 1],
                        source,
                        pair_masks,
                    )
                )
        if vectorize_recon:
            reconstruction = torch.stack(recon_pairs, dim=0).mean(dim=0).mean()
        if vectorize_forward:
            forward = torch.stack(forward_pairs, dim=0).mean(dim=0).mean()

    backward = torch.zeros((), device=device)
    rollout = torch.zeros((), device=device)
    eigenvalue = torch.zeros((), device=device)
    lie = torch.zeros((), device=device)
    pde = torch.zeros((), device=device)
    sparsity = torch.zeros((), device=device)
    worst_case = torch.zeros((), device=device)
    vamp2 = torch.zeros((), device=device)
    topology = torch.zeros((), device=device)
    presence = torch.zeros((), device=device)
    autoencoding = torch.zeros((), device=device)
    if _needs_non_vectorized_terms(loss_weights, model):
        rest_weights = replace(
            loss_weights,
            reconstruction=0.0,
            forward=0.0 if vectorize_forward else loss_weights.forward,
        )
        rest = mean_training_loss_breakdown(
            [
                compute_training_loss(
                    model,
                    sequence,
                    rest_weights,
                    extra_losses=extra_losses,
                    rollout_horizon=rollout_horizon,
                    rollout_start_indices=rollout_start_indices,
                )
                for sequence in sequences
            ]
        )
        if not vectorize_forward:
            forward = rest.forward
        autoencoding = rest.autoencoding
        backward = rest.backward
        rollout = rest.rollout
        eigenvalue = rest.eigenvalue
        lie = rest.lie
        pde = rest.pde
        sparsity = rest.sparsity
        worst_case = rest.worst_case
        vamp2 = rest.vamp2
        topology = rest.topology
        presence = rest.presence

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
