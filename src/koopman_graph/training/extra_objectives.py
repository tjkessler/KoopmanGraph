"""Loss terms for known equations, sparsity, worst case, and VAMP-2."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch
from torch import Tensor
from torch_geometric.data import Data

from koopman_graph.baselines.vamp2 import vamp2_loss
from koopman_graph.data import (
    GraphSnapshotSequence,
    resolve_pair_delta_t,
)
from koopman_graph.losses import (
    KoopmanSparsityLoss,
    LieConsistencyLoss,
    PDEResidualLoss,
    WorstCaseReconstructionLoss,
)
from koopman_graph.protocols import TrainableKoopmanModel
from koopman_graph.training.history import ExtraLosses
from koopman_graph.training.latent_cache import encode_sequence_latents
from koopman_graph.training.pair_objectives import (
    mean_pair_sequence_loss,
    model_default_delta_t,
    pair_control,
)

if TYPE_CHECKING:
    from koopman_graph.training.latent_cache import SequenceLatentCache

_LIE_CONSISTENCY_LOSS = LieConsistencyLoss()
_PDE_RESIDUAL_LOSS = PDEResidualLoss()
_KOOPMAN_SPARSITY_LOSS = KoopmanSparsityLoss()
_WORST_CASE_RECONSTRUCTION_LOSS = WorstCaseReconstructionLoss()


def _snapshot_with_x(snapshot: Data, x: Tensor) -> Data:
    """Copy a snapshot with other node features.

    Parameters
    ----------
    snapshot : Data
        Snapshot to copy.
    x : Tensor
        New node features.

    Returns
    -------
    Data
        The copy.
    """
    updated = snapshot.clone()
    updated.x = x
    return updated


def compute_lie_consistency_loss(
    model: TrainableKoopmanModel,
    sequence: GraphSnapshotSequence,
    *,
    weight: float,
    extra_losses: ExtraLosses | None,
) -> Tensor:
    """Average the disagreement between the generator and a known ``dx/dt``.

    Parameters
    ----------
    model : TrainableKoopmanModel
        Model in continuous time.
    sequence : GraphSnapshotSequence
        Snapshots at which the two are compared.
    weight : float
        Weight of the term. Nothing is computed for zero.
    extra_losses : ExtraLosses or None
        Holds the known right-hand side.

    Returns
    -------
    Tensor
        Mean loss.

    Raises
    ------
    ValueError
        If ``weight`` is not zero and the model is not continuous, ``extra_losses`` has
        no ``lie_dynamics_fn``, or a snapshot has no features.
    """
    device = next(model.parameters()).device
    if weight == 0.0:
        return torch.zeros((), device=device)
    if model.dynamics_mode != "continuous":
        msg = "Lie consistency requires model dynamics_mode='continuous'"
        raise ValueError(msg)
    if extra_losses is None or extra_losses.lie_dynamics_fn is None:
        msg = (
            "loss_weights.lie is non-zero but "
            "extra_losses.lie_dynamics_fn is not configured"
        )
        raise ValueError(msg)

    dynamics_from_snapshot = extra_losses.lie_dynamics_fn
    losses: list[Tensor] = []
    for snapshot in sequence:
        state = snapshot.x
        if state is None:
            msg = "Lie consistency requires snapshot.x"
            raise ValueError(msg)

        def observable_fn(x: Tensor, context: Data = snapshot) -> Tensor:
            """Encode node features on the graph of a snapshot.

            Parameters
            ----------
            x : Tensor
                Node features ``(num_nodes, channels)``.
            context : Data, optional
                Snapshot that supplies the graph.

            Returns
            -------
            Tensor
                Latent coordinates ``(num_nodes, latent_dim)``.
            """
            return model.encode(_snapshot_with_x(context, x))

        def dynamics_fn(x: Tensor, context: Data = snapshot) -> Tensor:
            """Evaluate the known right-hand side.

            Parameters
            ----------
            x : Tensor
                Node features ``(num_nodes, channels)``.
            context : Data, optional
                Snapshot that supplies the graph.

            Returns
            -------
            Tensor
                ``dx/dt`` at every node.
            """
            return dynamics_from_snapshot(_snapshot_with_x(context, x))

        losses.append(
            _LIE_CONSISTENCY_LOSS(
                state,
                observable_fn=observable_fn,
                dynamics_fn=dynamics_fn,
                koopman=model.koopman,
            )
        )
    return torch.stack(losses).mean()


def compute_pde_residual_loss(
    model: TrainableKoopmanModel,
    sequence: GraphSnapshotSequence,
    *,
    weight: float,
    extra_losses: ExtraLosses | None,
    predictions: Sequence[Tensor] | None = None,
) -> Tensor:
    """Average the residual of a known equation over one-step forecasts.

    Parameters
    ----------
    model : TrainableKoopmanModel
        The model.
    sequence : GraphSnapshotSequence
        Training trajectory.
    weight : float
        Weight of the term. Nothing is computed for zero.
    extra_losses : ExtraLosses or None
        Holds the residual function.
    predictions : sequence of Tensor or None, optional
        One-step forecasts, if already computed. There are ``T - 1``.

    Returns
    -------
    Tensor
        Mean loss.

    Raises
    ------
    ValueError
        If ``weight`` is not zero and ``extra_losses`` has no ``pde_residual_fn``, or
        ``predictions`` does not have one entry per step.
    """
    device = next(model.parameters()).device
    if weight == 0.0:
        return torch.zeros((), device=device)
    if extra_losses is None or extra_losses.pde_residual_fn is None:
        msg = (
            "loss_weights.pde is non-zero but "
            "extra_losses.pde_residual_fn is not configured"
        )
        raise ValueError(msg)

    residual_fn = extra_losses.pde_residual_fn
    losses: list[Tensor] = []
    default_delta_t = model_default_delta_t(model)
    num_pairs = sequence.num_timesteps - 1
    if predictions is not None and len(predictions) != num_pairs:
        msg = (
            f"predictions length ({len(predictions)}) must equal "
            f"num_pairs ({num_pairs})"
        )
        raise ValueError(msg)
    for timestep in range(num_pairs):
        target = sequence[timestep + 1]
        if predictions is None:
            prediction = model(
                sequence[timestep],
                control=pair_control(sequence, timestep),
                delta_t=resolve_pair_delta_t(
                    sequence,
                    timestep,
                    default_time_step=default_delta_t,
                ),
            )
        else:
            prediction = predictions[timestep]
        losses.append(
            _PDE_RESIDUAL_LOSS(
                prediction,
                target,
                pde_fn=residual_fn,
                mask=sequence.loss_mask_at(timestep + 1),
            )
        )
    return torch.stack(losses).mean()


def compute_sparsity_loss(
    model: TrainableKoopmanModel,
    *,
    weight: float,
) -> Tensor:
    """Return the penalty that favors a sparse operator.

    Parameters
    ----------
    model : TrainableKoopmanModel
        Model whose matrices are penalized.
    weight : float
        Weight of the term. Nothing is computed for zero.

    Returns
    -------
    Tensor
        The penalty.
    """
    device = next(model.parameters()).device
    if weight == 0.0:
        return torch.zeros((), device=device)
    return _KOOPMAN_SPARSITY_LOSS(model.koopman)


def _worst_case_pair(
    model: TrainableKoopmanModel,
    sequence: GraphSnapshotSequence,
    timestep: int,
    *,
    prediction: Tensor | None = None,
) -> Tensor:
    """Return the largest prediction error over the nodes for one step.

    Parameters
    ----------
    model : TrainableKoopmanModel
        The model.
    sequence : GraphSnapshotSequence
        Training trajectory.
    timestep : int
        Position of the snapshot before the step.
    prediction : Tensor or None, optional
        Forecast, if already computed.

    Returns
    -------
    Tensor
        Largest mean squared error of a node.
    """
    target_mask = sequence.loss_mask_at(timestep + 1)
    if prediction is None:
        prediction = model(
            sequence[timestep],
            control=pair_control(sequence, timestep),
            delta_t=resolve_pair_delta_t(
                sequence,
                timestep,
                default_time_step=model_default_delta_t(model),
            ),
        )
    return _WORST_CASE_RECONSTRUCTION_LOSS(
        prediction,
        sequence[timestep + 1].x,
        target_mask,
    )


def compute_worst_case_reconstruction_loss(
    model: TrainableKoopmanModel,
    sequence: GraphSnapshotSequence,
    *,
    weight: float,
    predictions: Sequence[Tensor] | None = None,
) -> Tensor:
    """Average the largest prediction error over the nodes over all steps.

    Parameters
    ----------
    model : TrainableKoopmanModel
        The model.
    sequence : GraphSnapshotSequence
        Training trajectory.
    weight : float
        Weight of the term. Nothing is computed for zero.
    predictions : sequence of Tensor or None, optional
        One-step forecasts, if already computed. There are ``T - 1``.

    Returns
    -------
    Tensor
        Mean over the steps of the largest error of a node.

    Raises
    ------
    ValueError
        If ``predictions`` does not have one entry per step, or ``sequence`` has fewer
        than two snapshots.
    """
    device = next(model.parameters()).device
    if weight == 0.0:
        return torch.zeros((), device=device)
    if predictions is None:
        return mean_pair_sequence_loss(model, sequence, _worst_case_pair)

    num_pairs = sequence.num_timesteps - 1
    if sequence.num_timesteps < 2:
        msg = "GraphSnapshotSequence must contain at least 2 snapshots for training"
        raise ValueError(msg)
    if len(predictions) != num_pairs:
        msg = (
            f"predictions length ({len(predictions)}) must equal "
            f"num_pairs ({num_pairs})"
        )
        raise ValueError(msg)
    total_loss = torch.zeros((), device=device)
    for timestep in range(num_pairs):
        total_loss = total_loss + _worst_case_pair(
            model,
            sequence,
            timestep,
            prediction=predictions[timestep],
        )
    return total_loss / num_pairs


def compute_vamp2_loss(
    model: TrainableKoopmanModel,
    sequence: GraphSnapshotSequence,
    *,
    weight: float,
    cache: SequenceLatentCache | None = None,
) -> Tensor:
    """Return the negative VAMP-2 score of the latent coordinates.

    All nodes are flattened into one vector of length ``N · d``, so the graph is not
    used. See :func:`~koopman_graph.baselines.vamp2.vamp2_loss`.

    Parameters
    ----------
    model : TrainableKoopmanModel
        Model that encodes.
    sequence : GraphSnapshotSequence
        Trajectory with at least two snapshots.
    weight : float
        Weight of the term. Nothing is computed for zero.
    cache : SequenceLatentCache or None, optional
        Encoded trajectory, if already computed.

    Returns
    -------
    Tensor
        The negative score, without the weight.

    Raises
    ------
    ValueError
        If ``weight`` is not zero and ``sequence`` has fewer than two snapshots.
    """
    device = next(model.parameters()).device
    if weight == 0.0:
        return torch.zeros((), device=device)
    if sequence.num_timesteps < 2:
        msg = "GraphSnapshotSequence must contain at least 2 snapshots for VAMP-2"
        raise ValueError(msg)
    resolved = cache if cache is not None else encode_sequence_latents(model, sequence)
    features = torch.stack([z.reshape(-1) for z in resolved.z], dim=0)
    return vamp2_loss(features[:-1], features[1:])
