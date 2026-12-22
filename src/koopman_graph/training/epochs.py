"""One epoch of training or validation."""

from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from typing import Literal, cast

import torch
from torch import Tensor, nn
from torch.optim import Optimizer

from koopman_graph.data import (
    GraphSnapshotSequence,
    HeteroGraphSnapshotSequence,
    RolloutStartIndices,
    SnapshotSequence,
    WindowLikeSampler,
    resolve_rollout_start_indices,
)
from koopman_graph.protocols import TrainableKoopmanModel
from koopman_graph.training.batched_objectives import compute_batched_training_loss
from koopman_graph.training.history import (
    ExtraLosses,
    LossWeights,
    TrainingLossBreakdown,
    mean_training_loss_breakdown,
)
from koopman_graph.training.objectives import compute_training_loss
from koopman_graph.training.time_batching import compute_window_batch_loss

_AMP_NON_CUDA_WARNED = False


def prepare_training_amp(
    use_amp: bool,
    device: torch.device,
    amp_dtype: torch.dtype | None = None,
    *,
    grad_scaler: torch.amp.GradScaler | None = None,
) -> tuple[bool, torch.dtype | None, torch.amp.GradScaler | None]:
    """Decide whether to use mixed precision, and prepare the gradient scaler.

    Mixed precision needs CUDA. On other devices it warns once and is switched off.

    Parameters
    ----------
    use_amp : bool
        Whether the caller asked for mixed precision.
    device : torch.device
        Device of the model.
    amp_dtype : torch.dtype or None, optional
        Data type for mixed precision. Defaults to ``torch.float16``.
    grad_scaler : torch.amp.GradScaler or None, optional
        Scaler to reuse. Created if missing.

    Returns
    -------
    tuple
        Whether mixed precision is on, its data type, and the scaler.
    """
    global _AMP_NON_CUDA_WARNED
    if not use_amp:
        return False, None, None
    if device.type != "cuda":
        if not _AMP_NON_CUDA_WARNED:
            warnings.warn(
                "use_amp=True is only supported on CUDA; continuing in FP32 "
                f"on device type {device.type!r}.",
                UserWarning,
                stacklevel=2,
            )
            _AMP_NON_CUDA_WARNED = True
        return False, None, None
    resolved_dtype = torch.float16 if amp_dtype is None else amp_dtype
    scaler = (
        grad_scaler
        if grad_scaler is not None
        else torch.amp.GradScaler("cuda", enabled=True)
    )
    return True, resolved_dtype, scaler


GradientSync = Callable[[nn.Module, float], bool]


def _backward_optimizer_step(
    model: TrainableKoopmanModel,
    optimizer: Optimizer,
    total: Tensor,
    *,
    max_grad_norm: float | None,
    amp_enabled: bool,
    grad_scaler: torch.amp.GradScaler | None,
    sync_gradients: GradientSync | None = None,
    weight: float = 1.0,
) -> None:
    """Compute gradients and take one optimizer step.

    Parameters
    ----------
    model : TrainableKoopmanModel
        Model to train.
    optimizer : Optimizer
        Optimizer of the model.
    total : Tensor
        Loss.
    max_grad_norm : float or None
        Largest gradient norm, or ``None``.
    amp_enabled : bool
        Whether mixed precision is on.
    grad_scaler : torch.amp.GradScaler or None
        Gradient scaler for mixed precision.
    sync_gradients : callable or None, optional
        ``(model, weight) -> bool``. Averages gradients over processes and returns
        ``False`` if no process has any.
    weight : float, optional
        Number of samples behind the loss. Default is ``1.0``.

    Notes
    -----
    A batch without any observed target has a constant loss and is skipped.
    """
    empty = not total.requires_grad and any(p.requires_grad for p in model.parameters())
    if empty and sync_gradients is None:
        return
    if not empty:
        scaled = grad_scaler.scale(total) if amp_enabled and grad_scaler else total
        scaled.backward()
    elif amp_enabled and grad_scaler is not None:
        grad_scaler.scale(total)  # creates the scale factor on the first step
    if sync_gradients is not None and not sync_gradients(
        cast(nn.Module, model), weight
    ):
        return
    if amp_enabled and grad_scaler is not None:
        if max_grad_norm is not None:
            grad_scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        grad_scaler.step(optimizer)
        grad_scaler.update()
        return
    if max_grad_norm is not None:
        nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
    optimizer.step()


def train_one_epoch(
    model: TrainableKoopmanModel,
    sequences: SnapshotSequence | Sequence[SnapshotSequence],
    optimizer: Optimizer,
    loss_weights: LossWeights,
    *,
    extra_losses: ExtraLosses | None = None,
    max_grad_norm: float | None = None,
    rollout_horizon: int | None = None,
    rollout_start_indices: Sequence[int] | Literal["tiled"] | None = None,
    use_amp: bool = False,
    amp_dtype: torch.dtype | None = None,
    grad_scaler: torch.amp.GradScaler | None = None,
    batch_graphs: bool = False,
    sync_gradients: GradientSync | None = None,
) -> TrainingLossBreakdown:
    """Train for one epoch on whole trajectories, with one optimizer step.

    Parameters
    ----------
    model : TrainableKoopmanModel
        Model to train.
    sequences : SnapshotSequence or sequence of SnapshotSequence
        One or more trajectories.
    optimizer : Optimizer
        Optimizer of the model.
    loss_weights : LossWeights
        Weights of the loss terms.
    max_grad_norm : float or None, optional
        Largest gradient norm. ``None`` does not limit it.
    rollout_horizon : int or None, optional
        Steps per forecast in the rollout term. ``None`` uses the whole trajectory.
    rollout_start_indices : sequence of int, "tiled", or None, optional
        Where these forecasts start. ``None`` uses the first snapshot. ``"tiled"``
        places them one after another.
    extra_losses : ExtraLosses or None
        Known equations for the ``lie`` and ``pde`` terms.
    use_amp : bool, optional
        Mixed precision on CUDA. Default is ``False``.
    amp_dtype : torch.dtype or None, optional
        Data type for mixed precision. Default is ``torch.float16``.
    grad_scaler : torch.amp.GradScaler or None, optional
        Gradient scaler to reuse between epochs.
    batch_graphs : bool, optional
        Compute the one-step prediction of all trajectories in one batch. The loss is
        the same. Default is ``False``.
    sync_gradients : callable or None, optional
        Averages gradients over processes in distributed training.

    Returns
    -------
    TrainingLossBreakdown
        Loss terms averaged over the trajectories.
    """
    if isinstance(sequences, (GraphSnapshotSequence, HeteroGraphSnapshotSequence)):
        trajectory_list = [sequences]
    else:
        trajectory_list = list(sequences)

    device = next(model.parameters()).device
    amp_enabled, resolved_dtype, scaler = prepare_training_amp(
        use_amp,
        device,
        amp_dtype,
        grad_scaler=grad_scaler,
    )

    model.train()
    optimizer.zero_grad(set_to_none=True)

    def _epoch_breakdown() -> TrainingLossBreakdown:
        """Return the loss of the epoch.

        Returns
        -------
        TrainingLossBreakdown
            Loss terms averaged over the trajectories.
        """
        if batch_graphs:
            return compute_batched_training_loss(
                model,
                trajectory_list,
                loss_weights,
                extra_losses=extra_losses,
                rollout_horizon=rollout_horizon,
                rollout_start_indices=rollout_start_indices,
            )
        breakdowns = [
            compute_training_loss(
                model,
                sequence,
                loss_weights,
                extra_losses=extra_losses,
                rollout_horizon=rollout_horizon,
                rollout_start_indices=rollout_start_indices,
            )
            for sequence in trajectory_list
        ]
        return mean_training_loss_breakdown(breakdowns)

    if amp_enabled and resolved_dtype is not None:
        with torch.amp.autocast("cuda", dtype=resolved_dtype):
            breakdown = _epoch_breakdown()
    else:
        breakdown = _epoch_breakdown()
    _backward_optimizer_step(
        model,
        optimizer,
        breakdown.total,
        max_grad_norm=max_grad_norm,
        amp_enabled=amp_enabled,
        grad_scaler=scaler,
        sync_gradients=sync_gradients,
        weight=len(trajectory_list),
    )
    return breakdown


def train_windowed_epoch(
    model: TrainableKoopmanModel,
    sampler: WindowLikeSampler,
    optimizer: Optimizer,
    loss_weights: LossWeights,
    *,
    extra_losses: ExtraLosses | None = None,
    epoch: int = 0,
    max_grad_norm: float | None = None,
    rollout_horizon: int | None = None,
    rollout_start_indices: RolloutStartIndices = None,
    rollout_starts_per_epoch: int | None = None,
    rollout_start_seed: int | None = None,
    use_amp: bool = False,
    amp_dtype: torch.dtype | None = None,
    grad_scaler: torch.amp.GradScaler | None = None,
    sync_gradients: GradientSync | None = None,
) -> TrainingLossBreakdown:
    """Train for one epoch on windows, with one optimizer step per batch.

    The returned loss is averaged over all windows. With a
    :class:`~koopman_graph.data.NeighborWindowSampler`, windows contain a subgraph, so
    the loss only approximates that of the full graph.

    Parameters
    ----------
    model : TrainableKoopmanModel
        Model to train.
    sampler : WindowSampler or NeighborWindowSampler
        Source of the windows.
    optimizer : Optimizer
        Optimizer of the model.
    loss_weights : LossWeights
        Weights of the loss terms.
    epoch : int, optional
        Epoch, counted from zero. Changes the order of the windows. Default is ``0``.
    max_grad_norm : float or None, optional
        Largest gradient norm. ``None`` does not limit it.
    rollout_horizon : int or None, optional
        Steps per forecast in the rollout term. Defaults to ``window_length - 1``.
    rollout_start_indices : sequence of int, "all", "tiled", or None, optional
        Where these forecasts start within a window. ``None`` uses the first snapshot.
        ``"tiled"`` places them one after another.
    rollout_starts_per_epoch : int or None, optional
        Number of random starting points, used instead of ``rollout_start_indices``. All
        windows of the epoch share them.
    rollout_start_seed : int or None, optional
        Seed of these random points. Epoch ``e`` uses ``rollout_start_seed + e``.
    extra_losses : ExtraLosses or None
        Known equations for the ``lie`` and ``pde`` terms.
    use_amp : bool, optional
        Mixed precision on CUDA. Default is ``False``.
    amp_dtype : torch.dtype or None, optional
        Data type for mixed precision. Default is ``torch.float16``.
    grad_scaler : torch.amp.GradScaler or None, optional
        Gradient scaler to reuse between epochs.
    sync_gradients : callable or None, optional
        Averages gradients over processes in distributed training.

    Returns
    -------
    TrainingLossBreakdown
        Loss terms averaged over the windows.

    Raises
    ------
    ValueError
        If a forecast of the rollout term does not fit in a window.
    """
    horizon = sampler.window_length - 1 if rollout_horizon is None else rollout_horizon
    reference_window = sampler.sequences[0].slice(0, sampler.window_length)
    starts = None
    if loss_weights.rollout != 0.0:
        starts = resolve_rollout_start_indices(
            reference_window,
            horizon=horizon,
            rollout_start_indices=rollout_start_indices,
            rollout_starts_per_epoch=rollout_starts_per_epoch,
            rollout_start_seed=rollout_start_seed,
            epoch=epoch,
        )

    device = next(model.parameters()).device
    amp_enabled, resolved_dtype, scaler = prepare_training_amp(
        use_amp,
        device,
        amp_dtype,
        grad_scaler=grad_scaler,
    )

    model.train()
    weighted_terms: dict[str, Tensor] | None = None
    window_count = steps = 0
    for batch in sampler.iter_epoch(epoch):
        steps += 1
        optimizer.zero_grad(set_to_none=True)
        autocast = (
            torch.amp.autocast("cuda", dtype=resolved_dtype)
            if amp_enabled and resolved_dtype is not None
            else nullcontext()
        )
        with autocast:
            batch_breakdown = (
                None
                if extra_losses is not None
                else compute_window_batch_loss(
                    model,
                    batch,
                    loss_weights,
                    rollout_horizon=rollout_horizon,
                    rollout_start_indices=starts,
                )
            )
            if batch_breakdown is None:
                batch_breakdown = mean_training_loss_breakdown(
                    [
                        compute_training_loss(
                            model,
                            window,
                            loss_weights,
                            extra_losses=extra_losses,
                            rollout_horizon=rollout_horizon,
                            rollout_start_indices=starts,
                        )
                        for window in batch
                    ]
                )
        _backward_optimizer_step(
            model,
            optimizer,
            batch_breakdown.total,
            max_grad_norm=max_grad_norm,
            amp_enabled=amp_enabled,
            grad_scaler=scaler,
            sync_gradients=sync_gradients,
            weight=len(batch),
        )

        batch_size = len(batch)
        detached = {
            name: getattr(batch_breakdown, name).detach() * batch_size
            for name in (
                "reconstruction",
                "forward",
                "backward",
                "rollout",
                "eigenvalue",
                "lie",
                "pde",
                "sparsity",
                "worst_case",
                "vamp2",
                "topology",
                "presence",
                "autoencoding",
                "total",
            )
        }
        if weighted_terms is None:
            weighted_terms = detached
        else:
            for name, value in detached.items():
                weighted_terms[name] = weighted_terms[name] + value
        window_count += batch_size

    count_steps = getattr(sampler, "batches_per_epoch", None)
    if sync_gradients is not None and count_steps is not None:
        # A process with fewer windows still joins every optimizer step.
        for _ in range(steps, count_steps(epoch)):
            optimizer.zero_grad(set_to_none=True)
            _backward_optimizer_step(
                model,
                optimizer,
                torch.zeros((), device=device),
                max_grad_norm=max_grad_norm,
                amp_enabled=amp_enabled,
                grad_scaler=scaler,
                sync_gradients=sync_gradients,
                weight=0.0,
            )
    if weighted_terms is None:
        return TrainingLossBreakdown.zeros(device)
    return TrainingLossBreakdown(
        **{name: value / window_count for name, value in weighted_terms.items()}
    )


def eval_one_epoch(
    model: TrainableKoopmanModel,
    sequences: SnapshotSequence | Sequence[SnapshotSequence],
    loss_weights: LossWeights,
    *,
    extra_losses: ExtraLosses | None = None,
    rollout_horizon: int | None = None,
    rollout_start_indices: Sequence[int] | Literal["tiled"] | None = None,
    batch_graphs: bool = False,
) -> TrainingLossBreakdown:
    """Compute the loss on validation data without changing the model.

    Parameters
    ----------
    model : TrainableKoopmanModel
        The model.
    sequences : SnapshotSequence or sequence of SnapshotSequence
        One or more trajectories.
    loss_weights : LossWeights
        Weights of the loss terms.
    rollout_horizon : int or None, optional
        Steps per forecast in the rollout term. ``None`` uses the whole trajectory.
    rollout_start_indices : sequence of int, "tiled", or None, optional
        Where these forecasts start. ``None`` uses the first snapshot. ``"tiled"``
        places them one after another.
    extra_losses : ExtraLosses or None
        Known equations for the ``lie`` and ``pde`` terms.
    batch_graphs : bool, optional
        Compute the one-step prediction of all trajectories in one batch. The loss is
        the same. Default is ``False``.

    Returns
    -------
    TrainingLossBreakdown
        Loss terms averaged over the trajectories.
    """
    if isinstance(sequences, (GraphSnapshotSequence, HeteroGraphSnapshotSequence)):
        trajectory_list = [sequences]
    else:
        trajectory_list = list(sequences)

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            if batch_graphs:
                return compute_batched_training_loss(
                    model,
                    trajectory_list,
                    loss_weights,
                    extra_losses=extra_losses,
                    rollout_horizon=rollout_horizon,
                    rollout_start_indices=rollout_start_indices,
                )
            breakdowns = [
                compute_training_loss(
                    model,
                    sequence,
                    loss_weights,
                    extra_losses=extra_losses,
                    rollout_horizon=rollout_horizon,
                    rollout_start_indices=rollout_start_indices,
                )
                for sequence in trajectory_list
            ]
    finally:
        model.train(was_training)
    return mean_training_loss_breakdown(breakdowns)
