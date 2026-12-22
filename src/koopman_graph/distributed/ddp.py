"""Training in several processes with PyTorch DistributedDataParallel (DDP).

DDP averages gradients only when the loss is computed by calling the wrapped model. The
Koopman losses call the encoder, operator, and decoder separately, so this module
averages gradients itself after each backward pass. Checkpoints contain the model
without the wrapper and load as usual.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal, cast

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler

from koopman_graph.data import (
    RolloutStartIndices,
    SnapshotSequence,
    WindowLikeSampler,
)
from koopman_graph.distributed._fit_epochs import (
    fit_epochs_distributed,
    resolve_distributed_window_sampler,
)
from koopman_graph.distributed.process import (
    _env_world_size,
    get_rank,
    get_world_size,
    init_process_group_from_env,
    is_main_process,
)
from koopman_graph.distributed.sampling import (
    DistributedWindowSampler,
    shard_sequences_for_rank,
)
from koopman_graph.protocols import TrainableKoopmanModel
from koopman_graph.training.device import resolve_device, sequence_to_device
from koopman_graph.training.epochs import prepare_training_amp
from koopman_graph.training.history import (
    ExtraLosses,
    FitHistory,
    LossWeights,
    LossWeightSchedule,
    LRSchedulerFactory,
)
from koopman_graph.training.loop import bind_pending_orbit_ties, resolve_lr_scheduler

__all__ = [
    "all_reduce_mean",
    "prepare_ddp_model",
    "resolve_find_unused_parameters",
    "run_ddp_fit_loop",
    "unwrap_model",
]


class _AttributeForwardDDP(DistributedDataParallel):
    """DDP wrapper that gives access to the attributes of the model.

    PyTorch's :class:`~torch.nn.parallel.DistributedDataParallel` hides attributes such
    as ``koopman`` and ``encode``, which the training loop uses. For checkpoints, take
    the model out with :func:`~koopman_graph.distributed.unwrap_model`.
    """

    def __getattr__(self, name: str) -> Any:
        """Look up an attribute on the wrapper, then on the model.

        Parameters
        ----------
        name : str
            Name of the attribute.

        Returns
        -------
        object
            The attribute.
        """
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.module, name)


def unwrap_model(model: nn.Module) -> nn.Module:
    """Return the model inside a DDP wrapper.

    Parameters
    ----------
    model : nn.Module
        Model, with or without a :class:`~torch.nn.parallel.DistributedDataParallel`
        wrapper.

    Returns
    -------
    nn.Module
        The model without the wrapper.
    """
    if isinstance(model, DistributedDataParallel):
        return cast(nn.Module, model.module)
    return model


def all_reduce_mean(value: float) -> float:
    """Average a number over all processes.

    Parameters
    ----------
    value : float
        Value of this process, for example its loss.

    Returns
    -------
    float
        The average, or ``value`` itself in a single process.
    """
    if not dist.is_available() or not dist.is_initialized() or get_world_size() == 1:
        return float(value)
    tensor = torch.tensor([float(value)], dtype=torch.float64)
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    tensor /= float(get_world_size())
    return float(tensor.item())


def resolve_find_unused_parameters(
    model: TrainableKoopmanModel,
    find_unused_parameters: bool | None,
) -> bool:
    """Choose the DDP option ``find_unused_parameters``.

    Parameters
    ----------
    model : TrainableKoopmanModel
        Model to train.
    find_unused_parameters : bool or None
        Your choice, or ``None`` for the default.

    Returns
    -------
    bool
        Your choice if given. Otherwise ``True`` for heterogeneous graph operators,
        whose relations may be missing from a batch, and ``False`` for all others.
    """
    if find_unused_parameters is not None:
        return bool(find_unused_parameters)
    return getattr(model, "koopman_kind", "pernode") == "hetero_graph"


def prepare_ddp_model(
    model: TrainableKoopmanModel,
    *,
    device: torch.device,
    find_unused_parameters: bool | None = None,
) -> nn.Module:
    """Move a model to a device and wrap it for training in several processes.

    In a loop of your own, call
    :func:`~koopman_graph.distributed.average_gradients` after ``backward`` if
    you compute the loss with ``encode`` or ``compute_training_loss``. DDP averages
    gradients only for losses computed by calling the wrapper.
    :func:`~koopman_graph.distributed.run_ddp_fit_loop` does this for you.

    Parameters
    ----------
    model : TrainableKoopmanModel
        Model to train.
    device : torch.device
        Device of this process.
    find_unused_parameters : bool or None, optional
        Passed to :class:`~torch.nn.parallel.DistributedDataParallel`. ``None``
        (default) means ``True`` for ``koopman="hetero_graph"`` and ``False`` otherwise.

    Returns
    -------
    nn.Module
        The wrapped model, or the model itself when no process group is running.

    Raises
    ------
    RuntimeError
        If there are several processes but no process group.
    """
    resolved_unused = resolve_find_unused_parameters(model, find_unused_parameters)
    module = cast(nn.Module, model)
    module.to(device)
    if not (dist.is_available() and dist.is_initialized()):
        world_size = _env_world_size() or 1
        if world_size == 1:
            return module
        msg = (
            "prepare_ddp_model requires an initialized process group when "
            f"WORLD_SIZE={world_size}; call init_process_group_from_env() first"
        )
        raise RuntimeError(msg)
    local_rank = int(os.environ.get("LOCAL_RANK", get_rank()))
    if device.type == "cuda":
        return _AttributeForwardDDP(
            module,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=resolved_unused,
        )
    return _AttributeForwardDDP(
        module,
        find_unused_parameters=resolved_unused,
    )


def _broadcast_module_state(module: nn.Module, *, src: int = 0) -> None:
    """Copy parameters and buffers from one process to all others.

    Parameters
    ----------
    module : nn.Module
        Model without wrapper, changed in place.
    src : int, optional
        Process to copy from. Default is ``0``.
    """
    if not dist.is_available() or not dist.is_initialized() or get_world_size() == 1:
        return
    for parameter in module.parameters():
        dist.broadcast(parameter.data, src=src)
    for buffer in module.buffers():
        dist.broadcast(buffer.data, src=src)


def _resolve_ddp_device(
    model: TrainableKoopmanModel,
    device: str | torch.device | None,
) -> torch.device:
    """Choose the training device of this process.

    Parameters
    ----------
    model : TrainableKoopmanModel
        Model whose device is used when ``device`` is ``None``.
    device : str, torch.device, or None
        Requested device.

    Returns
    -------
    torch.device
        The device, one GPU per process on CUDA machines.
    """
    if device is not None:
        return torch.device(device)
    local_rank = os.environ.get("LOCAL_RANK")
    if local_rank is not None and local_rank != "" and torch.cuda.is_available():
        return torch.device("cuda", int(local_rank))
    return resolve_device(model, None)


def run_ddp_fit_loop(
    model: TrainableKoopmanModel,
    train_sequences: Sequence[SnapshotSequence],
    *,
    epochs: int = 100,
    lr: float = 1e-3,
    optimizer: Callable[..., Optimizer] = torch.optim.Adam,
    device: str | torch.device | None = None,
    loss_weights: LossWeights | None = None,
    loss_weight_schedule: LossWeightSchedule | None = None,
    extra_losses: ExtraLosses | None = None,
    rollout_horizon: int | None = None,
    rollout_start_indices: RolloutStartIndices = None,
    rollout_starts_per_epoch: int | None = None,
    rollout_start_seed: int | None = None,
    lr_scheduler: LRScheduler | LRSchedulerFactory | None = None,
    window_length: int | None = None,
    batch_size: int = 8,
    windows_per_epoch: int | None = None,
    window_seed: int | None = None,
    sampler: WindowLikeSampler | DistributedWindowSampler | None = None,
    max_grad_norm: float | None = None,
    use_amp: bool = False,
    amp_dtype: torch.dtype | None = None,
    early_stopping_patience: int | None = None,
    early_stopping_min_delta: float = 0.0,
    early_stopping_monitor: Literal["train", "val"] = "train",
    val_sequences: Sequence[SnapshotSequence] | None = None,
    restore_best_weights: bool = False,
    checkpoint_path: str | Path | None = None,
    find_unused_parameters: bool | None = None,
    **optimizer_kwargs: Any,
) -> FitHistory:
    """Train a model in several processes with PyTorch DDP.

    Start the script with ``torchrun --nproc_per_node=<GPUs> script.py``. Every process
    receives the same data and works on its own share, and gradients are averaged after
    every step. On whole trajectories the result matches training in one process. With
    windows, ``batch_size`` counts per process: two processes with ``batch_size=4`` take
    the same steps as one with ``batch_size=8``. The options have the same meaning as in
    :func:`~koopman_graph.training.run_fit_loop`.

    Each process scores all of ``val_sequences``. Losses are averaged over the
    processes, and only the main process writes checkpoints.

    Parameters
    ----------
    model : TrainableKoopmanModel
        Model to train, changed in place in every process.
    train_sequences : sequence of SnapshotSequence
        Training trajectories. Pass the full list in every process. Without windows, at
        least one trajectory per process is needed.
    epochs : int, optional
        Number of epochs. Default is ``100``.
    lr : float, optional
        Learning rate. Default is ``1e-3``.
    optimizer : callable, optional
        Optimizer class. Default is :class:`torch.optim.Adam`.
    device : str, torch.device, or None, optional
        Device of this process. ``None`` (default) uses the GPU given by ``LOCAL_RANK``
        if there is one, and the current device of the model otherwise.
    loss_weights : LossWeights or None, optional
        Weights of the loss terms. ``None`` uses
        :func:`~koopman_graph.training.default_loss_weights`.
    loss_weight_schedule : callable or None, optional
        Function from the epoch to loss weights. Replaces ``loss_weights``.
    extra_losses : ExtraLosses or None, optional
        Known equations for the ``lie`` and ``pde`` loss terms.
    rollout_horizon : int or None, optional
        Steps per forecast in the rollout term.
    rollout_start_indices : sequence of int, "all", or None, optional
        Snapshots at which these forecasts start.
    rollout_starts_per_epoch : int or None, optional
        Draw this many random starting points in each epoch.
    rollout_start_seed : int or None, optional
        Seed of these draws.
    lr_scheduler : LRScheduler or callable, optional
        Function that builds a scheduler from the optimizer, for example
        ``lambda opt: StepLR(opt, 30)``. An existing scheduler is refused, because
        training creates its own optimizer.
    window_length : int or None, optional
        Train on windows of this many snapshots. ``None`` (default) trains on whole
        trajectories.
    batch_size : int, optional
        Windows per optimizer step in each process. Default is ``8``.
    windows_per_epoch : int or None, optional
        Largest number of windows per epoch, over all processes together.
    window_seed : int or None, optional
        Seed for shuffling the windows. Required with windows and several processes.
    sampler : DistributedWindowSampler or None, optional
        A ready-made sampler, used instead of ``window_length``. Other samplers are
        refused.
    max_grad_norm : float or None, optional
        Clip the gradient norm to this value.
    use_amp : bool, optional
        Mixed precision on CUDA. Default is ``False``.
    amp_dtype : torch.dtype or None, optional
        Type used for mixed precision.
    early_stopping_patience : int or None, optional
        Stop after this many epochs without improvement.
    early_stopping_min_delta : float, optional
        Smallest decrease that counts as an improvement. Default is ``0.0``.
    early_stopping_monitor : {"train", "val"}, optional
        Loss to watch. Default is ``"train"``.
    val_sequences : sequence of SnapshotSequence or None, optional
        Held-out trajectories.
    restore_best_weights : bool, optional
        Return to the weights of the best epoch. Default is ``False``.
    checkpoint_path : str, Path, or None, optional
        File to which the main process writes the model with the best weights when
        training ends.
    find_unused_parameters : bool or None, optional
        Passed to DDP. ``None`` (default) means ``True`` for ``koopman="hetero_graph"``
        and ``False`` otherwise.
    **optimizer_kwargs
        More arguments for the optimizer.

    Returns
    -------
    FitHistory
        Loss per epoch, averaged over the processes, and early-stopping information.

    Raises
    ------
    ValueError
        If options exclude each other, or there are fewer trajectories than processes.
    """
    if early_stopping_monitor == "val" and val_sequences is None:
        msg = 'early_stopping_monitor="val" requires val_sequences'
        raise ValueError(msg)

    init_process_group_from_env()

    train_device = _resolve_ddp_device(model, device)
    if train_device.type == "cuda":
        local_rank = int(os.environ.get("LOCAL_RANK", get_rank()))
        torch.cuda.set_device(local_rank)

    unwrapped = cast(nn.Module, model)
    unwrapped.to(train_device)
    train_sequences = [
        sequence_to_device(sequence, train_device) for sequence in train_sequences
    ]
    if val_sequences is not None:
        val_sequences = [
            sequence_to_device(sequence, train_device) for sequence in val_sequences
        ]

    bind_pending_orbit_ties(unwrapped, train_sequences)

    window_sampler = resolve_distributed_window_sampler(
        train_sequences,
        window_length=window_length,
        batch_size=batch_size,
        windows_per_epoch=windows_per_epoch,
        window_seed=window_seed,
        sampler=sampler,
        api_name="run_ddp_fit_loop",
    )
    if window_sampler is not None:
        window_sampler.sequences = [
            sequence_to_device(sequence, train_device)
            for sequence in window_sampler.sequences
        ]
        train_shard: Sequence[SnapshotSequence] = train_sequences
    else:
        train_shard = shard_sequences_for_rank(train_sequences)

    train_module = prepare_ddp_model(
        cast(TrainableKoopmanModel, unwrapped),
        device=train_device,
        find_unused_parameters=find_unused_parameters,
    )
    # Building the wrapper copies the weights of process 0 to all others. Training
    # then uses the model itself and averages gradients explicitly.
    trainable = cast(TrainableKoopmanModel, unwrapped)

    optim = optimizer(train_module.parameters(), lr=lr, **optimizer_kwargs)
    scheduler = resolve_lr_scheduler(lr_scheduler, optim)
    amp_enabled, resolved_amp_dtype, grad_scaler = prepare_training_amp(
        use_amp,
        train_device,
        amp_dtype,
    )
    amp_kwargs = {
        "use_amp": amp_enabled,
        "amp_dtype": resolved_amp_dtype,
        "grad_scaler": grad_scaler,
    }

    return fit_epochs_distributed(
        trainable,
        train_module,
        train_shard=train_shard,
        train_sequences=train_sequences,
        window_sampler=window_sampler,
        optim=optim,
        scheduler=scheduler,
        epochs=epochs,
        loss_weights=loss_weights,
        loss_weight_schedule=loss_weight_schedule,
        extra_losses=extra_losses,
        rollout_horizon=rollout_horizon,
        rollout_start_indices=rollout_start_indices,
        rollout_starts_per_epoch=rollout_starts_per_epoch,
        rollout_start_seed=rollout_start_seed,
        max_grad_norm=max_grad_norm,
        amp_kwargs=amp_kwargs,
        early_stopping_patience=early_stopping_patience,
        early_stopping_min_delta=early_stopping_min_delta,
        early_stopping_monitor=early_stopping_monitor,
        val_sequences=val_sequences,
        restore_best_weights=restore_best_weights,
        checkpoint_path=checkpoint_path,
        all_reduce_fn=all_reduce_mean,
        is_main_fn=is_main_process,
        broadcast_state_fn=_broadcast_module_state,
        unwrap_fn=unwrap_model,
    )
