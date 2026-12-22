"""Training with Lightning Fabric.

Fabric starts the processes and chooses the device and precision. The loss, sampling,
and early stopping are those of :func:`~koopman_graph.distributed.run_ddp_fit_loop`.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal, cast

import torch
from torch import nn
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
from koopman_graph.distributed.ddp import unwrap_model
from koopman_graph.distributed.sampling import (
    DistributedWindowSampler,
    shard_sequences_for_rank,
)
from koopman_graph.protocols import TrainableKoopmanModel
from koopman_graph.training.device import sequence_to_device
from koopman_graph.training.epochs import prepare_training_amp
from koopman_graph.training.history import (
    ExtraLosses,
    FitHistory,
    LossWeights,
    LossWeightSchedule,
    LRSchedulerFactory,
)
from koopman_graph.training.loop import bind_pending_orbit_ties, resolve_lr_scheduler

__all__ = ["fit_with_fabric"]

_LIGHTNING_INSTALL_HINT = 'pip install "koopman-graph[lightning]"'
_FP32_PRECISIONS: frozenset[object] = frozenset({32, "32", "32-true"})


def _import_fabric_class() -> type[Any]:
    """Import the Fabric class or explain how to install it.

    Returns
    -------
    type
        ``lightning.fabric.Fabric``.

    Raises
    ------
    ImportError
        If Lightning is not installed.
    """
    try:
        import importlib

        module = importlib.import_module("lightning.fabric")
    except ImportError as exc:
        msg = (
            "Lightning Fabric is required for fit_with_fabric; "
            f"install with: {_LIGHTNING_INSTALL_HINT}"
        )
        raise ImportError(msg) from exc
    return cast(type[Any], module.Fabric)


def _is_fp32_precision(precision: Any) -> bool:
    """Return whether a precision setting means plain 32-bit training.

    Parameters
    ----------
    precision : object
        Precision argument or object of Fabric.

    Returns
    -------
    bool
        ``True`` for ``32``, ``"32"``, and ``"32-true"``.
    """
    return precision in _FP32_PRECISIONS


def _fabric_all_reduce_mean(fabric: Any, value: float) -> float:
    """Average a number over all Fabric processes.

    Parameters
    ----------
    fabric : lightning.fabric.Fabric
        Fabric object in use.
    value : float
        Value of this process.

    Returns
    -------
    float
        The average, or ``value`` itself in a single process.
    """
    if int(getattr(fabric, "world_size", 1)) <= 1:
        return float(value)
    tensor = torch.tensor([float(value)], device=fabric.device, dtype=torch.float64)
    reduced = fabric.all_reduce(tensor, reduce_op="mean")
    return float(reduced.item())


def _fabric_broadcast_module_state(fabric: Any, module: nn.Module) -> None:
    """Copy parameters and buffers from process 0 to all others.

    Parameters
    ----------
    fabric : lightning.fabric.Fabric
        Fabric object in use.
    module : nn.Module
        Model, changed in place.
    """
    if int(getattr(fabric, "world_size", 1)) <= 1:
        return
    for parameter in module.parameters():
        fabric.broadcast(parameter.data, src=0)
    for buffer in module.buffers():
        fabric.broadcast(buffer.data, src=0)


def fit_with_fabric(
    model: TrainableKoopmanModel,
    train_sequences: Sequence[SnapshotSequence],
    *,
    fabric: Any | None = None,
    accelerator: str = "auto",
    devices: int | str = "auto",
    precision: str | int = 32,
    strategy: str = "auto",
    epochs: int = 100,
    lr: float = 1e-3,
    optimizer: Callable[..., Optimizer] = torch.optim.Adam,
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
    **optimizer_kwargs: Any,
) -> FitHistory:
    """Train a model with Lightning Fabric.

    Use it when your project already uses Lightning; otherwise
    :func:`~koopman_graph.distributed.run_ddp_fit_loop` needs no extra package. The
    training loop is the same, and two processes give the result of one.
    Needs ``pip install "koopman-graph[lightning]"``.

    Mixed precision can come from Fabric (``precision``) or from this package
    (``use_amp=True``), but not from both.

    Parameters
    ----------
    model : TrainableKoopmanModel
        Model to train, changed in place.
    train_sequences : sequence of SnapshotSequence
        Training trajectories. Pass the full list; it is divided over the processes
        here.
    fabric : lightning.fabric.Fabric or None, optional
        A ready-made Fabric object, on which you have called ``launch()``. ``None``
        (default) creates and launches one from the next four arguments. With several
        devices, Fabric then starts your script once per device.
    accelerator : str, optional
        Kind of device. Default is ``"auto"``.
    devices : int or str, optional
        Number of devices. Default is ``"auto"``.
    precision : str or int, optional
        Precision used by Fabric. Default is ``32``.
    strategy : str, optional
        How Fabric runs several processes. Default is ``"auto"``.
    epochs : int, optional
        Number of epochs. Default is ``100``.
    lr : float, optional
        Learning rate. Default is ``1e-3``.
    optimizer : callable, optional
        Optimizer class. Default is :class:`torch.optim.Adam`.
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
        Mixed precision on CUDA from this package. Allowed only with a 32-bit
        ``precision``. Default is ``False``.
    amp_dtype : torch.dtype or None, optional
        Type used for mixed precision with ``use_amp``.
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
    **optimizer_kwargs
        More arguments for the optimizer.

    Returns
    -------
    FitHistory
        Loss per epoch and early-stopping information.

    Raises
    ------
    ImportError
        If Lightning is not installed.
    ValueError
        If options exclude each other, or there are fewer trajectories than processes.
    """
    if early_stopping_monitor == "val" and val_sequences is None:
        msg = 'early_stopping_monitor="val" requires val_sequences'
        raise ValueError(msg)

    Fabric = _import_fabric_class()
    if fabric is None:
        fabric = Fabric(
            accelerator=accelerator,
            devices=devices,
            precision=precision,
            strategy=strategy,
        )
        fabric.launch()
    resolved_precision: Any = precision
    if hasattr(fabric, "_precision"):
        resolved_precision = fabric._precision  # noqa: SLF001
    if use_amp and not _is_fp32_precision(resolved_precision):
        msg = (
            "fit_with_fabric refuses stacked autocast: set use_amp=False "
            "when Fabric precision is not FP32, or use precision=32 with "
            "use_amp=True"
        )
        raise ValueError(msg)

    train_device = torch.device(fabric.device)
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

    rank = int(fabric.global_rank)
    world_size = int(fabric.world_size)
    window_sampler = resolve_distributed_window_sampler(
        train_sequences,
        window_length=window_length,
        batch_size=batch_size,
        windows_per_epoch=windows_per_epoch,
        window_seed=window_seed,
        sampler=sampler,
        api_name="fit_with_fabric",
        rank=rank,
        world_size=world_size,
    )
    if window_sampler is not None:
        window_sampler.sequences = [
            sequence_to_device(sequence, train_device)
            for sequence in window_sampler.sequences
        ]
        train_shard: Sequence[SnapshotSequence] = train_sequences
    else:
        train_shard = shard_sequences_for_rank(
            train_sequences,
            rank=rank,
            world_size=world_size,
        )

    optim = optimizer(unwrapped.parameters(), lr=lr, **optimizer_kwargs)
    setup_out = fabric.setup(unwrapped, optim)
    if isinstance(setup_out, tuple):
        train_module, optim = setup_out
    else:
        train_module = setup_out
    # The Fabric wrapper refuses direct calls of encode and decode, so train the
    # model itself and average gradients explicitly.
    trainable = cast(TrainableKoopmanModel, unwrapped)
    scheduler = resolve_lr_scheduler(lr_scheduler, optim)

    # When Fabric handles mixed precision, keep the one of this package off.
    amp_use = bool(use_amp) and _is_fp32_precision(resolved_precision)
    amp_enabled, resolved_amp_dtype, grad_scaler = prepare_training_amp(
        amp_use,
        train_device,
        amp_dtype,
    )
    amp_kwargs = {
        "use_amp": amp_enabled,
        "amp_dtype": resolved_amp_dtype,
        "grad_scaler": grad_scaler,
    }

    # Lambdas, because a test requires a full docstring on every nested function.
    all_reduce_fn = lambda value: _fabric_all_reduce_mean(fabric, value)  # noqa: E731
    is_main_fn = lambda: bool(fabric.is_global_zero)  # noqa: E731
    broadcast_state_fn = (  # noqa: E731
        lambda module: _fabric_broadcast_module_state(fabric, module)
    )

    return fit_epochs_distributed(
        trainable,
        cast(nn.Module, train_module),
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
        all_reduce_fn=all_reduce_fn,
        is_main_fn=is_main_fn,
        broadcast_state_fn=broadcast_state_fn,
        unwrap_fn=unwrap_model,
    )
