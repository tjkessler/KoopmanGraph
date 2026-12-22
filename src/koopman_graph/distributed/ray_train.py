"""Train a model in several processes with Ray Train.

Ray Train starts the workers. The loss, sampling, and early stopping are those of
:func:`~koopman_graph.distributed.run_ddp_fit_loop`.
"""

from __future__ import annotations

import importlib
import os
import tempfile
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
from koopman_graph.distributed.ddp import (
    _broadcast_module_state,
    all_reduce_mean,
    prepare_ddp_model,
    unwrap_model,
)
from koopman_graph.distributed.process import (
    init_process_group_from_env,
    is_main_process,
)
from koopman_graph.distributed.sampling import (
    DistributedWindowSampler,
    shard_sequences_for_rank,
)
from koopman_graph.distributed.seed import seed_everything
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

__all__ = ["run_ray_train_fit_loop", "multinode_recipe_enabled"]


def multinode_recipe_enabled() -> bool:
    """Return whether the multi-node test recipe is turned on.

    Set the environment variable ``KOOPMAN_GRAPH_MULTINODE=1`` to turn it on.

    Returns
    -------
    bool
        ``True`` when the variable is set.
    """
    return os.environ.get("KOOPMAN_GRAPH_MULTINODE") == "1"


_RAY_INSTALL_HINT = 'pip install "koopman-graph[ray]"'
_RESULT_FILENAME = "ray_train_result.pt"


def _unwrapped_state_dict(train_module: nn.Module) -> dict[str, Any]:
    """Return the weights of a model without a wrapper.

    A wrapped model would add the prefix ``module.`` to every name, and the checkpoint
    would not load.

    Parameters
    ----------
    train_module : nn.Module
        Model, possibly inside a DDP wrapper.

    Returns
    -------
    dict of str to Tensor
        Weights under the names used by the model itself.
    """
    return unwrap_model(train_module).state_dict()


def _prefer_driver_interpreter_for_uv_run() -> None:
    """Keep Ray workers on the Python interpreter of the driver.

    Under ``uv run``, Ray restarts workers with ``uv run ... python``, which can miss
    the installed environment. This turns that behavior off unless the user has set it.

    Notes
    -----
    Must run before ``import ray``, which reads the setting.
    """
    os.environ.setdefault("RAY_ENABLE_UV_RUN_RUNTIME_ENV", "0")


def _import_ray_train() -> Any:
    """Import ``ray.train`` or explain how to install it.

    Returns
    -------
    module
        The ``ray.train`` package.

    Raises
    ------
    ImportError
        If Ray Train is not installed.
    """
    _prefer_driver_interpreter_for_uv_run()
    try:
        importlib.import_module("ray")
        return importlib.import_module("ray.train")
    except ImportError as exc:
        msg = (
            "Ray Train is required for the Ray Train fit backend; "
            f"install with: {_RAY_INSTALL_HINT}"
        )
        raise ImportError(msg) from exc


def _worker_device() -> torch.device:
    """Return the device that Ray assigned to this worker.

    Returns
    -------
    torch.device
        Device for the model and data.
    """
    ray_torch = importlib.import_module("ray.train.torch")
    return torch.device(ray_torch.get_device())


def run_ray_train_fit_loop(
    model: TrainableKoopmanModel,
    train_sequences: Sequence[SnapshotSequence],
    *,
    num_workers: int = 1,
    use_gpu: bool = False,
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
    seed: int | None = None,
    find_unused_parameters: bool | None = None,
    **optimizer_kwargs: Any,
) -> FitHistory:
    """Train a model in several processes with Ray Train.

    Use it when your jobs already run on Ray; otherwise
    :func:`~koopman_graph.distributed.run_ddp_fit_loop` needs no extra package. The
    training loop is the same, and two workers give the result of one.
    Needs ``pip install "koopman-graph[ray]"``.

    The options without a description of their own work as in
    :func:`~koopman_graph.distributed.run_ddp_fit_loop`. The model and all data are
    copied to every worker, so they must fit in the memory of each. To train the members
    of an ensemble in parallel, use
    :func:`~koopman_graph.distributed.fit_ensemble_with_ray`.

    Parameters
    ----------
    model : TrainableKoopmanModel
        Model to train. After training it has the weights of the first worker.
    train_sequences : sequence of SnapshotSequence
        Training trajectories, copied to every worker.
    num_workers : int, optional
        Number of workers. Default is ``1``.
    use_gpu : bool, optional
        Give each worker a GPU. Default is ``False``.
    epochs, lr, optimizer, lr_scheduler, optimizer_kwargs
        Optimizer settings.
    loss_weights, loss_weight_schedule, extra_losses
        Loss settings.
    rollout_horizon, rollout_start_indices, rollout_starts_per_epoch, rollout_start_seed
        Settings of the rollout term.
    window_length, batch_size, windows_per_epoch, window_seed, sampler
        Window settings.
    max_grad_norm, use_amp, amp_dtype, find_unused_parameters
        Gradient clipping, mixed precision, and DDP settings.
    val_sequences, restore_best_weights, checkpoint_path
        Validation and checkpoint settings.
    early_stopping_patience, early_stopping_min_delta, early_stopping_monitor
        Early-stopping settings.
    seed : int or None, optional
        Random seed. Each worker uses ``seed`` plus its number.

    Returns
    -------
    FitHistory
        Loss per epoch and early-stopping information.

    Raises
    ------
    ImportError
        If Ray Train is not installed.
    ValueError
        If ``num_workers`` is below 1, or early stopping watches the validation loss
        without ``val_sequences``.
    ray.train.TrainingFailedError
        If a worker fails, for example because options exclude each other or there are
        fewer trajectories than workers. It shows the error of the worker.
    RuntimeError
        If Ray Train ends without a result.
    """
    _import_ray_train()
    if num_workers < 1:
        msg = f"num_workers must be >= 1, got {num_workers}"
        raise ValueError(msg)
    if early_stopping_monitor == "val" and val_sequences is None:
        msg = 'early_stopping_monitor="val" requires val_sequences'
        raise ValueError(msg)

    ray_train = importlib.import_module("ray.train")
    TorchTrainer = importlib.import_module("ray.train.torch").TorchTrainer
    ScalingConfig = ray_train.ScalingConfig
    Checkpoint = ray_train.Checkpoint
    report = ray_train.report

    # Create the matrices of node groups here, so that the result fits the model.
    bind_pending_orbit_ties(cast(nn.Module, model), list(train_sequences))
    # Workers receive copies of these objects.
    worker_model = cast(nn.Module, model)
    worker_train = list(train_sequences)
    worker_val = None if val_sequences is None else list(val_sequences)

    def train_loop_per_worker() -> None:
        """Train on one worker and report the result.

        Every worker reports the number of epochs and the final loss. The first one also
        returns the training history and the weights.
        """
        if seed is not None:
            rank = int(ray_train.get_context().get_world_rank())
            seed_everything(seed, rank=rank)

        # TorchTrainer has started the process group already.
        init_process_group_from_env()
        train_device = _worker_device()
        local_model = worker_model
        local_model.to(train_device)
        local_train = [
            sequence_to_device(sequence, train_device) for sequence in worker_train
        ]
        local_val = None
        if worker_val is not None:
            local_val = [
                sequence_to_device(sequence, train_device) for sequence in worker_val
            ]

        bind_pending_orbit_ties(local_model, local_train)

        window_sampler = resolve_distributed_window_sampler(
            local_train,
            window_length=window_length,
            batch_size=batch_size,
            windows_per_epoch=windows_per_epoch,
            window_seed=window_seed,
            sampler=sampler,
            api_name="run_ray_train_fit_loop",
        )
        if window_sampler is not None:
            window_sampler.sequences = [
                sequence_to_device(sequence, train_device)
                for sequence in window_sampler.sequences
            ]
            train_shard: Sequence[SnapshotSequence] = local_train
        else:
            train_shard = shard_sequences_for_rank(local_train)

        train_module = prepare_ddp_model(
            cast(TrainableKoopmanModel, local_model),
            device=train_device,
            find_unused_parameters=find_unused_parameters,
        )
        trainable = cast(TrainableKoopmanModel, unwrap_model(train_module))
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

        history = fit_epochs_distributed(
            trainable,
            train_module,
            train_shard=train_shard,
            train_sequences=local_train,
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
            val_sequences=local_val,
            restore_best_weights=restore_best_weights,
            checkpoint_path=checkpoint_path,
            all_reduce_fn=all_reduce_mean,
            is_main_fn=is_main_process,
            broadcast_state_fn=_broadcast_module_state,
            unwrap_fn=unwrap_model,
        )

        final_loss = float(history.loss[-1]) if history.loss else float("nan")
        metrics = {"epochs": int(history.epochs), "final_loss": final_loss}
        if is_main_process():
            with tempfile.TemporaryDirectory() as tmp:
                ckpt_dir = Path(tmp)
                torch.save(
                    {
                        "fit_history": history,
                        "state_dict": _unwrapped_state_dict(train_module),
                        "operator_identified": getattr(
                            trainable, "operator_identified", None
                        ),
                    },
                    ckpt_dir / _RESULT_FILENAME,
                )
                report(
                    metrics,
                    checkpoint=Checkpoint.from_directory(str(ckpt_dir)),
                )
        else:
            report(metrics)

    trainer = TorchTrainer(
        train_loop_per_worker=train_loop_per_worker,
        scaling_config=ScalingConfig(num_workers=num_workers, use_gpu=use_gpu),
    )
    result = trainer.fit()
    if getattr(result, "error", None) is not None:
        raise result.error

    checkpoint = result.checkpoint
    if checkpoint is None:
        msg = "Ray Train fit finished without a result checkpoint"
        raise RuntimeError(msg)

    with checkpoint.as_directory() as directory:
        payload = torch.load(
            Path(directory) / _RESULT_FILENAME,
            map_location="cpu",
            weights_only=False,
        )
    history = cast(FitHistory, payload["fit_history"])
    cast(nn.Module, model).load_state_dict(payload["state_dict"])
    model.operator_identified = payload["operator_identified"]  # type: ignore[attr-defined]
    return history
