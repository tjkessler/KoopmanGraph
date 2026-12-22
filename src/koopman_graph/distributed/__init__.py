"""Train a model in several processes, for example on several GPUs.

Start your script with ``torchrun`` and call
:func:`~koopman_graph.distributed.run_ddp_fit_loop`, or pass ``strategy="ddp"`` to
``fit``. Each process trains on its own share of the trajectories or windows, and
gradients are averaged after every step. Without ``torchrun`` the same call trains in
one process.

Two adapters do the same under other launchers:
:func:`~koopman_graph.distributed.fit_with_fabric` for Lightning Fabric and
:func:`~koopman_graph.distributed.run_ray_train_fit_loop` for Ray Train.
:class:`~koopman_graph.distributed.KoopmanLightningModule` wraps a model for a Lightning
``Trainer``. To train the members of an ensemble at the same time, one process per
member, use :func:`~koopman_graph.distributed.fit_ensemble_with_ray`.

Extra processes save time but not memory per process: each one holds the whole model and
the full graph.
"""

from typing import Any

from koopman_graph.distributed.ddp import (
    all_reduce_mean,
    prepare_ddp_model,
    run_ddp_fit_loop,
    unwrap_model,
)
from koopman_graph.distributed.fabric import fit_with_fabric
from koopman_graph.distributed.process import (
    average_gradients,
    barrier,
    get_rank,
    get_world_size,
    init_process_group_from_env,
    is_main_process,
)
from koopman_graph.distributed.sampling import (
    DistributedWindowSampler,
    shard_sequences_for_rank,
)
from koopman_graph.distributed.seed import seed_everything

__all__ = [
    "DistributedWindowSampler",
    "KoopmanLightningModule",
    "all_reduce_mean",
    "average_gradients",
    "barrier",
    "fit_ensemble_with_ray",
    "fit_with_fabric",
    "get_rank",
    "get_world_size",
    "init_process_group_from_env",
    "is_main_process",
    "materialize_sequences",
    "materialize_window_index_list",
    "prepare_ddp_model",
    "run_ddp_fit_loop",
    "run_ray_train_fit_loop",
    "seed_everything",
    "shard_sequences_for_rank",
    "unwrap_model",
]


def __getattr__(name: str) -> Any:
    """Import classes that need Lightning, Ray, or Dask on first use.

    Parameters
    ----------
    name : str
        Name requested from this module.

    Returns
    -------
    object
        The requested function or class.

    Raises
    ------
    AttributeError
        If the module has no such name.
    """
    if name == "KoopmanLightningModule":
        from koopman_graph.distributed.lightning_module import KoopmanLightningModule

        return KoopmanLightningModule
    if name == "fit_ensemble_with_ray":
        from koopman_graph.distributed.ray_jobs import fit_ensemble_with_ray

        return fit_ensemble_with_ray
    if name == "run_ray_train_fit_loop":
        from koopman_graph.distributed.ray_train import run_ray_train_fit_loop

        return run_ray_train_fit_loop
    if name == "materialize_sequences":
        from koopman_graph.distributed.dask_prep import materialize_sequences

        return materialize_sequences
    if name == "materialize_window_index_list":
        from koopman_graph.distributed.dask_prep import materialize_window_index_list

        return materialize_window_index_list
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)
