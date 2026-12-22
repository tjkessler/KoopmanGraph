"""Information about the processes of a training run.

Without a process group every function behaves as in a single process: rank ``0``, world
size ``1``, and nothing to wait for.
"""

from __future__ import annotations

import os

import torch
import torch.distributed as dist
from torch import Tensor, nn

__all__ = [
    "average_gradients",
    "barrier",
    "get_rank",
    "get_world_size",
    "init_process_group_from_env",
    "is_main_process",
]


def _is_initialized() -> bool:
    """Return whether a process group is active.

    Returns
    -------
    bool
        ``True`` after :mod:`torch.distributed` was initialized.
    """
    return dist.is_available() and dist.is_initialized()


def get_rank() -> int:
    """Return the number of this process, starting at 0.

    Returns
    -------
    int
        Rank in ``[0, world_size)``, or ``0`` without a process group.
    """
    if not _is_initialized():
        return 0
    return int(dist.get_rank())


def get_world_size() -> int:
    """Return the number of processes.

    Returns
    -------
    int
        World size, or ``1`` without a process group.
    """
    if not _is_initialized():
        return 1
    return int(dist.get_world_size())


def is_main_process() -> bool:
    """Return whether this process should write logs and checkpoints.

    Returns
    -------
    bool
        ``True`` for the process with rank ``0``.
    """
    return get_rank() == 0


def barrier() -> None:
    """Wait until all processes reach this point.

    Notes
    -----
    Returns at once without a process group.
    """
    if not _is_initialized():
        return
    dist.barrier()


def _env_world_size() -> int | None:
    """Read the environment variable ``WORLD_SIZE``.

    Returns
    -------
    int or None
        Its value, or ``None`` when it is unset or empty.
    """
    raw = os.environ.get("WORLD_SIZE")
    if raw is None or raw == "":
        return None
    return int(raw)


def _default_backend(*, world_size: int) -> str:
    """Choose the communication backend.

    Parameters
    ----------
    world_size : int
        Number of processes.

    Returns
    -------
    str
        ``"nccl"`` for several processes on CUDA GPUs, ``"gloo"`` otherwise.
    """
    if world_size > 1 and torch.cuda.is_available():
        return "nccl"
    return "gloo"


def init_process_group_from_env(
    *,
    backend: str | None = None,
) -> dist.ProcessGroup | None:
    """Start communication between processes launched by ``torchrun``.

    Reads the variables that ``torchrun`` sets: ``RANK``, ``WORLD_SIZE``,
    ``LOCAL_RANK``, ``MASTER_ADDR``, and ``MASTER_PORT``.

    Parameters
    ----------
    backend : str or None, optional
        Communication backend. ``None`` (default) uses ``"nccl"`` for several processes
        on CUDA GPUs and ``"gloo"`` otherwise.

    Returns
    -------
    torch.distributed.ProcessGroup or None
        The process group, or ``None`` when ``WORLD_SIZE`` is not set, as in a single
        process.

    Raises
    ------
    ValueError
        If ``WORLD_SIZE`` is set but one of the other variables that PyTorch needs is
        missing.

    Notes
    -----
    If a process group already exists, it is returned unchanged.
    """
    if _is_initialized():
        return dist.group.WORLD

    world_size = _env_world_size()
    if world_size is None:
        return None

    resolved_backend = (
        backend if backend is not None else _default_backend(world_size=world_size)
    )
    dist.init_process_group(backend=resolved_backend)
    local_rank = os.environ.get("LOCAL_RANK")
    if (
        local_rank is not None
        and local_rank != ""
        and resolved_backend == "nccl"
        and torch.cuda.is_available()
    ):
        torch.cuda.set_device(int(local_rank))
    return dist.group.WORLD


def average_gradients(module: nn.Module, weight: float) -> bool:
    """Replace every gradient by its weighted mean over all processes.

    PyTorch's ``DistributedDataParallel`` averages gradients only when the loss is
    computed by calling the wrapped model. Koopman losses call the encoder, operator,
    and decoder directly, so call this function after ``backward``. Every process must
    call it once per optimizer step.

    Parameters
    ----------
    module : nn.Module
        Model with gradients.
    weight : float
        Number of samples in the mean loss of this process, including samples without an
        observed target. ``0`` if it had no batch.

    Returns
    -------
    bool
        ``False`` when no process has gradients, so the optimizer step can be skipped.
    """
    parameters = [p for p in module.parameters() if p.requires_grad]
    if get_world_size() == 1:
        return any(p.grad is not None for p in parameters)
    device = parameters[0].device
    # Parameters that no process used keep grad=None, as in one process.
    used = [float(p.grad is not None) for p in parameters]
    counts = torch.tensor([float(weight), *used], dtype=torch.float32, device=device)
    dist.all_reduce(counts)
    total, *users = counts.tolist()
    if not any(users):
        return False
    active = [p for p, count in zip(parameters, users, strict=True) if count > 0]
    groups: dict[torch.dtype, list[Tensor]] = {}
    for parameter in active:
        groups.setdefault(parameter.dtype, []).append(parameter)
    for members in groups.values():
        flat = torch.cat(
            [
                torch.zeros_like(p).flatten()
                if p.grad is None
                else (p.grad * weight).flatten()
                for p in members
            ]
        )
        dist.all_reduce(flat)
        flat /= total
        for parameter, mean in zip(
            members, flat.split([p.numel() for p in members]), strict=True
        ):
            parameter.grad = mean.view_as(parameter).clone()
    return True
