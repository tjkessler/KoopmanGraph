"""Train the members of an ensemble in parallel with Ray.

Every member is trained by its own Ray task in a single process. To train one model on
several GPUs, use :func:`~koopman_graph.distributed.run_ddp_fit_loop`.
"""

from __future__ import annotations

import importlib
import os
import sys
from collections.abc import Callable, Sequence
from typing import Any

from koopman_graph.training import FitHistory

__all__ = ["fit_ensemble_with_ray"]

_RAY_INSTALL_HINT = 'pip install "koopman-graph[ray]"'

# GraphKoopmanModel.fit imports this package, so a module-level import of
# koopman_graph.model would be circular.
MemberFactory = Callable[[], Any]


def _prefer_driver_interpreter_for_uv_run() -> None:
    """Keep Ray workers on the Python interpreter of the driver.

    Under ``uv run``, Ray restarts workers with ``uv run ... python``, which can miss
    the installed environment (``ModuleNotFoundError: ray``). This turns that behavior
    off unless the user has set it.

    Notes
    -----
    Must run before ``import ray``, which reads the setting.
    """
    os.environ.setdefault("RAY_ENABLE_UV_RUN_RUNTIME_ENV", "0")


def _import_ray() -> Any:
    """Import ``ray`` or explain how to install it.

    Returns
    -------
    module
        The ``ray`` package.

    Raises
    ------
    ImportError
        If Ray is not installed.
    """
    _prefer_driver_interpreter_for_uv_run()
    try:
        return importlib.import_module("ray")
    except ImportError as exc:
        msg = (
            "Ray is required for fit_ensemble_with_ray; "
            f"install with: {_RAY_INSTALL_HINT}"
        )
        raise ImportError(msg) from exc


def _ray_init_kwargs(
    *,
    ray_address: str | None = None,
    **extra: Any,
) -> dict[str, Any]:
    """Return arguments for ``ray.init`` that keep workers on this interpreter.

    Parameters
    ----------
    ray_address : str or None, optional
        Address of a Ray cluster.
    **extra
        More arguments for ``ray.init``, for example ``num_cpus``.

    Returns
    -------
    dict of str to object
        Arguments for ``ray.init(**kwargs)``.
    """
    _prefer_driver_interpreter_for_uv_run()
    kwargs: dict[str, Any] = {
        "ignore_reinit_error": True,
        "runtime_env": {"py_executable": sys.executable},
    }
    if ray_address is not None:
        kwargs["address"] = ray_address
    kwargs.update(extra)
    return kwargs


def _fit_member_task(
    member_factory: MemberFactory,
    data_ref: Any,
    seed: int | None,
    fit_kwargs: dict[str, Any],
) -> tuple[dict[str, Any], FitHistory]:
    """Train one ensemble member in a Ray worker.

    Parameters
    ----------
    member_factory : callable
        Function without arguments that returns a new model.
    data_ref : object
        Training data, or a Ray reference to them.
    seed : int or None
        Random seed set before the model is created.
    fit_kwargs : dict
        Arguments for ``fit``.

    Returns
    -------
    state_dict : dict
        Weights of the trained member, on the CPU.
    history : FitHistory
        Training history of the member.
    """
    import torch

    if seed is not None:
        torch.manual_seed(int(seed))
    member = member_factory()
    if seed is not None:
        torch.manual_seed(int(seed))
    history = member.fit(data_ref, **fit_kwargs)
    state_dict = {
        key: value.detach().cpu() for key, value in member.state_dict().items()
    }
    return state_dict, history


def fit_ensemble_with_ray(
    member_factory: MemberFactory,
    data_sequence: Any,
    *,
    num_members: int,
    seeds: Sequence[int] | None = None,
    ray_address: str | None = None,
    **fit_kwargs: Any,
) -> tuple[list[dict[str, Any]], list[FitHistory]]:
    """Train ensemble members in parallel, one Ray task per member.

    :meth:`~koopman_graph.uq.EnsembleGraphKoopmanModel.fit` with
    ``parallel_backend="ray"`` calls this function and loads the weights. Needs ``pip
    install "koopman-graph[ray]"``.

    Parameters
    ----------
    member_factory : callable
        Function without arguments that returns a new
        :class:`~koopman_graph.model.GraphKoopmanModel`. Define it at module level so
        that Ray can send it to its workers.
    data_sequence : GraphSnapshotSequence, MultiTrajectory, or sequence of Data
        Training data, as for :meth:`~koopman_graph.model.GraphKoopmanModel.fit`.
    num_members : int
        Number of members, at least 1.
    seeds : sequence of int or None, optional
        One seed per member. ``None`` (default) uses ``0, 1, ..., num_members - 1``.
    ray_address : str or None, optional
        Address of a Ray cluster. ``None`` (default) uses the local machine. Ignored
        when Ray is already running.
    **fit_kwargs
        Arguments for the ``fit`` method of each member. ``parallel_backend`` and
        ``member_factory`` are refused.

    Returns
    -------
    state_dicts : list of dict
        Weights of each member, on the CPU, in member order.
    histories : list of FitHistory
        Training history of each member.

    Raises
    ------
    ImportError
        If Ray is not installed.
    ValueError
        If ``num_members`` is below 1 or the number of seeds is wrong.
    TypeError
        If ``fit_kwargs`` contains ``parallel_backend`` or ``member_factory``.
    """
    if num_members < 1:
        msg = f"num_members must be >= 1; got {num_members}"
        raise ValueError(msg)
    resolved_seeds: list[int | None]
    if seeds is None:
        resolved_seeds = list(range(num_members))
    else:
        resolved_seeds = [int(seed) for seed in seeds]
        if len(resolved_seeds) != num_members:
            msg = (
                "seeds must have length num_members; "
                f"got len(seeds)={len(resolved_seeds)}, num_members={num_members}"
            )
            raise ValueError(msg)

    banned = {"parallel_backend", "member_factory"}
    overlap = banned.intersection(fit_kwargs)
    if overlap:
        msg = (
            "fit_ensemble_with_ray does not accept "
            f"{sorted(overlap)}; pass member fit kwargs only"
        )
        raise TypeError(msg)

    ray = _import_ray()
    if not ray.is_initialized():
        ray.init(**_ray_init_kwargs(ray_address=ray_address))

    data_ref = ray.put(data_sequence)
    remote_fit = ray.remote(_fit_member_task)
    futures = [
        remote_fit.remote(member_factory, data_ref, seed, fit_kwargs)
        for seed in resolved_seeds
    ]
    results = ray.get(futures)
    state_dicts = [state for state, _history in results]
    histories = [history for _state, history in results]
    return state_dicts, histories
