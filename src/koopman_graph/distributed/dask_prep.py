"""Load many trajectories in parallel with Dask before training.

Dask prepares the data; training itself runs in PyTorch. Pass the resulting trajectories
to ``fit`` (in a :class:`~koopman_graph.data.MultiTrajectory`),
:func:`~koopman_graph.distributed.run_ddp_fit_loop`, or
:class:`~koopman_graph.distributed.DistributedWindowSampler`. Needs ``pip install
"koopman-graph[dask]"``.

Examples
--------
>>> import dask  # doctest: +SKIP
>>> from koopman_graph.data import MultiTrajectory
>>> from koopman_graph.distributed import materialize_sequences
>>> delayed_seqs = [dask.delayed(load)(p) for p in paths]  # doctest: +SKIP
>>> sequences = materialize_sequences(delayed_seqs)  # doctest: +SKIP
>>> model.fit(MultiTrajectory(sequences), epochs=10)  # doctest: +SKIP
"""

from __future__ import annotations

import importlib
from collections.abc import Sequence
from typing import Any

from koopman_graph.data import SnapshotSequence, WindowOrigin, build_window_index_list

__all__ = [
    "materialize_sequences",
    "materialize_window_index_list",
]

_DASK_INSTALL_HINT = 'pip install "koopman-graph[dask]"'


def _import_dask() -> Any:
    """Import ``dask`` or explain how to install it.

    Returns
    -------
    module
        The ``dask`` package.

    Raises
    ------
    ImportError
        If Dask is not installed.
    """
    try:
        return importlib.import_module("dask")
    except ImportError as exc:
        msg = (
            "Dask is required for materialize_sequences / "
            "materialize_window_index_list; "
            f"install with: {_DASK_INSTALL_HINT}"
        )
        raise ImportError(msg) from exc


def _window_origins_for_sequence(
    sequence_index: int,
    sequence: SnapshotSequence,
    window_length: int,
) -> list[WindowOrigin]:
    """List the windows of one trajectory.

    Parameters
    ----------
    sequence_index : int
        Position of the trajectory in the list of all trajectories.
    sequence : SnapshotSequence
        The trajectory.
    window_length : int
        Snapshots per window.

    Returns
    -------
    list of WindowOrigin
        Trajectory index and start of every window.

    Raises
    ------
    ValueError
        If ``sequence`` has fewer than ``window_length`` snapshots.
    """
    if sequence.num_timesteps < window_length:
        msg = (
            f"every sequence must contain at least {window_length} snapshots; "
            f"sequence {sequence_index} has {sequence.num_timesteps}"
        )
        raise ValueError(msg)
    return [
        WindowOrigin(sequence_index, start)
        for start in range(sequence.num_timesteps - window_length + 1)
    ]


def materialize_sequences(
    sequences: Sequence[Any],
    *,
    scheduler: str | None = "threads",
) -> list[SnapshotSequence]:
    """Load trajectories in parallel and return them as a list.

    Parameters
    ----------
    sequences : sequence
        Delayed objects that produce trajectories, trajectories already in memory, or a
        mix of both.
    scheduler : str or None, optional
        Dask scheduler, passed to ``dask.compute``. Default is ``"threads"``.

    Returns
    -------
    list of SnapshotSequence
        Trajectories in the order given.

    Raises
    ------
    ImportError
        If Dask is not installed.
    ValueError
        If ``sequences`` is empty.
    """
    dask = _import_dask()
    sequence_list = list(sequences)
    if not sequence_list:
        msg = "sequences must contain at least one trajectory"
        raise ValueError(msg)
    computed = dask.compute(*sequence_list, scheduler=scheduler)
    return list(computed)


def materialize_window_index_list(
    sequences: Sequence[Any],
    window_length: int,
    *,
    scheduler: str | None = "threads",
) -> list[WindowOrigin]:
    """List all training windows, with one Dask task per trajectory.

    Gives the same result as :func:`~koopman_graph.data.build_window_index_list`.
    Trajectories that are not yet in memory are loaded first.

    Parameters
    ----------
    sequences : sequence
        Trajectories, delayed or in memory.
    window_length : int
        Snapshots per window, at least ``2``.
    scheduler : str or None, optional
        Dask scheduler. Default is ``"threads"``.

    Returns
    -------
    list of WindowOrigin
        Trajectory index and start of every window, in order.

    Raises
    ------
    ImportError
        If Dask is not installed.
    ValueError
        If ``window_length`` is below 2, there are no trajectories, or one is shorter
        than ``window_length``.
    """
    dask = _import_dask()
    if window_length < 2:
        msg = f"window_length must be >= 2, got {window_length}"
        raise ValueError(msg)
    materialized = materialize_sequences(sequences, scheduler=scheduler)
    # Check for empty and short trajectories before any task starts.
    build_window_index_list(materialized, window_length)
    tasks = [
        dask.delayed(_window_origins_for_sequence)(index, sequence, window_length)
        for index, sequence in enumerate(materialized)
    ]
    parts = dask.compute(*tasks, scheduler=scheduler)
    return [origin for part in parts for origin in part]
