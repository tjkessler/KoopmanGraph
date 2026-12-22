"""Divide training data over processes."""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence

import torch

from koopman_graph.data.sampling import (
    WindowOrigin,
    as_trajectory_list,
    build_window_index_list,
)
from koopman_graph.data.trajectories import SnapshotSequence
from koopman_graph.distributed.process import get_rank, get_world_size

__all__ = [
    "DistributedWindowSampler",
    "shard_sequences_for_rank",
]


def shard_sequences_for_rank(
    sequences: SnapshotSequence | Sequence[SnapshotSequence],
    *,
    rank: int | None = None,
    world_size: int | None = None,
) -> list[SnapshotSequence]:
    """Return the trajectories that this process trains on.

    Process ``r`` of ``n`` gets ``sequences[r::n]``. To train on windows, use
    :class:`~koopman_graph.distributed.DistributedWindowSampler` instead.

    Parameters
    ----------
    sequences : GraphSnapshotSequence or HeteroGraphSnapshotSequence or sequence
        All training trajectories.
    rank : int or None, optional
        Number of this process. ``None`` (default) detects it.
    world_size : int or None, optional
        Number of processes. ``None`` (default) detects it.

    Returns
    -------
    list of GraphSnapshotSequence or HeteroGraphSnapshotSequence
        Trajectories of this process.

    Raises
    ------
    ValueError
        If there are no trajectories, fewer trajectories than processes, or ``rank`` or
        ``world_size`` is invalid.
    """
    sequence_list = as_trajectory_list(sequences)

    resolved_rank = get_rank() if rank is None else int(rank)
    resolved_world = get_world_size() if world_size is None else int(world_size)
    if resolved_rank < 0:
        msg = f"rank must be >= 0, got {resolved_rank}"
        raise ValueError(msg)
    if resolved_world < 1:
        msg = f"world_size must be >= 1, got {resolved_world}"
        raise ValueError(msg)
    if resolved_rank >= resolved_world:
        msg = (
            f"rank must be < world_size, got rank={resolved_rank}, "
            f"world_size={resolved_world}"
        )
        raise ValueError(msg)
    if not sequence_list:
        msg = "sequences must contain at least one trajectory"
        raise ValueError(msg)
    if len(sequence_list) < resolved_world:
        msg = (
            f"full-sequence distributed fit requires at least world_size "
            f"trajectories (got {len(sequence_list)} < {resolved_world}); "
            "use DistributedWindowSampler for windowed training, or reduce "
            "the number of ranks"
        )
        raise ValueError(msg)
    return sequence_list[resolved_rank::resolved_world]


class DistributedWindowSampler:
    """Sample training windows and divide them over processes.

    All processes shuffle the windows in the same order, and process ``r`` of ``n``
    takes every ``n``-th window starting at ``r``. No window is used twice in an epoch.

    Parameters
    ----------
    sequences : GraphSnapshotSequence or HeteroGraphSnapshotSequence or sequence
        Training trajectories, each with at least ``window_length`` snapshots.
    window_length : int
        Snapshots per window, at least ``2``.
    batch_size : int, optional
        Windows per batch in each process. Default is ``8``.
    windows_per_epoch : int or None, optional
        Largest number of windows per epoch, over all processes together. ``None``
        (default) uses all.
    shuffle : bool, optional
        Shuffle the windows in each epoch. Default is ``True``.
    seed : int or None, optional
        Random seed for shuffling; epoch ``e`` uses ``seed + e``. Required when
        ``shuffle=True`` and there are several processes, because they must agree on the
        order.
    rank : int or None, optional
        Number of this process. ``None`` (default) detects it.
    world_size : int or None, optional
        Number of processes. ``None`` (default) detects it.
    """

    def __init__(
        self,
        sequences: SnapshotSequence | Sequence[SnapshotSequence],
        *,
        window_length: int,
        batch_size: int = 8,
        windows_per_epoch: int | None = None,
        shuffle: bool = True,
        seed: int | None = None,
        rank: int | None = None,
        world_size: int | None = None,
    ) -> None:
        """List the windows and check the settings.

        Parameters
        ----------
        sequences : GraphSnapshotSequence or HeteroGraphSnapshotSequence or sequence
            Training trajectories.
        window_length : int
            Snapshots per window.
        batch_size : int, optional
            Windows per batch. Default is ``8``.
        windows_per_epoch : int or None, optional
            Largest number of windows per epoch, over all processes together.
        shuffle : bool, optional
            Shuffle the windows. Default is ``True``.
        seed : int or None, optional
            Random seed for shuffling.
        rank : int or None, optional
            Number of this process, to override the detected one.
        world_size : int or None, optional
            Number of processes, to override the detected one.

        Raises
        ------
        ValueError
            If a setting is out of range, or ``seed`` is missing when it is required.
        """
        if batch_size < 1:
            msg = f"batch_size must be >= 1, got {batch_size}"
            raise ValueError(msg)
        if windows_per_epoch is not None and windows_per_epoch < 1:
            msg = f"windows_per_epoch must be >= 1 when set, got {windows_per_epoch}"
            raise ValueError(msg)

        sequence_list = as_trajectory_list(sequences)

        resolved_rank = get_rank() if rank is None else int(rank)
        resolved_world = get_world_size() if world_size is None else int(world_size)
        if resolved_rank < 0:
            msg = f"rank must be >= 0, got {resolved_rank}"
            raise ValueError(msg)
        if resolved_world < 1:
            msg = f"world_size must be >= 1, got {resolved_world}"
            raise ValueError(msg)
        if resolved_rank >= resolved_world:
            msg = (
                f"rank must be < world_size, got rank={resolved_rank}, "
                f"world_size={resolved_world}"
            )
            raise ValueError(msg)
        if shuffle and resolved_world > 1 and seed is None:
            msg = (
                "DistributedWindowSampler requires seed when shuffle=True "
                "and world_size > 1 so ranks share one global permutation"
            )
            raise ValueError(msg)

        self.sequences = sequence_list
        self.window_length = window_length
        self.batch_size = batch_size
        self.windows_per_epoch = windows_per_epoch
        self.shuffle = shuffle
        self.seed = seed
        self.rank = resolved_rank
        self.world_size = resolved_world
        self._origins: list[WindowOrigin] = build_window_index_list(
            sequence_list,
            window_length,
        )

    @property
    def num_windows(self) -> int:
        """Number of windows in all trajectories together.

        Returns
        -------
        int
            Number of windows before they are divided.
        """
        return len(self._origins)

    def _global_selected_indices(self, epoch: int) -> list[int]:
        """Return the windows of an epoch for all processes, in order.

        Parameters
        ----------
        epoch : int
            Epoch, counted from zero.

        Returns
        -------
        list of int
            Indices of windows after shuffling and the limit per epoch.
        """
        indices = list(range(self.num_windows))
        if self.shuffle:
            generator = None
            if self.seed is not None:
                generator = torch.Generator()
                generator.manual_seed(self.seed + epoch)
            indices = torch.randperm(
                self.num_windows,
                generator=generator,
            ).tolist()
        limit = (
            self.num_windows
            if self.windows_per_epoch is None
            else min(self.windows_per_epoch, self.num_windows)
        )
        return indices[:limit]

    def rank_origin_indices(self, epoch: int = 0) -> list[int]:
        """Return the windows of an epoch for this process.

        Parameters
        ----------
        epoch : int, optional
            Epoch, counted from zero. Default is ``0``.

        Returns
        -------
        list of int
            Indices of windows in the list of all windows.

        Raises
        ------
        ValueError
            If ``epoch`` is negative.
        """
        if epoch < 0:
            msg = f"epoch must be >= 0, got {epoch}"
            raise ValueError(msg)
        selected = self._global_selected_indices(epoch)
        return selected[self.rank :: self.world_size]

    def batches_per_epoch(self, epoch: int = 0) -> int:
        """Return the number of optimizer steps per epoch.

        The number is the same for every process.

        Parameters
        ----------
        epoch : int, optional
            Epoch, counted from zero. Default is ``0``.

        Returns
        -------
        int
            Number of batches. A process with fewer windows can have one batch less.
        """
        largest = math.ceil(len(self._global_selected_indices(epoch)) / self.world_size)
        return math.ceil(largest / self.batch_size)

    def iter_epoch(
        self,
        epoch: int = 0,
    ) -> Iterator[list[SnapshotSequence]]:
        """Yield the batches of an epoch for this process.

        Parameters
        ----------
        epoch : int, optional
            Epoch, counted from zero. Default is ``0``.

        Yields
        ------
        list of GraphSnapshotSequence or HeteroGraphSnapshotSequence
            Up to ``batch_size`` windows.
        """
        shard = self.rank_origin_indices(epoch)
        for offset in range(0, len(shard), self.batch_size):
            batch = []
            for origin_index in shard[offset : offset + self.batch_size]:
                origin = self._origins[origin_index]
                batch.append(
                    self.sequences[origin.sequence_index].slice(
                        origin.start,
                        origin.start + self.window_length,
                    )
                )
            yield batch

    def __iter__(self) -> Iterator[list[SnapshotSequence]]:
        """Yield the batches of the first epoch for this process.

        Yields
        ------
        list of GraphSnapshotSequence or HeteroGraphSnapshotSequence
            Up to ``batch_size`` windows.
        """
        return self.iter_epoch(0)
