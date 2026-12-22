"""Latent states of a trajectory, encoded once and shared by the loss terms."""

from __future__ import annotations

from dataclasses import dataclass

from torch import Tensor

from koopman_graph.data import SnapshotSequence
from koopman_graph.data.construction import use_learned_graph
from koopman_graph.operators.global_local import stack_latent_window
from koopman_graph.protocols import TrainableKoopmanModel
from koopman_graph.training.timestep_encode import encode_at_timestep


@dataclass(frozen=True)
class SequenceLatentCache:
    """Latent states of every snapshot in a trajectory.

    Parameters
    ----------
    z : list of Tensor
        One tensor of latent coordinates per snapshot.
    """

    z: list[Tensor]

    @property
    def num_timesteps(self) -> int:
        """Return the number of snapshots.

        Returns
        -------
        int
            Length of ``z``.
        """
        return len(self.z)


def encode_sequence_latents(
    model: TrainableKoopmanModel,
    sequence: SnapshotSequence,
) -> SequenceLatentCache:
    """Encode every snapshot of a trajectory once.

    Parameters
    ----------
    model : TrainableKoopmanModel
        Model with ``encode`` or ``encode_at``.
    sequence : GraphSnapshotSequence or HeteroGraphSnapshotSequence
        Trajectory or window.

    Returns
    -------
    SequenceLatentCache
        The latent states.
    """
    latents = [
        encode_at_timestep(model, sequence, index)
        for index in range(sequence.num_timesteps)
    ]
    return SequenceLatentCache(z=latents)


def latent_window_from_cache(
    cache: SequenceLatentCache,
    timestep: int,
    local_window: int,
) -> Tensor:
    """Return the last latent states up to a time step.

    If the trajectory is too short, its first state is repeated.

    Parameters
    ----------
    cache : SequenceLatentCache
        Latent states from :func:`encode_sequence_latents`.
    timestep : int
        Last time step of the window.
    local_window : int
        Number of states, at least 1.

    Returns
    -------
    Tensor
        Tensor with shape ``(local_window, ..., d)``.

    Raises
    ------
    ValueError
        If ``timestep`` is out of range or ``local_window < 1``.
    """
    if local_window < 1:
        msg = f"local_window must be >= 1, got {local_window}"
        raise ValueError(msg)
    num_timesteps = cache.num_timesteps
    if timestep < 0 or timestep >= num_timesteps:
        msg = f"timestep must be in [0, {num_timesteps}), got {timestep}"
        raise ValueError(msg)

    start = max(0, timestep - local_window + 1)
    frames = cache.z[start : timestep + 1]
    return stack_latent_window(frames[:-1], window=local_window, current=frames[-1])


def with_learned_graph(
    model: TrainableKoopmanModel,
    sequence: SnapshotSequence,
    cache: SequenceLatentCache | None,
) -> tuple[SnapshotSequence, SequenceLatentCache | None]:
    """Prepare a loss term for a model that may learn its graph.

    The step and the decoder use the learned graph. The encoder is given the edges of
    the data, which its physics features may need.

    Parameters
    ----------
    model : TrainableKoopmanModel
        The model.
    sequence : SnapshotSequence
        Training trajectory.
    cache : SequenceLatentCache or None
        Encoded trajectory, if already computed.

    Returns
    -------
    tuple
        The trajectory with the edges for the step and the decoder, and its encoding.
        Both arguments are returned as they are if the model does not learn a graph.
    """
    graphs = use_learned_graph(model, sequence)  # type: ignore[arg-type]
    if graphs is not sequence and cache is None:
        cache = encode_sequence_latents(model, sequence)
    return graphs, cache
