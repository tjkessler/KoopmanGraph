"""Encoding of one time step, used by the loss terms."""

from __future__ import annotations

from torch import Tensor

from koopman_graph.data import SnapshotSequence
from koopman_graph.protocols import TrainableKoopmanModel


def encode_at_timestep(
    model: TrainableKoopmanModel,
    sequence: SnapshotSequence,
    index: int,
) -> Tensor:
    """Encode one snapshot of a sequence, together with the history it needs.

    Parameters
    ----------
    model : TrainableKoopmanModel
        The model. ``encode_at`` is used if it exists, and otherwise ``encode``.
    sequence : GraphSnapshotSequence or HeteroGraphSnapshotSequence
        Trajectory.
    index : int
        Position of the snapshot.

    Returns
    -------
    Tensor
        Latent coordinates of the nodes.
    """
    encode_at = getattr(model, "encode_at", None)
    if callable(encode_at):
        return encode_at(sequence, index)
    return model.encode(sequence[index])
