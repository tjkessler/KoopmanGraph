"""Noise on the measurements, to test how a model reacts to faulty sensors."""

from __future__ import annotations

import torch
from torch_geometric.data import Data


def corrupt_node_features(
    data: Data,
    *,
    magnitude: float,
    generator: torch.Generator | None = None,
) -> Data:
    """Add uniform random noise to the node features of a snapshot.

    Parameters
    ----------
    data : Data
        The snapshot. It is not changed.
    magnitude : float
        Largest change of a value.
    generator : torch.Generator or None, optional
        Random generator. ``None`` uses the global one.

    Returns
    -------
    Data
        A copy with noisy ``x``.

    Raises
    ------
    ValueError
        If ``x`` is missing or ``magnitude`` is negative.
    """
    if data.x is None:
        raise ValueError("corrupt_node_features requires Data.x")
    if magnitude < 0:
        raise ValueError(f"magnitude must be non-negative, got {magnitude}")
    noise = (
        torch.rand(data.x.shape, generator=generator, device=data.x.device) * 2.0 - 1.0
    )
    corrupted = data.clone()
    corrupted.x = data.x + float(magnitude) * noise
    return corrupted
