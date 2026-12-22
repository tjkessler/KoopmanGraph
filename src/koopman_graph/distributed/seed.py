"""Random seeds for training in several processes."""

from __future__ import annotations

import random

import torch

from koopman_graph.distributed.process import get_rank

__all__ = [
    "seed_everything",
]


def seed_everything(seed: int, *, rank: int | None = None) -> int:
    """Set the random seeds of Python, NumPy, and PyTorch.

    Parameters
    ----------
    seed : int
        Base seed, the same for all processes.
    rank : int or None, optional
        Number added to the seed, so that processes draw different numbers. ``None``
        (default) uses :func:`~koopman_graph.distributed.get_rank`.

    Returns
    -------
    int
        The seed that was set, ``seed + rank``.

    Raises
    ------
    ValueError
        If ``seed + rank`` is outside the range of NumPy, ``0`` to ``2**32 - 1``.

    Notes
    -----
    NumPy is seeded only if it is installed, and CUDA only if it is available.
    """
    resolved_rank = get_rank() if rank is None else int(rank)
    effective = int(seed) + int(resolved_rank)
    random.seed(effective)
    try:
        import numpy as np
    except ImportError:
        pass
    else:
        np.random.seed(effective)
    torch.manual_seed(effective)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(effective)
    return effective
