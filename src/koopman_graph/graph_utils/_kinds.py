"""Read kinds of nodes and edges, which are whole numbers."""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

__all__ = ["whole_numbers"]


def whole_numbers(values: Any, name: str, count: int) -> Tensor:
    """Convert the kinds of nodes or edges to a tensor.

    Parameters
    ----------
    values : array-like
        One whole number per node or edge.
    name : str
        Name of the argument, for the message.
    count : int
        Number of nodes or edges.

    Returns
    -------
    Tensor
        Kinds with shape ``(count,)``.

    Raises
    ------
    ValueError
        If the values have another shape or are not whole numbers.
    """
    advice = "Number the kinds first, for example generator 0 and load 1"
    try:
        kinds = torch.as_tensor(
            values.to_numpy() if hasattr(values, "to_numpy") else values
        )
    except (TypeError, ValueError, RuntimeError):
        msg = f"{name} must contain whole numbers. {advice}"
        raise ValueError(msg) from None
    if kinds.shape != (count,):
        msg = f"{name} must have shape ({count},), got {tuple(kinds.shape)}"
        raise ValueError(msg)
    if kinds.is_floating_point() or kinds.is_complex() or kinds.dtype == torch.bool:
        missing = kinds.is_floating_point() and bool(kinds.isnan().any())
        found = "a missing value" if missing else str(kinds.dtype)
        msg = f"{name} must contain whole numbers, got {found}. {advice}"
        raise ValueError(msg)
    return kinds.detach().cpu().long()
