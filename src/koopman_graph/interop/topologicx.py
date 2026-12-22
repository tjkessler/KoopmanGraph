"""Name incidence matrices for topological deep learning models such as TopoModelX.

The matrices are supplied by the caller and returned as tensors.
"""

from __future__ import annotations

import torch
from torch import Tensor


def incidence_tensors_from_arrays(
    boundary_0_1: Tensor,
    *,
    boundary_1_2: Tensor | None = None,
) -> dict[str, Tensor]:
    """Convert incidence matrices to tensors with standard names.

    Parameters
    ----------
    boundary_0_1 : Tensor
        Node–edge incidence ``B_1``. Shapes and signs are not checked.
    boundary_1_2 : Tensor or None, optional
        Edge–face incidence ``B_2``.

    Returns
    -------
    dict of str to Tensor
        The matrices as ``float32`` under ``"B1"`` and, if given, ``"B2"``.
    """
    payload = {"B1": boundary_0_1.to(dtype=torch.float32)}
    if boundary_1_2 is not None:
        payload["B2"] = boundary_1_2.to(dtype=torch.float32)
    return payload
