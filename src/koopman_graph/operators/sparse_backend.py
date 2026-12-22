"""Leading eigenvalues of large matrices with SciPy."""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from koopman_graph import _linalg


def sparse_leading_eigenvalues(
    matrix: Tensor,
    num_modes: int = 6,
) -> Tensor:
    """Return the eigenvalues of largest magnitude.

    Uses SciPy's sparse ``eigs`` when it is installed and the matrix is large enough.
    Otherwise computes all eigenvalues with ``torch.linalg.eigvals`` and keeps the
    leading ones.

    Parameters
    ----------
    matrix : Tensor
        Square matrix.
    num_modes : int, optional
        Number of eigenvalues to return.

    Returns
    -------
    Tensor
        Complex eigenvalues sorted by descending magnitude.
    """
    dense = matrix.detach()
    dim = int(dense.shape[0])
    k = max(1, min(int(num_modes), dim))
    if dim <= 32:
        values = _linalg.eigvals(dense)
        order = values.abs().argsort(descending=True)
        return values[order][:k]
    try:
        import numpy as np
        from scipy.sparse.linalg import eigs
    except ImportError:
        values = _linalg.eigvals(dense)
        order = values.abs().argsort(descending=True)
        return values[order][:k]
    array = dense.cpu().numpy()
    vals: Any
    vals, _ = eigs(array, k=k, which="LM")
    tensor = torch.from_numpy(np.asarray(vals))
    order = tensor.abs().argsort(descending=True)
    return tensor[order][:k]
