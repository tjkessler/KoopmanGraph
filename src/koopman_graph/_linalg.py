"""Eigenvalues and matrix exponentials that also work on Apple GPUs.

PyTorch lacks these functions on ``mps`` devices. There, the functions below compute on
the CPU and return the result, with gradients, on the device of the input. On other
devices they call PyTorch directly.
"""

from __future__ import annotations

import torch
from torch import Tensor

__all__ = [
    "eig",
    "eigh",
    "eigvals",
    "eigvalsh",
    "matrix_exp",
    "on_solver_device",
    "spectral_norm",
]


def on_solver_device(matrix: Tensor) -> Tensor:
    """Return the matrix on a device with all solvers and double precision.

    Parameters
    ----------
    matrix : Tensor
        Input matrices.

    Returns
    -------
    Tensor
        A CPU copy for ``mps`` input, otherwise ``matrix`` itself.
    """
    return matrix.cpu() if matrix.device.type == "mps" else matrix


def eig(matrix: Tensor) -> tuple[Tensor, Tensor]:
    """Return eigenvalues and right eigenvectors of square matrices.

    Parameters
    ----------
    matrix : Tensor
        Real or complex matrices with shape ``(..., n, n)``.

    Returns
    -------
    tuple of Tensor
        Complex eigenvalues ``(..., n)`` and eigenvectors ``(..., n, n)``.
    """
    values, vectors = torch.linalg.eig(on_solver_device(matrix))
    return values.to(matrix.device), vectors.to(matrix.device)


def eigvals(matrix: Tensor) -> Tensor:
    """Return eigenvalues of square matrices.

    Parameters
    ----------
    matrix : Tensor
        Real or complex matrices with shape ``(..., n, n)``.

    Returns
    -------
    Tensor
        Complex eigenvalues with shape ``(..., n)``.
    """
    return torch.linalg.eigvals(on_solver_device(matrix)).to(matrix.device)


def eigh(matrix: Tensor) -> tuple[Tensor, Tensor]:
    """Return eigenvalues and orthonormal eigenvectors of Hermitian matrices.

    Parameters
    ----------
    matrix : Tensor
        Hermitian matrices with shape ``(..., n, n)``.

    Returns
    -------
    tuple of Tensor
        Ascending real eigenvalues ``(..., n)`` and eigenvectors
        ``(..., n, n)``.
    """
    values, vectors = torch.linalg.eigh(on_solver_device(matrix))
    return values.to(matrix.device), vectors.to(matrix.device)


def eigvalsh(matrix: Tensor) -> Tensor:
    """Return ascending eigenvalues of Hermitian matrices.

    Parameters
    ----------
    matrix : Tensor
        Hermitian matrices with shape ``(..., n, n)``.

    Returns
    -------
    Tensor
        Real eigenvalues with shape ``(..., n)``.
    """
    return torch.linalg.eigvalsh(on_solver_device(matrix)).to(matrix.device)


def matrix_exp(matrix: Tensor) -> Tensor:
    """Return the matrix exponential of square matrices.

    Parameters
    ----------
    matrix : Tensor
        Matrices with shape ``(..., n, n)``.

    Returns
    -------
    Tensor
        ``exp(matrix)`` with the same shape.
    """
    return torch.linalg.matrix_exp(on_solver_device(matrix)).to(matrix.device)


def spectral_norm(matrix: Tensor) -> Tensor:
    """Return the largest singular value of matrices.

    Parameters
    ----------
    matrix : Tensor
        Matrices with shape ``(..., m, n)``.

    Returns
    -------
    Tensor
        Norms with shape ``(...)``.
    """
    norm = torch.linalg.matrix_norm(on_solver_device(matrix), ord=2)
    return norm.to(matrix.device)
