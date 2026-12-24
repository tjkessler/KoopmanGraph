"""Matrix functions that also work on Apple GPUs and do not crash on macOS.

PyTorch lacks most of these functions on ``mps`` devices. There, the functions below
compute on the CPU and return the result, with gradients, on the device of the input.
On other devices they call PyTorch directly.

``svd``, ``svdvals``, ``pinv``, ``qr``, ``lstsq``, and ``spectral_norm`` replace the
functions of the same name in ``torch.linalg``. On a Mac, PyTorch uses LAPACK from
Apple's Accelerate library, which has two faults on macOS 26:

- The QR factorization ``geqrf`` writes up to 2 MB past the end of an internal buffer
  for many real matrices with more than about 100 rows and columns, for example
  600 x 300. Python then crashes, often later and in unrelated code. PyTorch calls
  ``geqrf`` in ``qr``, in ``lstsq``, and in the singular value decomposition of tall
  matrices.
- The singular vectors that PyTorch gets are sometimes wrong, without an error, when a
  matrix with more than about 150 rows and columns does not have full rank.

For such matrices the functions below take another route, equally accurate. QR
factorizations are built from panels of 64 columns. The singular value decomposition of
a tall matrix comes from its transpose, which does not need ``geqrf``, and singular
vectors come from NumPy, which uses a newer interface of LAPACK. Pseudo-inverses and
least-squares solutions are computed from them. Small matrices, other systems, and
NVIDIA GPUs use PyTorch directly.

``lstsq`` also avoids a fault of PyTorch on every system. Its default driver on the CPU,
``gelsy``, reads from memory that was never set which columns to eliminate first. If the
matrix does not have full rank, the solution can then be wrong, without an error, and
change from call to call. The driver ``gelsd`` does not need this input.
"""

from __future__ import annotations

import sys

import numpy as np
import torch
from torch import Tensor

__all__ = [
    "eig",
    "eigh",
    "eigvals",
    "eigvalsh",
    "lstsq",
    "matrix_exp",
    "on_solver_device",
    "pinv",
    "qr",
    "spectral_norm",
    "svd",
    "svdvals",
]

# No fault was seen when the smaller dimension is 100 or less.
_SAFE_WIDTH = 64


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


def _needs_safe_route(matrix: Tensor) -> bool:
    """Return whether LAPACK on macOS could write out of bounds for a matrix.

    Parameters
    ----------
    matrix : Tensor
        Matrices with shape ``(..., m, n)``.

    Returns
    -------
    bool
        True on the CPU of a Mac when both dimensions exceed 64.
    """
    return (
        sys.platform == "darwin"
        and matrix.device.type == "cpu"
        and min(matrix.shape[-2:]) > _SAFE_WIDTH
    )


def _transpose_first(matrix: Tensor) -> bool:
    """Return whether singular values must come from the transposed matrix.

    Parameters
    ----------
    matrix : Tensor
        Matrices with shape ``(..., m, n)``.

    Returns
    -------
    bool
        True for tall matrices that need the safe route.
    """
    return matrix.shape[-2] > matrix.shape[-1] and _needs_safe_route(matrix)


def _numpy_svd(matrix: Tensor, full_matrices: bool) -> tuple[Tensor, Tensor, Tensor]:
    """Return the singular value decomposition computed by NumPy.

    Parameters
    ----------
    matrix : Tensor
        Finite matrices with shape ``(..., m, n)`` on the CPU.
    full_matrices : bool
        Whether ``U`` and ``Vh`` are square.

    Returns
    -------
    tuple of Tensor
        ``(U, S, Vh)`` without gradients.

    Raises
    ------
    torch.linalg.LinAlgError
        If the iteration does not converge.
    """
    array = matrix.numpy(force=True)
    try:
        left, values, right = np.linalg.svd(array, full_matrices=full_matrices)
    except np.linalg.LinAlgError:
        # Rare, for matrices without full rank. Another order of the rows changes only
        # the rounding, after which the iteration converges.
        try:
            left, values, right = np.linalg.svd(
                array[..., ::-1, :], full_matrices=full_matrices
            )
        except np.linalg.LinAlgError as exc:
            raise torch.linalg.LinAlgError(str(exc)) from exc
        left = left[..., ::-1, :].copy()
    return torch.from_numpy(left), torch.from_numpy(values), torch.from_numpy(right)


def svd(matrix: Tensor, full_matrices: bool = False) -> tuple[Tensor, Tensor, Tensor]:
    """Return the singular value decomposition ``U diag(S) Vh``.

    Parameters
    ----------
    matrix : Tensor
        Matrices with shape ``(..., m, n)``. With gradients, large matrices without full
        rank can give wrong vectors on a Mac; their gradient is undefined anyway.
    full_matrices : bool, optional
        Whether ``U`` and ``Vh`` are square. Default is ``False``, unlike in PyTorch.

    Returns
    -------
    tuple of Tensor
        ``(U, S, Vh)`` with non-increasing ``S``.

    Raises
    ------
    torch.linalg.LinAlgError
        If the iteration does not converge, for example because of a NaN.
    """
    solvable = on_solver_device(matrix)
    if _transpose_first(solvable):
        right, values, left = svd(solvable.mH, full_matrices=full_matrices)
        left, right = left.mH, right.mH
    elif (
        _needs_safe_route(solvable)
        and not solvable.requires_grad
        and bool(torch.isfinite(solvable).all())
    ):
        left, values, right = _numpy_svd(solvable, full_matrices)
    else:
        left, values, right = torch.linalg.svd(solvable, full_matrices=full_matrices)
    return left.to(matrix.device), values.to(matrix.device), right.to(matrix.device)


def svdvals(matrix: Tensor) -> Tensor:
    """Return non-increasing singular values.

    Parameters
    ----------
    matrix : Tensor
        Matrices with shape ``(..., m, n)``.

    Returns
    -------
    Tensor
        Singular values with shape ``(..., min(m, n))``.
    """
    solvable = on_solver_device(matrix)
    if _transpose_first(solvable):
        solvable = solvable.mH
    return torch.linalg.svdvals(solvable).to(matrix.device)


def _nonzero_svd(matrix: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Return the singular value decomposition without the zero singular values.

    Parameters
    ----------
    matrix : Tensor
        Matrix with shape ``(m, n)``.

    Returns
    -------
    tuple of Tensor
        ``(U, S, Vh)`` with shapes ``(m, r)``, ``(r,)``, and ``(r, n)``. Singular values
        below ``max(m, n)`` times the machine precision and the largest one count as
        zero, as in PyTorch.
    """
    left, values, right = svd(matrix)
    cutoff = max(matrix.shape) * torch.finfo(matrix.dtype).eps * values[0]
    kept = int((values > cutoff).sum())
    return left[:, :kept], values[:kept], right[:kept]


def pinv(matrix: Tensor) -> Tensor:
    """Return the pseudo-inverse of one matrix.

    Parameters
    ----------
    matrix : Tensor
        Matrix with shape ``(m, n)``.

    Returns
    -------
    Tensor
        Pseudo-inverse with shape ``(n, m)``.
    """
    solvable = on_solver_device(matrix)
    if _needs_safe_route(solvable) and not solvable.requires_grad:
        left, values, right = _nonzero_svd(solvable)
        inverse = (right.mH / values) @ left.mH
    elif _transpose_first(solvable):
        inverse = torch.linalg.pinv(solvable.mH).mH
    else:
        inverse = torch.linalg.pinv(solvable)
    return inverse.to(matrix.device)


def qr(matrix: Tensor, mode: str = "reduced") -> tuple[Tensor, Tensor]:
    """Return the QR factorization of one matrix.

    Parameters
    ----------
    matrix : Tensor
        Matrix with shape ``(m, n)``. On the safe route it cannot have gradients:
        PyTorch raises ``NotImplementedError`` in the backward pass.
    mode : {"reduced", "r"}, optional
        ``"r"`` computes only ``R`` and returns an empty ``Q``.

    Returns
    -------
    tuple of Tensor
        ``Q`` with shape ``(m, k)`` and ``R`` with shape ``(k, n)``, where
        ``k = min(m, n)``. The signs are those of LAPACK.
    """
    solvable = on_solver_device(matrix)
    factorize = _blocked_qr if _needs_safe_route(solvable) else torch.linalg.qr
    orthogonal, triangular = factorize(solvable, mode=mode)
    return orthogonal.to(matrix.device), triangular.to(matrix.device)


def _blocked_qr(matrix: Tensor, mode: str) -> tuple[Tensor, Tensor]:
    """Return the QR factorization from panels that are narrow enough to be safe.

    Parameters
    ----------
    matrix : Tensor
        Matrix with shape ``(m, n)``.
    mode : {"reduced", "r"}
        As in :func:`qr`.

    Returns
    -------
    tuple of Tensor
        ``Q`` and ``R``.
    """
    # Householder QR by blocks: factor a panel, then apply its reflections to the rest.
    size = min(matrix.shape)
    remaining = matrix.clone()
    panels: list[tuple[int, Tensor, Tensor]] = []
    for start in range(0, size, _SAFE_WIDTH):
        stop = min(start + _SAFE_WIDTH, size)
        reflectors, scales = torch.geqrf(remaining[start:, start:stop])
        panels.append((start, reflectors, scales))
        remaining[start:, start:stop] = reflectors
        if stop < matrix.shape[1]:
            remaining[start:, stop:] = torch.ormqr(
                reflectors, scales, remaining[start:, stop:], transpose=True
            )
    triangular = remaining[:size].triu()
    if mode == "r":
        return matrix.new_empty(0), triangular
    orthogonal = torch.eye(
        matrix.shape[0], size, dtype=matrix.dtype, device=matrix.device
    )
    for start, reflectors, scales in reversed(panels):
        orthogonal[start:, start:] = torch.ormqr(
            reflectors, scales, orthogonal[start:, start:]
        )
    return orthogonal, triangular


def lstsq(matrix: Tensor, target: Tensor) -> Tensor:
    """Return the least-squares solution of smallest norm.

    Parameters
    ----------
    matrix : Tensor
        Regressors with shape ``(m, n)``.
    target : Tensor
        Targets with shape ``(m, k)`` or ``(m,)``.

    Returns
    -------
    Tensor
        Solution with shape ``(n, k)`` or ``(n,)``. Directions whose singular value is
        below ``max(m, n)`` times the machine precision and the largest one are left
        out.
    """
    if not bool(torch.isfinite(matrix).all()):
        # The decompositions would raise an error.
        return target.new_full((matrix.shape[1], *target.shape[1:]), torch.nan)
    solvable, known = on_solver_device(matrix), on_solver_device(target)
    if not _needs_safe_route(solvable):
        # NVIDIA GPUs have only one driver.
        driver = "gelsd" if solvable.device.type == "cpu" else "gels"
        solution = torch.linalg.lstsq(solvable, known, driver=driver).solution
    elif solvable.requires_grad:
        # The gradient of singular vectors is undefined for equal singular values.
        solution = pinv(solvable) @ known
    else:
        left, values, right = _nonzero_svd(solvable)
        solution = (right.mH / values) @ (left.mH @ known)
    return solution.to(matrix.device)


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
    solvable = on_solver_device(matrix)
    if _transpose_first(solvable):
        solvable = solvable.mH
    return torch.linalg.matrix_norm(solvable, ord=2).to(matrix.device)
