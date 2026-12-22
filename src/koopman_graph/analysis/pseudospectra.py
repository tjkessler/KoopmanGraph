"""Sensitivity of eigenvalues to perturbations, on a grid in the complex plane.

:func:`~koopman_graph.analysis.resolvent_norm_grid` evaluates the resolvent norm
:math:`\\|(zI-A)^{-1}\\|` of a finite matrix. The set where it exceeds
:math:`1/\\epsilon` is the :math:`\\epsilon`-pseudospectrum: the points that a
perturbation of size :math:`\\epsilon` can turn into eigenvalues. Large values far from
every eigenvalue mean that the eigenvalues are fragile. The result describes the finite
matrix you pass. How well that matrix represents the infinite-dimensional Koopman
operator is a separate question, which :func:`~koopman_graph.analysis.resdmd` addresses.

Each grid point needs one singular value decomposition, so the cost is ``O(n_imag ·
n_real · m³)``.

References
----------
Colbrook, M. J. and Townsend, A. (2023/2024). Rigorous data-driven computation
of spectral properties of Koopman operators for dynamical systems.
*Communications on Pure and Applied Mathematics*, 77(1), 221–283.
https://doi.org/10.1002/cpa.22125 (``ColbrookTownsend2023ResDMD``)

Colbrook, M. J., Ayton, L. J., and Szőke, M. (2023). Residual dynamic mode
decomposition: robust and verified Koopmanism. *Journal of Fluid Mechanics*,
955, A21. https://doi.org/10.1017/jfm.2022.1052
(``Colbrook2023ResidualDMD``)
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from koopman_graph import _linalg

_EPS = 1e-12

__all__ = [
    "EmpiricalSpectralMeasure",
    "ResolventNormGrid",
    "empirical_spectral_measure",
    "resolvent_norm_grid",
]


@dataclass(frozen=True)
class ResolventNormGrid:
    """Resolvent norms on a rectangular grid in the complex plane.

    Attributes
    ----------
    real_grid : Tensor
        Real parts with shape ``(n_real,)``.
    imag_grid : Tensor
        Imaginary parts with shape ``(n_imag,)``.
    resolvent_norms : Tensor
        ``\\| (z I - A)^{-1} \\|`` with shape ``(n_imag, n_real)``, where ``z =
        real_grid[j] + 1j * imag_grid[i]``. Non-negative ``float64``, in the Euclidean
        norm or in the Gram norm when a Gram matrix was given.
    """

    real_grid: Tensor
    imag_grid: Tensor
    resolvent_norms: Tensor


@dataclass(frozen=True)
class EmpiricalSpectralMeasure:
    """Eigenvalues of a finite matrix with equal weights.

    Attributes
    ----------
    eigenvalues : Tensor
        Complex eigenvalues with shape ``(k,)``.
    weights : Tensor
        Weights with shape ``(k,)``, each ``1/k``.
    """

    eigenvalues: Tensor
    weights: Tensor


def resolvent_norm_grid(
    operator: Tensor,
    real_grid: Tensor,
    imag_grid: Tensor,
    *,
    gram: Tensor | None = None,
) -> ResolventNormGrid:
    """Evaluate the resolvent norm ``\\| (z I - A)^{-1} \\|`` on a complex grid.

    Near an eigenvalue the norm is large, and it is capped at a finite value on an
    eigenvalue. A normal matrix has norm one over the distance to the nearest
    eigenvalue. Larger values show that small errors in the matrix move the eigenvalues
    a lot.

    For an EDMD matrix, pass the dictionary Gram matrix ``gram = G00``. The norm of an
    observable is then the :math:`L^2` norm :math:`\\|g\\|_G^2=g^{H}Gg`, which does not
    change when a dictionary entry is rescaled. The Euclidean norm of the coefficients
    does.

    Parameters
    ----------
    operator : Tensor
        Square matrix ``A`` with shape ``(m, m)``, for example ``K`` or the assembled
        network operator.
    real_grid : Tensor
        Real parts of the grid, shape ``(n_real,)``.
    imag_grid : Tensor
        Imaginary parts of the grid, shape ``(n_imag,)``.
    gram : Tensor or None, optional
        Hermitian positive-definite Gram matrix ``Ψ₀ᴴΨ₀`` of the dictionary, shape ``(m,
        m)``. ``None`` (default) uses the Euclidean norm, which suits an ``operator``
        that acts on physical coordinates.

    Returns
    -------
    ResolventNormGrid
        Grids and resolvent norms with shape ``(n_imag, n_real)``.

    Raises
    ------
    ValueError
        If ``operator`` is not square, a grid is empty or not one-dimensional, or
        ``gram`` has the wrong shape or is not positive definite.
    """
    matrix = _require_square_operator(operator)
    if gram is not None:
        matrix = _gram_orthonormal_matrix(matrix, gram)
    real = _require_1d_grid(real_grid, name="real_grid")
    imag = _require_1d_grid(imag_grid, name="imag_grid")

    n_imag = int(imag.shape[0])
    n_real = int(real.shape[0])
    dim = int(matrix.shape[0])
    eye = torch.eye(dim, dtype=torch.complex128, device=matrix.device)
    norms = torch.empty(n_imag, n_real, dtype=torch.float64, device=matrix.device)

    for i in range(n_imag):
        for j in range(n_real):
            z = complex(float(real[j]), float(imag[i]))
            shifted = z * eye - matrix
            sigma_min = torch.linalg.svdvals(shifted).min().real
            sigma_min = torch.clamp(sigma_min, min=_EPS)
            norms[i, j] = 1.0 / sigma_min

    return ResolventNormGrid(
        real_grid=real.to(dtype=torch.float64),
        imag_grid=imag.to(dtype=torch.float64),
        resolvent_norms=norms,
    )


def empirical_spectral_measure(
    operator: Tensor | None = None,
    *,
    eigenvalues: Tensor | None = None,
) -> EmpiricalSpectralMeasure:
    """Assign equal weights to the eigenvalues of a finite matrix.

    Use it to compare or plot spectra as distributions. The measure has one point of
    weight ``1/k`` per eigenvalue, so it does not show a continuous spectrum.

    Parameters
    ----------
    operator : Tensor or None, optional
        Square matrix whose eigenvalues are computed. Give either this or
        ``eigenvalues``.
    eigenvalues : Tensor or None, optional
        Eigenvalues with shape ``(k,)``, real or complex.

    Returns
    -------
    EmpiricalSpectralMeasure
        Eigenvalues and their weights.

    Raises
    ------
    ValueError
        If both or neither of ``operator`` and ``eigenvalues`` are given, or a shape is
        invalid.
    """
    if (operator is None) == (eigenvalues is None):
        msg = "provide exactly one of operator or eigenvalues"
        raise ValueError(msg)

    if eigenvalues is None:
        assert operator is not None
        matrix = _require_square_operator(operator)
        eigs = _linalg.eigvals(matrix)
    else:
        if eigenvalues.ndim != 1 or eigenvalues.numel() < 1:
            msg = (
                "eigenvalues must be a nonempty 1-D tensor; "
                f"got shape {tuple(eigenvalues.shape)}"
            )
            raise ValueError(msg)
        eigs = _linalg.on_solver_device(eigenvalues).to(torch.complex128)

    num = int(eigs.shape[0])
    weights = torch.full((num,), 1.0 / num, dtype=torch.float64, device=eigs.device)
    return EmpiricalSpectralMeasure(eigenvalues=eigs, weights=weights)


def _gram_orthonormal_matrix(matrix: Tensor, gram: Tensor) -> Tensor:
    """Rewrite ``matrix`` in coordinates that are orthonormal under ``gram``.

    With ``gram = LLᴴ`` and ``S = Lᴴ``, the Gram norm of ``A`` is the 2-norm of ``S A
    S⁻¹``.

    Parameters
    ----------
    matrix : Tensor
        Complex matrix with shape ``(m, m)``.
    gram : Tensor
        Gram matrix of the dictionary with shape ``(m, m)``.

    Returns
    -------
    Tensor
        ``S A S⁻¹`` with shape ``(m, m)``.

    Raises
    ------
    ValueError
        If ``gram`` has the wrong shape or is not positive definite.
    """
    if tuple(gram.shape) != tuple(matrix.shape):
        msg = (
            f"gram must have shape {tuple(matrix.shape)}, got shape {tuple(gram.shape)}"
        )
        raise ValueError(msg)
    factor, info = torch.linalg.cholesky_ex(gram.to(torch.complex128))
    if int(info) != 0:
        msg = (
            "gram must be positive definite; drop dead or collinear "
            "dictionary entries first"
        )
        raise ValueError(msg)
    root = factor.mH
    return torch.linalg.solve_triangular(root, root @ matrix, upper=True, left=False)


def _require_square_operator(operator: Tensor) -> Tensor:
    """Check that ``operator`` is square and convert it to ``complex128``.

    Parameters
    ----------
    operator : Tensor
        Matrix to check.

    Returns
    -------
    Tensor
        Matrix as ``complex128``, shape ``(m, m)``.

    Raises
    ------
    ValueError
        If ``operator`` is not a square matrix or is empty.
    """
    if operator.ndim != 2 or operator.shape[0] != operator.shape[1]:
        msg = f"operator must be a square 2-D tensor; got shape {tuple(operator.shape)}"
        raise ValueError(msg)
    if operator.shape[0] < 1:
        msg = "operator dimension m must be ≥ 1"
        raise ValueError(msg)
    return _linalg.on_solver_device(operator).to(torch.complex128)


def _require_1d_grid(grid: Tensor, *, name: str) -> Tensor:
    """Check that a grid axis is non-empty and one-dimensional.

    Parameters
    ----------
    grid : Tensor
        Grid values.
    name : str
        Argument name used in the error message.

    Returns
    -------
    Tensor
        Grid values with shape ``(n,)``.

    Raises
    ------
    ValueError
        If ``grid`` is not one-dimensional or is empty.
    """
    if grid.ndim != 1 or grid.numel() < 1:
        msg = f"{name} must be a nonempty 1-D tensor; got shape {tuple(grid.shape)}"
        raise ValueError(msg)
    return grid.to(dtype=torch.float64)
