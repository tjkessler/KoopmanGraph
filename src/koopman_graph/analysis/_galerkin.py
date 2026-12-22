"""Sample Gram matrices and EDMD matrices for a fixed dictionary of observables.

Shared by :func:`~koopman_graph.analysis.resdmd` and the pseudospectra code. The caller
evaluates the dictionary (identity, polynomial features, or frozen encodings) and passes
the values.

Conventions
-----------
Rows are samples: ``psi0`` and ``psi1`` have shape ``(num_pairs, m)``. The Gram matrices
use the conjugate transpose::

    G00 = Ψ₀ᴴ Ψ₀,   G01 = Ψ₀ᴴ Ψ₁,   G11 = Ψ₁ᴴ Ψ₁

They are not divided by the number of pairs, because the scale cancels in ResDMD
residuals. The EDMD matrix is ``A = (G00 + εI)⁺ G01``, so ``Ψ₁ ≈ Ψ₀ A``.

The Gram matrix of ``𝒦*𝒦``, with entries ``⟨𝒦ψ_i, 𝒦ψ_j⟩``, is ``G11``. The product
``G01ᴴ G00⁺ G01 = Aᴴ G00 A`` is the Gram matrix of ``(P𝒦)*(P𝒦)``, which first projects
``𝒦ψ`` back onto the dictionary. The gap ``G11 - Aᴴ G00 A`` is positive semidefinite and
is what a ResDMD residual measures. Using the second matrix in place of ``G11`` would
make every EDMD eigenpair look exact.

Notes
-----
``(G00 + εI)⁺`` is a Hermitian pseudoinverse that drops eigenvalues below ``m`` times
machine epsilon relative to the largest, so unused or collinear dictionary entries are
removed instead of amplified.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

__all__ = [
    "GalerkinGramMatrices",
    "assemble_edmd_matrix",
    "assemble_galerkin_grams",
    "assemble_projected_k_star_k",
    "transition_observables",
]


@dataclass(frozen=True)
class GalerkinGramMatrices:
    """Sample Gram matrices of a fixed dictionary.

    Attributes
    ----------
    g00 : Tensor
        ``Ψ₀ᴴ Ψ₀`` with shape ``(m, m)``.
    g01 : Tensor
        ``Ψ₀ᴴ Ψ₁`` with shape ``(m, m)``.
    g11 : Tensor
        ``Ψ₁ᴴ Ψ₁`` with shape ``(m, m)``.
    num_pairs : int
        Number of consecutive observable pairs used to form the Grams.
    """

    g00: Tensor
    g01: Tensor
    g11: Tensor
    num_pairs: int


def transition_observables(psi: Tensor) -> tuple[Tensor, Tensor]:
    """Split a trajectory lift into consecutive observable pairs.

    Parameters
    ----------
    psi : Tensor
        Fixed-dictionary observables with shape ``(T, m)``, ``T ≥ 2``.

    Returns
    -------
    psi0, psi1 : Tensor
        ``psi[:-1]`` and ``psi[1:]``, each with shape ``(T - 1, m)``.

    Raises
    ------
    ValueError
        If ``psi`` is not 2-D or has fewer than two rows.
    """
    if psi.ndim != 2:
        msg = f"psi must be 2-D with shape (T, m), got ndim={psi.ndim}"
        raise ValueError(msg)
    if psi.shape[0] < 2:
        msg = (
            "psi must contain at least two timesteps for transition pairs; "
            f"got T={psi.shape[0]}"
        )
        raise ValueError(msg)
    return psi[:-1], psi[1:]


def assemble_galerkin_grams(
    psi0: Tensor,
    psi1: Tensor,
    *,
    regularization: float = 0.0,
) -> GalerkinGramMatrices:
    """Assemble sample Gram matrices from consecutive observables.

    Parameters
    ----------
    psi0 : Tensor
        Observables at time ``t`` with shape ``(num_pairs, m)``.
    psi1 : Tensor
        Observables at time ``t + 1`` with the same shape as ``psi0``.
    regularization : float, optional
        Tikhonov strength ``ε`` added to the returned ``g00`` only. Must be
        non-negative. Default is ``0.0``. Keep ``0.0`` when the result also feeds
        residual formulas with ``g01`` or ``g11``, and pass ``regularization`` to
        :func:`assemble_edmd_matrix` or :func:`assemble_projected_k_star_k` instead.

    Returns
    -------
    GalerkinGramMatrices
        Gram matrices ``g00``, ``g01``, ``g11`` and the number of pairs.

    Raises
    ------
    ValueError
        If shapes mismatch, ``num_pairs < 1``, or ``regularization < 0``.
    """
    _validate_pair_shapes(psi0, psi1)
    _validate_regularization(regularization)
    g00 = psi0.mH @ psi0
    g01 = psi0.mH @ psi1
    g11 = psi1.mH @ psi1
    if regularization > 0.0:
        eye = torch.eye(g00.shape[0], dtype=g00.dtype, device=g00.device)
        g00 = g00 + regularization * eye
    return GalerkinGramMatrices(
        g00=g00,
        g01=g01,
        g11=g11,
        num_pairs=int(psi0.shape[0]),
    )


def assemble_edmd_matrix(
    grams: GalerkinGramMatrices,
    *,
    regularization: float = 0.0,
) -> Tensor:
    """Return the EDMD matrix ``A = (G00 + εI)⁺ G01``, for which ``Ψ₁ ≈ Ψ₀ A``.

    ``A`` acts on row samples from the right. The column-acting ``K`` returned by
    ``fit_row_operator`` in the baselines is its transpose when the fit is exact.

    Parameters
    ----------
    grams : GalerkinGramMatrices
        Gram matrices from :func:`assemble_galerkin_grams`.
    regularization : float, optional
        Tikhonov strength added to ``g00``, on top of any already contained in
        ``grams.g00``. Default is ``0.0``.

    Returns
    -------
    Tensor
        Square EDMD matrix ``A`` with shape ``(m, m)``.

    Raises
    ------
    ValueError
        If ``regularization < 0``.
    """
    g00_reg = _regularized_g00(grams.g00, regularization)
    return _apply_g00_inverse(g00_reg, grams.g01)


def assemble_projected_k_star_k(
    grams: GalerkinGramMatrices,
    *,
    regularization: float = 0.0,
) -> Tensor:
    """Return the Gram matrix ``G01ᴴ (G00 + εI)⁺ G01`` of the EDMD surrogate.

    The surrogate is ``P𝒦``, where ``P`` is the least-squares projection onto the
    dictionary. The result equals ``Aᴴ (G00 + εI) A`` with ``A =
    assemble_edmd_matrix(...)`` at the same ``regularization``. It equals ``grams.g11``,
    the Gram matrix of ``𝒦*𝒦``, only when the dictionary is invariant.

    Parameters
    ----------
    grams : GalerkinGramMatrices
        Gram matrices from :func:`assemble_galerkin_grams`.
    regularization : float, optional
        Tikhonov strength added to ``g00``. Default is ``0.0``.

    Returns
    -------
    Tensor
        Hermitian ``(m, m)`` matrix, bounded above by ``grams.g11``.

    Raises
    ------
    ValueError
        If ``regularization < 0``.
    """
    g00_reg = _regularized_g00(grams.g00, regularization)
    # Solve G00 X = G01  ⇒  X = G00⁺ G01; then G01ᴴ X.
    g00_inv_g01 = _apply_g00_inverse(g00_reg, grams.g01)
    return grams.g01.mH @ g00_inv_g01


def _validate_pair_shapes(psi0: Tensor, psi1: Tensor) -> None:
    """Raise ``ValueError`` unless ``psi0`` and ``psi1`` are matching sample matrices.

    Parameters
    ----------
    psi0 : Tensor
        Observables before the step. Expected shape ``(num_pairs, m)``.
    psi1 : Tensor
        Observables after the step, with the same shape.

    Raises
    ------
    ValueError
        If ``psi0`` or ``psi1`` is not two-dimensional, their shapes differ, or they are
        empty.
    """
    if psi0.ndim != 2 or psi1.ndim != 2:
        msg = (
            "psi0 and psi1 must be 2-D with shape (num_pairs, m); "
            f"got ndim {psi0.ndim} and {psi1.ndim}"
        )
        raise ValueError(msg)
    if psi0.shape != psi1.shape:
        msg = (
            "psi0 and psi1 must share shape (num_pairs, m); "
            f"got {tuple(psi0.shape)} and {tuple(psi1.shape)}"
        )
        raise ValueError(msg)
    if psi0.shape[0] < 1:
        msg = (
            "psi0/psi1 must contain at least one transition pair; "
            f"got num_pairs={psi0.shape[0]}"
        )
        raise ValueError(msg)
    if psi0.shape[1] < 1:
        msg = f"dictionary dimension m must be ≥ 1; got m={psi0.shape[1]}"
        raise ValueError(msg)


def _validate_regularization(regularization: float) -> None:
    """Raise ``ValueError`` when ``regularization`` is negative.

    Parameters
    ----------
    regularization : float
        Tikhonov strength to check.

    Raises
    ------
    ValueError
        If ``regularization`` is negative.
    """
    if regularization < 0.0:
        msg = f"regularization must be ≥ 0, got {regularization}"
        raise ValueError(msg)


def _regularized_g00(g00: Tensor, regularization: float) -> Tensor:
    """Return ``g00 + regularization * I``.

    Parameters
    ----------
    g00 : Tensor
        Gram matrix with shape ``(m, m)``.
    regularization : float
        Non-negative Tikhonov strength. Zero returns ``g00`` itself.

    Returns
    -------
    Tensor
        Regularized Gram matrix with shape ``(m, m)``.
    """
    _validate_regularization(regularization)
    if regularization <= 0.0:
        return g00
    eye = torch.eye(g00.shape[0], dtype=g00.dtype, device=g00.device)
    return g00 + regularization * eye


def _apply_g00_inverse(g00: Tensor, rhs: Tensor) -> Tensor:
    """Compute ``G00⁺ rhs`` with a relative eigenvalue cutoff.

    Parameters
    ----------
    g00 : Tensor
        Hermitian positive-semidefinite Gram with shape ``(m, m)``.
    rhs : Tensor
        Right-hand side with shape ``(m, k)``.

    Returns
    -------
    Tensor
        ``G00⁺ rhs`` with shape ``(m, k)``.
    """
    rtol = g00.shape[0] * torch.finfo(g00.dtype).eps
    return torch.linalg.pinv(g00, rtol=rtol, hermitian=True) @ rhs
