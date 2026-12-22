"""Polynomial graph filters for coupling beyond direct neighbors.

With ``filter_degree=P``, :class:`~koopman_graph.GraphKoopmanOperator` acts on the
stacked node states as

.. math::

    K_{\\mathrm{eff}}
    = \\sum_{k=0}^{P} \\widehat{A}^{k} \\otimes K_{k},
    \\qquad
    K_{0} \\equiv K_{\\mathrm{self}},
    \\quad
    K_{1} \\equiv K_{\\mathrm{nbr}}.

The functions here assemble this matrix and apply it without assembling.

References
----------
Guo, Y., Schaller, M., Worthmann, K. & Streif, S. (2025). Modularized
data-driven approximation of the Koopman operator and generator.
*Physica D: Nonlinear Phenomena*, 476, 134651.
https://doi.org/10.1016/j.physd.2025.134651
(``Guo2025ModularEDMD``)

Guo et al. treat a related problem: a separate dictionary for each subsystem of a
network.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import torch
from torch import Tensor

__all__ = [
    "apply_monomial_powers",
    "dense_polynomial_kronecker",
    "validate_filter_degree",
]


def validate_filter_degree(filter_degree: object) -> int:
    """Check a filter degree and return it.

    Parameters
    ----------
    filter_degree : object
        Largest number of hops ``P``, an integer that is at least ``0``.

    Returns
    -------
    int
        The same number.

    Raises
    ------
    ValueError
        If ``filter_degree`` is not an integer or is negative.
    """
    if isinstance(filter_degree, bool) or not isinstance(filter_degree, int):
        msg = (
            "filter_degree must be a non-negative int, "
            f"got {filter_degree!r} ({type(filter_degree).__name__})"
        )
        raise ValueError(msg)
    if filter_degree < 0:
        msg = f"filter_degree must be >= 0, got {filter_degree}"
        raise ValueError(msg)
    return filter_degree


def dense_polynomial_kronecker(
    adjacency: Tensor,
    hop_matrices: Sequence[Tensor],
    *,
    start_power: int = 0,
) -> Tensor:
    """Assemble ``sum_k A^(start_power + k) ⊗ K_k`` as a dense matrix.

    Parameters
    ----------
    adjacency : Tensor
        Normalized adjacency with shape ``(N, N)``.
    hop_matrices : sequence of Tensor
        Matrices ``K_k``, each with shape ``(d, d)``. At least one.
    start_power : int, optional
        Power of ``adjacency`` that goes with ``hop_matrices[0]``. Default is ``0``, the
        identity.

    Returns
    -------
    Tensor
        Matrix with shape ``(N·d, N·d)``.

    Raises
    ------
    ValueError
        If ``adjacency`` is not square, ``start_power < 0``, or ``hop_matrices`` is
        empty or has a matrix of the wrong shape.
    """
    if adjacency.ndim != 2 or adjacency.shape[0] != adjacency.shape[1]:
        msg = (
            f"adjacency must be a square 2-D tensor, got shape {tuple(adjacency.shape)}"
        )
        raise ValueError(msg)
    if start_power < 0:
        msg = f"start_power must be >= 0, got {start_power}"
        raise ValueError(msg)
    if not hop_matrices:
        msg = "hop_matrices must be non-empty"
        raise ValueError(msg)

    latent_dim = hop_matrices[0].shape[0]
    expected = (latent_dim, latent_dim)
    for index, matrix in enumerate(hop_matrices):
        if matrix.shape != expected:
            msg = (
                f"hop_matrices[{index}] must have shape {expected}, "
                f"got {tuple(matrix.shape)}"
            )
            raise ValueError(msg)

    power = torch.linalg.matrix_power(adjacency, start_power)
    total = torch.kron(power, hop_matrices[0])
    for matrix in hop_matrices[1:]:
        power = power @ adjacency
        total = total + torch.kron(power, matrix)
    return total


def apply_monomial_powers(
    states: Tensor,
    hop_matrices: Sequence[Tensor],
    matvec: Callable[[Tensor], Tensor],
    *,
    min_power: int = 1,
) -> Tensor:
    """Return ``sum_k (A^k Z) K_k^T`` by repeated multiplication with ``A``.

    The self term ``k = 0`` is not included.

    Parameters
    ----------
    states : Tensor
        Node states ``Z`` with shape ``(N, d)``.
    hop_matrices : sequence of Tensor
        Matrices ``K_k`` for ``k = min_power, min_power + 1, …``, each with shape
        ``(d, d)``. An empty sequence gives zeros.
    matvec : callable
        Function that returns ``A Z``.
    min_power : int, optional
        Power of ``A`` that goes with ``hop_matrices[0]``. Default is ``1``, the
        smallest allowed.

    Returns
    -------
    Tensor
        Coupling term with the shape of ``states``.

    Raises
    ------
    ValueError
        If ``min_power < 1`` or a matrix has the wrong shape.
    """
    if min_power < 1:
        msg = f"min_power must be >= 1 (self term is not a matvec), got {min_power}"
        raise ValueError(msg)
    if not hop_matrices:
        return torch.zeros_like(states)

    latent_dim = states.shape[-1]
    expected = (latent_dim, latent_dim)
    for index, matrix in enumerate(hop_matrices):
        if matrix.shape != expected:
            msg = (
                f"hop_matrices[{index}] must have shape {expected}, "
                f"got {tuple(matrix.shape)}"
            )
            raise ValueError(msg)

    term = torch.zeros_like(states)
    powered = states
    n_factors = len(hop_matrices)
    max_power = min_power + n_factors - 1
    for power in range(1, max_power + 1):
        powered = matvec(powered)
        index = power - min_power
        if 0 <= index < n_factors:
            term = term + powered @ hop_matrices[index].T
    return term
