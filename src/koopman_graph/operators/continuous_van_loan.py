"""Conversion between a continuous generator and its discrete step.

:func:`van_loan_factors` turns ``(L, B)`` into the matrices of one step.
:func:`van_loan_generator_from_discrete` goes back, using :func:`matrix_log`.
"""

from __future__ import annotations

import math
from typing import Literal

import torch
from torch import Tensor

from koopman_graph import _linalg
from koopman_graph.spectrum_types import (
    DefectiveSpectrumError,
    _column_normalized_condition,
)

# Absolute error to expect from a round trip between discrete and continuous form in
# single precision.
VAN_LOAN_WRITEBACK_ATOL = 1e-5

DefectiveLogMode = Literal["error", "schur"]

_DEFECTIVE_LOG_MESSAGE = (
    "Eigenvector matrix is singular (defective or numerically "
    "non-diagonalizable). matrix_log does not invert V; pass "
    "defective='schur' for a SciPy Schur-Pade logarithm (CPU), "
    "or use a Schur invariant subspace. This is not a claim that "
    "defectivity marks every critical regime."
)


def _resolve_log_rcond(matrix: Tensor, rcond: float | None) -> float:
    """Return the reciprocal condition number below which eigenvectors are dependent.

    Parameters
    ----------
    matrix : Tensor
        Square matrix whose logarithm is requested.
    rcond : float or None
        Value to use, or ``None`` for ``d`` times the floating-point epsilon.

    Returns
    -------
    float
        Positive number.

    Raises
    ------
    ValueError
        If ``rcond`` is not a finite positive number.
    """
    if rcond is None:
        real_dtype = matrix.real.dtype if matrix.is_complex() else matrix.dtype
        return float(matrix.shape[0]) * float(torch.finfo(real_dtype).eps)
    value = float(rcond)
    if not math.isfinite(value) or value <= 0.0:
        msg = f"rcond must be a finite value > 0 when set, got {rcond}"
        raise ValueError(msg)
    return value


def _matrix_log_schur(matrix: Tensor) -> Tensor:
    """Return the principal logarithm computed by SciPy's ``logm`` on the CPU.

    Parameters
    ----------
    matrix : Tensor
        Square matrix with shape ``(d, d)``.

    Returns
    -------
    Tensor
        Logarithm on the device of ``matrix``, real for a real ``matrix``.

    Raises
    ------
    ImportError
        If SciPy is not installed.
    """
    try:
        from scipy.linalg import logm
    except ImportError as exc:
        msg = (
            "matrix_log(..., defective='schur') requires SciPy. "
            "Install with: pip install scipy  or  pip install "
            "'koopman-graph[dev]' or 'koopman-graph[mpc]'"
        )
        raise ImportError(msg) from exc

    array = matrix.detach().cpu().numpy()
    logged = torch.as_tensor(logm(array), device=matrix.device)
    if matrix.is_complex():
        return logged.to(dtype=matrix.dtype)
    return logged.real.to(dtype=matrix.dtype)


def matrix_log(
    matrix: Tensor,
    *,
    defective: DefectiveLogMode = "error",
    rcond: float | None = None,
) -> Tensor:
    """Return the principal logarithm of a square matrix.

    Computed from the eigendecomposition ``M = V diag(λ) V^{-1}`` as

    .. math::

        \\log M = V \\operatorname{diag}(\\log \\lambda_i) V^{-1}.

    A matrix without a full set of eigenvectors has no such form. The default raises
    :class:`~koopman_graph.analysis.DefectiveSpectrumError` in that case;
    ``defective="schur"`` uses SciPy's ``logm``, which handles it.

    Eigenvalues on the negative real axis have no real logarithm. For a real matrix the
    imaginary part is dropped, so the result is then wrong. Sample often enough that no
    mode turns by half a period or more per step.

    Parameters
    ----------
    matrix : Tensor
        Square matrix with shape ``(d, d)``.
    defective : {"error", "schur"}, optional
        What to do when the eigenvectors are nearly dependent. ``"error"`` (default)
        raises. ``"schur"`` uses SciPy on the CPU, without gradients.
    rcond : float or None, optional
        Eigenvectors count as dependent when their condition number exceeds
        ``1 / rcond``. Default is ``d`` times the floating-point epsilon. Ignored with
        ``defective="schur"``.

    Returns
    -------
    Tensor
        Matrix logarithm with shape ``(d, d)``, real for a real ``matrix``.

    Raises
    ------
    ValueError
        If ``defective`` is unknown, or ``rcond`` is not a finite positive number.
    DefectiveSpectrumError
        If ``defective="error"`` and the eigenvectors are nearly dependent.
    ImportError
        If ``defective="schur"`` and SciPy is not installed.

    References
    ----------
    Al-Mohy, A. H. and Higham, N. J. (2012). Improved inverse scaling
    and squaring algorithms for the matrix logarithm. *SIAM Journal on
    Scientific Computing*, 34(4), C153–C169.
    https://doi.org/10.1137/110852553
    (``AlMohyHigham2012``), the method behind SciPy's ``logm``.
    """
    if defective == "schur":
        return _matrix_log_schur(matrix)
    if defective != "error":
        msg = f"defective must be 'error' or 'schur', got {defective!r}"
        raise ValueError(msg)

    eigenvalues, eigenvectors = _linalg.eig(matrix)
    rcond_value = _resolve_log_rcond(matrix, rcond)
    kappa = _column_normalized_condition(eigenvectors)
    if (not math.isfinite(kappa)) or kappa > (1.0 / rcond_value):
        raise DefectiveSpectrumError(_DEFECTIVE_LOG_MESSAGE)
    try:
        inverse = torch.linalg.inv(eigenvectors)
    except torch.linalg.LinAlgError as exc:
        raise DefectiveSpectrumError(_DEFECTIVE_LOG_MESSAGE) from exc
    log_eigenvalues = torch.log(eigenvalues)
    result = eigenvectors @ torch.diag(log_eigenvalues) @ inverse
    if matrix.is_complex():
        return result
    return result.real


def van_loan_factors(
    generator: Tensor,
    control_matrix: Tensor,
    delta_t: float | Tensor,
) -> tuple[Tensor, Tensor]:
    """Return the matrices of one step of length ``Δt`` with constant control.

    The step is ``z(t + Δt) = z @ Phi11.T + u @ Phi12.T``. Both matrices come from one
    exponential (Van Loan's method)::

        block = [[L, B.T], [0, 0]]
        expm(block Δt) = [[Phi11, Phi12], [0, I]]

    Parameters
    ----------
    generator : Tensor
        Generator ``L`` with shape ``(latent_dim, latent_dim)``.
    control_matrix : Tensor
        Control matrix ``B`` with shape ``(control_dim, latent_dim)``.
    delta_t : float or Tensor
        Length of the interval.

    Returns
    -------
    tuple[Tensor, Tensor]
        ``(Phi11, Phi12)`` with shapes ``(latent_dim, latent_dim)`` and
        ``(latent_dim, control_dim)``.
    """
    latent_dim = generator.shape[0]
    control_dim = control_matrix.shape[0]
    delta = torch.as_tensor(delta_t, dtype=generator.dtype, device=generator.device)
    block = torch.zeros(
        (latent_dim + control_dim, latent_dim + control_dim),
        dtype=generator.dtype,
        device=generator.device,
    )
    block[:latent_dim, :latent_dim] = generator
    block[:latent_dim, latent_dim:] = control_matrix.T
    exponential = _linalg.matrix_exp(block * delta)
    phi11 = exponential[:latent_dim, :latent_dim]
    phi12 = exponential[:latent_dim, latent_dim:]
    return phi11, phi12


def van_loan_generator_from_discrete(
    discrete_k: Tensor,
    discrete_b: Tensor,
    delta_t: float | Tensor,
) -> tuple[Tensor, Tensor]:
    """Return the generator ``L`` and control matrix ``B`` of a discrete step.

    Inverse of :func:`van_loan_factors`. It solves::

        [[K, B_disc.T], [0, I]] = expm([[L, B.T], [0, 0]] Δt)

    for a step ``z @ K.T + u @ B_disc``.

    Parameters
    ----------
    discrete_k : Tensor
        Matrix ``K`` with shape ``(latent_dim, latent_dim)``.
    discrete_b : Tensor
        Matrix ``B_disc`` with shape ``(control_dim, latent_dim)``.
    delta_t : float or Tensor
        Length of the interval.

    Returns
    -------
    tuple[Tensor, Tensor]
        ``(L, B)`` with shapes ``(latent_dim, latent_dim)`` and
        ``(control_dim, latent_dim)``.

    Raises
    ------
    ValueError
        If ``delta_t`` is not positive.
    DefectiveSpectrumError
        If the block matrix has no full set of eigenvectors, for example when ``K`` has
        an eigenvalue of exactly one and the control acts on that mode.

    Notes
    -----
    A round trip is accurate to about ``1e-5`` in single precision for moderate ``Δt``.
    The result is wrong when a mode turns by half a period or more within ``Δt``; see
    :func:`matrix_log`.
    """
    latent_dim = discrete_k.shape[0]
    control_dim = discrete_b.shape[0]
    delta = float(torch.as_tensor(delta_t).item())
    if delta <= 0.0:
        msg = f"delta_t must be positive, got {delta}"
        raise ValueError(msg)

    identity = torch.eye(
        control_dim,
        dtype=discrete_k.dtype,
        device=discrete_k.device,
    )
    block = torch.zeros(
        (latent_dim + control_dim, latent_dim + control_dim),
        dtype=discrete_k.dtype,
        device=discrete_k.device,
    )
    block[:latent_dim, :latent_dim] = discrete_k
    block[:latent_dim, latent_dim:] = discrete_b.T
    block[latent_dim:, latent_dim:] = identity
    generator_block = matrix_log(block) / delta
    generator = generator_block[:latent_dim, :latent_dim]
    control_matrix = generator_block[:latent_dim, latent_dim:].T
    return generator, control_matrix
