"""Lyapunov matrix for a small discrete-time operator.

A matrix :math:`P\\succ 0` with :math:`K^{\\top}PK-P\\prec 0` proves that
:math:`z_{t+1}=Kz_t` is stable. When :math:`\\rho(K)<1`, the Stein equation
:math:`K^{\\top}PK-P=-I` has a unique positive-definite solution, so one dense SciPy
solve finds it.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from koopman_graph.operators.joint_stability import MAX_JOINT_LYAPUNOV_SIZE


@dataclass(frozen=True)
class LyapunovLMIResult:
    """Lyapunov matrix for the latent map ``z_next = K z``.

    Attributes
    ----------
    lyapunov_matrix : Tensor
        Symmetric ``P`` with ``K.T @ P @ K - P = -I`` when ``feasible``, so ``V(z) = z.T
        @ P @ z`` decreases along trajectories. Ignore it when ``feasible`` is
        ``False``.
    feasible : bool
        Whether ``P`` is positive definite and satisfies the decrease
        inequality numerically.
    """

    lyapunov_matrix: Tensor
    feasible: bool


def discrete_lyapunov_lmi(matrix: Tensor) -> LyapunovLMIResult:
    """Find a Lyapunov matrix ``P`` with ``K.T @ P @ K - P = -I``.

    ``K`` acts on column vectors, ``z_next = K z``. For row vectors, as elsewhere in the
    package, that is ``z_next = z @ K.T``.

    Parameters
    ----------
    matrix : Tensor
        Square discrete operator ``K``.

    Returns
    -------
    LyapunovLMIResult
        Lyapunov matrix and feasibility flag. ``feasible`` is ``False`` with an identity
        matrix when ``K`` is larger than ``MAX_JOINT_LYAPUNOV_SIZE`` (64), SciPy is
        missing, or the solve fails. It is ``False`` with the computed ``P`` when
        :math:`\\rho(K)\\ge 1`. For larger operators use
        :func:`~koopman_graph.analysis.schur_radius_bound`.
    """
    dim = int(matrix.shape[0])
    if dim > MAX_JOINT_LYAPUNOV_SIZE:
        return LyapunovLMIResult(
            lyapunov_matrix=torch.eye(dim, dtype=matrix.dtype),
            feasible=False,
        )
    try:
        import numpy as np
        import scipy.linalg as sla
    except ImportError:
        identity = torch.eye(dim, dtype=matrix.dtype, device=matrix.device)
        return LyapunovLMIResult(lyapunov_matrix=identity, feasible=False)
    k_np = matrix.detach().cpu().to(torch.float64).numpy()
    q = np.eye(dim)
    try:
        # SciPy solves A X A^H - X + Q = 0, so A = K^T gives K^T P K - P = -Q.
        p = sla.solve_discrete_lyapunov(k_np.T, q)
    except (ValueError, np.linalg.LinAlgError):
        identity = torch.eye(dim, dtype=matrix.dtype)
        return LyapunovLMIResult(lyapunov_matrix=identity, feasible=False)
    p = 0.5 * (p + p.T)
    decrease = k_np.T @ p @ k_np - p
    feasible = bool(
        np.isfinite(p).all()
        and np.linalg.eigvalsh(p).min() > 0.0
        and np.linalg.eigvalsh(decrease).max() < 0.0
    )
    return LyapunovLMIResult(
        lyapunov_matrix=torch.from_numpy(p).to(dtype=matrix.dtype),
        feasible=feasible,
    )
