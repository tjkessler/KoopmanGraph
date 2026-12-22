"""Stability bounds for the assembled matrix of a whole network.

The matrix ``K_eff`` of a network can be unstable even when its self and neighbor
matrices are stable, so test ``K_eff`` itself.
:func:`~koopman_graph.analysis.schur_radius_bound` returns the spectral radius,
:func:`~koopman_graph.analysis.gershgorin_radius_bound` a cheap upper bound, and
:func:`~koopman_graph.analysis.lyapunov_joint_bound` a Lyapunov matrix for small
networks. :func:`common_norm_bound` covers operators that switch between matrices or
average them.

References
----------
Gershgorin, S. (1931). Über die Abgrenzung der Eigenwerte einer Matrix.
*Izv. Akad. Nauk. USSR Otd. Fiz.-Mat. Nauk*, 6, 749–754.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor

from koopman_graph import _linalg

__all__ = [
    "JOINT_BOUND_KINDS",
    "MAX_JOINT_LYAPUNOV_SIZE",
    "MAX_JOINT_SCHUR_SIZE",
    "JointBoundKind",
    "JointStabilityCertificate",
    "build_joint_stability_certificate",
    "common_norm_bound",
    "gershgorin_radius_bound",
    "joint_certificate_from_assembled",
    "lyapunov_joint_bound",
    "require_joint_assembled_size",
    "schur_radius_bound",
]

JointBoundKind = Literal["gershgorin", "schur", "lyapunov"]
JOINT_BOUND_KINDS: frozenset[str] = frozenset({"gershgorin", "schur", "lyapunov"})

# Same limit as EigenvalueRegularizationLoss; the cost is that of an eigendecomposition.
MAX_JOINT_SCHUR_SIZE = 4096
# Solving the Lyapunov equation directly costs O((N·d)^6).
MAX_JOINT_LYAPUNOV_SIZE = 64


@dataclass(frozen=True)
class JointStabilityCertificate:
    """Stability margin of the assembled matrix ``K_eff`` of a network.

    Returned by ``stability_certificate(edge_index, num_nodes)`` of the graph operators.

    Attributes
    ----------
    bound : Tensor
        Upper bound on the spectral radius. For ``"schur"`` and ``"lyapunov"`` it is the
        spectral radius itself. For ``"gershgorin"`` it can be much larger.
    margin : Tensor
        ``1 - bound``. A positive margin proves that every mode decays. A negative
        margin of ``"gershgorin"`` proves nothing; use ``"schur"`` to decide.
    kind : {"gershgorin", "schur", "lyapunov"}
        How the bound was computed.
    lyapunov_matrix : Tensor or None
        Positive-definite ``P`` with ``P - K_eff^T P K_eff = I``, for ``"lyapunov"`` and
        a spectral radius below one. Otherwise ``None``.
    """

    bound: Tensor
    margin: Tensor
    kind: JointBoundKind = "gershgorin"
    lyapunov_matrix: Tensor | None = None


def build_joint_stability_certificate(
    bound: Tensor,
    *,
    kind: JointBoundKind = "gershgorin",
    lyapunov_matrix: Tensor | None = None,
) -> JointStabilityCertificate:
    """Wrap a bound in a :class:`~koopman_graph.analysis.JointStabilityCertificate`.

    Parameters
    ----------
    bound : Tensor
        Scalar upper bound on the spectral radius, or the spectral radius.
    kind : {"gershgorin", "schur", "lyapunov"}, optional
        How the bound was computed. Default is ``"gershgorin"``.
    lyapunov_matrix : Tensor or None, optional
        Lyapunov matrix, for ``kind="lyapunov"``.

    Returns
    -------
    JointStabilityCertificate
        Certificate with ``margin = 1 - bound``.

    Raises
    ------
    ValueError
        If ``kind`` is unknown.
    """
    if kind not in JOINT_BOUND_KINDS:
        msg = f"kind must be one of {sorted(JOINT_BOUND_KINDS)}, got {kind!r}"
        raise ValueError(msg)
    bound_scalar = bound.reshape(())
    return JointStabilityCertificate(
        bound=bound_scalar,
        margin=1.0 - bound_scalar,
        kind=kind,
        lyapunov_matrix=lyapunov_matrix,
    )


def require_joint_assembled_size(size: int, *, kind: JointBoundKind) -> None:
    """Raise an error if a matrix is too large for a kind of bound.

    Parameters
    ----------
    size : int
        Number of rows of the assembled matrix.
    kind : {"gershgorin", "schur", "lyapunov"}
        Kind of bound. The limit is 4096 rows for ``"schur"`` and 64 for ``"lyapunov"``.
        ``"gershgorin"`` has none.

    Raises
    ------
    ValueError
        If ``size`` is not positive or is above the limit, or ``kind`` is unknown.
    """
    if size < 1:
        msg = f"assembled joint certificate size must be positive, got {size}"
        raise ValueError(msg)
    if kind == "gershgorin":
        return
    if kind == "schur":
        ceiling = MAX_JOINT_SCHUR_SIZE
    elif kind == "lyapunov":
        ceiling = MAX_JOINT_LYAPUNOV_SIZE
    else:
        msg = f"kind must be one of {sorted(JOINT_BOUND_KINDS)}, got {kind!r}"
        raise ValueError(msg)
    if size > ceiling:
        msg = (
            f"assembled joint certificate kind={kind!r} requires "
            f"N·d ≤ {ceiling}, got size={size}"
        )
        raise ValueError(msg)


def _require_square_matrix(matrix: Tensor, *, caller: str) -> int:
    """Check that a matrix is square and return its size.

    Parameters
    ----------
    matrix : Tensor
        Matrix to check.
    caller : str
        Function name for the error message.

    Returns
    -------
    int
        Number of rows.

    Raises
    ------
    ValueError
        If ``matrix`` is not square or is empty.
    """
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        msg = f"{caller} expects a square 2-D matrix, got shape {tuple(matrix.shape)}"
        raise ValueError(msg)
    size = int(matrix.shape[0])
    if size < 1:
        msg = f"{caller} requires n ≥ 1"
        raise ValueError(msg)
    return size


def gershgorin_radius_bound(matrix: Tensor) -> Tensor:
    """Return the largest absolute row sum, an upper bound on the spectral radius.

    By Gershgorin's circle theorem, ``ρ(A) ≤ max_i Σ_j |a_ij|``. It needs no
    eigenvalues, but it can be far above ``ρ(A)``, so a value above one does not mean
    that ``A`` is unstable.

    Parameters
    ----------
    matrix : Tensor
        Square matrix, real or complex.

    Returns
    -------
    Tensor
        Real scalar.

    Raises
    ------
    ValueError
        If ``matrix`` is not square or is empty.
    """
    _require_square_matrix(matrix, caller="gershgorin_radius_bound")
    abs_matrix = matrix.abs()
    # Row sums of |A|, with the diagonal counted once.
    row_off = abs_matrix.sum(dim=-1) - abs_matrix.diagonal()
    radii = abs_matrix.diagonal() + row_off
    return radii.max().real


def common_norm_bound(matrices: Sequence[Tensor]) -> Tensor:
    """Return a growth bound for any sequence or average of several matrices.

    The bound is the largest norm among the matrices, using whichever of the 1-, 2-, and
    ∞-norm gives the smallest value. It holds for every switching sequence,
    ``ρ(K_{i_k} ⋯ K_{i_1})^{1/k} ≤ max_i ‖K_i‖``, and for every weighted average.
    Spectral radii do not: two matrices with ``ρ = 0.9`` can have a product or an
    average with ``ρ > 1``.

    Parameters
    ----------
    matrices : sequence of Tensor
        Square matrices of the same shape ``(d, d)``.

    Returns
    -------
    Tensor
        Scalar bound.

    Raises
    ------
    ValueError
        If ``matrices`` is empty.

    Notes
    -----
    A value below one proves stability under any switching. A value above one proves
    nothing: another norm might still show stability.
    """
    if len(matrices) == 0:
        msg = "common_norm_bound requires at least one matrix"
        raise ValueError(msg)
    stacked = _linalg.on_solver_device(torch.stack(list(matrices), dim=0))
    candidates = [
        torch.linalg.matrix_norm(stacked, ord=order).max()
        for order in (1, 2, float("inf"))
    ]
    return torch.stack(candidates).min().to(matrices[0].device)


def schur_radius_bound(matrix: Tensor) -> Tensor:
    """Return the spectral radius of an assembled matrix.

    The value is exact, not only a bound. It costs an eigendecomposition.

    Parameters
    ----------
    matrix : Tensor
        Square matrix, real or complex, with at most 4096 rows.

    Returns
    -------
    Tensor
        Scalar ``max |λ_i|``.

    Raises
    ------
    ValueError
        If ``matrix`` is not square, is empty, or has more than 4096 rows.

    Examples
    --------
    >>> import torch
    >>> from koopman_graph.analysis import schur_radius_bound
    >>> round(float(schur_radius_bound(torch.tensor([[0.5, 1.0], [0.0, 0.9]]))), 3)
    0.9
    """
    size = _require_square_matrix(matrix, caller="schur_radius_bound")
    require_joint_assembled_size(size, kind="schur")
    return _linalg.eigvals(matrix).abs().max().real


def joint_certificate_from_assembled(
    matrix: Tensor,
    *,
    kind: JointBoundKind,
) -> JointStabilityCertificate:
    """Compute the stability certificate of an assembled matrix.

    Parameters
    ----------
    matrix : Tensor
        Matrix ``K_eff`` of the whole network.
    kind : {"gershgorin", "schur", "lyapunov"}
        ``"gershgorin"`` is the largest absolute row sum. ``"schur"`` is the spectral
        radius, for at most 4096 rows. ``"lyapunov"`` adds a Lyapunov matrix, for at
        most 64 rows.

    Returns
    -------
    JointStabilityCertificate
        Certificate for ``matrix``.

    Raises
    ------
    ValueError
        If ``kind`` is unknown, or the matrix is not square, is empty, or is too large.
    """
    if kind == "gershgorin":
        return build_joint_stability_certificate(
            gershgorin_radius_bound(matrix),
            kind="gershgorin",
        )
    if kind == "schur":
        return build_joint_stability_certificate(
            schur_radius_bound(matrix),
            kind="schur",
        )
    if kind == "lyapunov":
        rho, lyap = lyapunov_joint_bound(matrix)
        return build_joint_stability_certificate(
            rho,
            kind="lyapunov",
            lyapunov_matrix=lyap,
        )
    msg = f"kind must be one of {sorted(JOINT_BOUND_KINDS)}, got {kind!r}"
    raise ValueError(msg)


def lyapunov_joint_bound(matrix: Tensor) -> tuple[Tensor, Tensor | None]:
    """Return the spectral radius and a Lyapunov matrix of an assembled matrix.

    When the spectral radius is below one, solves ``P - K^T P K = I``. Then ``x^T P x``
    decreases at every step, which also shows how large transients can get.

    Parameters
    ----------
    matrix : Tensor
        Real square matrix with at most 64 rows.

    Returns
    -------
    tuple of (Tensor, Tensor or None)
        Spectral radius, and ``P`` or ``None`` when the spectral radius is one or more.

    Raises
    ------
    ValueError
        If ``matrix`` is not square, is empty, is complex, or has more than 64 rows.
    """
    size = _require_square_matrix(matrix, caller="lyapunov_joint_bound")
    require_joint_assembled_size(size, kind="lyapunov")
    # Promote half precision; complex matrices are refused below.
    k = matrix.to(dtype=torch.promote_types(matrix.dtype, torch.float32))
    if k.is_complex():
        msg = "lyapunov_joint_bound requires a real assembled matrix"
        raise ValueError(msg)
    rho = _linalg.eigvals(k).abs().max().real
    if float(rho.detach()) >= 1.0 - 1e-8:
        return rho, None
    eye = torch.eye(size, dtype=k.dtype, device=k.device)
    # (I - kron(K.T, K.T)) vec(P) = vec(I)
    kron = torch.kron(k.transpose(-2, -1), k.transpose(-2, -1))
    system = torch.eye(size * size, dtype=k.dtype, device=k.device) - kron
    vec_p = torch.linalg.solve(system, eye.reshape(-1))
    lyap = vec_p.reshape(size, size)
    # Symmetrize numerical noise from the linear solve.
    lyap = 0.5 * (lyap + lyap.transpose(-2, -1))
    return rho, lyap
