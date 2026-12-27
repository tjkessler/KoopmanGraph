"""Least-squares solvers and the base class of the classical baselines.

The solvers work on matrices with one snapshot per row and return operators in the
convention ``x_next = x @ K.T``.
"""

from __future__ import annotations

import math
import warnings
from abc import ABC, abstractmethod
from typing import Literal

import torch
from torch import Tensor
from torch_geometric.data import Data

from koopman_graph import _linalg
from koopman_graph.data import GraphSnapshotSequence
from koopman_graph.data.validation import (
    check_finite_features,
    require_no_hyperedges,
    warn_about_ignored_masks,
    warn_about_uneven_time_steps,
)
from koopman_graph.graph_utils import snapshot_edge_weight

RankSpec = int | None | Literal["auto"]


def require_static_topology(sequence: GraphSnapshotSequence) -> None:
    """Reject dynamic-topology or hyperedge sequences for classical baselines.

    Classical DMD-family baselines flatten node states and copy only the
    initial graph topology onto predictions. Fitting on time-varying edges
    or hyperedge incidence would silently ignore that structure.

    Parameters
    ----------
    sequence : GraphSnapshotSequence
        Candidate training sequence.

    Raises
    ------
    ValueError
        If ``sequence.is_dynamic_topology`` is ``True`` or the sequence
        carries ``hyperedge_index``.
    """
    if sequence.is_dynamic_topology:
        msg = (
            "classical baselines require a fixed graph topology; "
            "got a sequence with is_dynamic_topology=True"
        )
        raise ValueError(msg)
    require_no_hyperedges(sequence)


def flatten_snapshots(sequence: GraphSnapshotSequence) -> Tensor:
    """Stack graph snapshot features into row-vector states.

    Parameters
    ----------
    sequence : GraphSnapshotSequence
        Graph snapshots to flatten.

    Returns
    -------
    Tensor
        Flattened state matrix with shape ``(num_timesteps, state_dim)``.

    Raises
    ------
    ValueError
        If ``sequence`` is empty.
    TypeError
        If node features are not floating-point tensors.
    """
    states = [snapshot.x.reshape(-1) for snapshot in sequence]
    if not states:
        msg = "sequence must contain at least one snapshot"
        raise ValueError(msg)
    if not states[0].is_floating_point():
        msg = f"snapshot features must be floating-point, got {states[0].dtype}"
        raise TypeError(msg)
    return torch.stack(states)


def gavish_donoho_omega(beta: float) -> float:
    """Cubic approximation to the unknown-``σ`` coefficient ``ω(β)``.

    Parameters
    ----------
    beta : float
        Aspect ratio ``β = min(m, n) / max(m, n)`` in ``(0, 1]``.

    Returns
    -------
    float
        Approximate ``ω(β)``. At ``β = 1`` this recovers ``≈ 2.858``.

    Raises
    ------
    ValueError
        If ``beta`` is outside ``(0, 1]``.

    Notes
    -----
    Gavish & Donoho (2014) give ``τ̂* = ω(β) · y_med`` for unknown noise
    level. Exact ``ω(β) = λ*(β) / √μ_β`` requires the Marchenko–Pastur
    median; the published cubic
    ``0.56 β³ − 0.95 β² + 1.82 β + 1.43`` is used here.

    References
    ----------
    Gavish, M. & Donoho, D. L. (2014). The optimal hard threshold for
    singular values is ``4/√3``. *IEEE Transactions on Information Theory*,
    60(8), 5040–5053. https://doi.org/10.1109/TIT.2014.2323359
    (``GavishDonoho2014``)
    """
    if not 0.0 < beta <= 1.0:
        msg = f"beta must lie in (0, 1], got {beta}"
        raise ValueError(msg)
    return ((0.56 * beta - 0.95) * beta + 1.82) * beta + 1.43


def optimal_hard_threshold_rank(
    singular_values: Tensor,
    *,
    num_rows: int,
    num_cols: int,
) -> int:
    """Select truncated-SVD rank by the Gavish–Donoho median threshold.

    Implements the unknown-``σ`` rule ``τ̂* = ω(β) · y_med`` where
    ``y_med`` is the median empirical singular value and
    ``β = min(m, n) / max(m, n)`` (transpose convention so ``β ∈ (0, 1]``).
    Singular values strictly above ``τ̂*``, and above the rounding level
    ``max(m, n) * eps * y_max``, are retained.

    For the square case ``β = 1``, ``ω(1) ≈ 2.858``. The known-``σ``
    companion threshold is ``τ* = λ*(β) √n σ`` with
    ``λ*(1) = 4/√3 ≈ 2.309``; this helper implements only the
    unknown-``σ`` median form.

    Assumptions (asymptotic optimality): additive white noise, matrix
    dimensions large relative to the signal rank, and a constant
    signal-to-noise ratio. Finite-sample recovery is not guaranteed.

    Parameters
    ----------
    singular_values : Tensor
        Non-increasing singular values from ``torch.linalg.svd`` (1-D).
    num_rows : int
        Number of rows ``m`` of the data matrix.
    num_cols : int
        Number of columns ``n`` of the data matrix.

    Returns
    -------
    int
        Selected rank in ``0 .. len(singular_values)``. ``0`` means every
        singular value fell at or below the threshold (e.g. all-zero data).

    Raises
    ------
    ValueError
        If shapes / dimensions are invalid or singular values are
        non-finite.

    References
    ----------
    Gavish, M. & Donoho, D. L. (2014). The optimal hard threshold for
    singular values is ``4/√3``. *IEEE Transactions on Information Theory*,
    60(8), 5040–5053. https://doi.org/10.1109/TIT.2014.2323359
    (``GavishDonoho2014``)
    """
    if singular_values.ndim != 1:
        msg = f"singular_values must be 1-D, got shape {tuple(singular_values.shape)}"
        raise ValueError(msg)
    if num_rows < 1 or num_cols < 1:
        msg = f"num_rows and num_cols must be >= 1, got {num_rows}, {num_cols}"
        raise ValueError(msg)
    if singular_values.numel() == 0:
        return 0
    if not torch.isfinite(singular_values).all():
        msg = "singular_values must be finite (no NaN/Inf)"
        raise ValueError(msg)

    beta = min(num_rows, num_cols) / max(num_rows, num_cols)
    omega = gavish_donoho_omega(beta)
    y_med = float(torch.median(singular_values).item())
    if y_med <= 0.0:
        return 0
    # On noise-free low-rank data the median is itself rounding error.
    rounding = (
        max(num_rows, num_cols)
        * torch.finfo(singular_values.dtype).eps
        * float(singular_values.max().item())
    )
    threshold = max(omega * y_med, rounding)
    return int((singular_values > threshold).sum().item())


def resolve_fit_rank(left: Tensor, rank: RankSpec) -> int | None:
    """Resolve ``rank`` to ``None`` (full LS) or a positive truncation.

    Parameters
    ----------
    left : Tensor
        Data matrix with shape ``(num_samples, feature_dim)`` whose SVD
        would be truncated.
    rank : int or None or {"auto"}
        Truncation request. ``None`` keeps full least squares. ``"auto"``
        applies :func:`optimal_hard_threshold_rank` to the singular values
        of ``left``.

    Returns
    -------
    int or None
        ``None`` for full least squares, otherwise a positive rank.

    Raises
    ------
    ValueError
        If ``rank`` is invalid or ``"auto"`` selects rank 0.
    """
    if rank is None:
        return None
    if rank == "auto":
        if left.ndim != 2:
            msg = f"left must be 2-D for rank='auto', got shape {tuple(left.shape)}"
            raise ValueError(msg)
        singular_values = _linalg.svdvals(left)
        selected = optimal_hard_threshold_rank(
            singular_values,
            num_rows=int(left.shape[0]),
            num_cols=int(left.shape[1]),
        )
        if selected < 1:
            msg = (
                "rank='auto' selected rank 0 (all singular values at or "
                "below the Gavish–Donoho threshold). Provide a denser / "
                "less noisy data matrix or set rank to a positive integer."
            )
            raise ValueError(msg)
        return selected
    if not isinstance(rank, int):
        msg = f"rank must be int, None, or 'auto', got {rank!r}"
        raise ValueError(msg)
    if rank < 1:
        msg = f"rank must be >= 1 when provided, got {rank}"
        raise ValueError(msg)
    max_rank = min(left.shape)
    if rank > max_rank:
        msg = f"rank must be <= {max_rank} for data matrix shape {tuple(left.shape)}"
        raise ValueError(msg)
    return rank


def fit_row_operator(left: Tensor, right: Tensor, rank: RankSpec) -> Tensor:
    """Fit ``right ~= left @ A`` and return ``K`` for ``x_next = x @ K.T``.

    Parameters
    ----------
    left : Tensor
        Source states or observables with shape ``(num_samples, state_dim)``.
    right : Tensor
        Target states or observables with shape ``(num_samples, state_dim)``.
    rank : int or None or {"auto"}
        Optional truncated-SVD rank. ``None`` uses full least squares.
        ``"auto"`` selects the rank by the Gavish–Donoho unknown-``σ``
        median hard threshold (see :func:`optimal_hard_threshold_rank`).

    Returns
    -------
    Tensor
        Row-convention Koopman matrix ``K`` with shape
        ``(state_dim, state_dim)``.

    Raises
    ------
    ValueError
        If ``rank`` is outside the valid range for the data matrix, or
        ``"auto"`` yields rank 0.

    References
    ----------
    Gavish, M. & Donoho, D. L. (2014). The optimal hard threshold for
    singular values is ``4/√3``. *IEEE Transactions on Information Theory*,
    60(8), 5040–5053. https://doi.org/10.1109/TIT.2014.2323359
    """
    resolved = resolve_fit_rank(left, rank)
    if resolved is None:
        solution = _linalg.lstsq(left, right)
        return solution.T

    u, singular_values, vh = _linalg.svd(left)
    u_r = u[:, :resolved]
    s_r = singular_values[:resolved]
    vh_r = vh[:resolved, :]
    solution = vh_r.T @ ((u_r.T @ right) / s_r.unsqueeze(1))
    return solution.T


def _principal_matrix_sqrt_aligned(matrix: Tensor, reference: Tensor) -> Tensor:
    """Matrix square root with the branch of each eigenvalue set by ``reference``.

    ``matrix`` is approximately ``reference @ reference``, so in its own
    eigenbasis the diagonal of ``reference`` approximates the wanted roots.
    Each root takes the sign that is closer to that diagonal entry.

    Parameters
    ----------
    matrix : Tensor
        Square matrix whose square root is required (typically
        ``K_forward @ inv(K_backward)``).
    reference : Tensor
        Forward operator used to resolve ``±√λ`` branch choices.

    Returns
    -------
    Tensor
        Real square-root matrix with the same dtype as ``matrix``.
    """
    eigenvalues, eigenvectors = torch.linalg.eig(matrix.to(dtype=torch.complex128))
    inverse = torch.linalg.inv(eigenvectors)
    roots = torch.sqrt(eigenvalues)
    expected = torch.diagonal(
        inverse @ reference.to(dtype=torch.complex128) @ eigenvectors
    )
    flip = (roots + expected).abs() < (roots - expected).abs()
    roots = torch.where(flip, -roots, roots)
    sqrt_matrix = (eigenvectors * roots) @ inverse
    return sqrt_matrix.real.to(dtype=matrix.dtype)


def _pod_basis(left: Tensor, rank: int | None) -> Tensor:
    """Leading right singular vectors of a snapshot matrix.

    Parameters
    ----------
    left : Tensor
        Snapshot rows with shape ``(num_samples, state_dim)``.
    rank : int or None
        Number of vectors, capped at the numerical rank. ``None`` keeps the
        numerical rank.

    Returns
    -------
    Tensor
        Orthonormal basis with shape ``(state_dim, r)``.
    """
    _, singular_values, vh = _linalg.svd(left)
    kept = _numerical_rank(singular_values, max(left.shape))
    if rank is not None:
        kept = min(kept, rank)
    return vh[: max(kept, 1)].T


def _numerical_rank(singular_values: Tensor, size: int) -> int:
    """Count singular values above ``size * eps * s_max``.

    Parameters
    ----------
    singular_values : Tensor
        Non-increasing singular values.
    size : int
        Larger dimension of the decomposed matrix.

    Returns
    -------
    int
        Numerical rank.
    """
    if singular_values.numel() == 0:
        return 0
    cutoff = size * torch.finfo(singular_values.dtype).eps * singular_values[0]
    return int((singular_values > cutoff).sum().item())


def fit_fb_row_operator(left: Tensor, right: Tensor, rank: RankSpec) -> Tensor:
    """Fit a forward–backward DMD operator in the package row convention.

    Projects both snapshot matrices onto the leading ``r`` POD modes of
    ``left``, fits forward and backward least-squares maps in those coordinates, forms
    ``M = K_f @ inv(K_b)``, takes the matrix square root aligned with ``K_f``, and lifts
    the result back (Dawson et al., 2016).
    The projection is what makes the inverse exist: a rank-``r`` backward map
    in the full state space is singular. The result ``K`` satisfies
    ``x_next = x @ K.T`` and vanishes on the discarded directions.

    Parameters
    ----------
    left : Tensor
        Source states with shape ``(num_samples, state_dim)``.
    right : Tensor
        Target states with shape ``(num_samples, state_dim)``.
    rank : int or None or {"auto"}
        Number of POD modes (same semantics as :func:`resolve_fit_rank`).
        ``None`` keeps the numerical rank of ``left``.

    Returns
    -------
    Tensor
        Forward–backward Koopman matrix ``K`` with shape
        ``(state_dim, state_dim)``.

    Raises
    ------
    ValueError
        If ``rank`` is invalid or the projected backward map is singular.

    References
    ----------
    Dawson, S. T. M., Hemati, M. S., Williams, M. O. & Rowley, C. W. (2016).
    Characterizing and correcting for the effect of sensor noise in the
    dynamic mode decomposition. *Experiments in Fluids*, 57(3), 42.
    https://doi.org/10.1007/s00348-016-2127-7
    """
    basis = _pod_basis(left, resolve_fit_rank(left, rank))
    source = left @ basis
    target = right @ basis
    k_forward = fit_row_operator(source, target, None)
    k_backward = fit_row_operator(target, source, None)
    try:
        composed = k_forward @ torch.linalg.inv(k_backward)
    except RuntimeError as exc:
        msg = "forward-backward DMD requires an invertible backward operator"
        raise ValueError(msg) from exc
    reduced = _principal_matrix_sqrt_aligned(composed, k_forward)
    return basis @ reduced @ basis.T


def fit_tls_row_operator(left: Tensor, right: Tensor, rank: RankSpec) -> Tensor:
    """Fit a total-least-squares DMD operator in the package row convention.

    Stacks column-oriented snapshot matrices, takes a truncated SVD of the
    joint matrix, and forms ``K = U_y @ pinv(U_x)`` so that
    ``x_next = x @ K.T``.

    TLS is solvable only when every retained direction of ``left`` stands
    above the noise in the joint matrix (Golub & Van Loan, 1980). A
    direction that carries only noise gives a random, often unstable,
    eigenvalue. With ``rank=None`` the truncation is therefore the largest
    ``r <= state_dim`` that meets their condition
    :math:`\\sigma_r(X) > \\sigma_{r+1}([X;Y])` above rounding.

    Parameters
    ----------
    left : Tensor
        Source states with shape ``(num_samples, state_dim)``.
    right : Tensor
        Target states with shape ``(num_samples, state_dim)``.
    rank : int or None or {"auto"}
        Truncation rank for the joint SVD. ``None`` uses the solvability
        rule above and equals ``state_dim`` on well-excited data. ``"auto"``
        / integers follow :func:`resolve_fit_rank` on ``left``, clamped to
        ``state_dim`` and to the numerical rank of the joint matrix.

    Returns
    -------
    Tensor
        TLS Koopman matrix ``K`` with shape ``(state_dim, state_dim)``.

    Raises
    ------
    ValueError
        If ``rank`` is invalid, shapes disagree, or the truncated
        ``U_x`` block is rank-deficient.

    References
    ----------
    Golub, G. H. & Van Loan, C. F. (1980). An analysis of the total least
    squares problem. *SIAM Journal on Numerical Analysis*, 17(6), 883–893.
    https://doi.org/10.1137/0717073
    """
    if left.shape != right.shape:
        msg = (
            f"left and right must share shape, got {tuple(left.shape)} and "
            f"{tuple(right.shape)}"
        )
        raise ValueError(msg)
    if left.ndim != 2:
        msg = f"left/right must be 2-D, got shape {tuple(left.shape)}"
        raise ValueError(msg)

    resolved = resolve_fit_rank(left, rank)
    state_dim = left.shape[1]
    x_columns = left.T
    y_columns = right.T
    stacked = torch.cat([x_columns, y_columns], dim=0)
    # Exact linear dynamics live in an at-most-``state_dim`` joint subspace;
    # truncating to ``min(stacked.shape)`` pulls in a null space and collapses K.
    max_rank = min(state_dim, min(stacked.shape))
    truncated_rank = max_rank if resolved is None else min(resolved, max_rank)
    if truncated_rank < 1:
        msg = f"TLS DMD truncation rank must be >= 1, got {truncated_rank}"
        raise ValueError(msg)

    u, joint_values, _ = _linalg.svd(stacked)
    numerical_rank = max(1, _numerical_rank(joint_values, max(stacked.shape)))
    truncated_rank = min(truncated_rank, numerical_rank)
    if resolved is None:
        truncated_rank = _solvable_tls_rank(
            _linalg.svdvals(left), joint_values, truncated_rank
        )
    u_r = u[:, :truncated_rank]
    u_x = u_r[:state_dim, :]
    u_y = u_r[state_dim:, :]
    try:
        return u_y @ _linalg.pinv(u_x)
    except RuntimeError as exc:
        msg = "TLS DMD failed: truncated U_x block is rank-deficient"
        raise ValueError(msg) from exc


def _solvable_tls_rank(
    source_values: Tensor,
    joint_values: Tensor,
    max_rank: int,
) -> int:
    """Largest truncation for which total least squares is well posed.

    Parameters
    ----------
    source_values : Tensor
        Singular values of the source matrix, non-increasing.
    joint_values : Tensor
        Singular values of the stacked source / target matrix.
    max_rank : int
        Upper bound on the returned rank.

    Returns
    -------
    int
        Largest ``r <= max_rank`` with
        ``source_values[r-1] > joint_values[r]``; ``1`` when no rank
        qualifies.
    """
    for rank in range(min(max_rank, int(source_values.numel())), 1, -1):
        noise = joint_values[rank] if rank < joint_values.numel() else 0.0
        if float(source_values[rank - 1]) > float(noise):
            return rank
    return 1


def fit_opt_row_operator(
    left: Tensor,
    right: Tensor,
    rank: RankSpec,
    *,
    max_iter: int = 100,
) -> Tensor:
    """Fit an optimized-DMD operator by variable projection.

    Fits the whole trajectory at once with a sum of exponentials,

    .. math::

        \\min_{\\alpha\\in\\mathbb{C}^{r},\\,B}
        \\|X-\\Phi(\\alpha)B\\|_F,\\qquad
        \\Phi_{tj}(\\alpha)=e^{\\alpha_j t},

    eliminates ``B`` by linear least squares, and refines :math:`\\alpha`
    with Levenberg–Marquardt on the projected residual (Askham & Kutz,
    2018). Every snapshot is weighted equally, so sensor noise does not bias
    the eigenvalues the way one-step regression does. The iteration starts
    from the exact-DMD eigenvalues and only accepts steps that reduce the
    residual, so the result never fits the trajectory worse than that start.
    The minimum is local, and modes growing over the window more than 100
    times faster than the start allows are refused. ``K`` is rebuilt as
    :math:`B^{\\top}\\operatorname{diag}(e^{\\alpha})(B^{\\top})^{+}` in the
    package row convention.

    Parameters
    ----------
    left : Tensor
        Source states with shape ``(num_samples, state_dim)``. Together with
        ``right`` they must be one contiguous, uniformly sampled trajectory
        (``right[:-1] == left[1:]``).
    right : Tensor
        Target states with shape ``(num_samples, state_dim)``.
    rank : int or None or {"auto"}
        Number of exponentials. ``None`` uses the numerical rank of
        ``left``.
    max_iter : int, optional
        Maximum Levenberg–Marquardt trial steps. The iteration stops earlier
        once the residual stagnates. Default is ``100``.

    Returns
    -------
    Tensor
        Optimized Koopman matrix ``K`` with shape ``(state_dim, state_dim)``.

    Raises
    ------
    ValueError
        If ``rank`` / ``max_iter`` is invalid.

    References
    ----------
    Askham, T. & Kutz, J. N. (2018). Variable projection methods for an
    optimized dynamic mode decomposition. *SIAM Journal on Applied Dynamical
    Systems*, 17(1), 380–416. https://doi.org/10.1137/M1124176
    """
    if max_iter < 1:
        msg = f"max_iter must be >= 1, got {max_iter}"
        raise ValueError(msg)
    resolved = resolve_fit_rank(left, rank)
    num_modes = int(_pod_basis(left, resolved).shape[1])
    initial = torch.linalg.eigvals(
        fit_row_operator(left, right, num_modes).to(dtype=torch.complex128)
    )
    initial = initial[torch.argsort(initial.abs(), descending=True)[:num_modes]]

    data = torch.cat([left[:1], right], dim=0).to(dtype=torch.complex128)
    eigenvalues, amplitudes = _variable_projection(data, initial, max_iter=max_iter)
    modes = amplitudes.T
    operator = (modes * eigenvalues) @ _linalg.pinv(modes)
    return operator.real.to(dtype=left.dtype)


def _exponential_fit(
    exponents: Tensor,
    times: Tensor,
    data: Tensor,
) -> tuple[float, Tensor, Tensor, Tensor, Tensor]:
    """Least-squares fit of ``data`` by fixed exponentials.

    Parameters
    ----------
    exponents : Tensor
        Complex exponents with shape ``(r,)``.
    times : Tensor
        Real sample times with shape ``(T,)``.
    data : Tensor
        Complex snapshots with shape ``(T, n)``.

    Returns
    -------
    tuple
        ``(objective, columns, basis, coefficients, residual)``: squared
        Frobenius residual, unit-norm exponential columns ``(T, r)``, an
        orthonormal basis of their span, coefficients ``(r, n)`` for the
        unit-norm columns, and the residual ``(T, n)``.
    """
    phase = times.unsqueeze(1) * exponents.unsqueeze(0)
    # Shift each column so growing modes cannot overflow; the span is unchanged.
    columns = torch.exp(phase - phase.real.amax(dim=0))
    columns = columns / torch.linalg.vector_norm(columns, dim=0)
    basis, singular_values, vh = _linalg.svd(columns)
    kept = max(1, _numerical_rank(singular_values, max(columns.shape)))
    basis = basis[:, :kept]
    projected = basis.mH @ data
    coefficients = vh[:kept].mH @ (projected / singular_values[:kept].unsqueeze(1))
    residual = data - basis @ projected
    objective = float(residual.abs().square().sum())
    return objective, columns, basis, coefficients, residual


def _variable_projection(
    data: Tensor,
    initial: Tensor,
    *,
    max_iter: int,
) -> tuple[Tensor, Tensor]:
    """Levenberg–Marquardt on the variable-projection functional.

    The Jacobian keeps the first Golub–Pereyra term (Kaufman's
    simplification). The gradient is still exact because the dropped term is
    orthogonal to the projected residual.

    Parameters
    ----------
    data : Tensor
        Complex snapshots with shape ``(T, n)``.
    initial : Tensor
        Starting discrete eigenvalues with shape ``(r,)``.
    max_iter : int
        Maximum number of trial steps.

    Returns
    -------
    tuple of Tensor
        Eigenvalues ``(r,)`` and amplitudes ``(r, n)`` with
        ``data[t] ≈ Σ_j c[j] * eigenvalues[j]**t * amplitudes[j]``. The factors ``c``
        give each exponential unit norm over the snapshots.
    """
    num_times = int(data.shape[0])
    # Unit time interval keeps exponents O(1); undone at the end.
    span = float(max(num_times - 1, 1))
    times = torch.arange(num_times, dtype=torch.float64, device=data.device) / span
    # An eigenvalue at zero has no finite exponent.
    magnitude = initial.abs().clamp_min(1e-8)
    exponents = torch.complex(magnitude.log(), torch.angle(initial)) * span

    compressed = data
    if data.shape[1] > num_times:
        # Right-orthogonal compression leaves every residual norm unchanged.
        left, singular_values, _ = _linalg.svd(data)
        compressed = left * singular_values
    floor = (torch.finfo(torch.float64).eps ** 2) * float(data.abs().square().sum())
    # A fast-growing exponential is a spike on the last snapshots and can
    # absorb noise there. Growth over the window may exceed that of the DMD
    # start by at most a factor of 100.
    growth_cap = max(0.0, float(exponents.real.max())) + math.log(100.0)
    objective, columns, basis, coefficients, residual = _exponential_fit(
        exponents, times, compressed
    )
    damping = 1.0
    for _ in range(max_iter):
        if objective <= floor or damping > 1e12:
            break
        derivative = times.unsqueeze(1) * columns
        derivative = derivative - basis @ (basis.mH @ derivative)
        normal = (derivative.mH @ derivative) * (coefficients @ coefficients.mH).T
        gradient = torch.einsum(
            "tj,tn,jn->j", derivative.conj(), residual, coefficients.conj()
        )
        diagonal = torch.diagonal(normal).real
        scale = diagonal.clamp_min(torch.finfo(torch.float64).eps * diagonal.max())
        if float(diagonal.max()) <= 0.0:
            break
        step = torch.linalg.solve(
            normal + damping * torch.diag(scale).to(normal.dtype), gradient
        )
        trial = _exponential_fit(exponents + step, times, compressed)
        admissible = float((exponents + step).real.max()) <= growth_cap
        if admissible and trial[0] < objective:
            decrease = (objective - trial[0]) / objective
            exponents = exponents + step
            objective, columns, basis, coefficients, residual = trial
            damping = max(damping / 5.0, 1e-12)
            if decrease < 1e-12:
                break
        else:
            damping *= 4.0

    eigenvalues = torch.exp(exponents / span)
    amplitudes = _exponential_fit(exponents, times, data)[3]
    return eigenvalues, amplitudes


def streaming_gram_init(
    state_dim: int,
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[Tensor, Tensor]:
    """Allocate zero Gram accumulators for online least-squares DMD.

    Parameters
    ----------
    state_dim : int
        Flattened state dimension.
    dtype : torch.dtype
        Accumulator dtype.
    device : torch.device
        Accumulator device.

    Returns
    -------
    tuple of Tensor
        ``(M, N)`` zero matrices with shape ``(state_dim, state_dim)``.
    """
    gram = torch.zeros(state_dim, state_dim, dtype=dtype, device=device)
    cross = torch.zeros(state_dim, state_dim, dtype=dtype, device=device)
    return gram, cross


def streaming_gram_update(
    gram: Tensor,
    cross: Tensor,
    source: Tensor,
    target: Tensor,
) -> tuple[Tensor, Tensor]:
    """Accumulate one transition into online least-squares Gram matrices.

    Maintains ``M = Σ x xᵀ`` and ``N = Σ x yᵀ`` for later
    :func:`streaming_gram_solve`. Forming ``M`` squares the condition number
    of the data; prefer :func:`streaming_qr_update` when states have mixed
    scales.

    Parameters
    ----------
    gram : Tensor
        Accumulator ``M`` with shape ``(state_dim, state_dim)``.
    cross : Tensor
        Accumulator ``N`` with shape ``(state_dim, state_dim)``.
    source : Tensor
        Source state vector ``(state_dim,)``.
    target : Tensor
        Target state vector ``(state_dim,)``.

    Returns
    -------
    tuple of Tensor
        Updated ``(gram, cross)``.

    Raises
    ------
    ValueError
        If ``source`` or ``target`` is not one-dimensional.
    """
    if source.ndim != 1 or target.ndim != 1:
        msg = "source/target must be 1-D state vectors"
        raise ValueError(msg)
    gram = gram + torch.outer(source, source)
    cross = cross + torch.outer(source, target)
    return gram, cross


def streaming_gram_solve(gram: Tensor, cross: Tensor) -> Tensor:
    """Solve for row-convention ``K`` from Gram accumulators.

    Uses least squares so early rank-deficient accumulators remain well
    defined; with enough independent pairs the result matches batch DMD.

    Parameters
    ----------
    gram : Tensor
        Accumulator ``M`` with shape ``(state_dim, state_dim)``.
    cross : Tensor
        Accumulator ``N`` with shape ``(state_dim, state_dim)``.

    Returns
    -------
    Tensor
        Operator ``K`` with shape ``(state_dim, state_dim)``.
    """
    operator_t = _linalg.lstsq(gram, cross)
    return operator_t.T


def streaming_qr_update(
    factor: Tensor,
    cross: Tensor,
    sources: Tensor,
    targets: Tensor,
) -> tuple[Tensor, Tensor]:
    """Absorb transitions into an online QR least-squares factorization.

    Keeps ``R`` and ``Z = Qᵀ Y`` of the QR factorization ``X = Q R`` of all
    source rows seen so far. ``‖R A - Z‖`` and ``‖X A - Y‖`` have the same
    minimizers, and ``R`` has the condition number of ``X`` rather than its
    square.

    Parameters
    ----------
    factor : Tensor
        Current ``R`` with shape ``(k, state_dim)``; ``k = 0`` to start.
    cross : Tensor
        Current ``Z`` with shape ``(k, state_dim)``.
    sources : Tensor
        New source rows ``(num_new, state_dim)``.
    targets : Tensor
        New target rows with the same shape.

    Returns
    -------
    tuple of Tensor
        Updated ``(R, Z)`` with at most ``state_dim`` rows.
    """
    stacked_sources = torch.cat([factor, sources.to(factor)], dim=0)
    stacked_targets = torch.cat([cross, targets.to(cross)], dim=0)
    orthogonal, updated = _linalg.qr(stacked_sources)
    return updated, orthogonal.T @ stacked_targets


def fit_controlled_row_operator(
    left: Tensor,
    right: Tensor,
    controls: Tensor,
    rank: RankSpec,
) -> tuple[Tensor, Tensor]:
    """Fit ``right ~= left @ K.T + controls @ B``.

    Parameters
    ----------
    left : Tensor
        Source states with shape ``(num_samples, state_dim)``.
    right : Tensor
        Target states with shape ``(num_samples, state_dim)``.
    controls : Tensor
        Control inputs with shape ``(num_samples, control_dim)``.
    rank : int or None or {"auto"}
        Optional truncated-SVD rank for the augmented regression. Same
        semantics as :func:`fit_row_operator`.

    Returns
    -------
    tuple of Tensor
        ``(K, B)`` with shapes ``(state_dim, state_dim)`` and
        ``(control_dim, state_dim)``.

    Raises
    ------
    ValueError
        If ``controls`` is not two-dimensional or does not have one row per row of
        ``left``.
    """
    if controls.ndim != 2:
        msg = (
            "controls must have shape (num_samples, control_dim), "
            f"got {tuple(controls.shape)}"
        )
        raise ValueError(msg)
    if controls.shape[0] != left.shape[0]:
        msg = f"controls has {controls.shape[0]} samples, expected {left.shape[0]}"
        raise ValueError(msg)
    augmented = torch.cat([left, controls], dim=-1)
    joint = fit_row_operator(augmented, right, rank)
    state_dim = left.shape[1]
    k_matrix = joint[:, :state_dim]
    b_matrix = joint[:, state_dim:].T
    return k_matrix, b_matrix


def require_global_controls(sequence: GraphSnapshotSequence) -> None:
    """Reject per-node (3-D) control layouts for classical DMDc.

    :class:`~koopman_graph.baselines.DMDcBaseline` fits a single global control
    vector per transition on flattened joint states. Accepting
    ``(T, N, control_dim)`` and flattening would silently encode different
    physics than neural / adaptation per-node row matching.

    Parameters
    ----------
    sequence : GraphSnapshotSequence
        Candidate training sequence with control inputs.

    Raises
    ------
    ValueError
        If controls are missing or have per-node (3-D) layout.
    """
    if not sequence.has_controls or sequence.control_inputs is None:
        msg = "sequence does not contain control inputs"
        raise ValueError(msg)
    if sequence.control_inputs.ndim == 3:
        msg = (
            "DMDcBaseline does not support per-node (3-D) control_inputs with "
            "shape (T, N, control_dim); use global controls with shape "
            "(T, control_dim). Neural GraphKoopmanModel / "
            "RecursiveKoopmanAdapter preserve per-node control rows — see the "
            "architecture control layout capability matrix"
        )
        raise ValueError(msg)


def transition_controls(sequence: GraphSnapshotSequence) -> Tensor:
    """Return global control inputs aligned with consecutive transitions.

    Parameters
    ----------
    sequence : GraphSnapshotSequence
        Sequence with global (2-D) controls.

    Returns
    -------
    Tensor
        Controls with shape ``(num_timesteps - 1, control_dim)``.

    Raises
    ------
    ValueError
        If controls are missing or have per-node (3-D) layout.
    """
    require_global_controls(sequence)
    controls = sequence.control_inputs
    if controls is None:  # pragma: no cover - guarded by require_global_controls
        msg = "sequence does not contain control inputs"
        raise ValueError(msg)
    return controls[:-1]


def copy_topology(initial_graph: Data) -> dict[str, Tensor]:
    """Copy topology tensors for a predicted PyG snapshot.

    Parameters
    ----------
    initial_graph : Data
        Graph snapshot providing ``edge_index`` and optional ``edge_weight``,
        ``node_type``, and ``edge_type``.

    Returns
    -------
    dict of str to Tensor
        Topology fields suitable for constructing a predicted ``Data`` object.
    """
    fields = {"edge_index": initial_graph.edge_index}
    edge_weight = snapshot_edge_weight(initial_graph)
    if edge_weight is not None:
        fields["edge_weight"] = edge_weight
    for name in ("node_type", "edge_type"):
        if name in initial_graph:
            fields[name] = initial_graph[name]
    return fields


def check_initial_graph(
    initial_graph: Data,
    *,
    num_nodes: int,
    in_channels: int,
) -> None:
    """Validate an initial graph shape against fitted baseline metadata.

    Parameters
    ----------
    initial_graph : Data
        Initial graph snapshot for autoregressive prediction.
    num_nodes : int
        Node count recorded when the baseline was fit.
    in_channels : int
        Feature dimension recorded when the baseline was fit.

    Raises
    ------
    ValueError
        If node count or feature dimension does not match fitted metadata.
    """
    if initial_graph.num_nodes != num_nodes:
        msg = f"initial graph has {initial_graph.num_nodes} nodes, expected {num_nodes}"
        raise ValueError(msg)
    if initial_graph.x.shape[1] != in_channels:
        msg = (
            f"initial graph has feature dimension {initial_graph.x.shape[1]}, "
            f"expected {in_channels}"
        )
        raise ValueError(msg)


def check_training_data(
    sequence: GraphSnapshotSequence,
    *,
    uses_controls: bool = False,
    uses_masks: bool = False,
    uses_edge_weights: bool = False,
    uses_times: bool = False,
    stacklevel: int = 3,
) -> None:
    """Reject NaN, and warn about inputs, masks, or uneven time steps a fit ignores.

    Parameters
    ----------
    sequence : GraphSnapshotSequence
        Training trajectory.
    uses_controls : bool, optional
        Whether the baseline uses ``control_inputs``. Default is ``False``.
    uses_masks : bool, optional
        Whether the baseline leaves out missing readings. Default is ``False``.
    uses_edge_weights : bool, optional
        Whether the baseline uses ``edge_weight``. Default is ``False``.
    uses_times : bool, optional
        Whether the baseline uses ``timestamps``. Default is ``False``.
    stacklevel : int, optional
        Stack level for the warnings. Default is ``3``.

    Raises
    ------
    ValueError
        If a feature, or a control or edge weight that the baseline uses, is NaN or
        infinite.
    """
    check_finite_features(
        [sequence], controls=uses_controls, edge_weights=uses_edge_weights
    )
    if sequence.has_controls and not uses_controls:
        warnings.warn(
            "This baseline ignores control_inputs and attributes their effect to the "
            "state. Use DMDcBaseline, or GraphKoopmanModel with control_dim.",
            UserWarning,
            stacklevel=stacklevel,
        )
    if not uses_masks:
        warn_about_ignored_masks(sequence, "This baseline", stacklevel=stacklevel + 1)
    if not uses_times:
        warn_about_uneven_time_steps([sequence], stacklevel=stacklevel + 1)


class ClassicalBaseline(ABC):
    """Base class of the baselines that flatten all nodes into one state vector.

    ``observation_masks`` and ``presence_masks`` are ignored, with a warning: missing
    readings are fitted as data. Fill them in first, or use
    :class:`~koopman_graph.baselines.GraphDMDBaseline`, which leaves them out.

    Subclasses implement :meth:`_is_fitted`, ``fit``, ``predict``, and ``spectrum``.

    Attributes
    ----------
    time_step : float
        Physical duration represented by one snapshot transition.
    rank : int or None or {"auto"}
        Truncated-SVD rank request. ``None`` uses full least squares;
        ``"auto"`` selects the Gavish–Donoho hard threshold at fit time.
    selected_rank : int or None
        Rank actually used by the last successful ``fit``. ``None``
        before fit, or when ``rank is None`` (full least squares). After
        ``rank="auto"`` or an integer ``rank``, this is the positive
        truncation used.
    K : Tensor or None
        Fitted Koopman matrix, or ``None`` before ``fit``.
    num_nodes : int or None
        Node count recorded at fit time.
    in_channels : int or None
        Feature dimension recorded at fit time.
    state_dim : int or None
        Flattened state dimension recorded at fit time.
    """

    def __init__(self, *, time_step: float = 1.0, rank: RankSpec = None) -> None:
        """Initialize shared baseline hyperparameters.

        Parameters
        ----------
        time_step : float, optional
            Physical duration represented by one snapshot transition. Default
            is ``1.0``.
        rank : int or None or {"auto"}, optional
            Optional truncated-SVD rank. ``None`` uses full least squares.
            ``"auto"`` applies the Gavish–Donoho unknown-``σ`` median hard
            threshold at fit time.

        Raises
        ------
        ValueError
            If ``time_step`` is not positive or ``rank`` is invalid.
        """
        if time_step <= 0:
            msg = f"time_step must be positive, got {time_step}"
            raise ValueError(msg)
        if rank is not None and rank != "auto":
            if not isinstance(rank, int):
                msg = f"rank must be int, None, or 'auto', got {rank!r}"
                raise ValueError(msg)
            if rank < 1:
                msg = f"rank must be >= 1 when provided, got {rank}"
                raise ValueError(msg)
        self.time_step = float(time_step)
        self.rank: RankSpec = rank
        self.selected_rank: int | None = None
        self.K: Tensor | None = None
        self.num_nodes: int | None = None
        self.in_channels: int | None = None
        self.state_dim: int | None = None

    @abstractmethod
    def _is_fitted(self) -> bool:
        """Return whether fit-time operators and metadata are available.

        Returns
        -------
        bool
            ``True`` when the baseline can run ``predict`` / ``spectrum``.
        """

    def _unfitted_message(self) -> str:
        """Return the class-specific unfitted error message.

        Returns
        -------
        str
            Message used by :meth:`_check_fitted` and require helpers.
        """
        return (
            f"{type(self).__name__} must be fit before prediction or spectral analysis"
        )

    def _check_fitted(self) -> None:
        """Raise if the baseline has not been fit.

        Raises
        ------
        RuntimeError
            If required fitted state is missing.
        """
        if not self._is_fitted():
            raise RuntimeError(self._unfitted_message())

    def _require_operator(self) -> Tensor:
        """Return the fitted Koopman matrix after a fitted-state check.

        Returns
        -------
        Tensor
            Fitted operator ``K``.

        Raises
        ------
        RuntimeError
            If the baseline has not been fit.
        """
        self._check_fitted()
        if self.K is None:
            raise RuntimeError(self._unfitted_message())
        return self.K

    def _require_graph_metadata(self) -> tuple[int, int]:
        """Return ``(num_nodes, in_channels)`` after a fitted-state check.

        Returns
        -------
        tuple of int
            Fitted node count and feature dimension.

        Raises
        ------
        RuntimeError
            If the baseline has not been fit.
        """
        self._check_fitted()
        if self.num_nodes is None or self.in_channels is None:
            raise RuntimeError(self._unfitted_message())
        return self.num_nodes, self.in_channels
