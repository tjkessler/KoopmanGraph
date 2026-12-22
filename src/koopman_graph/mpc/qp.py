"""The quadratic program of the model predictive controller.

The unknowns are the stacked inputs ``U = [u_0; …; u_{H-1}]`` of the plant

    x_{h+1} = A_h x_h + B_h u_h + w_h,    y_h = C x_h + d

The cost is quadratic in outputs and inputs, with limits on ``u`` and optional limits on
``y_1 … y_H``. The offset ``d`` makes the output exact for a decoder with a bias. OSQP
solves the program (``pip install "koopman-graph[mpc]"``).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

_OSQP_MAX_ITER = 50_000
#: Weight of violated limits, relative to the largest curvature of the cost.
_SLACK_WEIGHT = 1e4

_OSQP_IMPORT_ERROR = (
    "OSQP is required for KoopmanMPC. Install with: pip install 'koopman-graph[mpc]'"
)


def require_osqp() -> Any:
    """Import ``osqp`` or explain how to install it.

    Returns
    -------
    module
        The ``osqp`` module.

    Raises
    ------
    ImportError
        If OSQP is not installed.
    """
    try:
        import osqp
    except ImportError as exc:  # pragma: no cover - exercised via mock
        raise ImportError(_OSQP_IMPORT_ERROR) from exc
    return osqp


def _as_2d_spd(
    matrix: NDArray[np.floating],
    name: str,
    size: int,
) -> NDArray[np.float64]:
    """Check a cost matrix and convert it to ``float64``.

    Parameters
    ----------
    matrix : ndarray
        Cost matrix.
    name : str
        Argument name used in the error message.
    size : int
        Expected number of rows and columns.

    Returns
    -------
    ndarray
        Matrix with shape ``(size, size)``.

    Raises
    ------
    ValueError
        If the matrix has the wrong shape or is not symmetric positive semidefinite.
    """
    arr = np.asarray(matrix, dtype=np.float64)
    if arr.shape != (size, size):
        msg = f"{name} must have shape {(size, size)}, got {arr.shape}"
        raise ValueError(msg)
    if not np.allclose(arr, arr.T, atol=1e-8):
        msg = f"{name} must be symmetric"
        raise ValueError(msg)
    eig = np.linalg.eigvalsh(arr)
    if float(eig.min()) < -1e-10:
        msg = f"{name} must be positive semidefinite"
        raise ValueError(msg)
    return 0.5 * (arr + arr.T)


def _stage_stack(
    matrix: NDArray[np.floating],
    horizon: int,
) -> NDArray[np.float64]:
    """Repeat a matrix for every stage, or check a given stack.

    Parameters
    ----------
    matrix : ndarray
        Matrix with shape ``(m, n)`` or stack with shape ``(H, m, n)``.
    horizon : int
        Horizon ``H``.

    Returns
    -------
    ndarray
        Stack with shape ``(H, m, n)``.

    Raises
    ------
    ValueError
        If a stack does not have ``H`` stages.
    """
    if matrix.ndim == 2:
        return np.broadcast_to(matrix, (horizon, *matrix.shape))
    if matrix.ndim != 3 or matrix.shape[0] != horizon:
        msg = (
            "time-varying matrices must have shape "
            f"({horizon}, rows, columns), got {matrix.shape}"
        )
        raise ValueError(msg)
    return matrix


def assemble_condensed_mpc(
    *,
    a_mat: NDArray[np.floating],
    b_mat: NDArray[np.floating],
    c_mat: NDArray[np.floating],
    x0: NDArray[np.floating],
    references: NDArray[np.floating],
    q_cost: NDArray[np.floating],
    r_cost: NDArray[np.floating],
    qf_cost: NDArray[np.floating],
    u_min: NDArray[np.floating] | None,
    u_max: NDArray[np.floating] | None,
    y_min: NDArray[np.floating] | None,
    y_max: NDArray[np.floating] | None,
    stage_margins: NDArray[np.floating] | None = None,
    output_offset: NDArray[np.floating] | None = None,
    state_offsets: NDArray[np.floating] | None = None,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """Build the arrays ``(P, q, A, l, u)`` of the quadratic program.

    Parameters
    ----------
    a_mat : ndarray
        State matrix ``A`` for column vectors with shape ``(d, d)``, or one per stage
        with shape ``(H, d, d)``.
    b_mat : ndarray
        Input matrix ``B_u`` with shape ``(d, C)``, or ``(H, d, C)``.
    c_mat : ndarray
        Output map ``C`` with shape ``(F, d)``.
    x0 : ndarray
        Initial state with shape ``(d,)``.
    references : ndarray
        Target outputs with shape ``(H + 1, F)``.
    q_cost, r_cost, qf_cost : ndarray
        Output, input, and final output cost matrices, symmetric positive semidefinite.
    u_min, u_max : ndarray or None
        Input limits with shape ``(C,)``.
    y_min, y_max : ndarray or None
        Output limits with shape ``(F,)``, applied at stages ``1 … H``. Stage 0 is the
        measured state, which no input can change.
    stage_margins : ndarray or None, optional
        Margins with shape ``(H + 1,)``, non-negative. Stage ``h ≥ 1`` uses ``y_min +
        m_h`` and ``y_max - m_h`` for all features. Entry 0 is not used, and input
        limits are not changed. Requires output limits.
    output_offset : ndarray or None, optional
        Offset ``d`` with shape ``(F,)``. ``None`` means zero.
    state_offsets : ndarray or None, optional
        Offsets ``w_h`` with shape ``(H, d)``. ``None`` means zero.

    Returns
    -------
    tuple of ndarray
        Dense arrays ``(P, q, A, l, u)`` of ``min 0.5 Uᵀ P U + qᵀ U`` with ``l ≤ A U ≤
        u``. Rows for input limits come before rows for output limits.

    Raises
    ------
    ValueError
        If ``references`` has fewer than two rows, the shapes of the arrays do not fit
        together, or ``stage_margins`` is negative or given without output limits.
    """
    a = np.asarray(a_mat, dtype=np.float64)
    b = np.asarray(b_mat, dtype=np.float64)
    c = np.asarray(c_mat, dtype=np.float64)
    x0_vec = np.asarray(x0, dtype=np.float64).reshape(-1)
    refs = np.asarray(references, dtype=np.float64)

    if refs.ndim != 2:
        msg = f"references must be 2-D (H+1, F), got shape {refs.shape}"
        raise ValueError(msg)
    horizon = refs.shape[0] - 1
    if horizon < 1:
        msg = "references must include at least one stage plus terminal"
        raise ValueError(msg)
    d = a.shape[-1]
    if a.ndim not in {2, 3} or a.shape[-2] != d:
        msg = f"a_mat must be square, got {a.shape}"
        raise ValueError(msg)
    control_dim = b.shape[-1]
    if b.ndim not in {2, 3} or b.shape[-2] != d:
        msg = f"b_mat must have shape {(d, control_dim)}, got {b.shape}"
        raise ValueError(msg)
    a_stages = _stage_stack(a, horizon)
    b_stages = _stage_stack(b, horizon)
    out_dim = c.shape[0]
    if c.shape[1] != d:
        msg = f"c_mat must have shape {(out_dim, d)}, got {c.shape}"
        raise ValueError(msg)
    if x0_vec.shape != (d,):
        msg = f"x0 must have shape {(d,)}, got {x0_vec.shape}"
        raise ValueError(msg)
    if refs.shape[1] != out_dim:
        msg = f"references must have shape (H+1, {out_dim}), got {refs.shape}"
        raise ValueError(msg)
    offset = (
        np.zeros(out_dim, dtype=np.float64)
        if output_offset is None
        else np.asarray(output_offset, dtype=np.float64).reshape(-1)
    )
    if offset.shape != (out_dim,):
        msg = f"output_offset must have shape {(out_dim,)}, got {offset.shape}"
        raise ValueError(msg)
    drift = (
        np.zeros((horizon, d), dtype=np.float64)
        if state_offsets is None
        else np.asarray(state_offsets, dtype=np.float64)
    )
    if drift.shape != (horizon, d):
        msg = f"state_offsets must have shape {(horizon, d)}, got {drift.shape}"
        raise ValueError(msg)

    q_mat = _as_2d_spd(q_cost, "Q", out_dim)
    r_mat = _as_2d_spd(r_cost, "R", control_dim)
    qf_mat = _as_2d_spd(qf_cost, "Qf", out_dim)

    # Outputs split into a part without input and a linear map of the input:
    # y_h = free_h + maps_h U, for h = 0 ... H (stage 0 has a zero map).
    n_u = horizon * control_dim
    state_free = x0_vec
    state_map = np.zeros((d, n_u), dtype=np.float64)
    free = [c @ state_free + offset]
    maps = [c @ state_map]
    for h in range(horizon):
        state_free = a_stages[h] @ state_free + drift[h]
        state_map = a_stages[h] @ state_map
        state_map[:, h * control_dim : (h + 1) * control_dim] += b_stages[h]
        free.append(c @ state_free + offset)
        maps.append(c @ state_map)

    # Cost: sum_{h=0}^{H-1} ||y_h - r_h||_Q^2 + ||u_h||_R^2 + ||y_H - r_H||_{Qf}^2
    p_mat = np.zeros((n_u, n_u), dtype=np.float64)
    q_vec = np.zeros(n_u, dtype=np.float64)
    for h in range(horizon + 1):
        weight = qf_mat if h == horizon else q_mat
        p_mat += maps[h].T @ weight @ maps[h]
        q_vec += maps[h].T @ weight @ (free[h] - refs[h])
        if h < horizon:
            block = slice(h * control_dim, (h + 1) * control_dim)
            p_mat[block, block] += r_mat

    # Remove asymmetry from rounding.
    p_mat = 0.5 * (p_mat + p_mat.T)

    # Constraints: input limits and optional output limits.
    constraint_rows: list[NDArray[np.float64]] = []
    lower: list[float] = []
    upper: list[float] = []

    eye_u = np.eye(n_u)
    if u_min is not None or u_max is not None:
        u_lo = (
            np.asarray(u_min, dtype=np.float64).reshape(-1)
            if u_min is not None
            else np.full(control_dim, -np.inf)
        )
        u_hi = (
            np.asarray(u_max, dtype=np.float64).reshape(-1)
            if u_max is not None
            else np.full(control_dim, np.inf)
        )
        if u_lo.shape != (control_dim,) or u_hi.shape != (control_dim,):
            msg = f"u_min/u_max must have shape {(control_dim,)}"
            raise ValueError(msg)
        constraint_rows.append(eye_u)
        lower.extend(np.tile(u_lo, horizon).tolist())
        upper.extend(np.tile(u_hi, horizon).tolist())

    margins: NDArray[np.float64] | None = None
    if stage_margins is not None:
        if y_min is None and y_max is None:
            msg = "stage_margins require y_min and/or y_max"
            raise ValueError(msg)
        margins = np.asarray(stage_margins, dtype=np.float64).reshape(-1)
        if margins.shape != (horizon + 1,):
            msg = f"stage_margins must have shape {(horizon + 1,)}, got {margins.shape}"
            raise ValueError(msg)
        if np.any(margins < -1e-12):
            msg = "stage_margins must be non-negative"
            raise ValueError(msg)
        margins = np.maximum(margins, 0.0)

    if y_min is not None or y_max is not None:
        y_lo = (
            np.asarray(y_min, dtype=np.float64).reshape(-1)
            if y_min is not None
            else np.full(out_dim, -np.inf)
        )
        y_hi = (
            np.asarray(y_max, dtype=np.float64).reshape(-1)
            if y_max is not None
            else np.full(out_dim, np.inf)
        )
        if y_lo.shape != (out_dim,) or y_hi.shape != (out_dim,):
            msg = f"y_min/y_max must have shape {(out_dim,)}"
            raise ValueError(msg)
        for h in range(1, horizon + 1):
            margin = 0.0 if margins is None else float(margins[h])
            stage_lo = y_lo + margin
            stage_hi = y_hi - margin
            constraint_rows.append(maps[h])
            lower.extend((stage_lo - free[h]).tolist())
            upper.extend((stage_hi - free[h]).tolist())

    if constraint_rows:
        a_ineq = np.vstack(constraint_rows)
        l_vec = np.asarray(lower, dtype=np.float64)
        u_vec = np.asarray(upper, dtype=np.float64)
    else:
        # OSQP needs at least one constraint: use 0*U = 0.
        a_ineq = np.zeros((1, n_u), dtype=np.float64)
        l_vec = np.array([0.0])
        u_vec = np.array([0.0])

    return p_mat, q_vec, a_ineq, l_vec, u_vec


def solve_dense_qp(
    p_mat: NDArray[np.floating],
    q_vec: NDArray[np.floating],
    a_ineq: NDArray[np.floating],
    l_vec: NDArray[np.floating],
    u_vec: NDArray[np.floating],
) -> NDArray[np.float64]:
    """Solve a quadratic program with OSQP.

    Parameters
    ----------
    p_mat : ndarray
        Matrix ``P`` of ``0.5 xᵀ P x + qᵀ x`` with shape ``(n, n)``.
    q_vec : ndarray
        Vector ``q`` with shape ``(n,)``.
    a_ineq : ndarray
        Matrix ``A`` of ``l ≤ A x ≤ u`` with shape ``(m, n)``.
    l_vec : ndarray
        Lower limits with shape ``(m,)``.
    u_vec : ndarray
        Upper limits with shape ``(m,)``.

    Returns
    -------
    ndarray
        Solution ``x`` with shape ``(n,)``. A result that OSQP marks as inaccurate is
        also returned.

    Raises
    ------
    ImportError
        If OSQP is not installed.
    RuntimeError
        If there is no solution or OSQP fails.
    """
    osqp = require_osqp()
    from scipy import sparse

    if np.any(np.asarray(l_vec) > np.asarray(u_vec)):
        msg = (
            "KoopmanMPC QP solve failed (status='empty bounds'). A lower bound "
            "exceeds its upper bound; tightening margins may be wider than the "
            "output box."
        )
        raise RuntimeError(msg)

    p_csc = sparse.csc_matrix(np.asarray(p_mat, dtype=np.float64))
    a_csc = sparse.csc_matrix(np.asarray(a_ineq, dtype=np.float64))
    q = np.asarray(q_vec, dtype=np.float64).reshape(-1)
    lower = np.asarray(l_vec, dtype=np.float64).reshape(-1)
    upper = np.asarray(u_vec, dtype=np.float64).reshape(-1)

    solver = osqp.OSQP()
    solver.setup(
        P=p_csc,
        q=q,
        A=a_csc,
        l=lower,
        u=upper,
        verbose=False,
        polishing=False,
        eps_abs=1e-8,
        eps_rel=1e-8,
        max_iter=_OSQP_MAX_ITER,
    )
    result = solver.solve()
    status = getattr(result.info, "status", None)
    if result.x is None or status not in {"solved", "solved inaccurate"}:
        msg = (
            f"KoopmanMPC QP solve failed (status={status!r}). "
            "Relax constraints or the horizon, or check model controllability."
        )
        raise RuntimeError(msg)
    return np.asarray(result.x, dtype=np.float64)


def solve_softened_qp(
    p_mat: NDArray[np.floating],
    q_vec: NDArray[np.floating],
    a_ineq: NDArray[np.floating],
    l_vec: NDArray[np.floating],
    u_vec: NDArray[np.floating],
    *,
    n_hard: int,
) -> NDArray[np.float64]:
    """Solve a quadratic program and allow output limits to be violated.

    Use it when the exact program has no solution. The first ``n_hard`` rows, the input
    limits, still hold. Violations of later rows are penalized far above the tracking
    cost.

    Parameters
    ----------
    p_mat, q_vec, a_ineq, l_vec, u_vec : ndarray
        Data from ``assemble_condensed_mpc``.
    n_hard : int
        Number of leading rows that must hold.

    Returns
    -------
    ndarray
        Inputs with approximately the smallest squared violation.

    Raises
    ------
    RuntimeError
        If the input limits contradict each other or OSQP fails.

    Notes
    -----
    On a program that has an exact solution this one can still violate the limits
    slightly, so solve the exact program first.
    """
    p_hard = np.asarray(p_mat, dtype=np.float64)
    rows = np.asarray(a_ineq, dtype=np.float64)
    n_u = p_hard.shape[0]
    n_soft = rows.shape[0] - n_hard
    if n_soft < 1:
        return solve_dense_qp(p_mat, q_vec, a_ineq, l_vec, u_vec)
    curvature = max(float(np.abs(np.diag(p_hard)).max()), 1e-8)
    p_soft = np.zeros((n_u + n_soft, n_u + n_soft), dtype=np.float64)
    p_soft[:n_u, :n_u] = p_hard
    p_soft[n_u:, n_u:] = _SLACK_WEIGHT * curvature * np.eye(n_soft)
    # l <= a U + s <= u with a free, penalized s for each output row.
    a_soft = np.zeros((rows.shape[0], n_u + n_soft), dtype=np.float64)
    a_soft[:, :n_u] = rows
    a_soft[n_hard:, n_u:] = np.eye(n_soft)
    lower = np.asarray(l_vec, dtype=np.float64).copy()
    upper = np.asarray(u_vec, dtype=np.float64).copy()
    # A margin wider than the limits leaves no interval; aim for its middle.
    empty = np.flatnonzero(lower[n_hard:] > upper[n_hard:]) + n_hard
    middle = 0.5 * (lower[empty] + upper[empty])
    lower[empty] = middle
    upper[empty] = middle
    q_soft = np.concatenate([np.asarray(q_vec, dtype=np.float64), np.zeros(n_soft)])
    return solve_dense_qp(p_soft, q_soft, a_soft, lower, upper)[:n_u]
