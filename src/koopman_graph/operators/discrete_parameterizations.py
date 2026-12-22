"""Build and reset the discrete-time parameterizations of ``K``."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from koopman_graph import _linalg
from koopman_graph.operators.contract import (
    DISSIPATIVE_MIN_EIGENVALUE,
    InitMode,
    bounded_diagonal,
    cayley_orthogonal,
    skew_noise,
    strict_diagonal_values,
    strict_spectral_bound,
)


def identity_diag_raw(max_spectral_radius: float) -> float:
    """Return the raw value that maps close to eigenvalue one with ``"odo"``.

    Parameters
    ----------
    max_spectral_radius : float
        Limit on the diagonal entries.

    Returns
    -------
    float
        Starting value before the ``tanh`` map.
    """
    target = min(1.0, max_spectral_radius) * (1.0 - 1e-6)
    ratio = target / max_spectral_radius
    return float(torch.atanh(torch.tensor(ratio)).item())


def identity_strict_diag_raw(max_spectral_radius: float) -> float:
    """Return the raw value that maps close to the limit with ``"schur"``.

    ``"lyapunov"`` uses the same map.

    Parameters
    ----------
    max_spectral_radius : float
        Limit on the spectral radius, at most ``1``.

    Returns
    -------
    float
        Starting value before the ``tanh`` map.
    """
    bound = strict_spectral_bound(max_spectral_radius)
    target = bound * (1.0 - 1e-6)
    ratio = target / bound
    return float(torch.atanh(torch.tensor(ratio)).item())


def near_bound_values(like: Tensor, target: float, init_scale: float) -> Tensor:
    """Draw starting diagonal values slightly inside ``target``.

    Values are ``target * (1 - s * (1 + |g|))`` with ``g`` standard normal and
    ``s = init_scale``. Starting closer than that to the bound saturates the
    ``tanh`` map: at a gap of ``1e-6`` its gradient is about ``2e-6`` and the
    eigenvalues barely move for thousands of steps.

    Parameters
    ----------
    like : Tensor
        Parameter supplying shape, dtype, and device.
    target : float
        Value approached from below.
    init_scale : float
        Relative gap scale.

    Returns
    -------
    Tensor
        Positive starting values below ``target``.
    """
    gap = init_scale * (1.0 + torch.randn_like(like).abs())
    return target * (1.0 - gap.clamp(min=1e-4, max=0.5))


def odo_orthogonal_factors(
    cayley_O1: Tensor,
    cayley_O2: Tensor,
) -> tuple[Tensor, Tensor]:
    """Build the two orthogonal factors of ``"odo"``.

    Parameters
    ----------
    cayley_O1, cayley_O2 : Tensor
        Parameters of the two orthogonal matrices.

    Returns
    -------
    tuple of Tensor
        Orthogonal matrices ``(O_1, O_2)``.
    """
    return cayley_orthogonal(cayley_O1), cayley_orthogonal(cayley_O2)


def odo_diagonal(diag_raw: Tensor, max_spectral_radius: float) -> Tensor:
    """Build the bounded diagonal factor of ``"odo"``.

    Parameters
    ----------
    diag_raw : Tensor
        Unconstrained diagonal parameters.
    max_spectral_radius : float
        Limit on the diagonal entries.

    Returns
    -------
    Tensor
        Diagonal matrix with entries in ``[-max_spectral_radius, max_spectral_radius]``.
    """
    return bounded_diagonal(diag_raw, max_spectral_radius)


def assemble_odo_matrix(
    cayley_O1: Tensor,
    cayley_O2: Tensor,
    diag_raw: Tensor,
    max_spectral_radius: float,
) -> Tensor:
    """Assemble ``K = O_1 D O_2^T``.

    Parameters
    ----------
    cayley_O1, cayley_O2 : Tensor
        Parameters of the two orthogonal matrices.
    diag_raw : Tensor
        Unconstrained diagonal parameters.
    max_spectral_radius : float
        Limit on the diagonal entries.

    Returns
    -------
    Tensor
        Matrix with largest singular value at most ``max_spectral_radius``.
    """
    o1, o2 = odo_orthogonal_factors(cayley_O1, cayley_O2)
    diagonal = odo_diagonal(diag_raw, max_spectral_radius)
    return o1 @ diagonal @ o2.T


def schur_triangular(
    schur_diag_raw: Tensor,
    schur_off_raw: Tensor,
    max_spectral_radius: float,
) -> Tensor:
    """Build the upper-triangular factor ``T`` of ``"schur"``.

    Parameters
    ----------
    schur_diag_raw : Tensor
        Unconstrained diagonal parameters of ``T``.
    schur_off_raw : Tensor
        Strictly upper-triangular entries of ``T`` (lower triangle ignored).
    max_spectral_radius : float
        Limit on the diagonal entries, not reached.

    Returns
    -------
    Tensor
        Upper-triangular matrix whose diagonal holds the eigenvalues.
    """
    diag_vals = strict_diagonal_values(schur_diag_raw, max_spectral_radius)
    triangular = torch.triu(schur_off_raw, diagonal=1)
    return triangular + torch.diag(diag_vals)


def assemble_schur_matrix(
    cayley_Q: Tensor,
    schur_diag_raw: Tensor,
    schur_off_raw: Tensor,
    max_spectral_radius: float,
) -> Tensor:
    """Assemble ``K = Q T Q^T`` with upper-triangular ``T``.

    Parameters
    ----------
    cayley_Q : Tensor
        Parameters of the orthogonal matrix ``Q``.
    schur_diag_raw : Tensor
        Unconstrained diagonal parameters of ``T``.
    schur_off_raw : Tensor
        Strictly upper-triangular entries of ``T``.
    max_spectral_radius : float
        Limit on the diagonal entries, not reached.

    Returns
    -------
    Tensor
        Matrix with real eigenvalues inside the limit.
    """
    q = cayley_orthogonal(cayley_Q)
    return (
        q @ schur_triangular(schur_diag_raw, schur_off_raw, max_spectral_radius) @ q.T
    )


def dissipative_factor(dissipative_L: Tensor, latent_dim: int) -> Tensor:
    """Build the lower-triangular factor ``L`` of ``S = L L^T + eps I``.

    Parameters
    ----------
    dissipative_L : Tensor
        Lower-triangular factor parameters.
    latent_dim : int
        Size of ``L``.

    Returns
    -------
    Tensor
        Lower-triangular factor with positive diagonal entries.
    """
    lower = torch.tril(dissipative_L)
    diag_index = torch.arange(latent_dim, device=lower.device)
    lower[diag_index, diag_index] = (
        torch.nn.functional.softplus(lower[diag_index, diag_index])
        + DISSIPATIVE_MIN_EIGENVALUE
    )
    return lower


def dissipative_generator(dissipative_L: Tensor, latent_dim: int) -> Tensor:
    """Build the positive-definite matrix ``S = L L^T + eps I``, with ``eps = 1e-3``.

    Parameters
    ----------
    dissipative_L : Tensor
        Lower-triangular factor parameters.
    latent_dim : int
        Size of ``S``.

    Returns
    -------
    Tensor
        Symmetric positive-definite matrix.
    """
    factor = dissipative_factor(dissipative_L, latent_dim)
    identity = torch.eye(latent_dim, device=factor.device, dtype=factor.dtype)
    return factor @ factor.T + DISSIPATIVE_MIN_EIGENVALUE * identity


def assemble_dissipative_matrix(dissipative_L: Tensor, latent_dim: int) -> Tensor:
    """Assemble ``K = exp(-S)``.

    Parameters
    ----------
    dissipative_L : Tensor
        Lower-triangular factor parameters.
    latent_dim : int
        Size of ``K``.

    Returns
    -------
    Tensor
        Symmetric matrix with eigenvalues in ``(0, 1)``.
    """
    generator = dissipative_generator(dissipative_L, latent_dim)
    return _linalg.matrix_exp(-generator)


def lyapunov_diagonal(lyap_diag_raw: Tensor, max_spectral_radius: float) -> Tensor:
    """Return the eigenvalues of the ``"lyapunov"`` parameterization.

    Parameters
    ----------
    lyap_diag_raw : Tensor
        Unconstrained diagonal parameters.
    max_spectral_radius : float
        Limit on the spectral radius, at most ``1``.

    Returns
    -------
    Tensor
        Eigenvalues strictly inside ``(-max_spectral_radius, max_spectral_radius)``.
    """
    return strict_diagonal_values(lyap_diag_raw, max_spectral_radius)


def lyapunov_certificate_matrix(cayley_Q: Tensor, lyap_p_raw: Tensor) -> Tensor:
    """Return the Lyapunov matrix ``P = Q diag(p) Q^T``.

    Parameters
    ----------
    cayley_Q : Tensor
        Parameters of the orthogonal matrix ``Q``.
    lyap_p_raw : Tensor
        Unconstrained parameters of the positive diagonal ``p``.

    Returns
    -------
    Tensor
        Symmetric positive-definite matrix.
    """
    q = cayley_orthogonal(cayley_Q)
    p = torch.nn.functional.softplus(lyap_p_raw) + 1e-6
    return q @ torch.diag(p) @ q.T


def assemble_lyapunov_matrix(
    cayley_Q: Tensor,
    lyap_diag_raw: Tensor,
    max_spectral_radius: float,
) -> Tensor:
    """Assemble the symmetric matrix ``K = Q diag(d) Q^T``.

    Parameters
    ----------
    cayley_Q : Tensor
        Parameters of the orthogonal matrix ``Q``.
    lyap_diag_raw : Tensor
        Unconstrained diagonal parameters.
    max_spectral_radius : float
        Limit on the eigenvalues, not reached.

    Returns
    -------
    Tensor
        Symmetric matrix with eigenvalues inside the limit.
    """
    q = cayley_orthogonal(cayley_Q)
    return q @ torch.diag(lyapunov_diagonal(lyap_diag_raw, max_spectral_radius)) @ q.T


def reset_dense_matrix(
    matrix: Tensor,
    *,
    init_mode: InitMode,
    init_scale: float,
) -> None:
    """Reinitialize a dense matrix ``K`` in place.

    Parameters
    ----------
    matrix : Tensor
        Matrix to overwrite.
    init_mode : InitMode
        How the matrix starts.
    init_scale : float
        Noise scale for ``"identity_noise"``.

    Raises
    ------
    ValueError
        If ``init_mode`` is unknown.
    """
    if init_mode == "identity":
        nn.init.eye_(matrix)
    elif init_mode == "identity_noise":
        with torch.no_grad():
            matrix.copy_(_linalg.matrix_exp(skew_noise(matrix, init_scale)))
    elif init_mode == "xavier":
        nn.init.xavier_uniform_(matrix)
    else:
        msg = f"Unknown init_mode: {init_mode!r}"
        raise ValueError(msg)


def reset_odo_matrix(
    cayley_O1: Tensor,
    cayley_O2: Tensor,
    diag_raw: Tensor,
    *,
    init_mode: InitMode,
    init_scale: float,
    max_spectral_radius: float,
) -> None:
    """Reinitialize the ``"odo"`` parameters in place.

    Parameters
    ----------
    cayley_O1 : Tensor
        Parameters of the first orthogonal matrix.
    cayley_O2 : Tensor
        Parameters of the second orthogonal matrix.
    diag_raw : Tensor
        Unconstrained diagonal parameters.
    init_mode : InitMode
        How the parameters start.
    init_scale : float
        Noise scale for ``"identity_noise"``.
    max_spectral_radius : float
        Limit that sets where the diagonal starts.

    Raises
    ------
    ValueError
        If ``init_mode`` is unknown.
    """
    nn.init.zeros_(cayley_O1)
    nn.init.zeros_(cayley_O2)
    if init_mode == "identity":
        nn.init.constant_(diag_raw, identity_diag_raw(max_spectral_radius))
    elif init_mode == "identity_noise":
        nn.init.constant_(diag_raw, identity_diag_raw(max_spectral_radius))
        with torch.no_grad():
            target = min(1.0, max_spectral_radius)
            updated = near_bound_values(diag_raw, target, init_scale)
            diag_raw.copy_(torch.atanh(updated / max_spectral_radius))
    elif init_mode == "xavier":
        nn.init.xavier_uniform_(cayley_O1)
        nn.init.xavier_uniform_(cayley_O2)
        nn.init.uniform_(diag_raw, -0.5, 0.5)
    else:
        msg = f"Unknown init_mode: {init_mode!r}"
        raise ValueError(msg)


def reset_strict_diagonal(
    diag_param: Tensor,
    *,
    init_mode: InitMode,
    init_scale: float,
    max_spectral_radius: float,
    cayley: Tensor | None = None,
    off_param: Tensor | None = None,
) -> None:
    """Reinitialize a bounded diagonal, and the other factors if given.

    Used by ``"schur"`` and ``"lyapunov"``.

    Parameters
    ----------
    diag_param : Tensor
        Unconstrained diagonal parameters.
    init_mode : InitMode
        How the parameters start.
    init_scale : float
        Noise scale for ``"identity_noise"``.
    max_spectral_radius : float
        Limit on the eigenvalues.
    cayley : Tensor or None
        Parameters of the orthogonal matrix.
    off_param : Tensor or None
        Entries above the diagonal.

    Raises
    ------
    ValueError
        If ``init_mode`` is unknown.
    """
    if cayley is not None:
        nn.init.zeros_(cayley)
    if off_param is not None:
        nn.init.zeros_(off_param)
    if init_mode == "identity":
        nn.init.constant_(diag_param, identity_strict_diag_raw(max_spectral_radius))
    elif init_mode == "identity_noise":
        nn.init.constant_(diag_param, identity_strict_diag_raw(max_spectral_radius))
        with torch.no_grad():
            bound = strict_spectral_bound(max_spectral_radius)
            updated = near_bound_values(diag_param, bound, init_scale)
            diag_param.copy_(torch.atanh(updated / bound))
    elif init_mode == "xavier":
        if cayley is not None:
            nn.init.xavier_uniform_(cayley)
        if off_param is not None:
            nn.init.xavier_uniform_(off_param)
            off_param.data.copy_(torch.triu(off_param.data, diagonal=1))
        nn.init.uniform_(diag_param, -0.5, 0.5)
    else:
        msg = f"Unknown init_mode: {init_mode!r}"
        raise ValueError(msg)


def reset_schur_matrix(
    cayley_Q: Tensor,
    schur_diag_raw: Tensor,
    schur_off_raw: Tensor,
    *,
    init_mode: InitMode,
    init_scale: float,
    max_spectral_radius: float,
) -> None:
    """Reinitialize the ``"schur"`` parameters in place.

    Parameters
    ----------
    cayley_Q : Tensor
        Parameters of the orthogonal matrix ``Q``.
    schur_diag_raw : Tensor
        Unconstrained diagonal parameters.
    schur_off_raw : Tensor
        Entries above the diagonal.
    init_mode : InitMode
        How the parameters start.
    init_scale : float
        Noise scale for ``"identity_noise"``.
    max_spectral_radius : float
        Limit that sets where the diagonal starts.
    """
    reset_strict_diagonal(
        schur_diag_raw,
        init_mode=init_mode,
        init_scale=init_scale,
        max_spectral_radius=max_spectral_radius,
        cayley=cayley_Q,
        off_param=schur_off_raw,
    )


def reset_dissipative_matrix(
    dissipative_L: Tensor,
    *,
    init_mode: InitMode,
    init_scale: float,
) -> None:
    """Reinitialize the ``"dissipative"`` parameters in place.

    Parameters
    ----------
    dissipative_L : Tensor
        Lower-triangular factor of ``S``.
    init_mode : InitMode
        How the parameters start.
    init_scale : float
        Noise scale for ``"identity_noise"``.

    Raises
    ------
    ValueError
        If ``init_mode`` is unknown.
    """
    nn.init.zeros_(dissipative_L)
    if init_mode == "identity_noise":
        with torch.no_grad():
            dissipative_L.add_(torch.randn_like(dissipative_L) * init_scale)
    elif init_mode == "xavier":
        nn.init.xavier_uniform_(dissipative_L)
        dissipative_L.data.copy_(torch.tril(dissipative_L.data))
    elif init_mode != "identity":
        msg = f"Unknown init_mode: {init_mode!r}"
        raise ValueError(msg)


def reset_lyapunov_matrix(
    cayley_Q: Tensor,
    lyap_diag_raw: Tensor,
    lyap_p_raw: Tensor,
    *,
    init_mode: InitMode,
    init_scale: float,
    max_spectral_radius: float,
) -> None:
    """Reinitialize the ``"lyapunov"`` parameters in place.

    Parameters
    ----------
    cayley_Q : Tensor
        Parameters of the orthogonal matrix ``Q``.
    lyap_diag_raw : Tensor
        Unconstrained parameters of the eigenvalues.
    lyap_p_raw : Tensor
        Unconstrained parameters of the diagonal of ``P``.
    init_mode : InitMode
        How the parameters start.
    init_scale : float
        Noise scale for ``"identity_noise"``.
    max_spectral_radius : float
        Limit that sets where the diagonal starts.
    """
    reset_strict_diagonal(
        lyap_diag_raw,
        init_mode=init_mode,
        init_scale=init_scale,
        max_spectral_radius=max_spectral_radius,
        cayley=cayley_Q,
    )
    nn.init.zeros_(lyap_p_raw)


_SINKHORN_ITERS = 8
_CAYLEY_DAMP = 1e-6


def assemble_row_stochastic_matrix(raw: Tensor) -> Tensor:
    """Assemble a non-negative matrix whose rows sum to one.

    Applies a softmax to each row. With the step ``z @ K.T``, each new coordinate is a
    weighted average of the old ones, so values stay within the range of the current
    state. The sum of the coordinates changes; :func:`assemble_doubly_stochastic_matrix`
    preserves it.

    Parameters
    ----------
    raw : Tensor
        Unconstrained logits with shape ``(d, d)``.

    Returns
    -------
    Tensor
        Row-stochastic matrix with the same shape.
    """
    return torch.softmax(raw, dim=-1)


def assemble_doubly_stochastic_matrix(
    raw: Tensor,
    *,
    iterations: int = _SINKHORN_ITERS,
) -> Tensor:
    """Assemble a non-negative matrix whose rows and columns sum to one.

    With the step ``z @ K.T``, the sum of the latent coordinates is preserved.

    Parameters
    ----------
    raw : Tensor
        Unconstrained logits with shape ``(d, d)``.
    iterations : int, optional
        Number of row and column normalizations. Default is ``8``.

    Returns
    -------
    Tensor
        Non-negative matrix. Column sums are one up to rounding; row sums approach one
        with more iterations.

    Notes
    -----
    Sinkhorn iteration after Cuturi (2013; ``Cuturi2013Sinkhorn``).
    """
    matrix = torch.exp(raw)
    for _ in range(int(iterations)):
        matrix = matrix / matrix.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        matrix = matrix / matrix.sum(dim=-2, keepdim=True).clamp_min(1e-12)
    return matrix


def _symmetric_from_raw(raw: Tensor) -> Tensor:
    """Return the symmetric part of a matrix.

    Parameters
    ----------
    raw : Tensor
        Square matrix.

    Returns
    -------
    Tensor
        ``(raw + raw^T) / 2``.
    """
    return 0.5 * (raw + raw.transpose(-1, -2))


def assemble_symplectic_matrix(raw: Tensor) -> Tensor:
    """Assemble a symplectic matrix by the Cayley transform of ``H = J S``.

    ``S`` is symmetric and ``J`` is the standard symplectic matrix. ``latent_dim`` must
    be even.

    Parameters
    ----------
    raw : Tensor
        Unconstrained square factor with shape ``(d, d)`` and even ``d``.

    Returns
    -------
    Tensor
        Matrix ``(I - H)^{-1} (I + H)``. A small damping term keeps the solve well
        posed, so the result is symplectic up to about that size.

    Raises
    ------
    ValueError
        If ``d`` is odd.

    Notes
    -----
    Same structure as Hamiltonian neural networks (Greydanus, Dzamba, and Yosinski,
    2019; ``Greydanus2019HNN``). The constraint applies to the latent step, not to
    decoded states.
    """
    dim = int(raw.shape[-1])
    if dim % 2 != 0:
        msg = f"symplectic parameterization requires even latent_dim, got {dim}"
        raise ValueError(msg)
    half = dim // 2
    identity_half = torch.eye(half, dtype=raw.dtype, device=raw.device)
    zeros = torch.zeros_like(identity_half)
    symplectic_j = torch.cat(
        [
            torch.cat([zeros, identity_half], dim=-1),
            torch.cat([-identity_half, zeros], dim=-1),
        ],
        dim=-2,
    )
    symmetric = _symmetric_from_raw(raw)
    hamiltonian = symplectic_j @ symmetric
    identity = torch.eye(dim, dtype=raw.dtype, device=raw.device)
    damped = identity - hamiltonian + _CAYLEY_DAMP * identity
    return torch.linalg.solve(damped, identity + hamiltonian)


def reset_logit_matrix(
    raw: Tensor,
    *,
    init_mode: InitMode,
    init_scale: float,
) -> None:
    """Reinitialize the logits of a stochastic matrix, close to the identity by default.

    Parameters
    ----------
    raw : Tensor
        Logits to overwrite.
    init_mode : InitMode
        How the logits start.
    init_scale : float
        Noise scale for ``"identity_noise"``.

    Raises
    ------
    ValueError
        If ``init_mode`` is unknown.
    """
    with torch.no_grad():
        raw.fill_(-8.0)
        raw.fill_diagonal_(8.0)
        if init_mode == "identity_noise":
            raw.add_(torch.randn_like(raw) * init_scale)
        elif init_mode == "xavier":
            nn.init.xavier_uniform_(raw)
        elif init_mode != "identity":
            msg = f"Unknown init_mode: {init_mode!r}"
            raise ValueError(msg)


def reset_symplectic_matrix(
    raw: Tensor,
    *,
    init_mode: InitMode,
    init_scale: float,
) -> None:
    """Reinitialize the ``"symplectic"`` parameters close to the identity map.

    Parameters
    ----------
    raw : Tensor
        Unconstrained parameters of ``S``.
    init_mode : InitMode
        How the parameters start.
    init_scale : float
        Noise scale for ``"identity_noise"`` and ``"xavier"``.

    Raises
    ------
    ValueError
        If ``init_mode`` is unknown.
    """
    with torch.no_grad():
        raw.zero_()
        if init_mode in {"identity_noise", "xavier"}:
            raw.add_(torch.randn_like(raw) * init_scale)
        elif init_mode != "identity":
            msg = f"Unknown init_mode: {init_mode!r}"
            raise ValueError(msg)
