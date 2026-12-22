"""Build and reset the continuous-time parameterizations of the generator ``L``."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from koopman_graph import _linalg
from koopman_graph.operators.contract import (
    DISSIPATIVE_MIN_EIGENVALUE,
    STABILITY_EPS_MARGIN,
    InitMode,
    Parameterization,
    StabilityCertificate,
    build_stability_certificate,
    cayley_orthogonal,
    skew_noise,
    strict_spectral_bound,
)


def negative_strict_diagonal_values(
    raw: Tensor,
    max_real_eigenvalue: float,
) -> Tensor:
    """Map unconstrained parameters to strictly negative eigenvalues.

    Parameters
    ----------
    raw : Tensor
        Unconstrained diagonal parameters with shape ``(latent_dim,)``.
    max_real_eigenvalue : float
        Largest decay rate.

    Returns
    -------
    Tensor
        Values in ``(-max_real_eigenvalue, 0)``, at most ``-1e-4`` (or half the bound,
        if that is smaller in magnitude), so ``raw = 0`` is still stable.
    """
    bound = strict_spectral_bound(max_real_eigenvalue)
    eps = min(STABILITY_EPS_MARGIN, 0.5 * bound)
    return -eps - torch.tanh(raw).abs() * (bound - eps)


def identity_negative_diag_raw(max_real_eigenvalue: float) -> float:
    """Return the raw value that maps to one percent of the largest decay rate.

    Parameters
    ----------
    max_real_eigenvalue : float
        Largest decay rate.

    Returns
    -------
    float
        Starting value before the ``tanh`` map.
    """
    bound = strict_spectral_bound(max_real_eigenvalue)
    target = -bound * 1e-2
    ratio = abs(target) / bound
    return float(torch.atanh(torch.tensor(ratio)).item())


def assemble_odo_generator(
    cayley_O1: Tensor,
    cayley_O2: Tensor,
    diag_raw: Tensor,
    max_real_eigenvalue: float,
) -> Tensor:
    """Assemble ``L = O_1 D O_2^T`` with negative diagonal ``D``.

    Parameters
    ----------
    cayley_O1, cayley_O2 : Tensor
        Parameters of the two orthogonal matrices.
    diag_raw : Tensor
        Unconstrained diagonal parameters.
    max_real_eigenvalue : float
        Largest magnitude of the diagonal entries.

    Returns
    -------
    Tensor
        Matrix with shape ``(d, d)``. Its eigenvalues can have positive real part.
    """
    o1, o2 = cayley_orthogonal(cayley_O1), cayley_orthogonal(cayley_O2)
    values = negative_strict_diagonal_values(diag_raw, max_real_eigenvalue)
    return o1 @ torch.diag(values) @ o2.T


def assemble_schur_generator(
    cayley_Q: Tensor,
    schur_diag_raw: Tensor,
    schur_off_raw: Tensor,
    max_real_eigenvalue: float,
) -> Tensor:
    """Assemble ``L = Q T Q^T`` with upper-triangular ``T``.

    Parameters
    ----------
    cayley_Q : Tensor
        Parameters of the orthogonal matrix ``Q``.
    schur_diag_raw : Tensor
        Unconstrained diagonal parameters of ``T``.
    schur_off_raw : Tensor
        Entries of ``T`` above the diagonal. The rest is ignored.
    max_real_eigenvalue : float
        Largest decay rate.

    Returns
    -------
    Tensor
        Matrix with real negative eigenvalues.
    """
    diag_vals = negative_strict_diagonal_values(schur_diag_raw, max_real_eigenvalue)
    triangular = torch.triu(schur_off_raw, diagonal=1) + torch.diag(diag_vals)
    q = cayley_orthogonal(cayley_Q)
    return q @ triangular @ q.T


def assemble_dissipative_generator(
    dissipative_L: Tensor,
    latent_dim: int,
) -> Tensor:
    """Assemble ``L = -S`` with symmetric positive-definite ``S``.

    Parameters
    ----------
    dissipative_L : Tensor
        Lower-triangular factor parameters.
    latent_dim : int
        Size of ``L``.

    Returns
    -------
    Tensor
        Symmetric matrix with eigenvalues below ``-1e-3``.
    """
    lower = torch.tril(dissipative_L)
    diag_index = torch.arange(latent_dim, device=lower.device)
    lower[diag_index, diag_index] = (
        torch.nn.functional.softplus(lower[diag_index, diag_index])
        + DISSIPATIVE_MIN_EIGENVALUE
    )
    identity = torch.eye(latent_dim, device=lower.device, dtype=lower.dtype)
    spd = lower @ lower.T + DISSIPATIVE_MIN_EIGENVALUE * identity
    return -spd


def lyapunov_diagonal(
    lyap_diag_raw: Tensor,
    max_real_eigenvalue: float,
) -> Tensor:
    """Return the eigenvalues of the ``"lyapunov"`` parameterization.

    Parameters
    ----------
    lyap_diag_raw : Tensor
        Unconstrained diagonal parameters.
    max_real_eigenvalue : float
        Largest decay rate.

    Returns
    -------
    Tensor
        Strictly negative values.
    """
    return negative_strict_diagonal_values(lyap_diag_raw, max_real_eigenvalue)


def lyapunov_certificate_matrix(
    cayley_Q: Tensor,
    lyap_p_raw: Tensor,
) -> Tensor:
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


def assemble_lyapunov_generator(
    cayley_Q: Tensor,
    lyap_diag_raw: Tensor,
    max_real_eigenvalue: float,
) -> Tensor:
    """Assemble the symmetric matrix ``L = Q diag(d) Q^T``.

    Parameters
    ----------
    cayley_Q : Tensor
        Parameters of the orthogonal matrix ``Q``.
    lyap_diag_raw : Tensor
        Unconstrained diagonal parameters.
    max_real_eigenvalue : float
        Largest decay rate.

    Returns
    -------
    Tensor
        Symmetric matrix with negative eigenvalues.
    """
    q = cayley_orthogonal(cayley_Q)
    return q @ torch.diag(lyapunov_diagonal(lyap_diag_raw, max_real_eigenvalue)) @ q.T


def reset_dense_generator(
    matrix: Tensor,
    *,
    init_mode: InitMode,
    init_scale: float,
) -> None:
    """Reinitialize a dense generator ``L`` in place.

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
        nn.init.zeros_(matrix)
    elif init_mode == "identity_noise":
        with torch.no_grad():
            matrix.copy_(skew_noise(matrix, init_scale))
    elif init_mode == "xavier":
        nn.init.xavier_uniform_(matrix)
    else:
        msg = f"Unknown init_mode: {init_mode!r}"
        raise ValueError(msg)


def reset_odo_generator(
    cayley_O1: Tensor,
    cayley_O2: Tensor,
    diag_raw: Tensor,
    *,
    init_mode: InitMode,
    init_scale: float,
    max_real_eigenvalue: float,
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
    max_real_eigenvalue : float
        Largest decay rate, which sets where the diagonal starts.

    Raises
    ------
    ValueError
        If ``init_mode`` is unknown.
    """
    nn.init.zeros_(cayley_O1)
    nn.init.zeros_(cayley_O2)
    if init_mode in {"identity", "identity_noise"}:
        nn.init.constant_(diag_raw, identity_negative_diag_raw(max_real_eigenvalue))
        if init_mode == "identity_noise":
            with torch.no_grad():
                diag_raw.add_(torch.randn_like(diag_raw) * init_scale)
    elif init_mode == "xavier":
        nn.init.xavier_uniform_(cayley_O1)
        nn.init.xavier_uniform_(cayley_O2)
        nn.init.normal_(diag_raw)
    else:
        msg = f"Unknown init_mode: {init_mode!r}"
        raise ValueError(msg)


def reset_schur_generator(
    cayley_Q: Tensor,
    schur_diag_raw: Tensor,
    schur_off_raw: Tensor,
    *,
    init_mode: InitMode,
    init_scale: float,
    max_real_eigenvalue: float,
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
    max_real_eigenvalue : float
        Largest decay rate, which sets where the diagonal starts.

    Raises
    ------
    ValueError
        If ``init_mode`` is unknown.
    """
    nn.init.zeros_(cayley_Q)
    nn.init.zeros_(schur_off_raw)
    if init_mode in {"identity", "identity_noise"}:
        nn.init.constant_(
            schur_diag_raw, identity_negative_diag_raw(max_real_eigenvalue)
        )
        if init_mode == "identity_noise":
            with torch.no_grad():
                schur_off_raw.add_(torch.randn_like(schur_off_raw) * init_scale)
    elif init_mode == "xavier":
        nn.init.xavier_uniform_(cayley_Q)
        nn.init.xavier_uniform_(schur_off_raw)
        nn.init.normal_(schur_diag_raw)
    else:
        msg = f"Unknown init_mode: {init_mode!r}"
        raise ValueError(msg)


def reset_dissipative_generator(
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
    elif init_mode != "identity":
        msg = f"Unknown init_mode: {init_mode!r}"
        raise ValueError(msg)


def reset_lyapunov_generator(
    cayley_Q: Tensor,
    lyap_diag_raw: Tensor,
    lyap_p_raw: Tensor,
    *,
    init_mode: InitMode,
    init_scale: float,
    max_real_eigenvalue: float,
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
    max_real_eigenvalue : float
        Largest decay rate, which sets where the eigenvalues start.

    Raises
    ------
    ValueError
        If ``init_mode`` is unknown.
    """
    nn.init.zeros_(cayley_Q)
    if init_mode in {"identity", "identity_noise"}:
        nn.init.constant_(
            lyap_diag_raw, identity_negative_diag_raw(max_real_eigenvalue)
        )
        nn.init.constant_(lyap_p_raw, 0.0)
        if init_mode == "identity_noise":
            with torch.no_grad():
                lyap_diag_raw.add_(torch.randn_like(lyap_diag_raw) * init_scale)
    elif init_mode == "xavier":
        nn.init.xavier_uniform_(cayley_Q)
        nn.init.normal_(lyap_diag_raw)
        nn.init.normal_(lyap_p_raw)
    else:
        msg = f"Unknown init_mode: {init_mode!r}"
        raise ValueError(msg)


def max_real_part_of_generator(generator: Tensor) -> Tensor:
    """Return the largest real part of the eigenvalues of a generator.

    Parameters
    ----------
    generator : Tensor
        Matrix ``L`` with shape ``(latent_dim, latent_dim)``.

    Returns
    -------
    Tensor
        Scalar ``max Re λ_i(L)``.
    """
    return _linalg.eigvals(generator).real.max()


def continuous_bound_metric(
    parameterization: Parameterization,
    *,
    max_real_eigenvalue: float,
    diag_raw: Tensor | None = None,
    schur_diag_raw: Tensor | None = None,
    lyap_diag_raw: Tensor | None = None,
    dissipative_generator: Tensor | None = None,
    assembled_generator: Tensor | None = None,
) -> Tensor:
    """Return the largest real part that the parameters allow.

    For ``"schur"`` and ``"lyapunov"`` this is the largest diagonal entry, for
    ``"dissipative"`` and ``"dense"`` the largest real part of the eigenvalues. For
    ``"odo"`` it is the largest diagonal entry, which does not bound the eigenvalues.

    Parameters
    ----------
    parameterization : Parameterization
        Parameterization of ``L``. Its parameters must be given.
    max_real_eigenvalue : float
        Largest decay rate.
    diag_raw : Tensor or None, optional
        Diagonal parameters of ``"odo"``.
    schur_diag_raw : Tensor or None, optional
        Diagonal parameters of ``"schur"``.
    lyap_diag_raw : Tensor or None, optional
        Eigenvalue parameters of ``"lyapunov"``.
    dissipative_generator : Tensor or None, optional
        Assembled ``L`` of ``"dissipative"``.
    assembled_generator : Tensor or None, optional
        Assembled ``L`` of ``"dense"``.

    Returns
    -------
    Tensor
        Scalar.

    Raises
    ------
    ValueError
        If ``parameterization="auxiliary_spectral"`` or a required argument is missing.
    """
    if parameterization in {"odo", "schur", "lyapunov"}:
        if parameterization == "odo":
            raw = diag_raw
        elif parameterization == "schur":
            raw = schur_diag_raw
        else:
            raw = lyap_diag_raw
        if raw is None:
            msg = f"{parameterization} bound_metric requires diagonal raw parameters"
            raise ValueError(msg)
        diagonal = negative_strict_diagonal_values(raw, max_real_eigenvalue)
        return diagonal.max()
    if parameterization == "dissipative":
        if dissipative_generator is None:
            msg = "dissipative bound_metric requires dissipative_generator"
            raise ValueError(msg)
        return _linalg.eigvalsh(dissipative_generator).max()
    if parameterization == "auxiliary_spectral":
        msg = (
            "bound_metric is unavailable for parameterization="
            "'auxiliary_spectral' (state-dependent spectrum); use "
            "instantaneous_spectrum(z) / generator_at(z)"
        )
        raise ValueError(msg)
    if assembled_generator is None:
        msg = "dense bound_metric requires assembled_generator"
        raise ValueError(msg)
    return max_real_part_of_generator(assembled_generator)


def continuous_stability_certificate(
    parameterization: Parameterization,
    *,
    bound_metric: Tensor | None = None,
    lyapunov_diagonal: Tensor | None = None,
    lyapunov_matrix: Tensor | None = None,
) -> StabilityCertificate | None:
    """Return the stability margin guaranteed by a parameterization, if any.

    Parameters
    ----------
    parameterization : Parameterization
        Parameterization of ``L``.
    bound_metric : Tensor or None, optional
        Value of :func:`continuous_bound_metric`, for ``"schur"`` and ``"dissipative"``.
    lyapunov_diagonal : Tensor or None, optional
        Eigenvalues, for ``"lyapunov"``.
    lyapunov_matrix : Tensor or None, optional
        Lyapunov matrix ``P``, for ``"lyapunov"``.

    Returns
    -------
    StabilityCertificate or None
        Certificate for ``"schur"``, ``"dissipative"``, and ``"lyapunov"``, otherwise
        ``None``.

    Raises
    ------
    ValueError
        If ``lyapunov_diagonal`` is missing for ``"lyapunov"``, or ``bound_metric`` for
        ``"schur"`` or ``"dissipative"``.
    """
    if parameterization == "lyapunov":
        if lyapunov_diagonal is None:
            msg = "lyapunov stability_certificate requires lyapunov_diagonal"
            raise ValueError(msg)
        return build_stability_certificate(
            -lyapunov_diagonal.max(),
            lyapunov_matrix=lyapunov_matrix,
        )
    if parameterization in {"schur", "dissipative"}:
        if bound_metric is None:
            msg = f"{parameterization} stability_certificate requires bound_metric"
            raise ValueError(msg)
        return build_stability_certificate(-bound_metric)
    return None
