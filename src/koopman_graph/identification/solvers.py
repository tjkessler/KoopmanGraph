"""Least-squares solvers for per-node Koopman operators.

The operator acts on row vectors, ``z_next = z @ K.T``. Ridge and total least squares
have closed forms. Constrained least squares finds an operator with a spectral radius of
at most 1. It searches only operators that are contractions in the eigenvector basis of
the unconstrained fit, so a better stable operator may exist.

References
----------
Williams, M. O., Kevrekidis, I. G. & Rowley, C. W. (2015). A data-driven
approximation of the Koopman operator: extending dynamic mode
decomposition. *Journal of Nonlinear Science*, 25(6), 1307–1346.
https://doi.org/10.1007/s00332-015-9258-5

Dawson, S. T. M., Hemati, M. S., Williams, M. O. & Rowley, C. W. (2016).
Characterizing and correcting for the effect of sensor noise in the
dynamic mode decomposition. *Experiments in Fluids*, 57(3), 42.
https://doi.org/10.1007/s00348-016-2127-7

Hemati, M. S., Rowley, C. W., Deem, E. A. & Cattafesta, L. N. (2017).
De-biasing the dynamic mode decomposition for applied Koopman spectral
analysis of noisy datasets. *Theoretical and Computational Fluid
Dynamics*, 31(4), 349–368. https://doi.org/10.1007/s00162-017-0432-2

Xu, Y., Shao, K., Logothetis, N. K. & Shen, Z. (2025). ResKoopNet: learning Koopman
representations for complex dynamics with spectral residuals. *Proceedings of the 42nd
International Conference on Machine Learning*, PMLR 267:69647–69674.
https://proceedings.mlr.press/v267/xu25y.html (``Xu2025ResKoopNet``; trains the
dictionary on residuals, which these solvers do not.)
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from koopman_graph import _linalg
from koopman_graph.identification.config import IdentificationConfig
from koopman_graph.identification.protocol import LatentPairs, OperatorSnapshot
from koopman_graph.operators.discrete import KoopmanOperator

__all__ = [
    "ClosedFormBackend",
    "apply_operator_snapshot",
    "identify_operator",
]

_UNIT_DISK_RADIUS = 1.0


def _flatten_latent_pairs(encodings: LatentPairs) -> tuple[Tensor, Tensor]:
    """Reshape latent pairs to one row per sample.

    Parameters
    ----------
    encodings : LatentPairs
        Pairs with latent width :math:`d` on the last axis.

    Returns
    -------
    tuple of Tensor
        States before and after each step, both with shape ``(n_samples, d)``.

    Raises
    ------
    ValueError
        If the tensors have fewer than two dimensions.
    """
    z_t = encodings.z_t
    z_next = encodings.z_next
    if z_t.ndim < 2:
        msg = (
            "latent encodings must be at least 2-D with trailing latent "
            f"width, got shape {tuple(z_t.shape)}"
        )
        raise ValueError(msg)
    width = z_t.shape[-1]
    return z_t.reshape(-1, width), z_next.reshape(-1, width)


def _fit_ridge_row_operator(left: Tensor, right: Tensor, ridge: float) -> Tensor:
    """Fit ``right ≈ left @ K.T`` by least squares with a ridge penalty.

    For ``ridge > 0`` this solves ``[left; sqrt(ridge) I] A = [right; 0]`` and returns
    ``K = A.T``. The penalty is added to ``left.T @ left`` as is, so its effect depends
    on the scale of the data and the number of samples.

    Parameters
    ----------
    left : Tensor
        States before each step with shape ``(n_samples, d)``.
    right : Tensor
        States after each step with shape ``(n_samples, d)``.
    ridge : float
        Ridge weight, finite and non-negative.

    Returns
    -------
    Tensor
        Operator ``K`` with shape ``(d, d)``.

    Raises
    ------
    ValueError
        If ``ridge`` is 0 and there are fewer samples than latent dimensions.
    """
    n_samples, dim = left.shape
    if right.shape != left.shape:
        msg = (
            "ridge left/right must share shape, "
            f"got {tuple(left.shape)} vs {tuple(right.shape)}"
        )
        raise ValueError(msg)
    if ridge == 0.0 and n_samples < dim:
        msg = (
            "ridge identification with ridge=0 needs at least latent_dim "
            f"samples; got {n_samples} samples and dim {dim}"
        )
        raise ValueError(msg)
    if ridge == 0.0:
        return torch.linalg.lstsq(left, right).solution.T

    sqrt_ridge = math.sqrt(ridge)
    identity = torch.eye(dim, dtype=left.dtype, device=left.device)
    stacked_left = torch.cat([left, sqrt_ridge * identity], dim=0)
    stacked_right = torch.cat(
        [right, torch.zeros(dim, right.shape[1], dtype=left.dtype, device=left.device)],
        dim=0,
    )
    return torch.linalg.lstsq(stacked_left, stacked_right).solution.T


def _fit_tls_row_operator(left: Tensor, right: Tensor) -> Tensor:
    """Fit ``right ≈ left @ K.T`` by total least squares.

    Ordinary least squares treats ``left`` as exact, and noise in it biases the
    eigenvalues toward zero. Total least squares allows for noise on both sides. The fit
    uses the largest rank for which the problem is well posed. Directions that contain
    only noise are mapped to zero instead of getting a random, possibly unstable,
    eigenvalue.

    Parameters
    ----------
    left : Tensor
        States before each step with shape ``(n_samples, d)``.
    right : Tensor
        States after each step with shape ``(n_samples, d)``.

    Returns
    -------
    Tensor
        Operator ``K`` with shape ``(d, d)``.

    Raises
    ------
    ValueError
        If the shapes differ or the data are degenerate.
    """
    from koopman_graph.baselines.base import fit_tls_row_operator

    return fit_tls_row_operator(left, right, rank=None)


def _fit_stable_row_operator(
    left: Tensor,
    right: Tensor,
    ridge: float,
    *,
    max_radius: float = _UNIT_DISK_RADIUS,
    max_iter: int = 500,
) -> Tensor:
    """Fit ``right ≈ left @ K.T`` with a bounded spectral radius.

    The set of all operators with :math:`\\rho(K)\\le 1` is not convex. This solves the
    convex problem

    .. math::

        \\min_K \\|\\text{right}-\\text{left}K^{\\top}\\|_F^2
        +\\text{ridge}\\,\\|K\\|_F^2
        \\quad\\text{s.t.}\\quad \\|V^{-1}KV\\|_2\\le 1,

    where the columns of ``V`` are the eigenvectors of the unconstrained fit, scaled to
    unit norm. Every such ``K`` has :math:`\\rho(K)\\le 1`. The search starts from the
    unconstrained fit with its unstable eigenvalues clipped to the unit circle and its
    stable modes unchanged, and only improves on that. The method is accelerated
    projected gradient descent.

    Parameters
    ----------
    left, right : Tensor
        States before and after each step with shape ``(n_samples, d)``.
    ridge : float
        Ridge weight, non-negative.
    max_radius : float, optional
        Bound on :math:`\\|V^{-1}KV\\|_2`. Default is ``1``.
    max_iter : int, optional
        Largest number of iterations. Default is ``500``.

    Returns
    -------
    Tensor
        Operator ``K`` with shape ``(d, d)``. The unconstrained fit is returned when it
        already satisfies the bound.

    Raises
    ------
    ValueError
        If the unconstrained fit is not finite.
    """
    unconstrained = _fit_ridge_row_operator(left, right, ridge)
    if not bool(torch.isfinite(unconstrained).all()):
        msg = "constrained_ls unconstrained fit is non-finite"
        raise ValueError(msg)
    eigenvalues, basis = _linalg.eig(unconstrained.to(torch.complex128))
    if float(eigenvalues.abs().max()) <= max_radius:
        return unconstrained

    singular = torch.linalg.svdvals(basis)
    if float(singular[-1]) <= 1e-8 * float(singular[0]):
        # The eigenvectors are nearly dependent: bound the norm of K itself instead.
        basis = torch.eye(basis.shape[0], dtype=basis.dtype, device=basis.device)
    inverse = torch.linalg.inv(basis)

    source = left.to(torch.complex128)
    target = right.to(torch.complex128)
    dim = int(left.shape[1])
    # Column form: minimize tr(K G K^H) - 2 Re tr(K C^H), G = X^T X + ridge I.
    gram = source.mT @ source.conj() + ridge * torch.eye(
        dim, dtype=source.dtype, device=source.device
    )
    cross = target.mT @ source.conj()
    inner = basis.mH @ basis
    outer = inverse @ gram @ inverse.mH
    linear = basis.mH @ cross @ inverse.mH
    lipschitz = float(
        torch.linalg.matrix_norm(inner, ord=2) * torch.linalg.matrix_norm(outer, ord=2)
    )

    def objective(coordinates: Tensor) -> float:
        """Evaluate the objective up to a constant.

        Parameters
        ----------
        coordinates : Tensor
            ``V^{-1} K V`` with shape ``(d, d)``.

        Returns
        -------
        float
            Value of the objective.
        """
        quadratic = (coordinates.conj() * (inner @ coordinates @ outer)).sum().real
        return float(quadratic - 2.0 * (coordinates.conj() * linear).sum().real)

    current = _project_spectral_norm(
        inverse @ unconstrained.to(torch.complex128) @ basis, max_radius
    )
    best_value = objective(current)
    momentum, weight = current, 1.0
    for _ in range(max_iter):
        gradient = inner @ momentum @ outer - linear
        candidate = _project_spectral_norm(momentum - gradient / lipschitz, max_radius)
        value = objective(candidate)
        next_weight = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * weight * weight))
        if value > best_value:
            if weight == 1.0:
                break
            momentum, weight = current, 1.0
            continue
        momentum = candidate + ((weight - 1.0) / next_weight) * (candidate - current)
        change = float((candidate - current).abs().max())
        current, best_value, weight = candidate, value, next_weight
        if change <= 1e-12 * max_radius:
            break
    return (basis @ current @ inverse).real.to(dtype=left.dtype)


def _project_spectral_norm(matrix: Tensor, bound: float) -> Tensor:
    """Clip the singular values of a matrix.

    Parameters
    ----------
    matrix : Tensor
        Matrix with shape ``(d, d)``.
    bound : float
        Largest singular value allowed.

    Returns
    -------
    Tensor
        Closest matrix in the Frobenius norm that satisfies the bound.
    """
    left, singular_values, right = torch.linalg.svd(matrix, full_matrices=False)
    return (left * singular_values.clamp(max=bound)) @ right


def identify_operator(
    encodings: LatentPairs,
    config: IdentificationConfig,
) -> OperatorSnapshot:
    """Fit a per-node Koopman operator to latent pairs.

    Parameters
    ----------
    encodings : LatentPairs
        Latent states before and after each step. The last axis is the latent width
        :math:`d`; all other axes are treated as samples.
    config : IdentificationConfig
        Solver and ridge weight. See
        :class:`~koopman_graph.identification.IdentificationConfig` for the solvers.

    Returns
    -------
    OperatorSnapshot
        Operator ``matrix`` with shape ``(d, d)``.

    Raises
    ------
    NotImplementedError
        If ``config.solver`` is ``"varpro"``. Use
        :class:`~koopman_graph.baselines.OptDMDBaseline` for variable projection.
    ValueError
        If there are no pairs, or too few for the solver.
    """
    if config.solver == "varpro":
        msg = (
            "solver='varpro' is not implemented in identification; "
            "use koopman_graph.baselines.OptDMDBaseline for variable projection, "
            "or choose ridge / tls / constrained_ls / alternating"
        )
        raise NotImplementedError(msg)

    left, right = _flatten_latent_pairs(encodings)
    device = left.device
    left, right = _linalg.on_solver_device(left), _linalg.on_solver_device(right)
    if left.shape[0] < 1:
        msg = "identification requires at least one latent pair"
        raise ValueError(msg)

    method = "ridge" if config.solver == "alternating" else config.solver
    if method == "ridge":
        matrix = _fit_ridge_row_operator(left, right, config.ridge)
    elif method == "tls":
        matrix = _fit_tls_row_operator(left, right)
    elif method == "constrained_ls":
        matrix = _fit_stable_row_operator(left, right, config.ridge)
    else:
        msg = f"unsupported identification solver {config.solver!r}"
        raise ValueError(msg)
    return OperatorSnapshot(matrix=matrix.to(device))


def apply_operator_snapshot(koopman: nn.Module, snapshot: OperatorSnapshot) -> None:
    """Write a fitted matrix into a per-node operator.

    Parameters
    ----------
    koopman : nn.Module
        A dense, uncontrolled :class:`~koopman_graph.operators.KoopmanOperator`. Changed
        in place.
    snapshot : OperatorSnapshot
        Fit with ``matrix`` set.

    Raises
    ------
    ValueError
        If the operator is of another kind, or ``snapshot.matrix`` is missing or has the
        wrong shape.
    """
    if not isinstance(koopman, KoopmanOperator):
        msg = (
            "identification currently supports discrete per-node "
            "KoopmanOperator only, got "
            f"{type(koopman).__name__}"
        )
        raise ValueError(msg)
    if koopman.parameterization != "dense":
        msg = (
            "identification requires parameterization='dense', "
            f"got {koopman.parameterization!r}"
        )
        raise ValueError(msg)
    if koopman.control_dim != 0:
        msg = (
            "identification does not support controlled operators "
            f"(control_dim={koopman.control_dim})"
        )
        raise ValueError(msg)
    matrix = snapshot.matrix
    if matrix is None:
        msg = "OperatorSnapshot.matrix is required for per-node identification"
        raise ValueError(msg)
    koopman.set_dense_matrix(matrix)


class ClosedFormBackend:
    """Operator fit with the solvers of this package.

    Wraps :func:`~koopman_graph.identification.identify_operator` in the
    :class:`~koopman_graph.identification.IdentificationBackend` interface.
    """

    def fit_operator(
        self,
        encodings: LatentPairs,
        config: IdentificationConfig,
    ) -> OperatorSnapshot:
        """Fit a per-node operator to latent pairs.

        Parameters
        ----------
        encodings : LatentPairs
            Latent states before and after each step.
        config : IdentificationConfig
            Solver and ridge weight.

        Returns
        -------
        OperatorSnapshot
            Fitted operator.
        """
        return identify_operator(encodings, config)
