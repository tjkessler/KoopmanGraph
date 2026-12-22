"""Operator interface, option names, and helpers shared by all operators."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

import torch
from torch import Tensor

InitMode = Literal["identity", "identity_noise", "xavier"]
Parameterization = Literal[
    "dense",
    "odo",
    "schur",
    "dissipative",
    "lyapunov",
    "auxiliary_spectral",
    "row_stochastic",
    "doubly_stochastic",
    "symplectic",
    "stable",
]
#: Kinds of time evolution. ``"stochastic"`` is the discrete linear step plus learned
#: diagonal process noise.
DynamicsMode = Literal["discrete", "continuous", "stochastic"]
#: Built-in operators of :class:`~koopman_graph.GraphKoopmanModel`.
KoopmanKind = Literal[
    "pernode",
    "graph",
    "hypergraph",
    "hetero_graph",
    "global_local",
    "continuous_graph",
    "switched",
    "mixture",
    "parametric",
    "hodge",
]

STABILITY_EPS_MARGIN = 1e-4
DISSIPATIVE_MIN_EIGENVALUE = 1e-3


@dataclass(frozen=True)
class StabilityCertificate:
    """Stability margin of a single operator matrix.

    Returned by ``stability_certificate()`` for parameterizations that guarantee
    stability. It covers one ``latent_dim × latent_dim`` matrix. For a whole network,
    call ``stability_certificate(edge_index, num_nodes)`` on the graph operator, which
    returns a :class:`~koopman_graph.analysis.JointStabilityCertificate`.

    The margin limits long-run growth, not transients: powers of a non-normal matrix can
    grow before they decay. :func:`~koopman_graph.analysis.compute_spectral_diagnostics`
    measures that effect.

    Attributes
    ----------
    margin : Tensor
        Distance to the stability limit; positive when stable. Discrete operators report
        ``1 - bound_metric()``, continuous ones ``-bound_metric()``.
    lyapunov_matrix : Tensor or None
        Positive-definite matrix ``P`` of a Lyapunov function, for ``"stable"`` and
        ``"lyapunov"``. Otherwise ``None``.
    """

    margin: Tensor
    lyapunov_matrix: Tensor | None = None


@runtime_checkable
class KoopmanOperatorContract(Protocol):
    """Interface that every Koopman operator implements.

    :class:`~koopman_graph.KoopmanOperator`,
    :class:`~koopman_graph.ContinuousKoopmanOperator`, and
    :class:`~koopman_graph.GraphKoopmanOperator` satisfy it. Implement it to use your
    own operator in :class:`~koopman_graph.GraphKoopmanModel`. Operators that act node
    by node ignore the graph arguments.

    Attributes
    ----------
    latent_dim : int
        Width of the latent state.
    control_dim : int
        Number of control inputs. ``0`` means no control.
    parameterization : Parameterization
        How the matrix is built from its parameters.
    """

    latent_dim: int
    control_dim: int
    parameterization: Parameterization

    @property
    def matrix(self) -> Tensor:
        """Operator matrix with shape ``(latent_dim, latent_dim)``.

        Returns
        -------
        Tensor
            ``K`` in discrete time, the generator ``L`` in continuous time. For
            operators with neighbor coupling, the self matrix.
        """
        ...

    def advance(
        self,
        z: Tensor,
        delta_t: float | Tensor | None = None,
        *,
        control: Tensor | None = None,
        edge_index: Tensor | None = None,
        edge_weight: Tensor | None = None,
    ) -> Tensor:
        """Advance the latent state by one step, or by ``delta_t`` in continuous time.

        Parameters
        ----------
        z : Tensor
            Latent states with shape ``(..., latent_dim)``.
        delta_t : float, Tensor, or None, optional
            Length of the interval. Required in continuous time, ignored in discrete
            time.
        control : Tensor or None, optional
            Control input, required when ``control_dim > 0``.
        edge_index : Tensor or None, optional
            Graph with shape ``(2, num_edges)``. Required by operators with neighbor
            coupling.
        edge_weight : Tensor or None, optional
            Edge weights with shape ``(num_edges,)``.

        Returns
        -------
        Tensor
            Next latent states with the shape of ``z``.
        """
        ...

    def inverse_advance(
        self,
        z: Tensor,
        delta_t: float | Tensor | None = None,
        *,
        control: Tensor | None = None,
        inverse_matrix: Tensor | None = None,
        edge_index: Tensor | None = None,
        edge_weight: Tensor | None = None,
    ) -> Tensor:
        """Recover the previous latent state.

        Parameters
        ----------
        z : Tensor
            Latent states after the forward step.
        delta_t : float, Tensor, or None, optional
            Length of the interval. Required in continuous time, ignored in discrete
            time.
        control : Tensor or None, optional
            Control applied during the forward step.
        inverse_matrix : Tensor or None, optional
            Precomputed inverse. Discrete time only.
        edge_index : Tensor or None, optional
            Graph with shape ``(2, num_edges)``. Required by operators with neighbor
            coupling.
        edge_weight : Tensor or None, optional
            Edge weights with shape ``(num_edges,)``.

        Returns
        -------
        Tensor
            Previous latent states with the shape of ``z``.
        """
        ...

    def bound_metric(self) -> Tensor:
        """Return an inexpensive bound on the growth of the operator.

        It bounds the spectral radius in discrete time and the largest real part of the
        eigenvalues in continuous time. Training uses it to monitor stability without an
        eigendecomposition. For operators with neighbor coupling it usually covers each
        matrix on its own, and the network can still be unstable.

        Returns
        -------
        Tensor
            Scalar bound.
        """
        ...


def resolve_factory_stability_bound(
    operator: object,
    *,
    dynamics_mode: DynamicsMode,
) -> float:
    """Return the stability limit an operator was built with.

    Discrete operators store it as ``max_spectral_radius`` and continuous operators as
    ``max_real_eigenvalue``. The model takes both under the single name
    ``koopman_max_spectral_radius``.

    Parameters
    ----------
    operator : object
        Koopman operator.
    dynamics_mode : {"discrete", "continuous", "stochastic"}
        Time evolution of the model. ``"stochastic"`` counts as discrete.

    Returns
    -------
    float
        Limit on the spectral radius, or on the decay rate in continuous time.

    Raises
    ------
    TypeError
        If ``dynamics_mode`` is unknown or the operator does not store the limit.
    """
    if dynamics_mode == "continuous":
        bound = getattr(operator, "max_real_eigenvalue", None)
        attr_name = "max_real_eigenvalue"
    elif dynamics_mode in {"discrete", "stochastic"}:
        bound = getattr(operator, "max_spectral_radius", None)
        attr_name = "max_spectral_radius"
    else:
        msg = (
            "dynamics_mode must be 'discrete', 'continuous', or 'stochastic', "
            f"got {dynamics_mode!r}"
        )
        raise TypeError(msg)
    if bound is None:
        msg = (
            f"{type(operator).__name__} missing {attr_name} for "
            f"dynamics_mode={dynamics_mode!r}"
        )
        raise TypeError(msg)
    return float(bound)


def cache_is_differentiable(cached: Tensor) -> bool:
    """Return whether a cached matrix may be used with the current gradient mode.

    A matrix assembled under ``torch.no_grad()``, for example during validation, carries
    no graph. Using it in a training step would cut the operator parameters off from the
    loss.

    Parameters
    ----------
    cached : Tensor
        Previously assembled matrix.

    Returns
    -------
    bool
        ``True`` when gradients are off or the cached matrix has a graph.
    """
    return not torch.is_grad_enabled() or cached.requires_grad


def strict_spectral_bound(max_spectral_radius: float) -> float:
    """Return the limit that eigenvalues stay strictly below.

    Parameters
    ----------
    max_spectral_radius : float
        Requested limit on the spectral radius.

    Returns
    -------
    float
        ``max_spectral_radius - 1e-4``, and never less than ``1e-4``.
    """
    return max(max_spectral_radius - STABILITY_EPS_MARGIN, STABILITY_EPS_MARGIN)


def skew_noise(like: Tensor, init_scale: float) -> Tensor:
    """Draw skew-symmetric Gaussian noise for a start near the identity.

    Used as ``K = exp(noise)`` in discrete time and ``L = noise`` in
    continuous time. The start is then a small random rotation whose
    eigenvalues lie exactly on the stability boundary. Unstructured noise
    would instead start the model with growing modes: ``I + sG`` has spectral
    radius near ``1 + s * sqrt(d)``.

    Parameters
    ----------
    like : Tensor
        Square matrix supplying shape, dtype, and device.
    init_scale : float
        Standard deviation of the off-diagonal entries.

    Returns
    -------
    Tensor
        Skew-symmetric matrix.
    """
    noise = torch.randn_like(like) * init_scale
    return (noise - noise.T) / 2**0.5


def coupling_noise(like: Tensor, init_scale: float) -> Tensor:
    """Draw noise for a coupling factor that starts near zero.

    Entries are scaled by ``1 / sqrt(d)`` so the operator norm stays near
    ``2 * init_scale`` whatever the latent width.

    Parameters
    ----------
    like : Tensor
        Factor supplying shape, dtype, and device.
    init_scale : float
        Target scale of the factor's norm.

    Returns
    -------
    Tensor
        Noise with the shape of ``like``.
    """
    return torch.randn_like(like) * init_scale / max(1, like.shape[-1]) ** 0.5


def cayley_orthogonal(skew_params: Tensor) -> Tensor:
    """Build an orthogonal matrix with the Cayley transform.

    Parameters
    ----------
    skew_params : Tensor
        Square parameter matrix; only its skew-symmetric part is used.

    Returns
    -------
    Tensor
        Orthogonal matrix with the same shape as ``skew_params``.
    """
    skew = 0.5 * (skew_params - skew_params.T)
    identity = torch.eye(skew.shape[0], device=skew.device, dtype=skew.dtype)
    return torch.linalg.solve(identity - skew, identity + skew)


def bounded_diagonal(raw: Tensor, max_radius: float) -> Tensor:
    """Map unconstrained parameters to a diagonal matrix with bounded entries.

    Parameters
    ----------
    raw : Tensor
        Unconstrained diagonal parameters with shape ``(latent_dim,)``.
    max_radius : float
        Maximum absolute value on the diagonal.

    Returns
    -------
    Tensor
        Diagonal matrix with entries in ``[-max_radius, max_radius]``.
    """
    values = torch.tanh(raw) * max_radius
    return torch.diag(values)


def strict_diagonal_values(raw: Tensor, max_spectral_radius: float) -> Tensor:
    """Map unconstrained parameters to eigenvalues strictly inside a bound.

    Parameters
    ----------
    raw : Tensor
        Unconstrained diagonal parameters with shape ``(latent_dim,)``.
    max_spectral_radius : float
        Requested limit on the spectral radius.

    Returns
    -------
    Tensor
        Values strictly inside ``(-max_spectral_radius, max_spectral_radius)``.
    """
    bound = strict_spectral_bound(max_spectral_radius)
    return torch.tanh(raw) * bound


def safe_diagonal_inverse(diag_values: Tensor) -> Tensor:
    """Return ``diag(1 / d_i)``, flooring tiny entries without changing their sign.

    Parameters
    ----------
    diag_values : Tensor
        Diagonal entries, of either sign.

    Returns
    -------
    Tensor
        Diagonal inverse. Entries smaller in magnitude than the floating-point epsilon
        are replaced by ``sign(d_i) * eps`` first.
    """
    eps = torch.finfo(diag_values.dtype).eps
    safe = torch.copysign(diag_values.abs().clamp_min(eps), diag_values)
    return torch.diag(1.0 / safe)


def build_stability_certificate(
    margin: Tensor,
    *,
    lyapunov_matrix: Tensor | None = None,
) -> StabilityCertificate:
    """Wrap a stability margin in a :class:`StabilityCertificate`.

    Parameters
    ----------
    margin : Tensor
        Distance to the stability limit; positive when stable.
    lyapunov_matrix : Tensor or None, optional
        Positive-definite matrix ``P`` of a Lyapunov function.

    Returns
    -------
    StabilityCertificate
        Certificate that holds both.
    """
    return StabilityCertificate(margin=margin, lyapunov_matrix=lyapunov_matrix)
