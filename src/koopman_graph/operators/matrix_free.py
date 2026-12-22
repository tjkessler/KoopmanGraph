"""Apply, invert, and analyze network operators without assembling the matrix.

The matrix ``K_eff`` of a network has ``(N·d)²`` entries. These functions only need
products with it, which cost about as much as one forward step. Operators with
``sparsity="distributed"`` use them. They run on one device; the name does not refer to
training on several.

A flat vector of length ``N·d`` stacks the node states, ``Z.reshape(-1)`` for ``Z`` with
shape ``(N, d)``. :func:`~koopman_graph.operators.flatten_node_latents` and
:func:`~koopman_graph.operators.unflatten_node_latents` convert between the two.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from koopman_graph import _linalg
from koopman_graph.graph_utils import (
    RELATION_NORMALIZATION_MODES,
    RelationNormalization,
    relation_normalized_adjacency_matvec,
)
from koopman_graph.graph_utils.topology import (
    hyperedge_normalized_adjacency_matvec,
    random_walk_normalized_adjacency_matvec,
    symmetric_normalized_adjacency_matvec,
)
from koopman_graph.operators.graph_types import (
    GRAPH_ADJACENCY_MODES,
    GraphAdjacency,
)
from koopman_graph.spectrum_types import KoopmanSpectrum, generator_mode_order

__all__ = [
    "DEFAULT_DISTRIBUTED_EIGREG_NUM_MODES",
    "DEFAULT_DISTRIBUTED_SPECTRUM_NUM_MODES",
    "DEFAULT_MATRIX_FREE_INVERSE_MAX_ITERS",
    "DEFAULT_MATRIX_FREE_INVERSE_TOL",
    "DEFAULT_MATRIX_FREE_SPECTRUM_TOL",
    "MatrixFreeInverseResult",
    "MatrixFreeSpectrumResult",
    "apply_k_eff_graph",
    "apply_k_eff_hetero",
    "apply_k_eff_hypergraph",
    "flatten_node_latents",
    "invert_k_eff_graph",
    "invert_k_eff_hetero",
    "invert_k_eff_hypergraph",
    "spectrum_k_eff_graph",
    "spectrum_k_eff_hetero",
    "spectrum_k_eff_hypergraph",
    "unflatten_node_latents",
]

DEFAULT_MATRIX_FREE_INVERSE_MAX_ITERS = 64
DEFAULT_MATRIX_FREE_INVERSE_TOL = 1e-6
DEFAULT_MATRIX_FREE_SPECTRUM_TOL = 1e-6
# Number of leading eigenvalues for sparsity="distributed".
DEFAULT_DISTRIBUTED_SPECTRUM_NUM_MODES = 8
DEFAULT_DISTRIBUTED_EIGREG_NUM_MODES = DEFAULT_DISTRIBUTED_SPECTRUM_NUM_MODES


@dataclass(frozen=True)
class MatrixFreeInverseResult:
    """Solution found by an ``invert_k_eff_*`` function.

    Attributes
    ----------
    solution : Tensor
        Solution with the shape of the right-hand side.
    residual_norm : Tensor
        Absolute residual ``||b - K_eff x||``.
    iterations : int
        Number of iterations.
    converged : bool
        Always ``True``; a solve that does not converge raises an error.
    """

    solution: Tensor
    residual_norm: Tensor
    iterations: int
    converged: bool


@dataclass(frozen=True)
class MatrixFreeSpectrumResult:
    """Leading eigenvalues found by a ``spectrum_k_eff_*`` function.

    Attributes
    ----------
    eigenvalues : Tensor
        Complex values with shape ``(num_modes,)``, largest magnitude first.
    num_modes : int
        Number of eigenvalues.
    residual_norms : Tensor
        Error ``||K v - λ v|| / ||v||`` of each eigenvalue, with shape ``(num_modes,)``.
    converged : bool
        Always ``True``; a computation that does not converge raises an error.
    eigenvectors : Tensor
        Unit eigenvectors as columns, with shape ``(N·d, num_modes)``. Entries are
        ordered node by node. For an eigenvalue that occurs several times, one vector of
        its eigenspace.
    """

    eigenvalues: Tensor
    num_modes: int
    residual_norms: Tensor
    converged: bool
    eigenvectors: Tensor


def leading_spectrum(
    result: MatrixFreeSpectrumResult, time_step: float | None
) -> KoopmanSpectrum:
    """Add growth rates and frequencies to leading eigenvalues.

    Parameters
    ----------
    result : MatrixFreeSpectrumResult
        Leading eigenvalues and eigenvectors of a network.
    time_step : float or None
        Time between snapshots. ``None`` if the eigenvalues belong to a generator.

    Returns
    -------
    KoopmanSpectrum
        Spectrum with ``num_modes`` modes, slowest decay first.

    Raises
    ------
    ValueError
        If ``time_step`` is not positive.
    """
    if time_step is not None and time_step <= 0:
        msg = f"time_step must be positive, got {time_step}"
        raise ValueError(msg)
    eigenvalues, eigenvectors = result.eigenvalues, result.eigenvectors
    if time_step is None:
        order = generator_mode_order(eigenvalues)
        eigenvalues, eigenvectors = eigenvalues[order], eigenvectors[:, order]
        growth_rates = eigenvalues.real
        frequencies = eigenvalues.imag / (2 * torch.pi)
    else:
        growth_rates = torch.log(eigenvalues.abs().clamp_min(1e-30)) / time_step
        frequencies = torch.angle(eigenvalues) / (2 * torch.pi * time_step)
    return KoopmanSpectrum(
        eigenvalues=eigenvalues,
        eigenvectors=eigenvectors,
        magnitudes=eigenvalues.abs(),
        growth_rates=growth_rates,
        frequencies=frequencies,
        time_step=1.0 if time_step is None else float(time_step),
        is_generator=time_step is None,
    )


def flatten_node_latents(z: Tensor) -> Tensor:
    """Stack node states into one vector.

    Parameters
    ----------
    z : Tensor
        Latent states with shape ``(num_nodes, latent_dim)``.

    Returns
    -------
    Tensor
        Vector with shape ``(num_nodes * latent_dim,)``.

    Raises
    ------
    ValueError
        If ``z`` does not have two dimensions.
    """
    if z.ndim != 2:
        msg = (
            "flatten_node_latents expects z with shape "
            f"(num_nodes, latent_dim), got {tuple(z.shape)}"
        )
        raise ValueError(msg)
    return z.reshape(-1)


def unflatten_node_latents(
    flat: Tensor,
    *,
    num_nodes: int,
    latent_dim: int,
) -> Tensor:
    """Split a vector into node states.

    Parameters
    ----------
    flat : Tensor
        Vector with shape ``(num_nodes * latent_dim,)``.
    num_nodes : int
        Number of nodes ``N``.
    latent_dim : int
        Width of the latent state.

    Returns
    -------
    Tensor
        Latent states with shape ``(num_nodes, latent_dim)``.

    Raises
    ------
    ValueError
        If a size is not positive or ``flat`` has the wrong length.
    """
    if num_nodes < 1:
        msg = f"num_nodes must be positive, got {num_nodes}"
        raise ValueError(msg)
    if latent_dim < 1:
        msg = f"latent_dim must be positive, got {latent_dim}"
        raise ValueError(msg)
    expected = num_nodes * latent_dim
    if flat.ndim != 1 or int(flat.numel()) != expected:
        msg = (
            "unflatten_node_latents expects flat with shape "
            f"({expected},), got {tuple(flat.shape)}"
        )
        raise ValueError(msg)
    return flat.reshape(num_nodes, latent_dim)


def _validate_square_factor(
    matrix: Tensor, *, name: str, latent_dim: int, num_nodes: int | None = None
) -> None:
    """Raise an error if a matrix does not have shape ``(d, d)``.

    Parameters
    ----------
    matrix : Tensor
        Matrix to check.
    name : str
        Name of the argument in the error message.
    latent_dim : int
        Expected size ``d``.
    num_nodes : int or None, optional
        If given, one matrix per node with shape ``(num_nodes, d, d)`` is also accepted.

    Raises
    ------
    ValueError
        If the shape is wrong.
    """
    expected = (latent_dim, latent_dim)
    if num_nodes is not None and matrix.shape == (num_nodes, *expected):
        return
    if matrix.shape != expected:
        msg = f"{name} must have shape {expected}, got {tuple(matrix.shape)}"
        raise ValueError(msg)


def _apply_factor(states: Tensor, factor: Tensor) -> Tensor:
    """Multiply every node state by a matrix.

    Parameters
    ----------
    states : Tensor
        Node states with shape ``(N, d)``.
    factor : Tensor
        One matrix with shape ``(d, d)``, or one per node with shape ``(N, d, d)``.

    Returns
    -------
    Tensor
        Node states with shape ``(N, d)``.
    """
    if factor.ndim == 2:
        return states @ factor.transpose(-2, -1)
    return torch.einsum("nab,nb->na", factor, states)


def apply_k_eff_graph(
    flat: Tensor,
    *,
    k_self: Tensor,
    k_nbr: Tensor,
    edge_index: Tensor,
    num_nodes: int,
    adjacency: GraphAdjacency = "symmetric",
    edge_weight: Tensor | None = None,
    k_bwd: Tensor | None = None,
) -> Tensor:
    """Multiply a vector by the matrix of a graph operator.

    This is one step of :class:`~koopman_graph.GraphKoopmanOperator` without control.

    Parameters
    ----------
    flat : Tensor
        Node states as a vector with shape ``(N·d,)``.
    k_self : Tensor
        Self matrix with shape ``(d, d)``, or one per node with shape ``(N, d, d)``.
    k_nbr : Tensor
        Neighbor matrix with shape ``(d, d)``, or one per node with shape
        ``(N, d, d)``.
    edge_index : Tensor
        Edge index with shape ``(2, num_edges)``.
    num_nodes : int
        Number of nodes ``N``.
    adjacency : {"symmetric", "random_walk", "dual_random_walk"}, optional
        How the adjacency is normalized. Default is ``"symmetric"``.
    edge_weight : Tensor or None, optional
        Edge weights with shape ``(num_edges,)``.
    k_bwd : Tensor or None, optional
        Backward neighbor matrix, required for ``"dual_random_walk"``.

    Returns
    -------
    Tensor
        Vector with shape ``(N·d,)``.

    Raises
    ------
    ValueError
        If a shape or ``adjacency`` is wrong, or ``k_bwd`` is missing.
    """
    if adjacency not in GRAPH_ADJACENCY_MODES:
        msg = (
            "adjacency must be one of "
            f"{sorted(GRAPH_ADJACENCY_MODES)}, got {adjacency!r}"
        )
        raise ValueError(msg)
    latent_dim = int(k_self.shape[-1])
    for name, factor in (("k_self", k_self), ("k_nbr", k_nbr)):
        _validate_square_factor(
            factor, name=name, latent_dim=latent_dim, num_nodes=num_nodes
        )
    z = unflatten_node_latents(flat, num_nodes=num_nodes, latent_dim=latent_dim)
    self_term = _apply_factor(z, k_self)

    if adjacency == "symmetric":
        neighbor = symmetric_normalized_adjacency_matvec(
            edge_index,
            z,
            edge_weight=edge_weight,
            num_nodes=num_nodes,
        )
        z_next = self_term + _apply_factor(neighbor, k_nbr)
        return flatten_node_latents(z_next)

    neighbor_fwd = random_walk_normalized_adjacency_matvec(
        edge_index,
        z,
        edge_weight=edge_weight,
        num_nodes=num_nodes,
        direction="forward",
    )
    z_next = self_term + _apply_factor(neighbor_fwd, k_nbr)
    if adjacency == "random_walk":
        return flatten_node_latents(z_next)
    if k_bwd is None:
        msg = "k_bwd is required when adjacency='dual_random_walk'"
        raise ValueError(msg)
    _validate_square_factor(k_bwd, name="k_bwd", latent_dim=latent_dim)
    neighbor_bwd = random_walk_normalized_adjacency_matvec(
        edge_index,
        z,
        edge_weight=edge_weight,
        num_nodes=num_nodes,
        direction="backward",
    )
    z_next = z_next + neighbor_bwd @ k_bwd.transpose(-2, -1)
    return flatten_node_latents(z_next)


def apply_k_eff_hetero(
    flat: Tensor,
    *,
    k_self: Tensor,
    k_relations: Sequence[Tensor],
    edge_indices: Sequence[Tensor],
    num_nodes: int,
    normalization: RelationNormalization = "rgcn_in_degree",
    edge_weights: Sequence[Tensor | None] | None = None,
) -> Tensor:
    """Multiply a vector by the matrix of an operator with several relations.

    This is one step of :class:`~koopman_graph.operators.HeteroGraphKoopmanOperator`
    without control, for node types of equal width::

        Z_next = Z @ K_self.T + sum_r (Â_r Z) @ K_r.T

    Parameters
    ----------
    flat : Tensor
        Node states as a vector with shape ``(N·d,)``.
    k_self : Tensor
        Self matrix with shape ``(d, d)``.
    k_relations : sequence of Tensor
        One matrix with shape ``(d, d)`` per relation.
    edge_indices : sequence of Tensor
        One edge index per relation, in the same order.
    num_nodes : int
        Number of nodes of all types together.
    normalization : {"rgcn_in_degree", "random_walk"}, optional
        How the adjacency of each relation is normalized. Default is
        ``"rgcn_in_degree"``.
    edge_weights : sequence of Tensor or None, optional
        One tensor of edge weights per relation.

    Returns
    -------
    Tensor
        Vector with shape ``(N·d,)``.

    Raises
    ------
    ValueError
        If a shape, the number of relations, or ``normalization`` is wrong.
    """
    if normalization not in RELATION_NORMALIZATION_MODES:
        msg = (
            "normalization must be one of "
            f"{sorted(RELATION_NORMALIZATION_MODES)}, got {normalization!r}"
        )
        raise ValueError(msg)
    latent_dim = int(k_self.shape[0])
    _validate_square_factor(k_self, name="k_self", latent_dim=latent_dim)
    num_relations = len(k_relations)
    if num_relations < 1:
        msg = "k_relations must contain at least one relation factor"
        raise ValueError(msg)
    if len(edge_indices) != num_relations:
        msg = (
            f"edge_indices length ({len(edge_indices)}) must match "
            f"k_relations length ({num_relations})"
        )
        raise ValueError(msg)
    if edge_weights is None:
        weights: list[Tensor | None] = [None] * num_relations
    else:
        if len(edge_weights) != num_relations:
            msg = (
                f"edge_weights length ({len(edge_weights)}) must match "
                f"k_relations length ({num_relations})"
            )
            raise ValueError(msg)
        weights = list(edge_weights)

    for idx, k_rel in enumerate(k_relations):
        _validate_square_factor(
            k_rel,
            name=f"k_relations[{idx}]",
            latent_dim=latent_dim,
        )

    z = unflatten_node_latents(flat, num_nodes=num_nodes, latent_dim=latent_dim)
    z_next = z @ k_self.transpose(-2, -1)
    for relation_idx, edge_index in enumerate(edge_indices):
        aggregated = relation_normalized_adjacency_matvec(
            edge_index,
            z,
            edge_weight=weights[relation_idx],
            num_nodes=num_nodes,
            normalization=normalization,
        )
        z_next = z_next + aggregated @ k_relations[relation_idx].transpose(-2, -1)
    return flatten_node_latents(z_next)


def _invert_square_factor(matrix: Tensor) -> Tensor:
    """Invert the self matrix, or raise an error if it is singular.

    Parameters
    ----------
    matrix : Tensor
        Matrix with shape ``(d, d)``.

    Returns
    -------
    Tensor
        Inverse with the same shape.

    Raises
    ------
    ValueError
        If ``matrix`` is not square or is singular.
    """
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        msg = (
            "_invert_square_factor expects a square 2-D matrix, "
            f"got shape {tuple(matrix.shape)}"
        )
        raise ValueError(msg)
    try:
        return torch.linalg.inv(matrix)
    except RuntimeError as exc:
        msg = "k_self is singular; matrix-free inverse preconditioner failed"
        raise ValueError(msg) from exc


def _apply_self_preconditioner(
    flat: Tensor,
    k_self_inv: Tensor,
    *,
    num_nodes: int,
    latent_dim: int,
) -> Tensor:
    """Multiply every node state by the inverse self matrix.

    Parameters
    ----------
    flat : Tensor
        Vector with shape ``(N·d,)``.
    k_self_inv : Tensor
        Inverse self matrix with shape ``(d, d)``.
    num_nodes : int
        Number of nodes ``N``.
    latent_dim : int
        Width of the latent state.

    Returns
    -------
    Tensor
        Vector with shape ``(N·d,)``.
    """
    z = unflatten_node_latents(flat, num_nodes=num_nodes, latent_dim=latent_dim)
    return flatten_node_latents(z @ k_self_inv.transpose(-2, -1))


def _richardson_invert(
    apply_k: Callable[[Tensor], Tensor],
    apply_m_inv: Callable[[Tensor], Tensor],
    rhs: Tensor,
    *,
    max_iters: int,
    tol: float,
    x0: Tensor | None,
) -> MatrixFreeInverseResult:
    """Solve ``K x = b`` by the iteration ``x ← x + M^{-1}(b - K x)``.

    Parameters
    ----------
    apply_k : callable
        Function that returns ``K x``.
    apply_m_inv : callable
        Function that returns ``M^{-1} x``.
    rhs : Tensor
        Right-hand side ``b``.
    max_iters : int
        Largest number of iterations.
    tol : float
        Relative residual at which to stop, or absolute if ``b`` is zero.
    x0 : Tensor or None
        Starting point. Default is zero.

    Returns
    -------
    MatrixFreeInverseResult
        Solution and its residual.

    Raises
    ------
    ValueError
        If an argument is invalid, or the residual is above ``tol`` after ``max_iters``
        iterations.
    """
    if max_iters < 1:
        msg = f"max_iters must be positive, got {max_iters}"
        raise ValueError(msg)
    if tol <= 0.0:
        msg = f"tol must be positive, got {tol}"
        raise ValueError(msg)
    if rhs.ndim != 1:
        msg = f"rhs must be a 1-D flat vector, got shape {tuple(rhs.shape)}"
        raise ValueError(msg)

    x = torch.zeros_like(rhs) if x0 is None else x0
    if x.shape != rhs.shape:
        msg = f"x0 must have shape {tuple(rhs.shape)}, got {tuple(x.shape)}"
        raise ValueError(msg)

    rhs_norm = float(torch.linalg.vector_norm(rhs).detach())
    residual = rhs - apply_k(x)
    residual_norm = torch.linalg.vector_norm(residual)
    denom = rhs_norm if rhs_norm > 0.0 else 1.0
    if float(residual_norm.detach()) / denom <= tol:
        return MatrixFreeInverseResult(
            solution=x,
            residual_norm=residual_norm,
            iterations=0,
            converged=True,
        )

    for iteration in range(1, max_iters + 1):
        x = x + apply_m_inv(residual)
        residual = rhs - apply_k(x)
        residual_norm = torch.linalg.vector_norm(residual)
        if float(residual_norm.detach()) / denom <= tol:
            return MatrixFreeInverseResult(
                solution=x,
                residual_norm=residual_norm,
                iterations=iteration,
                converged=True,
            )

    msg = (
        "matrix-free Richardson inverse failed to converge within "
        f"max_iters={max_iters} (tol={tol}, "
        f"residual_norm={float(residual_norm.detach())}, "
        f"rhs_norm={rhs_norm})"
    )
    raise ValueError(msg)


def invert_k_eff_graph(
    rhs: Tensor,
    *,
    k_self: Tensor,
    k_nbr: Tensor,
    edge_index: Tensor,
    num_nodes: int,
    adjacency: GraphAdjacency = "symmetric",
    edge_weight: Tensor | None = None,
    k_bwd: Tensor | None = None,
    max_iters: int = DEFAULT_MATRIX_FREE_INVERSE_MAX_ITERS,
    tol: float = DEFAULT_MATRIX_FREE_INVERSE_TOL,
    x0: Tensor | None = None,
) -> MatrixFreeInverseResult:
    """Solve ``K_eff x = b`` for a graph operator by iteration.

    Each iteration inverts the self matrix and corrects for the neighbors. It converges
    when the coupling is weak compared with ``K_self``. If it does not, assemble the
    matrix (``GraphKoopmanOperator(sparsity="dense")``).

    Parameters
    ----------
    rhs : Tensor
        Right-hand side ``b`` with shape ``(N·d,)``.
    k_self, k_nbr : Tensor
        Self and neighbor matrices with shape ``(d, d)``.
    edge_index : Tensor
        Edge index with shape ``(2, num_edges)``.
    num_nodes : int
        Number of nodes ``N``.
    adjacency : {"symmetric", "random_walk", "dual_random_walk"}, optional
        How the adjacency is normalized. Default is ``"symmetric"``.
    edge_weight : Tensor or None, optional
        Edge weights with shape ``(num_edges,)``.
    k_bwd : Tensor or None, optional
        Backward neighbor matrix, required for ``"dual_random_walk"``.
    max_iters : int, optional
        Largest number of iterations. Default is ``64``.
    tol : float, optional
        Relative residual at which to stop. Default is ``1e-6``.
    x0 : Tensor or None, optional
        Starting point. Default is zero.

    Returns
    -------
    MatrixFreeInverseResult
        Solution and its residual.

    Raises
    ------
    ValueError
        If an argument is invalid, ``k_self`` is singular, or the iteration does not
        converge.
    """
    latent_dim = int(k_self.shape[0])
    _validate_square_factor(k_self, name="k_self", latent_dim=latent_dim)
    k_self_inv = _invert_square_factor(k_self)

    def _apply_k(flat: Tensor) -> Tensor:
        """Return ``K_eff`` times a vector.

        Parameters
        ----------
        flat : Tensor
            Vector with shape ``(N·d,)``.

        Returns
        -------
        Tensor
            Vector with shape ``(N·d,)``.
        """
        return apply_k_eff_graph(
            flat,
            k_self=k_self,
            k_nbr=k_nbr,
            edge_index=edge_index,
            num_nodes=num_nodes,
            adjacency=adjacency,
            edge_weight=edge_weight,
            k_bwd=k_bwd,
        )

    def _apply_m_inv(flat: Tensor) -> Tensor:
        """Multiply every node state by the inverse self matrix.

        Parameters
        ----------
        flat : Tensor
            Vector with shape ``(N·d,)``.

        Returns
        -------
        Tensor
            Vector with shape ``(N·d,)``.
        """
        return _apply_self_preconditioner(
            flat,
            k_self_inv,
            num_nodes=num_nodes,
            latent_dim=latent_dim,
        )

    return _richardson_invert(
        _apply_k,
        _apply_m_inv,
        rhs,
        max_iters=max_iters,
        tol=tol,
        x0=x0,
    )


def invert_k_eff_hetero(
    rhs: Tensor,
    *,
    k_self: Tensor,
    k_relations: Sequence[Tensor],
    edge_indices: Sequence[Tensor],
    num_nodes: int,
    normalization: RelationNormalization = "rgcn_in_degree",
    edge_weights: Sequence[Tensor | None] | None = None,
    max_iters: int = DEFAULT_MATRIX_FREE_INVERSE_MAX_ITERS,
    tol: float = DEFAULT_MATRIX_FREE_INVERSE_TOL,
    x0: Tensor | None = None,
) -> MatrixFreeInverseResult:
    """Solve ``K_eff x = b`` for an operator with several relations by iteration.

    Same method and limits as :func:`~koopman_graph.operators.invert_k_eff_graph`.

    Parameters
    ----------
    rhs : Tensor
        Right-hand side ``b`` with shape ``(N·d,)``.
    k_self : Tensor
        Self matrix with shape ``(d, d)``.
    k_relations : sequence of Tensor
        One matrix with shape ``(d, d)`` per relation.
    edge_indices : sequence of Tensor
        One edge index per relation, in the same order.
    num_nodes : int
        Number of nodes of all types together.
    normalization : {"rgcn_in_degree", "random_walk"}, optional
        How the adjacency of each relation is normalized. Default is
        ``"rgcn_in_degree"``.
    edge_weights : sequence of Tensor or None, optional
        One tensor of edge weights per relation.
    max_iters : int, optional
        Largest number of iterations. Default is ``64``.
    tol : float, optional
        Relative residual at which to stop. Default is ``1e-6``.
    x0 : Tensor or None, optional
        Starting point. Default is zero.

    Returns
    -------
    MatrixFreeInverseResult
        Solution and its residual.

    Raises
    ------
    ValueError
        If an argument is invalid, ``k_self`` is singular, or the iteration does not
        converge.
    """
    latent_dim = int(k_self.shape[0])
    _validate_square_factor(k_self, name="k_self", latent_dim=latent_dim)
    k_self_inv = _invert_square_factor(k_self)

    def _apply_k(flat: Tensor) -> Tensor:
        """Return ``K_eff`` times a vector.

        Parameters
        ----------
        flat : Tensor
            Vector with shape ``(N·d,)``.

        Returns
        -------
        Tensor
            Vector with shape ``(N·d,)``.
        """
        return apply_k_eff_hetero(
            flat,
            k_self=k_self,
            k_relations=k_relations,
            edge_indices=edge_indices,
            num_nodes=num_nodes,
            normalization=normalization,
            edge_weights=edge_weights,
        )

    def _apply_m_inv(flat: Tensor) -> Tensor:
        """Multiply every node state by the inverse self matrix.

        Parameters
        ----------
        flat : Tensor
            Vector with shape ``(N·d,)``.

        Returns
        -------
        Tensor
            Vector with shape ``(N·d,)``.
        """
        return _apply_self_preconditioner(
            flat,
            k_self_inv,
            num_nodes=num_nodes,
            latent_dim=latent_dim,
        )

    return _richardson_invert(
        _apply_k,
        _apply_m_inv,
        rhs,
        max_iters=max_iters,
        tol=tol,
        x0=x0,
    )


_MAX_KRYLOV_DIMENSION = 640


def _default_ncv(dim: int, num_modes: int) -> int:
    """Return the default number of Arnoldi basis vectors.

    Parameters
    ----------
    dim : int
        Number of rows ``N·d``.
    num_modes : int
        Number of eigenvalues.

    Returns
    -------
    int
        ``min(dim, max(2 * num_modes + 2, 20))``.
    """
    return min(dim, max(2 * num_modes + 2, 20))


class _NotConvergedError(ValueError):
    """The Krylov space is too small for the requested eigenvalues."""


def _converged_arnoldi_eigs(
    apply_k: Callable[[Tensor], Tensor],
    dim: int,
    *,
    ncv: int,
    grow: bool,
    **options: Any,
) -> MatrixFreeSpectrumResult:
    """Compute leading eigenvalues, with more basis vectors if needed.

    Parameters
    ----------
    apply_k : callable
        Function that returns ``K x``.
    dim : int
        Number of rows of ``K``.
    ncv : int
        Number of basis vectors to start with.
    grow : bool
        Whether to double ``ncv`` until the eigenvalues converge.
    **options
        Remaining arguments of :func:`_arnoldi_eigs`.

    Returns
    -------
    MatrixFreeSpectrumResult
        Leading eigenvalues.

    Raises
    ------
    ValueError
        If the modes do not converge.

    Notes
    -----
    One starting vector finds each distinct eigenvalue once, so repeated eigenvalues,
    common on symmetric graphs, are listed once.
    """
    limit = min(dim, _MAX_KRYLOV_DIMENSION)
    while True:
        try:
            return _arnoldi_eigs(apply_k, dim, ncv=ncv, **options)
        except _NotConvergedError:
            if not grow or ncv >= limit:
                raise
        ncv = min(2 * ncv, limit)


def _arnoldi_eigs(
    apply_k: Callable[[Tensor], Tensor],
    dim: int,
    *,
    num_modes: int,
    tol: float,
    ncv: int,
    seed: int,
    device: torch.device,
    dtype: torch.dtype,
) -> MatrixFreeSpectrumResult:
    """Compute the eigenvalues of largest magnitude by Arnoldi iteration.

    Parameters
    ----------
    apply_k : callable
        Function that returns ``K x`` for a real vector of length ``dim``.
    dim : int
        Number of rows of ``K``.
    num_modes : int
        Number of eigenvalues to return.
    tol : float
        Accepted error of each eigenvalue.
    ncv : int
        Number of basis vectors, from ``num_modes`` to ``dim``.
    seed : int
        Seed of the random starting vector.
    device : torch.device
        Device of the computation.
    dtype : torch.dtype
        Real type in which ``K`` is applied.

    Returns
    -------
    MatrixFreeSpectrumResult
        Leading eigenvalues and their errors.

    Raises
    ------
    ValueError
        If ``dim``, ``num_modes``, ``tol``, or ``ncv`` is out of range.
    _NotConvergedError
        If fewer than ``num_modes`` eigenvalues converge. This is a ``ValueError``.
    """
    if dim < 1:
        msg = f"dim must be positive, got {dim}"
        raise ValueError(msg)
    if num_modes < 1 or num_modes > dim:
        msg = f"num_modes must be in [1, {dim}], got {num_modes}"
        raise ValueError(msg)
    if tol <= 0.0:
        msg = f"tol must be positive, got {tol}"
        raise ValueError(msg)
    if ncv < num_modes or ncv > dim:
        msg = f"ncv must be in [{num_modes}, {dim}], got {ncv}"
        raise ValueError(msg)

    # Orthogonalize in double precision. Products with K run in the caller's type.
    work_dtype = torch.float64
    complex_dtype = torch.complex128
    out_complex = torch.complex128 if dtype == torch.float64 else torch.complex64

    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    v0 = torch.randn(dim, generator=generator, dtype=work_dtype)
    # Apple GPUs lack double precision, so the basis then stays on the CPU.
    work_device = torch.device("cpu") if device.type == "mps" else device
    v0 = v0.to(device=work_device)
    v0 = v0 / torch.linalg.vector_norm(v0)

    def _apply_work(flat64: Tensor) -> Tensor:
        """Return ``K`` times a double-precision vector.

        Parameters
        ----------
        flat64 : Tensor
            Vector with shape ``(dim,)``.

        Returns
        -------
        Tensor
            Product, converted back to double precision.
        """
        product = apply_k(flat64.to(dtype=dtype).to(device=device))
        return product.to(device=work_device).to(dtype=work_dtype)

    # V[:, j] is the j-th basis vector. H has shape (ncv + 1, ncv).
    columns = [v0]
    zero = torch.zeros((), dtype=work_dtype, device=work_device)
    entries: list[list[Tensor]] = []

    krylov = ncv
    for col in range(ncv):
        w = _apply_work(columns[col])
        coefficients = [zero] * (col + 1)
        for _ in range(2):  # The second pass is for accuracy.
            for row in range(col + 1):
                coeff = torch.dot(columns[row], w)
                coefficients[row] = coefficients[row] + coeff
                w = w - coeff * columns[row]
        beta = torch.linalg.vector_norm(w)
        entries.append([*coefficients, beta])
        if float(beta.detach()) <= tol * max(
            1.0, float(torch.linalg.vector_norm(columns[col]).detach())
        ):
            krylov = col + 1
            break
        if col + 1 < ncv:
            columns.append(w / beta)

    h_square = torch.stack(
        [torch.stack((entries[c] + [zero] * krylov)[:krylov]) for c in range(krylov)],
        dim=1,
    )
    eigvals_h, eigvecs_h = _linalg.eig(h_square.to(complex_dtype))
    # Approximate eigenvectors V_m @ y.
    v_m = torch.stack(columns[:krylov], dim=1).to(complex_dtype)
    ritz_vectors = v_m @ eigvecs_h

    residuals: list[Tensor] = []
    for index in range(krylov):
        lam = eigvals_h[index]
        ritz_vec = ritz_vectors[:, index]
        real_part = _apply_work(ritz_vec.real)
        imag_part = _apply_work(ritz_vec.imag)
        k_ritz = torch.complex(real_part, imag_part)
        resid = torch.linalg.vector_norm(k_ritz - lam * ritz_vec)
        scale = torch.linalg.vector_norm(ritz_vec)
        residuals.append(resid / scale.clamp_min(1e-30))

    residual_tensor = torch.stack(residuals)
    # Sort by |λ|, then Re λ, then Im λ, all descending. Rounding |λ| keeps
    # conjugate pairs together.
    order = sorted(
        range(krylov),
        key=lambda i: (
            -round(float(eigvals_h[i].abs().detach()), 10),
            -round(float(eigvals_h[i].real.detach()), 10),
            -float(eigvals_h[i].imag.detach()),
        ),
    )
    order_t = torch.tensor(order, device=eigvals_h.device, dtype=torch.long)
    eigvals_sorted = eigvals_h[order_t]
    resid_sorted = residual_tensor[order_t]

    # Every leading value must have converged. Skipping one that has not would report
    # a smaller eigenvalue as the leading one.
    converged = int((resid_sorted[:num_modes] <= tol).long().cumprod(0).sum())
    if converged < num_modes:
        msg = (
            f"matrix-free Arnoldi spectrum found only {converged} of {num_modes} "
            f"modes within tol={tol} (ncv={ncv}, krylov={krylov}); pass a larger "
            "ncv or fewer num_modes"
        )
        raise _NotConvergedError(msg)

    eigenvalues = eigvals_sorted[:num_modes].to(dtype=out_complex)
    residual_norms = resid_sorted[:num_modes].to(dtype=work_dtype)
    if dtype != torch.float64:
        residual_norms = residual_norms.to(dtype=torch.float32)
    return MatrixFreeSpectrumResult(
        eigenvalues=eigenvalues,
        num_modes=num_modes,
        residual_norms=residual_norms,
        converged=True,
        eigenvectors=ritz_vectors[:, order_t[:num_modes]].to(dtype=out_complex),
    )


def spectrum_k_eff_graph(
    *,
    k_self: Tensor,
    k_nbr: Tensor,
    edge_index: Tensor,
    num_nodes: int,
    num_modes: int,
    adjacency: GraphAdjacency = "symmetric",
    edge_weight: Tensor | None = None,
    k_bwd: Tensor | None = None,
    tol: float = DEFAULT_MATRIX_FREE_SPECTRUM_TOL,
    ncv: int | None = None,
    max_arnoldi: int | None = None,
    seed: int = 0,
) -> MatrixFreeSpectrumResult:
    """Return the eigenvalues of largest magnitude of a graph operator.

    Uses Arnoldi iteration, which needs only products with the matrix. An eigenvalue
    that occurs several times, as is common on symmetric graphs, is listed once.

    Parameters
    ----------
    k_self, k_nbr : Tensor
        Self and neighbor matrices with shape ``(d, d)``, or one per node with shape
        ``(N, d, d)``.
    edge_index : Tensor
        Edge index with shape ``(2, num_edges)``.
    num_nodes : int
        Number of nodes ``N``.
    num_modes : int
        Number of eigenvalues to return.
    adjacency : {"symmetric", "random_walk", "dual_random_walk"}, optional
        How the adjacency is normalized. Default is ``"symmetric"``.
    edge_weight : Tensor or None, optional
        Edge weights with shape ``(num_edges,)``.
    k_bwd : Tensor or None, optional
        Backward neighbor matrix, required for ``"dual_random_walk"``.
    tol : float, optional
        Accepted error of each eigenvalue. Default is ``1e-6``.
    ncv : int or None, optional
        Number of basis vectors, which sets memory and accuracy. By default it starts at
        ``min(N·d, max(2 * num_modes + 2, 20))`` and doubles, up to ``min(N·d, 640)``,
        until the eigenvalues converge.
    max_arnoldi : int or None, optional
        Another name for ``ncv``. If both are given they must agree.
    seed : int, optional
        Seed of the random starting vector. Default is ``0``.

    Returns
    -------
    MatrixFreeSpectrumResult
        Eigenvalues and their errors.

    Raises
    ------
    ValueError
        If an argument is invalid or the eigenvalues do not converge.
    """
    latent_dim = int(k_self.shape[-1])
    dim = num_nodes * latent_dim
    resolved_ncv = _default_ncv(dim, num_modes) if ncv is None else int(ncv)
    if max_arnoldi is not None:
        if ncv is not None and int(max_arnoldi) != resolved_ncv:
            msg = (
                "max_arnoldi and ncv must agree when both are provided; "
                f"got max_arnoldi={max_arnoldi}, ncv={ncv}"
            )
            raise ValueError(msg)
        resolved_ncv = int(max_arnoldi)

    def _apply_k(flat: Tensor) -> Tensor:
        """Return ``K_eff`` times a vector.

        Parameters
        ----------
        flat : Tensor
            Vector with shape ``(N·d,)``.

        Returns
        -------
        Tensor
            Vector with shape ``(N·d,)``.
        """
        return apply_k_eff_graph(
            flat,
            k_self=k_self,
            k_nbr=k_nbr,
            edge_index=edge_index,
            num_nodes=num_nodes,
            adjacency=adjacency,
            edge_weight=edge_weight,
            k_bwd=k_bwd,
        )

    return _converged_arnoldi_eigs(
        _apply_k,
        dim,
        num_modes=num_modes,
        tol=tol,
        ncv=resolved_ncv,
        grow=ncv is None and max_arnoldi is None,
        seed=seed,
        device=k_self.device,
        dtype=k_self.dtype if k_self.is_floating_point() else torch.float32,
    )


def spectrum_k_eff_hetero(
    *,
    k_self: Tensor,
    k_relations: Sequence[Tensor],
    edge_indices: Sequence[Tensor],
    num_nodes: int,
    num_modes: int,
    normalization: RelationNormalization = "rgcn_in_degree",
    edge_weights: Sequence[Tensor | None] | None = None,
    tol: float = DEFAULT_MATRIX_FREE_SPECTRUM_TOL,
    ncv: int | None = None,
    max_arnoldi: int | None = None,
    seed: int = 0,
) -> MatrixFreeSpectrumResult:
    """Return the eigenvalues of largest magnitude for several relations.

    Same method as :func:`~koopman_graph.operators.spectrum_k_eff_graph`.

    Parameters
    ----------
    k_self : Tensor
        Self matrix with shape ``(d, d)``.
    k_relations : sequence of Tensor
        One matrix with shape ``(d, d)`` per relation.
    edge_indices : sequence of Tensor
        One edge index per relation, in the same order.
    num_nodes : int
        Number of nodes of all types together.
    num_modes : int
        Number of eigenvalues to return.
    normalization : {"rgcn_in_degree", "random_walk"}, optional
        How the adjacency of each relation is normalized. Default is
        ``"rgcn_in_degree"``.
    edge_weights : sequence of Tensor or None, optional
        One tensor of edge weights per relation.
    tol : float, optional
        Accepted error of each eigenvalue. Default is ``1e-6``.
    ncv : int or None, optional
        Number of basis vectors. By default it grows until the eigenvalues converge, up
        to ``min(N·d, 640)``.
    max_arnoldi : int or None, optional
        Another name for ``ncv``. If both are given they must agree.
    seed : int, optional
        Seed of the random starting vector. Default is ``0``.

    Returns
    -------
    MatrixFreeSpectrumResult
        Eigenvalues and their errors.

    Raises
    ------
    ValueError
        If an argument is invalid or the eigenvalues do not converge.
    """
    latent_dim = int(k_self.shape[0])
    dim = num_nodes * latent_dim
    resolved_ncv = _default_ncv(dim, num_modes) if ncv is None else int(ncv)
    if max_arnoldi is not None:
        if ncv is not None and int(max_arnoldi) != resolved_ncv:
            msg = (
                "max_arnoldi and ncv must agree when both are provided; "
                f"got max_arnoldi={max_arnoldi}, ncv={ncv}"
            )
            raise ValueError(msg)
        resolved_ncv = int(max_arnoldi)

    def _apply_k(flat: Tensor) -> Tensor:
        """Return ``K_eff`` times a vector.

        Parameters
        ----------
        flat : Tensor
            Vector with shape ``(N·d,)``.

        Returns
        -------
        Tensor
            Vector with shape ``(N·d,)``.
        """
        return apply_k_eff_hetero(
            flat,
            k_self=k_self,
            k_relations=k_relations,
            edge_indices=edge_indices,
            num_nodes=num_nodes,
            normalization=normalization,
            edge_weights=edge_weights,
        )

    return _converged_arnoldi_eigs(
        _apply_k,
        dim,
        num_modes=num_modes,
        tol=tol,
        ncv=resolved_ncv,
        grow=ncv is None and max_arnoldi is None,
        seed=seed,
        device=k_self.device,
        dtype=k_self.dtype if k_self.is_floating_point() else torch.float32,
    )


def apply_k_eff_hypergraph(
    flat: Tensor,
    *,
    k_self: Tensor,
    k_hedge: Tensor,
    hyperedge_index: Tensor,
    num_nodes: int,
    hyperedge_weight: Tensor | None = None,
) -> Tensor:
    """Multiply a vector by the matrix of a hypergraph operator.

    This is one step of :class:`~koopman_graph.HypergraphKoopmanOperator` with
    ``incidence_mode="zhou_symmetric"`` and without control.

    Parameters
    ----------
    flat : Tensor
        Node states as a vector with shape ``(N·d,)``.
    k_self, k_hedge : Tensor
        Self and hyperedge matrices with shape ``(d, d)``.
    hyperedge_index : Tensor
        Pairs of node and hyperedge with shape ``(2, nnz)``.
    num_nodes : int
        Number of nodes ``N``.
    hyperedge_weight : Tensor or None, optional
        Weights with shape ``(num_hyperedges,)``.

    Returns
    -------
    Tensor
        Vector with shape ``(N·d,)``.

    Raises
    ------
    ValueError
        If a shape is wrong.
    """
    latent_dim = int(k_self.shape[0])
    _validate_square_factor(k_self, name="k_self", latent_dim=latent_dim)
    _validate_square_factor(k_hedge, name="k_hedge", latent_dim=latent_dim)
    z = unflatten_node_latents(flat, num_nodes=num_nodes, latent_dim=latent_dim)
    coupled = hyperedge_normalized_adjacency_matvec(
        hyperedge_index,
        z,
        hyperedge_weight=hyperedge_weight,
        num_nodes=num_nodes,
    )
    z_next = z @ k_self.transpose(-2, -1) + coupled @ k_hedge.transpose(-2, -1)
    return flatten_node_latents(z_next)


def invert_k_eff_hypergraph(
    rhs: Tensor,
    *,
    k_self: Tensor,
    k_hedge: Tensor,
    hyperedge_index: Tensor,
    num_nodes: int,
    hyperedge_weight: Tensor | None = None,
    max_iters: int = DEFAULT_MATRIX_FREE_INVERSE_MAX_ITERS,
    tol: float = DEFAULT_MATRIX_FREE_INVERSE_TOL,
    x0: Tensor | None = None,
) -> MatrixFreeInverseResult:
    """Solve ``K_eff x = b`` for a hypergraph operator by iteration.

    Same method and limits as :func:`~koopman_graph.operators.invert_k_eff_graph`.

    Parameters
    ----------
    rhs : Tensor
        Right-hand side ``b`` with shape ``(N·d,)``.
    k_self, k_hedge : Tensor
        Self and hyperedge matrices with shape ``(d, d)``.
    hyperedge_index : Tensor
        Pairs of node and hyperedge with shape ``(2, nnz)``.
    num_nodes : int
        Number of nodes ``N``.
    hyperedge_weight : Tensor or None, optional
        Weights with shape ``(num_hyperedges,)``.
    max_iters, tol, x0
        As in :func:`~koopman_graph.operators.invert_k_eff_graph`.

    Returns
    -------
    MatrixFreeInverseResult
        Solution and its residual.

    Raises
    ------
    ValueError
        If an argument is invalid, ``k_self`` is singular, or the iteration does not
        converge.
    """
    latent_dim = int(k_self.shape[0])
    k_self_inv = _invert_square_factor(k_self)

    def _apply_k(flat: Tensor) -> Tensor:
        """Return ``K_eff`` times a vector.

        Parameters
        ----------
        flat : Tensor
            Vector with shape ``(N·d,)``.

        Returns
        -------
        Tensor
            Vector with shape ``(N·d,)``.
        """
        return apply_k_eff_hypergraph(
            flat,
            k_self=k_self,
            k_hedge=k_hedge,
            hyperedge_index=hyperedge_index,
            num_nodes=num_nodes,
            hyperedge_weight=hyperedge_weight,
        )

    def _apply_m_inv(flat: Tensor) -> Tensor:
        """Multiply every node state by the inverse self matrix.

        Parameters
        ----------
        flat : Tensor
            Vector with shape ``(N·d,)``.

        Returns
        -------
        Tensor
            Vector with shape ``(N·d,)``.
        """
        return _apply_self_preconditioner(
            flat,
            k_self_inv,
            num_nodes=num_nodes,
            latent_dim=latent_dim,
        )

    return _richardson_invert(
        _apply_k,
        _apply_m_inv,
        rhs,
        max_iters=max_iters,
        tol=tol,
        x0=x0,
    )


def spectrum_k_eff_hypergraph(
    *,
    k_self: Tensor,
    k_hedge: Tensor,
    hyperedge_index: Tensor,
    num_nodes: int,
    num_modes: int,
    hyperedge_weight: Tensor | None = None,
    tol: float = DEFAULT_MATRIX_FREE_SPECTRUM_TOL,
    ncv: int | None = None,
    seed: int = 0,
) -> MatrixFreeSpectrumResult:
    """Return the eigenvalues of largest magnitude of a hypergraph operator.

    Same method as :func:`~koopman_graph.operators.spectrum_k_eff_graph`.

    Parameters
    ----------
    k_self, k_hedge : Tensor
        Self and hyperedge matrices with shape ``(d, d)``.
    hyperedge_index : Tensor
        Pairs of node and hyperedge with shape ``(2, nnz)``.
    num_nodes : int
        Number of nodes ``N``.
    num_modes : int
        Number of eigenvalues to return.
    hyperedge_weight : Tensor or None, optional
        Weights with shape ``(num_hyperedges,)``.
    tol, ncv, seed
        As in :func:`~koopman_graph.operators.spectrum_k_eff_graph`.

    Returns
    -------
    MatrixFreeSpectrumResult
        Eigenvalues and their errors.

    Raises
    ------
    ValueError
        If an argument is invalid or the eigenvalues do not converge.
    """
    latent_dim = int(k_self.shape[0])
    dim = num_nodes * latent_dim
    resolved_ncv = _default_ncv(dim, num_modes) if ncv is None else int(ncv)

    def _apply_k(flat: Tensor) -> Tensor:
        """Return ``K_eff`` times a vector.

        Parameters
        ----------
        flat : Tensor
            Vector with shape ``(N·d,)``.

        Returns
        -------
        Tensor
            Vector with shape ``(N·d,)``.
        """
        return apply_k_eff_hypergraph(
            flat,
            k_self=k_self,
            k_hedge=k_hedge,
            hyperedge_index=hyperedge_index,
            num_nodes=num_nodes,
            hyperedge_weight=hyperedge_weight,
        )

    return _converged_arnoldi_eigs(
        _apply_k,
        dim,
        num_modes=num_modes,
        tol=tol,
        ncv=resolved_ncv,
        grow=ncv is None,
        seed=seed,
        device=k_self.device,
        dtype=k_self.dtype if k_self.is_floating_point() else torch.float32,
    )
