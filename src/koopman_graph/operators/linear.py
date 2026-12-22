"""Graph operators as linear maps that are applied without being assembled.

Use them for networks whose ``N·d × N·d`` matrix does not fit in memory.
:class:`~koopman_graph.operators.MatrixFreeGraphLinearOperator` covers one self and one
neighbor matrix, :class:`~koopman_graph.operators.PolynomialGraphLinearOperator` several
hops. Both use the symmetric normalization, which is meant for undirected graphs with
non-negative weights. They work on vectors of length ``N·d`` that stack the node states.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import torch
from torch import Tensor

from koopman_graph.graph_utils import (
    dense_symmetric_normalized_adjacency,
    symmetric_normalized_adjacency_matvec,
)
from koopman_graph.graph_utils.topology import (
    symmetric_normalized_adjacency_edge_weights,
)
from koopman_graph.operators.matrix_free import (
    DEFAULT_MATRIX_FREE_INVERSE_MAX_ITERS,
    DEFAULT_MATRIX_FREE_INVERSE_TOL,
    DEFAULT_MATRIX_FREE_SPECTRUM_TOL,
    _apply_self_preconditioner,
    _converged_arnoldi_eigs,
    _invert_square_factor,
    _richardson_invert,
    apply_k_eff_graph,
    flatten_node_latents,
    invert_k_eff_graph,
    spectrum_k_eff_graph,
    unflatten_node_latents,
)
from koopman_graph.operators.polynomial_graph import (
    apply_monomial_powers,
    dense_polynomial_kronecker,
)

# Same limit as EigenvalueRegularizationLoss and the joint Schur bound (``N·d``).
MAX_DENSE_LINEAR_OPERATOR_SIZE = 4096
DEFAULT_EXPM_TAYLOR_TERMS = 16

__all__ = [
    "DEFAULT_EXPM_TAYLOR_TERMS",
    "EigResult",
    "LinearOperatorProtocol",
    "MAX_DENSE_LINEAR_OPERATOR_SIZE",
    "MatrixFreeGraphLinearOperator",
    "MemoryEstimate",
    "PolynomialGraphLinearOperator",
]


@dataclass(frozen=True)
class MemoryEstimate:
    """Size of an operator and of its dense matrix.

    Attributes
    ----------
    dim : int
        Length of the vectors, ``N·d``.
    dense_entries : int
        Number of entries of the dense matrix, ``(N·d)²``.
    dense_allowed : bool
        Whether ``dense_matrix`` accepts the size (``N·d`` up to 4096).
    notes : str
        Explanation in words.
    """

    dim: int
    dense_entries: int
    dense_allowed: bool
    notes: str


@dataclass(frozen=True)
class EigResult:
    """Leading eigenvalues found by Arnoldi iteration.

    Attributes
    ----------
    eigenvalues : Tensor
        Complex values with shape ``(k,)``, largest magnitude first.
    residual_norms : Tensor
        Error ``||A v - λ v|| / ||v||`` of each eigenvalue, with shape ``(k,)``.
    converged : bool
        Whether every error is within the requested tolerance.
    """

    eigenvalues: Tensor
    residual_norms: Tensor
    converged: bool


@runtime_checkable
class LinearOperatorProtocol(Protocol):
    """Interface of a linear map that is applied without being assembled.

    All vectors have length ``N·d`` and stack the node states. ``isinstance`` checks
    only that the methods exist.
    """

    def matvec(self, x: Tensor) -> Tensor:
        """Return ``A x``.

        Parameters
        ----------
        x : Tensor
            Vector with shape ``(N·d,)``.

        Returns
        -------
        Tensor
            Vector with shape ``(N·d,)``.
        """
        ...

    def rmatvec(self, x: Tensor) -> Tensor:
        """Return ``A^T x``.

        Parameters
        ----------
        x : Tensor
            Vector with shape ``(N·d,)``.

        Returns
        -------
        Tensor
            Vector with shape ``(N·d,)``.
        """
        ...

    def solve(self, b: Tensor, *, tol: float, max_iters: int) -> Tensor:
        """Solve ``A x = b`` by iteration.

        Parameters
        ----------
        b : Tensor
            Right-hand side with shape ``(N·d,)``.
        tol : float
            Relative residual at which to stop.
        max_iters : int
            Largest number of iterations.

        Returns
        -------
        Tensor
            Solution with shape ``(N·d,)``.
        """
        ...

    def expm_action(self, t: float, b: Tensor) -> Tensor:
        """Return ``expm(t A) b`` without forming the exponential.

        Parameters
        ----------
        t : float
            Factor in the exponent.
        b : Tensor
            Vector with shape ``(N·d,)``.

        Returns
        -------
        Tensor
            Vector with shape ``(N·d,)``.
        """
        ...

    def leading_eigpairs(self, k: int, *, tol: float) -> EigResult:
        """Return the ``k`` eigenvalues of largest magnitude.

        Parameters
        ----------
        k : int
            Number of eigenvalues.
        tol : float
            Accepted error of each eigenvalue.

        Returns
        -------
        EigResult
            Eigenvalues, their errors, and whether all are within ``tol``.
        """
        ...

    def residual_norm(self, x: Tensor, b: Tensor) -> Tensor:
        """Return ``||A x - b||_2``.

        Parameters
        ----------
        x, b : Tensor
            Vectors with shape ``(N·d,)``.

        Returns
        -------
        Tensor
            Scalar.
        """
        ...

    @property
    def memory_estimate(self) -> MemoryEstimate:
        """Size of the operator and of its dense matrix.

        Returns
        -------
        MemoryEstimate
            Sizes, and whether the dense matrix may be assembled.
        """
        ...


def _require_flat(name: str, value: Tensor, *, dim: int) -> Tensor:
    """Check that a vector is real, finite, and of the right length.

    Parameters
    ----------
    name : str
        Name of the argument in the error message.
    value : Tensor
        Vector to check.
    dim : int
        Expected length.

    Returns
    -------
    Tensor
        The same vector.

    Raises
    ------
    TypeError
        If ``value`` is not a tensor.
    ValueError
        If the length, type, or a value is wrong.
    """
    if not isinstance(value, Tensor):
        raise TypeError(f"{name} must be a Tensor, got {type(value).__name__}")
    if value.is_complex():
        raise ValueError(f"{name} must be real")
    if not value.is_floating_point():
        raise ValueError(f"{name} must be a floating-point tensor")
    if value.ndim != 1 or int(value.shape[0]) != int(dim):
        raise ValueError(f"{name} must have shape ({dim},), got {tuple(value.shape)}")
    if not bool(torch.isfinite(value).all().item()):
        raise ValueError(f"{name} must be finite")
    return value


def _taylor_expm_action(
    matvec: Callable[[Tensor], Tensor],
    t: float,
    b: Tensor,
    *,
    norm: float = 0.0,
    n_terms: int = DEFAULT_EXPM_TAYLOR_TERMS,
) -> Tensor:
    """Return ``expm(t A) b`` from the Taylor series, in steps with ``|t| ‖A‖ ≤ 1``.

    Parameters
    ----------
    matvec : callable
        Function that returns ``A v``.
    t : float
        Factor in the exponent.
    b : Tensor
        Vector ``b``.
    norm : float, optional
        Upper bound on ``‖A‖``, which sets the number of steps. The default uses one
        step.
    n_terms : int, optional
        Number of terms per step after the first. Default is ``16``, which leaves a
        relative error of about ``1e-14`` per step.

    Returns
    -------
    Tensor
        Vector with the type of ``b``.

    Raises
    ------
    ValueError
        If ``t`` or ``n_terms`` is invalid.
    """
    if not isinstance(t, int | float) or isinstance(t, bool):
        raise ValueError(f"t must be a finite float, got {t!r}")
    if not torch.isfinite(torch.tensor(float(t))):
        raise ValueError(f"t must be finite, got {t!r}")
    if isinstance(n_terms, bool) or not isinstance(n_terms, int) or n_terms < 1:
        raise ValueError(f"n_terms must be a positive int, got {n_terms!r}")
    if float(t) == 0.0:
        return b.clone()
    steps = max(1, math.ceil(abs(float(t)) * norm))
    scale = float(t) / steps
    out = b
    for _ in range(steps):
        term = out
        for order in range(1, n_terms + 1):
            term = matvec(term) * (scale / order)
            out = out + term
    return out


class _SymmetricGraphLinearMap:
    """Common part of the graph operators in this module.

    Parameters
    ----------
    hop_matrices : tuple of Tensor
        Matrices ``K_0, …, K_P`` of the same shape ``(d, d)``.
    edge_index : Tensor
        Edge index with shape ``(2, num_edges)``.
    num_nodes : int
        Number of nodes ``N``.
    edge_weight : Tensor or None
        Edge weights with shape ``(num_edges,)``.
    """

    def __init__(
        self,
        hop_matrices: tuple[Tensor, ...],
        edge_index: Tensor,
        num_nodes: int,
        edge_weight: Tensor | None,
    ) -> None:
        """Check and store the matrices and the graph.

        Parameters
        ----------
        hop_matrices : tuple of Tensor
            Matrices ``K_0, …, K_P`` of the same shape ``(d, d)``.
        edge_index : Tensor
            Edge index with shape ``(2, num_edges)``.
        num_nodes : int
            Number of nodes ``N``.
        edge_weight : Tensor or None
            Edge weights with shape ``(num_edges,)``.

        Raises
        ------
        TypeError
            If an entry of ``hop_matrices`` is not a tensor.
        ValueError
            If a matrix, ``num_nodes``, or ``edge_index`` is invalid.
        """
        if len(hop_matrices) < 1:
            raise ValueError("hop_matrices must be non-empty")
        latent_dim = int(hop_matrices[0].shape[0])
        if latent_dim < 1:
            raise ValueError("latent_dim must be >= 1")
        expected = (latent_dim, latent_dim)
        for index, matrix in enumerate(hop_matrices):
            if not isinstance(matrix, Tensor):
                raise TypeError(
                    f"hop_matrices[{index}] must be a Tensor, "
                    f"got {type(matrix).__name__}"
                )
            if matrix.shape != expected:
                msg = (
                    f"hop_matrices[{index}] must have shape {expected}, "
                    f"got {tuple(matrix.shape)}"
                )
                raise ValueError(msg)
            if matrix.is_complex() or not matrix.is_floating_point():
                raise ValueError("hop_matrices must be real floating-point")
            if not bool(torch.isfinite(matrix).all().item()):
                raise ValueError("hop_matrices must be finite")
        if isinstance(num_nodes, bool) or not isinstance(num_nodes, int):
            raise ValueError(f"num_nodes must be a positive int, got {num_nodes!r}")
        if num_nodes < 1:
            raise ValueError(f"num_nodes must be >= 1, got {num_nodes}")
        if not isinstance(edge_index, Tensor) or edge_index.ndim != 2:
            raise ValueError("edge_index must have shape (2, E)")
        if int(edge_index.shape[0]) != 2:
            raise ValueError(
                f"edge_index must have shape (2, E), got {tuple(edge_index.shape)}"
            )
        self.hop_matrices = hop_matrices
        self.edge_index = edge_index
        self.edge_weight = edge_weight
        self.num_nodes = int(num_nodes)
        self.latent_dim = latent_dim
        self.dim = self.num_nodes * self.latent_dim

    def _adj_matvec(self, states: Tensor) -> Tensor:
        """Multiply node states by the normalized adjacency ``Â``.

        Parameters
        ----------
        states : Tensor
            Node states with shape ``(N, d)``.

        Returns
        -------
        Tensor
            ``Â Z`` with shape ``(N, d)``.
        """
        return symmetric_normalized_adjacency_matvec(
            self.edge_index,
            states,
            edge_weight=self.edge_weight,
            num_nodes=self.num_nodes,
        )

    def _adj_rmatvec(self, states: Tensor) -> Tensor:
        """Multiply node states by the transpose of ``Â``.

        Parameters
        ----------
        states : Tensor
            Node states with shape ``(N, d)``.

        Returns
        -------
        Tensor
            ``Â^T Z`` with shape ``(N, d)``. The same as ``Â Z`` for undirected graphs.
        """
        row, col = self.edge_index
        weights = symmetric_normalized_adjacency_edge_weights(
            self.edge_index,
            num_nodes=self.num_nodes,
            edge_weight=self.edge_weight,
            dtype=states.dtype,
            device=states.device,
        )
        return torch.zeros_like(states).index_add_(
            0, col, states[row] * weights.unsqueeze(-1)
        )

    def _apply_hops(
        self,
        flat: Tensor,
        hops: tuple[Tensor, ...],
        adj_matvec: Callable[[Tensor], Tensor],
    ) -> Tensor:
        """Return ``Σ_k Â^k ⊗ K_k`` times a vector.

        Parameters
        ----------
        flat : Tensor
            Vector with shape ``(N·d,)``.
        hops : tuple of Tensor
            Matrices ``K_0, …, K_P``.
        adj_matvec : callable
            Function that returns ``Â Z``.

        Returns
        -------
        Tensor
            Vector with shape ``(N·d,)``.
        """
        states = unflatten_node_latents(
            flat,
            num_nodes=self.num_nodes,
            latent_dim=self.latent_dim,
        )
        out = states @ hops[0].transpose(-2, -1)
        if len(hops) > 1:
            out = out + apply_monomial_powers(
                states,
                hops[1:],
                adj_matvec,
                min_power=1,
            )
        return flatten_node_latents(out)

    def matvec(self, x: Tensor) -> Tensor:
        """Return ``A x``.

        Parameters
        ----------
        x : Tensor
            Vector with shape ``(N·d,)``.

        Returns
        -------
        Tensor
            Vector with shape ``(N·d,)``.
        """
        flat = _require_flat("x", x, dim=self.dim)
        return self._apply_hops(flat, self.hop_matrices, self._adj_matvec)

    def rmatvec(self, x: Tensor) -> Tensor:
        """Return ``A^T x``.

        Parameters
        ----------
        x : Tensor
            Vector with shape ``(N·d,)``.

        Returns
        -------
        Tensor
            Vector with shape ``(N·d,)``.
        """
        transposed = tuple(matrix.transpose(-2, -1) for matrix in self.hop_matrices)
        flat = _require_flat("x", x, dim=self.dim)
        return self._apply_hops(flat, transposed, self._adj_rmatvec)

    def residual_norm(self, x: Tensor, b: Tensor) -> Tensor:
        """Return ``||A x - b||_2``.

        Parameters
        ----------
        x, b : Tensor
            Vectors with shape ``(N·d,)``.

        Returns
        -------
        Tensor
            Scalar.
        """
        left = self.matvec(_require_flat("x", x, dim=self.dim))
        rhs = _require_flat("b", b, dim=self.dim)
        return torch.linalg.vector_norm(left - rhs)

    def expm_action(self, t: float, b: Tensor) -> Tensor:
        """Return ``expm(t A) b`` from Taylor series over short intervals.

        The cost is 16 products with ``A`` per interval. The number of intervals is
        about ``|t|`` times the sum of the norms of the matrices ``K_k``.

        Parameters
        ----------
        t : float
            Factor in the exponent.
        b : Tensor
            Vector with shape ``(N·d,)``.

        Returns
        -------
        Tensor
            Vector with shape ``(N·d,)``.
        """
        rhs = _require_flat("b", b, dim=self.dim)
        # In the norm max_i |x_i| / sqrt(degree_i), Â is bounded by one for every graph
        # with non-negative weights.
        norm = sum(float(k.detach().abs().sum(dim=1).max()) for k in self.hop_matrices)
        return _taylor_expm_action(self.matvec, t, rhs, norm=norm)

    def _solve_richardson(
        self,
        b: Tensor,
        *,
        tol: float,
        max_iters: int,
    ) -> Tensor:
        """Solve ``A x = b`` by Richardson iteration.

        Parameters
        ----------
        b : Tensor
            Right-hand side with shape ``(N·d,)``.
        tol : float
            Relative residual at which to stop.
        max_iters : int
            Largest number of iterations.

        Returns
        -------
        Tensor
            Solution with shape ``(N·d,)``.
        """
        rhs = _require_flat("b", b, dim=self.dim)
        k_self_inv = _invert_square_factor(self.hop_matrices[0])

        def _apply_m_inv(flat: Tensor) -> Tensor:
            """Multiply every node state by the inverse of ``K_0``.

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
                num_nodes=self.num_nodes,
                latent_dim=self.latent_dim,
            )

        result = _richardson_invert(
            self.matvec,
            _apply_m_inv,
            rhs,
            max_iters=max_iters,
            tol=tol,
            x0=None,
        )
        return result.solution

    def _leading_from_matvec(self, k: int, *, tol: float) -> EigResult:
        """Return leading eigenvalues by Arnoldi iteration.

        Parameters
        ----------
        k : int
            Number of eigenvalues.
        tol : float
            Accepted error of each eigenvalue.

        Returns
        -------
        EigResult
            Eigenvalues and their errors.

        Raises
        ------
        ValueError
            If ``k`` is not an integer from 1 to the dimension of the map.
        """
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError(f"k must be a positive int, got {k!r}")
        if k > self.dim:
            raise ValueError(f"k must be <= dim={self.dim}, got {k}")
        ncv = min(self.dim, max(2 * k + 2, 20))
        raw = _converged_arnoldi_eigs(
            self.matvec,
            self.dim,
            num_modes=k,
            tol=tol,
            ncv=ncv,
            grow=True,
            seed=0,
            device=self.hop_matrices[0].device,
            dtype=self.hop_matrices[0].dtype,
        )
        return EigResult(
            eigenvalues=raw.eigenvalues,
            residual_norms=raw.residual_norms,
            converged=raw.converged,
        )

    def dense_matrix(self) -> Tensor:
        """Assemble the operator as a dense matrix.

        Returns
        -------
        Tensor
            Matrix with shape ``(N·d, N·d)``.

        Raises
        ------
        ValueError
            If ``N·d`` is above 4096.
        """
        if self.dim > MAX_DENSE_LINEAR_OPERATOR_SIZE:
            msg = (
                "dense assembly refused: N·d = "
                f"{self.dim} exceeds MAX_DENSE_LINEAR_OPERATOR_SIZE="
                f"{MAX_DENSE_LINEAR_OPERATOR_SIZE}. Use matvec / solve / "
                "leading_eigpairs. Trainer DDP does not raise this ceiling."
            )
            raise ValueError(msg)
        adjacency = dense_symmetric_normalized_adjacency(
            self.edge_index,
            self.num_nodes,
            edge_weight=self.edge_weight,
            dtype=self.hop_matrices[0].dtype,
        )
        return dense_polynomial_kronecker(adjacency, self.hop_matrices)

    @property
    def memory_estimate(self) -> MemoryEstimate:
        """Size of the operator and of its dense matrix.

        Returns
        -------
        MemoryEstimate
            Sizes, and whether the dense matrix may be assembled.
        """
        allowed = self.dim <= MAX_DENSE_LINEAR_OPERATOR_SIZE
        return MemoryEstimate(
            dim=self.dim,
            dense_entries=self.dim * self.dim,
            dense_allowed=allowed,
            notes=(
                "matrix-free operator math; trainer DDP / [distributed] "
                "does not shrink the dense N·d representation"
            ),
        )


class PolynomialGraphLinearOperator(_SymmetricGraphLinearMap):
    """Graph operator with matrices for two or more hops, applied without assembling.

    It is ``Σ_k Â^k ⊗ K_k`` for ``k = 0, …, P`` with ``P ≥ 2`` and the symmetrically
    normalized adjacency ``Â`` of an undirected graph.
    :attr:`~koopman_graph.GraphKoopmanOperator.filter_degree` is ``P`` in a trained
    operator.

    Parameters
    ----------
    hop_matrices : sequence of Tensor
        Matrices ``K_0, …, K_P`` of the same shape ``(d, d)``, at least three.
    edge_index : Tensor
        Edge index with shape ``(2, num_edges)``, each edge in both directions.
    num_nodes : int
        Number of nodes ``N``.
    edge_weight : Tensor or None, optional
        Edge weights with shape ``(num_edges,)``.
    """

    def __init__(
        self,
        hop_matrices: tuple[Tensor, ...] | list[Tensor],
        *,
        edge_index: Tensor,
        num_nodes: int,
        edge_weight: Tensor | None = None,
    ) -> None:
        """Check and store the matrices and the graph.

        Parameters
        ----------
        hop_matrices : sequence of Tensor
            Matrices ``K_0, …, K_P``, at least three.
        edge_index : Tensor
            Edge index with shape ``(2, num_edges)``.
        num_nodes : int
            Number of nodes ``N``.
        edge_weight : Tensor or None, optional
            Edge weights with shape ``(num_edges,)``.

        Raises
        ------
        ValueError
            If there are fewer than three matrices or an argument is invalid.
        """
        hops = tuple(hop_matrices)
        if len(hops) < 3:
            raise ValueError(
                "PolynomialGraphLinearOperator requires P>=2 "
                f"(at least three hop matrices), got {len(hops)}"
            )
        super().__init__(hops, edge_index, num_nodes, edge_weight)

    def solve(
        self,
        b: Tensor,
        *,
        tol: float = DEFAULT_MATRIX_FREE_INVERSE_TOL,
        max_iters: int = DEFAULT_MATRIX_FREE_INVERSE_MAX_ITERS,
    ) -> Tensor:
        """Solve ``A x = b`` by Richardson iteration.

        Works best when the coupling is weak compared with ``K_0``.

        Parameters
        ----------
        b : Tensor
            Right-hand side with shape ``(N·d,)``.
        tol : float, optional
            Relative residual at which to stop.
        max_iters : int, optional
            Largest number of iterations.

        Returns
        -------
        Tensor
            Solution with shape ``(N·d,)``.

        Raises
        ------
        ValueError
            If ``b`` has the wrong shape, ``K_0`` is singular, or the iteration does not
            converge.
        """
        return self._solve_richardson(b, tol=tol, max_iters=max_iters)

    def leading_eigpairs(
        self,
        k: int,
        *,
        tol: float = DEFAULT_MATRIX_FREE_SPECTRUM_TOL,
    ) -> EigResult:
        """Return the ``k`` eigenvalues of largest magnitude, by Arnoldi iteration.

        Parameters
        ----------
        k : int
            Number of eigenvalues.
        tol : float, optional
            Accepted error of each eigenvalue.

        Returns
        -------
        EigResult
            Eigenvalues, their errors, and whether all are within ``tol``.

        Raises
        ------
        ValueError
            If ``k`` is not an integer from 1 to ``N·d``, or the eigenvalues do not
            converge.
        """
        return self._leading_from_matvec(k, tol=tol)


class MatrixFreeGraphLinearOperator(_SymmetricGraphLinearMap):
    """Graph operator with one self and one neighbor matrix, applied without assembling.

    It is ``I ⊗ K_self + Â ⊗ K_nbr`` with the symmetrically normalized adjacency ``Â``
    of an undirected graph.

    Parameters
    ----------
    k_self, k_nbr : Tensor
        Matrices with shape ``(d, d)``.
    edge_index : Tensor
        Edge index with shape ``(2, num_edges)``, each edge in both directions.
    num_nodes : int
        Number of nodes ``N``.
    edge_weight : Tensor or None, optional
        Edge weights with shape ``(num_edges,)``.
    """

    def __init__(
        self,
        k_self: Tensor,
        k_nbr: Tensor,
        *,
        edge_index: Tensor,
        num_nodes: int,
        edge_weight: Tensor | None = None,
    ) -> None:
        """Check and store the matrices and the graph.

        Parameters
        ----------
        k_self, k_nbr : Tensor
            Matrices with shape ``(d, d)``.
        edge_index : Tensor
            Edge index with shape ``(2, num_edges)``.
        num_nodes : int
            Number of nodes ``N``.
        edge_weight : Tensor or None, optional
            Edge weights with shape ``(num_edges,)``.

        Raises
        ------
        ValueError
            If a matrix, ``num_nodes``, or ``edge_index`` is invalid.
        """
        super().__init__((k_self, k_nbr), edge_index, num_nodes, edge_weight)

    def matvec(self, x: Tensor) -> Tensor:
        """Return ``A x``.

        Parameters
        ----------
        x : Tensor
            Vector with shape ``(N·d,)``.

        Returns
        -------
        Tensor
            Vector with shape ``(N·d,)``.
        """
        flat = _require_flat("x", x, dim=self.dim)
        return apply_k_eff_graph(
            flat,
            k_self=self.hop_matrices[0],
            k_nbr=self.hop_matrices[1],
            edge_index=self.edge_index,
            num_nodes=self.num_nodes,
            adjacency="symmetric",
            edge_weight=self.edge_weight,
        )

    def solve(
        self,
        b: Tensor,
        *,
        tol: float = DEFAULT_MATRIX_FREE_INVERSE_TOL,
        max_iters: int = DEFAULT_MATRIX_FREE_INVERSE_MAX_ITERS,
    ) -> Tensor:
        """Solve ``A x = b`` by iteration.

        Works best when the coupling is weak compared with ``K_self``.

        Parameters
        ----------
        b : Tensor
            Right-hand side with shape ``(N·d,)``.
        tol : float, optional
            Relative residual at which to stop.
        max_iters : int, optional
            Largest number of iterations.

        Returns
        -------
        Tensor
            Solution with shape ``(N·d,)``.

        Raises
        ------
        ValueError
            If ``b`` has the wrong shape, ``K_self`` is singular, or the iteration does
            not converge.
        """
        rhs = _require_flat("b", b, dim=self.dim)
        result = invert_k_eff_graph(
            rhs,
            k_self=self.hop_matrices[0],
            k_nbr=self.hop_matrices[1],
            edge_index=self.edge_index,
            num_nodes=self.num_nodes,
            adjacency="symmetric",
            edge_weight=self.edge_weight,
            max_iters=max_iters,
            tol=tol,
        )
        return result.solution

    def leading_eigpairs(
        self,
        k: int,
        *,
        tol: float = DEFAULT_MATRIX_FREE_SPECTRUM_TOL,
    ) -> EigResult:
        """Return the ``k`` eigenvalues of largest magnitude, by Arnoldi iteration.

        Parameters
        ----------
        k : int
            Number of eigenvalues.
        tol : float, optional
            Accepted error of each eigenvalue.

        Returns
        -------
        EigResult
            Eigenvalues, their errors, and whether all are within ``tol``.

        Raises
        ------
        ValueError
            If ``k`` is not an integer from 1 to ``N·d``, or the eigenvalues do not
            converge.
        """
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError(f"k must be a positive int, got {k!r}")
        raw = spectrum_k_eff_graph(
            k_self=self.hop_matrices[0],
            k_nbr=self.hop_matrices[1],
            edge_index=self.edge_index,
            num_nodes=self.num_nodes,
            num_modes=k,
            adjacency="symmetric",
            edge_weight=self.edge_weight,
            tol=tol,
        )
        return EigResult(
            eigenvalues=raw.eigenvalues,
            residual_norms=raw.residual_norms,
            converged=raw.converged,
        )
