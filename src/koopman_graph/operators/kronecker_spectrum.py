"""Exact spectra of graph operators from one small problem per graph eigenvalue.

Let ``v`` be an eigenvector of the normalized adjacency ``Â`` with eigenvalue ``λ``.
Then the network matrix ``Σ_k Â^k ⊗ K_k`` maps ``v ⊗ w`` to ``v ⊗ B(λ) w`` with the
small matrix ``B(λ) = Σ_k λ^k K_k``. The ``N·d`` eigenvalues of the network are
therefore those of ``N`` matrices with shape ``(d, d)``, which costs far less than
decomposing the assembled matrix. The same holds for a generator
``I ⊗ L_self + Â ⊗ L_nbr``.

This needs one ``Â``, so ``adjacency`` must be ``"symmetric"`` or ``"random_walk"``, and
the same matrices for all nodes. ``GraphKoopmanOperator.spectrum`` and
``ContinuousGraphKoopmanOperator.spectrum`` use it on their own when it applies. The
functions return ``None`` when the decomposition of ``Â`` is not accurate enough; then
decompose the assembled matrix.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor

from koopman_graph import _linalg
from koopman_graph.graph_utils.topology import (
    dense_graph_laplacian,
    dense_random_walk_normalized_adjacency,
    dense_symmetric_normalized_adjacency,
)
from koopman_graph.operators.graph_types import (
    DISCRETE_GRAPH_ADJACENCY_MODES,
    GraphAdjacency,
    GraphSparsity,
)
from koopman_graph.spectrum_types import KoopmanSpectrum, generator_mode_order

__all__ = [
    "DEFAULT_KRONECKER_ADJ_RESIDUAL_TOL",
    "adjacency_factor_eigenvalues",
    "eigenvalues_k_eff_kronecker_polynomial",
    "eigenvalues_k_eff_kronecker_sum",
    "kronecker_sum_spectrum_eligible",
    "spectrum_k_eff_kronecker_polynomial",
    "spectrum_k_eff_kronecker_sum",
    "spectrum_l_eff_kronecker_sum",
]

# Largest accepted ||Â V - V Λ||_F / ||Â V||_F. Loose enough for single precision.
DEFAULT_KRONECKER_ADJ_RESIDUAL_TOL = 1e-4

_ELIGIBLE_SPARSITY: frozenset[str] = frozenset({"dense", "block_diagonal"})
_ELIGIBLE_ADJACENCY: frozenset[str] = frozenset(
    {"symmetric", "random_walk", "laplacian"}
)


def kronecker_sum_spectrum_eligible(
    *,
    adjacency: GraphAdjacency | str,
    sparsity: GraphSparsity | str,
    shared_self: bool,
) -> bool:
    """Return whether the spectrum of a graph operator splits into small problems.

    Parameters
    ----------
    adjacency : {"symmetric", "random_walk", "dual_random_walk", "laplacian"}
        How the adjacency is normalized. ``"dual_random_walk"`` uses two matrices that
        do not commute, so it never qualifies.
    sparsity : {"dense", "block_diagonal", "distributed"}
        How the operator is applied. ``"distributed"`` uses an iterative method instead.
    shared_self : bool
        Whether all nodes share ``K_self``. With an orbit partition they do not.

    Returns
    -------
    bool
        ``True`` when the functions of this module apply.
    """
    if adjacency not in DISCRETE_GRAPH_ADJACENCY_MODES:
        return False
    if sparsity not in {"dense", "block_diagonal", "distributed"}:
        return False
    return (
        shared_self
        and sparsity in _ELIGIBLE_SPARSITY
        and adjacency in _ELIGIBLE_ADJACENCY
    )


def _factors_finite(*tensors: Tensor) -> bool:
    """Return whether every tensor is finite.

    Parameters
    ----------
    *tensors : Tensor
        Tensors to check.

    Returns
    -------
    bool
        ``True`` when all entries are finite.
    """
    return all(bool(torch.isfinite(tensor).all().item()) for tensor in tensors)


def _complex_dtype(dtype: torch.dtype) -> torch.dtype:
    """Return the complex type that matches a real one.

    Parameters
    ----------
    dtype : torch.dtype
        ``float32`` or ``float64``.

    Returns
    -------
    torch.dtype
        ``complex64`` or ``complex128``.
    """
    return torch.complex64 if dtype == torch.float32 else torch.complex128


def _random_walk_eigendecomposition(
    adj: Tensor,
    *,
    residual_tol: float,
) -> tuple[Tensor, Tensor] | None:
    """Decompose a matrix that need not be symmetric, and check the result.

    Parameters
    ----------
    adj : Tensor
        Normalized adjacency with shape ``(N, N)``.
    residual_tol : float
        Largest accepted relative residual.

    Returns
    -------
    tuple of Tensor or None
        Eigenvalues, and eigenvectors in columns. ``None`` when they are not accurate
        enough.
    """
    eigenvalues, eigenvectors = _linalg.eig(adj)
    if not _factors_finite(eigenvalues, eigenvectors):
        return None
    reconstructed = eigenvectors @ torch.diag(eigenvalues)
    target = adj.to(dtype=eigenvectors.dtype) @ eigenvectors
    denom = torch.linalg.vector_norm(target).clamp_min(1e-30)
    residual = torch.linalg.vector_norm(target - reconstructed) / denom
    if not bool(torch.isfinite(residual).item()):
        return None
    if float(residual) > residual_tol:
        return None
    return eigenvalues, eigenvectors


def _adjacency_eigenpairs(
    edge_index: Tensor,
    num_nodes: int,
    *,
    adjacency: GraphAdjacency | str,
    edge_weight: Tensor | None,
    dtype: torch.dtype,
    residual_tol: float,
) -> tuple[Tensor, Tensor] | None:
    """Return eigenvalues and eigenvectors of the normalized adjacency.

    Parameters
    ----------
    edge_index : Tensor
        Edge index with shape ``(2, num_edges)``.
    num_nodes : int
        Number of nodes ``N``.
    adjacency : {"symmetric", "random_walk"}
        How the adjacency is normalized.
    edge_weight : Tensor or None
        Edge weights with shape ``(num_edges,)``.
    dtype : torch.dtype
        Real type of the adjacency matrix.
    residual_tol : float
        Largest accepted relative residual.

    Returns
    -------
    tuple of Tensor or None
        Complex eigenvalues, and eigenvectors in columns. ``None`` when they are not
        accurate enough.
    """
    complex_dtype = _complex_dtype(dtype)
    if adjacency in ("symmetric", "laplacian"):
        assemble = (
            dense_symmetric_normalized_adjacency
            if adjacency == "symmetric"
            else dense_graph_laplacian
        )
        adj = assemble(
            edge_index,
            num_nodes,
            edge_weight=edge_weight,
            dtype=dtype,
        )
        if not _factors_finite(adj):
            return None
        if not torch.allclose(adj, adj.T, atol=1e-6, rtol=1e-5):
            # With one-way edges the eigenvalues are complex in general.
            return _random_walk_eigendecomposition(adj, residual_tol=residual_tol)
        eigenvalues, eigenvectors = _linalg.eigh(adj)
        if not _factors_finite(eigenvalues, eigenvectors):
            return None
        return (
            eigenvalues.to(dtype=complex_dtype),
            eigenvectors.to(dtype=complex_dtype),
        )

    if adjacency == "random_walk":
        adj = dense_random_walk_normalized_adjacency(
            edge_index,
            num_nodes,
            edge_weight=edge_weight,
            dtype=dtype,
            direction="forward",
        )
        if not _factors_finite(adj):
            return None
        return _random_walk_eigendecomposition(adj, residual_tol=residual_tol)

    return None


def _require_eligible_adjacency(adjacency: GraphAdjacency | str) -> None:
    """Raise an error if ``adjacency`` uses more than one matrix.

    Parameters
    ----------
    adjacency : str
        How the adjacency is normalized.

    Raises
    ------
    ValueError
        If ``adjacency`` is ``"dual_random_walk"`` or unknown.
    """
    if adjacency in _ELIGIBLE_ADJACENCY:
        return
    msg = (
        "Kronecker-sum spectrum requires adjacency in "
        "{'symmetric', 'random_walk', 'laplacian'}; received "
        f"{adjacency!r}. Dual random-walk has two non-commuting "
        "shifts; use dense effective_matrix eigendecomposition."
    )
    raise ValueError(msg)


def _factor_pencil(lam: Tensor, hop_matrices: Sequence[Tensor]) -> Tensor:
    """Return the small matrices :math:`B(\\lambda) = \\sum_k \\lambda^k K_k`.

    Parameters
    ----------
    lam : Tensor
        Eigenvalues of the adjacency, with any shape.
    hop_matrices : sequence of Tensor
        Complex matrices ``(K_0, …, K_P)`` of the same shape ``(d, d)``.

    Returns
    -------
    Tensor
        Matrices with shape ``(*lam.shape, d, d)``.
    """
    shift = lam.reshape(*lam.shape, 1, 1)
    block = hop_matrices[0].expand(*lam.shape, *hop_matrices[0].shape)
    power = shift
    for index, matrix in enumerate(hop_matrices[1:], start=1):
        block = block + power * matrix
        if index + 1 < len(hop_matrices):
            power = power * shift
    return block


def _factor_pencil_blocks(
    *,
    hop_matrices: Sequence[Tensor],
    edge_index: Tensor,
    num_nodes: int,
    adjacency: GraphAdjacency | str,
    edge_weight: Tensor | None,
    residual_tol: float,
) -> tuple[Tensor, Tensor, Tensor] | None:
    """Check the arguments and build the small matrix of every graph eigenvalue.

    Parameters
    ----------
    hop_matrices : sequence of Tensor
        Matrices ``(K_0, …, K_P)`` of the same shape ``(d, d)``.
    edge_index : Tensor
        Edge index with shape ``(2, num_edges)``.
    num_nodes : int
        Number of nodes ``N``.
    adjacency : {"symmetric", "random_walk"}
        How the adjacency is normalized.
    edge_weight : Tensor or None
        Edge weights with shape ``(num_edges,)``.
    residual_tol : float
        Largest accepted relative residual of the eigenvectors of ``Â``.

    Returns
    -------
    tuple of Tensor or None
        Eigenvalues ``λ_i`` of ``Â``, matrices ``B(λ_i)`` with shape ``(N, d, d)``, and
        eigenvectors of ``Â`` in columns. ``None`` when they are not accurate enough.

    Raises
    ------
    ValueError
        If ``adjacency`` is not ``"symmetric"`` or ``"random_walk"``.
    """
    _require_eligible_adjacency(adjacency)
    hops = tuple(hop_matrices)
    if not hops:
        return None
    first = hops[0]
    if first.ndim != 2 or first.shape[0] != first.shape[1]:
        return None
    for matrix in hops[1:]:
        if matrix.ndim != 2 or matrix.shape != first.shape:
            return None
    if num_nodes < 1:
        return None
    if not _factors_finite(*hops):
        return None

    adj_pairs = _adjacency_eigenpairs(
        edge_index,
        num_nodes,
        adjacency=adjacency,
        edge_weight=edge_weight,
        dtype=first.dtype,
        residual_tol=residual_tol,
    )
    if adj_pairs is None:
        return None
    adj_eigs, adj_vecs = adj_pairs
    factor_dtype = _complex_dtype(first.dtype)
    blocks = _factor_pencil(
        adj_eigs.to(dtype=factor_dtype),
        tuple(matrix.to(dtype=factor_dtype) for matrix in hops),
    )
    return adj_eigs, blocks, adj_vecs


def _k_eff_eigenpairs_kronecker_polynomial(
    *,
    hop_matrices: Sequence[Tensor],
    edge_index: Tensor,
    num_nodes: int,
    adjacency: GraphAdjacency | str,
    edge_weight: Tensor | None,
    residual_tol: float,
) -> tuple[Tensor, Tensor] | None:
    """Return eigenvalues and modes of ``Σ_k Â^k ⊗ K_k``, not sorted.

    Parameters
    ----------
    hop_matrices : sequence of Tensor
        Matrices ``(K_0, …, K_P)`` of the same shape ``(d, d)``.
    edge_index : Tensor
        Edge index with shape ``(2, num_edges)``.
    num_nodes : int
        Number of nodes ``N``.
    adjacency : {"symmetric", "random_walk"}
        How the adjacency is normalized.
    edge_weight : Tensor or None
        Edge weights with shape ``(num_edges,)``.
    residual_tol : float
        Largest accepted relative residual of the eigenvectors of ``Â``.

    Returns
    -------
    tuple of Tensor or None
        Eigenvalues with shape ``(N·d,)`` and unit eigenvectors in the columns of an
        ``(N·d, N·d)`` matrix, or ``None`` when they are not accurate enough.

    Raises
    ------
    ValueError
        If ``adjacency`` is not ``"symmetric"`` or ``"random_walk"``.
    """
    assembled = _factor_pencil_blocks(
        hop_matrices=hop_matrices,
        edge_index=edge_index,
        num_nodes=num_nodes,
        adjacency=adjacency,
        edge_weight=edge_weight,
        residual_tol=residual_tol,
    )
    if assembled is None:
        return None
    _, blocks, node_vectors = assembled
    block_eigs, block_vecs = _linalg.eig(blocks)
    if not _factors_finite(block_eigs, block_vecs):
        return None
    # Column (i, m) is kron(u_i, v_{i,m}), with the states stacked node by node.
    ambient = torch.einsum("ni,iem->neim", node_vectors, block_vecs)
    evecs = ambient.reshape(num_nodes * blocks.shape[-1], -1)
    norms = torch.linalg.vector_norm(evecs, dim=0).clamp_min(1e-30)
    return block_eigs.reshape(-1), evecs / norms


def _k_eff_eigenpairs_kronecker_sum(
    *,
    k_self: Tensor,
    k_nbr: Tensor,
    edge_index: Tensor,
    num_nodes: int,
    adjacency: GraphAdjacency | str,
    edge_weight: Tensor | None,
    residual_tol: float,
) -> tuple[Tensor, Tensor] | None:
    """Return eigenvalues and modes for one self and one neighbor matrix.

    Parameters
    ----------
    k_self : Tensor
        Self matrix with shape ``(d, d)``.
    k_nbr : Tensor
        Neighbor matrix with shape ``(d, d)``.
    edge_index : Tensor
        Edge index with shape ``(2, num_edges)``.
    num_nodes : int
        Number of nodes ``N``.
    adjacency : {"symmetric", "random_walk"}
        How the adjacency is normalized.
    edge_weight : Tensor or None
        Edge weights with shape ``(num_edges,)``.
    residual_tol : float
        Largest accepted relative residual of the eigenvectors of ``Â``.

    Returns
    -------
    tuple of Tensor or None
        Eigenvalues with shape ``(N·d,)`` and unit eigenvectors in the columns of an
        ``(N·d, N·d)`` matrix, or ``None`` when they are not accurate enough.

    Raises
    ------
    ValueError
        If ``adjacency`` is not ``"symmetric"`` or ``"random_walk"``.
    """
    return _k_eff_eigenpairs_kronecker_polynomial(
        hop_matrices=(k_self, k_nbr),
        edge_index=edge_index,
        num_nodes=num_nodes,
        adjacency=adjacency,
        edge_weight=edge_weight,
        residual_tol=residual_tol,
    )


def _discrete_spectrum_from_eigenpairs(
    pairs: tuple[Tensor, Tensor],
    time_step: float,
) -> KoopmanSpectrum:
    """Sort eigenvalues by magnitude and compute growth rates and frequencies.

    Parameters
    ----------
    pairs : tuple of Tensor
        Eigenvalues and eigenvectors.
    time_step : float
        Time between snapshots.

    Returns
    -------
    KoopmanSpectrum
        Spectrum with the largest magnitude first.
    """
    eigenvalues, eigenvectors = pairs
    magnitudes = eigenvalues.abs()
    order = torch.argsort(magnitudes, descending=True)
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]
    magnitudes = magnitudes[order]
    growth_rates = torch.log(magnitudes.clamp_min(1e-30)) / time_step
    frequencies = torch.angle(eigenvalues) / (2 * torch.pi * time_step)
    return KoopmanSpectrum(
        eigenvalues=eigenvalues,
        eigenvectors=eigenvectors,
        magnitudes=magnitudes,
        growth_rates=growth_rates,
        frequencies=frequencies,
        time_step=float(time_step),
    )


def eigenvalues_k_eff_kronecker_sum(
    *,
    k_self: Tensor,
    k_nbr: Tensor,
    edge_index: Tensor,
    num_nodes: int,
    adjacency: GraphAdjacency | str,
    edge_weight: Tensor | None = None,
    residual_tol: float = DEFAULT_KRONECKER_ADJ_RESIDUAL_TOL,
) -> Tensor | None:
    """Return the eigenvalues of ``I ⊗ K_self + Â ⊗ K_nbr``.

    The case ``P = 1`` of :func:`eigenvalues_k_eff_kronecker_polynomial`.

    Parameters
    ----------
    k_self : Tensor
        Self matrix with shape ``(d, d)``.
    k_nbr : Tensor
        Neighbor matrix with shape ``(d, d)``.
    edge_index : Tensor
        Edge index with shape ``(2, num_edges)``.
    num_nodes : int
        Number of nodes ``N``.
    adjacency : {"symmetric", "random_walk"}
        How the adjacency is normalized.
    edge_weight : Tensor or None, optional
        Edge weights with shape ``(num_edges,)``.
    residual_tol : float, optional
        Largest accepted relative residual of the eigenvectors of ``Â``. Default is
        ``1e-4``.

    Returns
    -------
    Tensor or None
        Complex eigenvalues with shape ``(N·d,)``, not sorted, or ``None`` when they are
        not accurate enough.

    Raises
    ------
    ValueError
        If ``adjacency`` is not ``"symmetric"`` or ``"random_walk"``.
    """
    return eigenvalues_k_eff_kronecker_polynomial(
        hop_matrices=(k_self, k_nbr),
        edge_index=edge_index,
        num_nodes=num_nodes,
        adjacency=adjacency,
        edge_weight=edge_weight,
        residual_tol=residual_tol,
    )


def eigenvalues_k_eff_kronecker_polynomial(
    *,
    hop_matrices: Sequence[Tensor],
    edge_index: Tensor,
    num_nodes: int,
    adjacency: GraphAdjacency | str,
    edge_weight: Tensor | None = None,
    residual_tol: float = DEFAULT_KRONECKER_ADJ_RESIDUAL_TOL,
) -> Tensor | None:
    """Return the eigenvalues of ``Σ_k Â^k ⊗ K_k``.

    Parameters
    ----------
    hop_matrices : sequence of Tensor
        Matrices ``(K_0, …, K_P)`` of the same shape ``(d, d)``.
    edge_index : Tensor
        Edge index with shape ``(2, num_edges)``.
    num_nodes : int
        Number of nodes ``N``.
    adjacency : {"symmetric", "random_walk", "laplacian"}
        How the adjacency is normalized. With ``"laplacian"``, ``Â`` stands for
        ``D_out - A``.
    edge_weight : Tensor or None, optional
        Edge weights with shape ``(num_edges,)``.
    residual_tol : float, optional
        Largest accepted relative residual of the eigenvectors of ``Â``. Default is
        ``1e-4``.

    Returns
    -------
    Tensor or None
        Complex eigenvalues with shape ``(N·d,)``, not sorted. ``None`` when they are
        not accurate enough, or when the matrices are not finite or differ in shape.

    Raises
    ------
    ValueError
        If ``adjacency`` is ``"dual_random_walk"`` or unknown.
    """
    pairs = adjacency_factor_eigenvalues(
        hop_matrices=hop_matrices,
        edge_index=edge_index,
        num_nodes=num_nodes,
        adjacency=adjacency,
        edge_weight=edge_weight,
        residual_tol=residual_tol,
    )
    return None if pairs is None else pairs[1].reshape(-1)


def adjacency_factor_eigenvalues(
    *,
    hop_matrices: Sequence[Tensor],
    edge_index: Tensor,
    num_nodes: int,
    adjacency: GraphAdjacency | str,
    edge_weight: Tensor | None = None,
    residual_tol: float = DEFAULT_KRONECKER_ADJ_RESIDUAL_TOL,
) -> tuple[Tensor, Tensor] | None:
    """Return the eigenvalues of the network, grouped by graph eigenvalue.

    Shows how each spatial pattern of the graph grows or decays. The eigenvectors of the
    network are not formed, so this needs less memory than a full decomposition.

    Parameters
    ----------
    hop_matrices : sequence of Tensor
        Matrices ``(K_0, …, K_P)`` of the same shape ``(d, d)``.
    edge_index : Tensor
        Edge index with shape ``(2, num_edges)``.
    num_nodes : int
        Number of nodes ``N``.
    adjacency : {"symmetric", "random_walk", "laplacian"}
        How the adjacency is normalized. With ``"laplacian"``, ``Â`` stands for
        ``D_out - A``.
    edge_weight : Tensor or None, optional
        Edge weights with shape ``(num_edges,)``.
    residual_tol : float, optional
        Largest accepted relative residual of the eigenvectors of ``Â``. Default is
        ``1e-4``.

    Returns
    -------
    tuple of Tensor or None
        Eigenvalues ``λ_i`` of ``Â`` with shape ``(N,)``, and eigenvalues of ``B(λ_i)``
        with shape ``(N, d)``. ``None`` when they are not accurate enough, or when the
        matrices are not finite or differ in shape.

    Raises
    ------
    ValueError
        If ``adjacency`` is ``"dual_random_walk"`` or unknown.
    """
    assembled = _factor_pencil_blocks(
        hop_matrices=hop_matrices,
        edge_index=edge_index,
        num_nodes=num_nodes,
        adjacency=adjacency,
        edge_weight=edge_weight,
        residual_tol=residual_tol,
    )
    if assembled is None:
        return None
    adjacency_eigenvalues, blocks, _ = assembled
    eigenvalues = _linalg.eigvals(blocks)
    if not _factors_finite(eigenvalues):
        return None
    return adjacency_eigenvalues, eigenvalues


def spectrum_k_eff_kronecker_polynomial(
    *,
    hop_matrices: Sequence[Tensor],
    edge_index: Tensor,
    num_nodes: int,
    adjacency: GraphAdjacency | str,
    edge_weight: Tensor | None = None,
    time_step: float = 1.0,
    residual_tol: float = DEFAULT_KRONECKER_ADJ_RESIDUAL_TOL,
) -> KoopmanSpectrum | None:
    """Return the spectrum of ``Σ_k Â^k ⊗ K_k`` with its modes.

    The result has the form of :func:`~koopman_graph.compute_spectrum`, without
    ``diagnostics``.

    Parameters
    ----------
    hop_matrices : sequence of Tensor
        Matrices ``(K_0, …, K_P)`` of the same shape ``(d, d)``.
    edge_index : Tensor
        Edge index with shape ``(2, num_edges)``.
    num_nodes : int
        Number of nodes ``N``.
    adjacency : {"symmetric", "random_walk", "laplacian"}
        How the adjacency is normalized. With ``"laplacian"``, ``Â`` stands for
        ``D_out - A``.
    edge_weight : Tensor or None, optional
        Edge weights with shape ``(num_edges,)``.
    time_step : float, optional
        Time between snapshots, positive. Default is ``1.0``.
    residual_tol : float, optional
        Largest accepted relative residual of the eigenvectors of ``Â``. Default is
        ``1e-4``.

    Returns
    -------
    KoopmanSpectrum or None
        Spectrum with the largest magnitude first. ``None`` when it is not accurate
        enough, when the matrices are not finite or differ in shape, or when
        ``time_step`` is not positive.

    Raises
    ------
    ValueError
        If ``adjacency`` is ``"dual_random_walk"`` or unknown.
    """
    if time_step <= 0:
        return None
    pairs = _k_eff_eigenpairs_kronecker_polynomial(
        hop_matrices=hop_matrices,
        edge_index=edge_index,
        num_nodes=num_nodes,
        adjacency=adjacency,
        edge_weight=edge_weight,
        residual_tol=residual_tol,
    )
    if pairs is None:
        return None
    return _discrete_spectrum_from_eigenpairs(pairs, time_step)


def spectrum_k_eff_kronecker_sum(
    *,
    k_self: Tensor,
    k_nbr: Tensor,
    edge_index: Tensor,
    num_nodes: int,
    adjacency: GraphAdjacency | str,
    edge_weight: Tensor | None = None,
    time_step: float = 1.0,
    residual_tol: float = DEFAULT_KRONECKER_ADJ_RESIDUAL_TOL,
) -> KoopmanSpectrum | None:
    """Return the spectrum of ``I ⊗ K_self + Â ⊗ K_nbr`` with its modes.

    The case ``P = 1`` of :func:`spectrum_k_eff_kronecker_polynomial`.

    Parameters
    ----------
    k_self : Tensor
        Self matrix with shape ``(d, d)``.
    k_nbr : Tensor
        Neighbor matrix with shape ``(d, d)``.
    edge_index : Tensor
        Edge index with shape ``(2, num_edges)``.
    num_nodes : int
        Number of nodes ``N``.
    adjacency : {"symmetric", "random_walk"}
        How the adjacency is normalized.
    edge_weight : Tensor or None, optional
        Edge weights with shape ``(num_edges,)``.
    time_step : float, optional
        Time between snapshots, positive. Default is ``1.0``.
    residual_tol : float, optional
        Largest accepted relative residual of the eigenvectors of ``Â``. Default is
        ``1e-4``.

    Returns
    -------
    KoopmanSpectrum or None
        Spectrum with the largest magnitude first, or ``None`` when it is not accurate
        enough.

    Raises
    ------
    ValueError
        If ``adjacency`` is not ``"symmetric"`` or ``"random_walk"``.
    """
    return spectrum_k_eff_kronecker_polynomial(
        hop_matrices=(k_self, k_nbr),
        edge_index=edge_index,
        num_nodes=num_nodes,
        adjacency=adjacency,
        edge_weight=edge_weight,
        time_step=time_step,
        residual_tol=residual_tol,
    )


def spectrum_l_eff_kronecker_sum(
    *,
    l_self: Tensor,
    l_nbr: Tensor,
    edge_index: Tensor,
    num_nodes: int,
    adjacency: GraphAdjacency | str,
    edge_weight: Tensor | None = None,
    residual_tol: float = DEFAULT_KRONECKER_ADJ_RESIDUAL_TOL,
) -> KoopmanSpectrum | None:
    """Return the spectrum of the generator ``I ⊗ L_self + Â ⊗ L_nbr`` with its modes.

    The result has the form of
    :func:`~koopman_graph.analysis.compute_generator_spectrum`: growth rates are real
    parts, and frequencies are imaginary parts divided by ``2π``.

    Parameters
    ----------
    l_self : Tensor
        Self generator with shape ``(d, d)``.
    l_nbr : Tensor
        Neighbor generator with shape ``(d, d)``.
    edge_index : Tensor
        Edge index with shape ``(2, num_edges)``.
    num_nodes : int
        Number of nodes ``N``.
    adjacency : {"symmetric", "random_walk"}
        How the adjacency is normalized.
    edge_weight : Tensor or None, optional
        Edge weights with shape ``(num_edges,)``.
    residual_tol : float, optional
        Largest accepted relative residual of the eigenvectors of ``Â``. Default is
        ``1e-4``.

    Returns
    -------
    KoopmanSpectrum or None
        Spectrum with the slowest decay first, or ``None`` when it is not accurate
        enough.

    Raises
    ------
    ValueError
        If ``adjacency`` is not ``"symmetric"`` or ``"random_walk"``.
    """
    pairs = _k_eff_eigenpairs_kronecker_polynomial(
        hop_matrices=(l_self, l_nbr),
        edge_index=edge_index,
        num_nodes=num_nodes,
        adjacency=adjacency,
        edge_weight=edge_weight,
        residual_tol=residual_tol,
    )
    if pairs is None:
        return None
    eigenvalues, eigenvectors = pairs
    order = generator_mode_order(eigenvalues)
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]
    magnitudes = eigenvalues.abs()
    growth_rates = eigenvalues.real
    frequencies = eigenvalues.imag / (2 * torch.pi)
    return KoopmanSpectrum(
        eigenvalues=eigenvalues,
        eigenvectors=eigenvectors,
        magnitudes=magnitudes,
        growth_rates=growth_rates,
        frequencies=frequencies,
        time_step=1.0,
        is_generator=True,
    )
