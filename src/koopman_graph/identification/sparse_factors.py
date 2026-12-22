"""Sparse least-squares fit of a graph Koopman operator.

Finds which entries of the self matrix :math:`K_{\\mathrm{self}}` and the neighbor
matrix :math:`K_{\\mathrm{nbr}}` are needed in

.. math::

    Z_{t+1}
    \\approx
    Z_t K_{\\mathrm{self}}^{\\top}
    +
    (\\hat A Z_t) K_{\\mathrm{nbr}}^{\\top}.

Small entries or groups are removed by sequential thresholding (Brunton et al., 2016) or
by a group-lasso iteration, and the remaining ones are fitted again without penalty.

To make an operator sparse while training a model, use
:class:`~koopman_graph.losses.KoopmanSparsityLoss`. To find polynomial equations for the
latent states, use :func:`~koopman_graph.analysis.identify_sparse_dynamics`. Pan et al.
(2021) prune an EDMD dictionary by multi-task feature learning, a different problem.

References
----------
Brunton, S. L., Proctor, J. L. & Kutz, J. N. (2016). Discovering
governing equations from data by sparse identification of nonlinear
dynamical systems. *Proceedings of the National Academy of Sciences*,
113(15), 3932–3937. https://doi.org/10.1073/pnas.1517384113
(``Brunton2016SINDy``)

Pan, S., Arnold-Medabalimi, N. & Duraisamy, K. (2021). Sparsity-promoting
algorithms for the discovery of informative Koopman-invariant subspaces.
*Journal of Fluid Mechanics*, 917, A18. https://doi.org/10.1017/jfm.2021.271
(``Pan2021SparseSubspace``)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor

from koopman_graph import _linalg
from koopman_graph.graph_utils.topology import (
    dense_random_walk_normalized_adjacency,
    dense_symmetric_normalized_adjacency,
)

__all__ = [
    "DEFAULT_GROUP_LASSO_MAX_ITER",
    "DEFAULT_STLSQ_MAX_ITER",
    "SparseFactorGroup",
    "SparseFactorMethod",
    "SparseFactorReport",
    "identify_sparse_graph_factors",
]

SparseFactorGroup = Literal["none", "self_nbr", "orbit"]
SparseFactorMethod = Literal["stlsq", "group_lasso"]
SparseFactorAdjacency = Literal["symmetric", "random_walk"]

DEFAULT_STLSQ_MAX_ITER = 10
DEFAULT_GROUP_LASSO_MAX_ITER = 200
_ISTA_REL_TOL = 1e-8
_GROUPS = frozenset({"none", "self_nbr", "orbit"})
_METHODS = frozenset({"stlsq", "group_lasso"})
_ADJACENCIES = frozenset({"symmetric", "random_walk"})


@dataclass(frozen=True)
class SparseFactorReport:
    """Sparse matrices of a graph operator.

    The matrices act on row vectors, ``Z_next = Z @ K_self.T + (Â Z) @ K_nbr.T``.
    Removed entries are exactly zero.

    Attributes
    ----------
    K_self, K_nbr : Tensor
        Self and neighbor matrices with shape ``(d, d)``.
    active_mask_self, active_mask_nbr : Tensor
        ``True`` for entries that were kept.
    residual : float
        Mean squared one-step error in latent space.
    nnz : int
        Number of nonzero entries in both matrices.
    n_samples : int
        Number of transitions, counting nodes separately.
    method : {"stlsq", "group_lasso"}
        Method used to select entries.
    group : {"none", "self_nbr", "orbit"}
        Which entries were kept or removed together.
    threshold : float
        Threshold used.
    """

    K_self: Tensor
    K_nbr: Tensor
    active_mask_self: Tensor
    active_mask_nbr: Tensor
    residual: float
    nnz: int
    n_samples: int
    method: SparseFactorMethod
    group: SparseFactorGroup
    threshold: float

    def __post_init__(self) -> None:
        """Check shapes, error, and counts.

        Raises
        ------
        ValueError
            If the shapes differ, ``residual`` is not finite, or a count is invalid.
        """
        if self.K_self.shape != self.K_nbr.shape:
            msg = (
                "K_self and K_nbr must share shape, "
                f"got {tuple(self.K_self.shape)} vs {tuple(self.K_nbr.shape)}"
            )
            raise ValueError(msg)
        if self.K_self.ndim != 2 or self.K_self.shape[0] != self.K_self.shape[1]:
            msg = f"K_self must be square 2-D, got shape {tuple(self.K_self.shape)}"
            raise ValueError(msg)
        if self.active_mask_self.shape != self.K_self.shape:
            msg = "active_mask_self must match K_self"
            raise ValueError(msg)
        if self.active_mask_nbr.shape != self.K_nbr.shape:
            msg = "active_mask_nbr must match K_nbr"
            raise ValueError(msg)
        if not _finite_float(self.residual) or self.residual < 0.0:
            msg = f"residual must be a finite non-negative float, got {self.residual}"
            raise ValueError(msg)
        if self.nnz < 0 or self.n_samples < 1:
            msg = (
                "nnz must be non-negative and n_samples >= 1, "
                f"got nnz={self.nnz}, n_samples={self.n_samples}"
            )
            raise ValueError(msg)
        if self.threshold < 0.0:
            msg = f"threshold must be non-negative, got {self.threshold}"
            raise ValueError(msg)


def _finite_float(value: float) -> bool:
    """Return whether a number is finite.

    Parameters
    ----------
    value : float
        Number to test.

    Returns
    -------
    bool
        ``False`` for infinite values and NaN.
    """
    return value == value and value not in (float("inf"), float("-inf"))


def _assemble_adjacency(
    edge_index: Tensor,
    *,
    num_nodes: int,
    edge_weight: Tensor | None,
    dtype: torch.dtype,
    adjacency: SparseFactorAdjacency,
) -> Tensor:
    """Build the normalized adjacency matrix :math:`\\hat A`.

    Parameters
    ----------
    edge_index : Tensor
        Edges with shape ``(2, E)``.
    num_nodes : int
        Number of nodes ``N``.
    edge_weight : Tensor or None
        Edge weights with shape ``(E,)``, non-negative.
    dtype : torch.dtype
        Data type of the encodings.
    adjacency : {"symmetric", "random_walk"}
        Normalization.

    Returns
    -------
    Tensor
        Dense matrix with shape ``(N, N)``.

    Raises
    ------
    ValueError
        If ``edge_index`` has the wrong shape or refers to missing nodes.
    """
    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        msg = (
            f"edge_index must have shape (2, num_edges), got {tuple(edge_index.shape)}"
        )
        raise ValueError(msg)
    if int(edge_index.numel()) > 0:
        max_index = int(edge_index.max().item())
        min_index = int(edge_index.min().item())
        if min_index < 0 or max_index >= num_nodes:
            msg = (
                f"edge_index entries must lie in [0, {num_nodes}), "
                f"got min={min_index}, max={max_index}"
            )
            raise ValueError(msg)
    if adjacency == "symmetric":
        return dense_symmetric_normalized_adjacency(
            edge_index,
            num_nodes,
            edge_weight=edge_weight,
            dtype=dtype,
        )
    return dense_random_walk_normalized_adjacency(
        edge_index,
        num_nodes,
        edge_weight=edge_weight,
        dtype=dtype,
        direction="forward",
    )


def _stacked_design(
    z_pairs: Tensor,
    adjacency: Tensor,
) -> tuple[Tensor, Tensor]:
    """Build the regressors ``[Z | ÂZ]`` and targets ``Z_next``.

    Parameters
    ----------
    z_pairs : Tensor
        Encodings with shape ``(T, N, d)``.
    adjacency : Tensor
        Normalized adjacency with shape ``(N, N)``.

    Returns
    -------
    tuple of Tensor
        Regressors with shape ``((T-1) N, 2d)`` and targets with shape ``((T-1) N, d)``.
    """
    current = z_pairs[:-1]
    target = z_pairs[1:]
    shift = adjacency.to(device=current.device, dtype=current.dtype)
    neighbor = shift @ current
    left = current.reshape(-1, current.shape[-1])
    right = neighbor.reshape(-1, neighbor.shape[-1])
    design = torch.cat([left, right], dim=1)
    return design, target.reshape(-1, target.shape[-1])


def _group_masks(
    group: SparseFactorGroup,
    latent_dim: int,
    *,
    device: torch.device,
) -> tuple[Tensor, ...]:
    """Return one mask per group of entries in the stacked solution.

    Parameters
    ----------
    group : {"none", "self_nbr", "orbit"}
        Which entries belong together.
    latent_dim : int
        Latent width ``d``.
    device : torch.device
        Device of the masks.

    Returns
    -------
    tuple of Tensor
        Masks with shape ``(2d, d)``.
    """
    rows = 2 * latent_dim
    cols = latent_dim
    if group == "none":
        masks = []
        for row in range(rows):
            for col in range(cols):
                mask = torch.zeros(rows, cols, dtype=torch.bool, device=device)
                mask[row, col] = True
                masks.append(mask)
        return tuple(masks)
    if group == "self_nbr":
        self_mask = torch.zeros(rows, cols, dtype=torch.bool, device=device)
        self_mask[:latent_dim] = True
        neighbor_mask = torch.zeros(rows, cols, dtype=torch.bool, device=device)
        neighbor_mask[latent_dim:] = True
        return (self_mask, neighbor_mask)
    masks = []
    for col in range(cols):
        mask = torch.zeros(rows, cols, dtype=torch.bool, device=device)
        mask[:, col] = True
        masks.append(mask)
    return tuple(masks)


def _threshold_groups(
    solution: Tensor,
    masks: tuple[Tensor, ...],
    threshold: float,
) -> Tensor:
    """Set groups with a Euclidean norm below ``threshold`` to zero.

    Parameters
    ----------
    solution : Tensor
        Stacked matrices ``[K_self.T; K_nbr.T]`` with shape ``(2d, d)``.
    masks : tuple of Tensor
        One mask per group.
    threshold : float
        Smallest norm to keep. For single entries this is the absolute value.

    Returns
    -------
    Tensor
        Copy of ``solution`` with small groups removed.
    """
    out = solution.clone()
    for mask in masks:
        values = out[mask]
        if float(values.norm().item()) < threshold:
            out[mask] = 0
    return out


def _refit_on_support(
    design: Tensor,
    target: Tensor,
    support: Tensor,
) -> Tensor:
    """Fit the kept entries again by least squares without penalty.

    Parameters
    ----------
    design : Tensor
        Regressors with shape ``(M, 2d)``.
    target : Tensor
        Targets with shape ``(M, d)``.
    support : Tensor
        ``True`` for kept entries, shape ``(2d, d)``.

    Returns
    -------
    Tensor
        Solution with removed entries exactly zero.
    """
    latent_dim = target.shape[1]
    solution = torch.zeros(
        design.shape[1],
        latent_dim,
        dtype=design.dtype,
        device=design.device,
    )
    shared_rows = torch.equal(support, support[:, :1].expand_as(support))
    if shared_rows:
        active = support[:, 0]
        if not bool(active.any().item()):
            return solution
        fitted = torch.linalg.lstsq(design[:, active], target).solution
        solution[active] = fitted
        return solution
    for col in range(latent_dim):
        active = support[:, col]
        if not bool(active.any().item()):
            continue
        fitted = torch.linalg.lstsq(design[:, active], target[:, col]).solution
        solution[active, col] = fitted
    return solution


def _stlsq_factors(
    design: Tensor,
    target: Tensor,
    masks: tuple[Tensor, ...],
    *,
    threshold: float,
    max_iter: int,
) -> Tensor:
    """Alternate thresholding and refitting until the kept entries settle.

    Parameters
    ----------
    design, target : Tensor
        Regressors and targets.
    masks : tuple of Tensor
        One mask per group.
    threshold : float
        Smallest group norm to keep.
    max_iter : int
        Largest number of iterations.

    Returns
    -------
    Tensor
        Sparse solution with shape ``(2d, d)``.
    """
    solution = torch.linalg.lstsq(design, target).solution
    for _ in range(max_iter):
        previous = solution.clone()
        solution = _threshold_groups(solution, masks, threshold)
        support = solution.abs() > 0
        solution = _refit_on_support(design, target, support)
        solution = _threshold_groups(solution, masks, threshold)
        if torch.allclose(solution, previous):
            break
    return solution


def _group_soft_threshold(
    solution: Tensor,
    masks: tuple[Tensor, ...],
    tau: float,
) -> Tensor:
    """Shrink the norm of each group by ``tau``, or to zero.

    Parameters
    ----------
    solution : Tensor
        Stacked matrices.
    masks : tuple of Tensor
        One mask per group.
    tau : float
        Amount of shrinkage.

    Returns
    -------
    Tensor
        Shrunken copy of ``solution``.
    """
    out = solution.clone()
    for mask in masks:
        values = out[mask]
        norm = float(values.norm().item())
        if norm == 0.0:
            continue
        scale = max(0.0, 1.0 - tau / norm)
        out[mask] = values * scale
    return out


def _ista_group_lasso(
    design: Tensor,
    target: Tensor,
    masks: tuple[Tensor, ...],
    *,
    threshold: float,
    max_iter: int,
) -> Tensor:
    """Select groups with a group-lasso iteration, then refit.

    Parameters
    ----------
    design, target : Tensor
        Regressors and targets.
    masks : tuple of Tensor
        One mask per group.
    threshold : float
        Penalty ``λ``, also used as the smallest group norm to keep.
    max_iter : int
        Largest number of iterations.

    Returns
    -------
    Tensor
        Sparse solution with shape ``(2d, d)``.
    """
    gram = design.T @ design
    lipschitz = _linalg.eigvalsh(gram).amax()
    step = 1.0 / float(lipschitz.clamp(min=1e-12).item())
    solution = torch.linalg.lstsq(design, target).solution
    for _ in range(max_iter):
        previous = solution.clone()
        residual = design @ solution - target
        solution = solution - step * (design.T @ residual)
        solution = _group_soft_threshold(solution, masks, step * threshold)
        delta = (solution - previous).norm()
        scale = previous.norm().clamp(min=1e-12)
        if float((delta / scale).item()) < _ISTA_REL_TOL:
            break
    solution = _threshold_groups(solution, masks, threshold)
    support = solution.abs() > 0
    solution = _refit_on_support(design, target, support)
    return _threshold_groups(solution, masks, threshold)


def identify_sparse_graph_factors(
    z_pairs: Tensor,
    edge_index: Tensor,
    *,
    group: SparseFactorGroup = "self_nbr",
    method: SparseFactorMethod = "stlsq",
    threshold: float,
    edge_weight: Tensor | None = None,
    adjacency: SparseFactorAdjacency = "symmetric",
    max_iter: int | None = None,
) -> SparseFactorReport:
    """Fit a graph operator with as few nonzero entries as possible.

    Compare the residual at several thresholds. It rises sharply once needed entries are
    removed.

    Parameters
    ----------
    z_pairs : Tensor
        Encodings of consecutive snapshots with shape ``(T, N, d)`` and ``T >= 2``.
    edge_index : Tensor
        Edges with shape ``(2, E)``.
    group : {"none", "self_nbr", "orbit"}, optional
        Which entries are kept or removed together. ``"self_nbr"`` (default) treats each
        matrix as one group and thus tests whether neighbors matter at all. ``"none"``
        treats every entry separately. ``"orbit"`` groups row ``i`` of both matrices,
        which holds everything that drives latent coordinate ``i``.
    method : {"stlsq", "group_lasso"}, optional
        ``"stlsq"`` (default) is sequentially thresholded least squares.
        ``"group_lasso"`` shrinks groups by proximal gradient steps. Both end with a fit
        without penalty.
    threshold : float
        Smallest group norm to keep, or smallest absolute value for ``group="none"``.
        The group lasso also uses it as the penalty weight ``λ``.
    edge_weight : Tensor or None, optional
        Edge weights with shape ``(E,)``. ``None`` (default) weights every edge equally.
    adjacency : {"symmetric", "random_walk"}, optional
        Normalization of the adjacency matrix. Default is ``"symmetric"``. Use the one
        of the model that produced the encodings.
    max_iter : int or None, optional
        Largest number of iterations. ``None`` (default) means ``10`` for ``"stlsq"``
        and ``200`` for ``"group_lasso"``.

    Returns
    -------
    SparseFactorReport
        Matrices, kept entries, and residual.

    Raises
    ------
    ValueError
        If a shape or argument is invalid, or ``T < 2``.
    """
    if group not in _GROUPS:
        msg = f"group must be one of {sorted(_GROUPS)}, got {group!r}"
        raise ValueError(msg)
    if method not in _METHODS:
        msg = f"method must be one of {sorted(_METHODS)}, got {method!r}"
        raise ValueError(msg)
    if adjacency not in _ADJACENCIES:
        msg = (
            "adjacency must be 'symmetric' or 'random_walk' "
            f"(dual random-walk is out of scope), got {adjacency!r}"
        )
        raise ValueError(msg)
    if threshold < 0.0 or not _finite_float(float(threshold)):
        msg = f"threshold must be a finite non-negative float, got {threshold}"
        raise ValueError(msg)
    if z_pairs.ndim != 3:
        msg = f"z_pairs must have shape (T, N, d), got {tuple(z_pairs.shape)}"
        raise ValueError(msg)
    num_times, num_nodes, latent_dim = (int(dim) for dim in z_pairs.shape)
    if num_times < 2:
        msg = f"z_pairs requires T >= 2 consecutive encodings, got T={num_times}"
        raise ValueError(msg)
    if num_nodes < 1 or latent_dim < 1:
        msg = f"z_pairs requires N >= 1 and d >= 1, got N={num_nodes}, d={latent_dim}"
        raise ValueError(msg)
    if not z_pairs.is_floating_point():
        msg = f"z_pairs must be floating-point, got {z_pairs.dtype}"
        raise ValueError(msg)
    if max_iter is None:
        resolved_iter = (
            DEFAULT_STLSQ_MAX_ITER
            if method == "stlsq"
            else DEFAULT_GROUP_LASSO_MAX_ITER
        )
    else:
        resolved_iter = int(max_iter)
    if resolved_iter < 1:
        msg = f"max_iter must be >= 1, got {resolved_iter}"
        raise ValueError(msg)

    z_pairs = _linalg.on_solver_device(z_pairs)
    shift = _assemble_adjacency(
        edge_index,
        num_nodes=num_nodes,
        edge_weight=edge_weight,
        dtype=z_pairs.dtype,
        adjacency=adjacency,
    )
    design, target = _stacked_design(z_pairs, shift)
    masks = _group_masks(group, latent_dim, device=z_pairs.device)
    if method == "stlsq":
        stacked = _stlsq_factors(
            design,
            target,
            masks,
            threshold=float(threshold),
            max_iter=resolved_iter,
        )
    else:
        stacked = _ista_group_lasso(
            design,
            target,
            masks,
            threshold=float(threshold),
            max_iter=resolved_iter,
        )
    k_self = stacked[:latent_dim].T.contiguous()
    k_nbr = stacked[latent_dim:].T.contiguous()
    residual = float((design @ stacked - target).square().mean().item())
    mask_self = k_self.abs() > 0
    mask_nbr = k_nbr.abs() > 0
    nnz = int(mask_self.sum().item() + mask_nbr.sum().item())
    return SparseFactorReport(
        K_self=k_self,
        K_nbr=k_nbr,
        active_mask_self=mask_self,
        active_mask_nbr=mask_nbr,
        residual=residual,
        nnz=nnz,
        n_samples=int(design.shape[0]),
        method=method,
        group=group,
        threshold=float(threshold),
    )
