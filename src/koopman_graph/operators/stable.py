"""Operators that are stable by construction and can still oscillate.

This is the ``"stable"`` parameterization. It covers every stable matrix, complex
eigenvalues included. The parameterizations ``"schur"``, ``"lyapunov"``, and
``"dissipative"`` force real eigenvalues and cannot represent a damped rotation.

Discrete time
-------------
A real matrix has spectral radius below ``r`` exactly when it is similar to
``r`` times a strict contraction, so

.. math::

    K = r \\, T^{-1} C T, \\qquad \\|C\\|_2 < 1.

``T`` is lower triangular with a positive diagonal. ``C`` is the leading block
of a ``2d × 2d`` rotation, which reaches every contraction (Halmos dilation).
All parameters are unconstrained. The same model set is parameterized
differently by Fan, Yi, Rye, Shi and Manchester (2024), *Learning Stable Koopman
Embeddings for Identification and Control*, https://arxiv.org/abs/2401.08153.

The factor ``T`` also bounds transients:
``‖K^k‖ ≤ cond(T) r^k`` for every ``k``.

Networks
--------
For ``K_eff = I ⊗ K_self + Â ⊗ K_nbr`` with a symmetric ``Â`` whose eigenvalues
lie in ``[-1, 1]``, choose two contractions ``C_+`` and ``C_-`` and one shared
``T``:

.. math::

    K_{self} = \\tfrac{r}{2} T^{-1}(C_+ + C_-)T, \\qquad
    K_{nbr} = \\tfrac{r}{2} T^{-1}(C_+ - C_-)T.

Each graph-Fourier block ``K_self + μ K_nbr`` is then ``r`` times a convex
combination of ``C_+`` and ``C_-`` in the metric of ``T``. The bound
``ρ(K_eff) ≤ r`` therefore holds for every undirected graph of any size, and for
any sequence of such graphs, because the metric does not depend on the graph.
Directed and multi-hop filters use a more conservative split: the terms share a
budget ``w_0 + w_1 + … = 1`` with ``K_i = r w_i T^{-1} C_i T``. This is valid
whenever each graph filter has norm at most one.

Continuous time
---------------
Every Hurwitz matrix can be written ``L = (J - R) Q`` with ``J`` skew-symmetric
and ``R``, ``Q`` positive definite (Gillis and Sharma, 2017, *On computing the
distance to stability for matrices using linear dissipative Hamiltonian
systems*, https://doi.org/10.1016/j.automatica.2017.07.047).

Rounding
--------
Rounding moves the eigenvalues by up to about ``cond(T)`` times the precision,
which matters in single precision once ``T`` is ill-conditioned. The assembled
matrices are therefore measured in double precision. If they and the rounding of
later sums could pass the bound, they are scaled down, or shifted to faster decay
in continuous time, by just enough. Otherwise they are returned bit for bit.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor, nn

from koopman_graph import _linalg
from koopman_graph.operators._cache import MatrixCache
from koopman_graph.operators.contract import (
    InitMode,
    cayley_orthogonal,
    skew_noise,
    strict_spectral_bound,
)

__all__ = [
    "StableGraphFactors",
    "StableGraphGenerators",
    "assemble_stable_generator",
    "assemble_stable_matrix",
    "contraction_from_skew",
    "is_undirected_topology",
    "metric_factor",
    "skew_from_contraction",
    "stable_parameters_from_matrix",
]

_DISSIPATION_FLOOR = 1e-6
# Rounding of K_self + mu K_nbr and of the correction itself, in units of the precision.
_ROUNDING_STEPS = 8.0


def _in_metric(
    terms: Sequence[Tensor], factor: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    """Return ``T M T^{-1}`` for each term, and the scale of rounding errors.

    Parameters
    ----------
    terms : sequence of Tensor
        Assembled ``(d, d)`` matrices.
    factor : Tensor
        Lower-triangular ``T``.

    Returns
    -------
    tuple of Tensor
        The similar matrices ``(terms, d, d)``, the sum of the Frobenius norms of the
        terms, and ``cond(T)``. Rounding a weighted sum of the terms changes its norm
        by at most the product of the last two and the precision, times a small
        number. In double precision on the CPU, without gradient.
    """
    metric = factor.detach().cpu().double()
    exact = torch.stack([term.detach().cpu().double() for term in terms])
    similar = torch.linalg.solve_triangular(
        metric, metric @ exact, upper=False, left=False
    )
    return similar, torch.linalg.matrix_norm(exact).sum(), torch.linalg.cond(metric)


def _realized_radius(
    terms: Sequence[Tensor],
    factor: Tensor,
    *,
    symmetric_filter: bool,
    roundings: int = 1,
) -> Tensor:
    """Bound the spectral radius of a network from its assembled matrices.

    Takes the better of two bounds: the norm in the metric of ``T``, which is tight, and
    the Frobenius norm, which does not suffer from an ill-conditioned ``T``.

    Parameters
    ----------
    terms : sequence of Tensor
        ``(K_self, K_1, …)`` as assembled.
    factor : Tensor
        Lower-triangular ``T``.
    symmetric_filter : bool
        Whether there is at most one coupling, with filter eigenvalues in ``[-1, 1]``.
    roundings : int, optional
        How many later roundings to allow for. Default is ``1``.

    Returns
    -------
    Tensor
        Double-precision scalar on the CPU, without gradient.
    """
    similar, size, condition = _in_metric(terms, factor)
    precision = roundings * _ROUNDING_STEPS * torch.finfo(factor.dtype).eps
    if symmetric_filter and len(terms) == 2:
        extremes = torch.stack([similar[0] + similar[1], similar[0] - similar[1]])
        norm = torch.linalg.matrix_norm(extremes, ord=2).max()
    else:
        norm = torch.linalg.matrix_norm(similar, ord=2).sum()
    return torch.minimum(norm + precision * condition * size, (1 + precision) * size)


def _realized_growth(terms: Sequence[Tensor], factor: Tensor) -> tuple[Tensor, Tensor]:
    """Bound the largest real part of a network from its assembled generators.

    Takes the better of two bounds: the numerical range in the metric of ``T``, which is
    tight, and the plain one, which does not suffer from an ill-conditioned ``T``.

    Parameters
    ----------
    terms : sequence of Tensor
        ``(L_self,)`` or ``(L_self, L_nbr)`` as assembled.
    factor : Tensor
        Lower-triangular ``T``.

    Returns
    -------
    tuple of Tensor
        The bound, and the decay to add to ``L_self`` so that it becomes negative.
        Double precision on the CPU, without gradient.
    """
    similar, size, condition = _in_metric(terms, factor)
    plain = torch.stack([term.detach().cpu().double() for term in terms])
    precision = _ROUNDING_STEPS * torch.finfo(factor.dtype).eps
    growths = []
    for matrices, error in ((similar, precision * condition), (plain, precision)):
        if len(terms) == 2:
            matrices = torch.stack(
                [matrices[0] + matrices[1], matrices[0] - matrices[1]]
            )
        top = torch.linalg.eigvalsh(0.5 * (matrices + matrices.mT)).max()
        growths.append(top + error * size)
    # The shift is rounded too. Twice the growth covers that, unless T is so
    # ill-conditioned that its metric cannot certify anything.
    usable = precision * condition * factor.shape[0] ** 0.5 < 0.25
    shifts = [2.0 * growth.clamp(min=0.0) for growth in growths]
    shifts[0] = torch.where((growths[0] <= 0) | usable, shifts[0], shifts[1])
    return torch.stack(growths).min(), torch.stack(shifts).min()


def _scale_into_bound(
    terms: Sequence[Tensor],
    factor: Tensor,
    max_spectral_radius: float,
    *,
    symmetric_filter: bool,
) -> tuple[Tensor, ...]:
    """Scale matrices down if rounding could take a network past its bound.

    Parameters
    ----------
    terms : sequence of Tensor
        ``(K_self, K_1, …)`` as assembled.
    factor : Tensor
        Lower-triangular ``T``.
    max_spectral_radius : float
        Upper limit on the spectral radius.
    symmetric_filter : bool
        See :func:`_realized_radius`.

    Returns
    -------
    tuple of Tensor
        The terms, unchanged unless the correction is needed.
    """
    # Scaling rounds once more, so that the result still measures within the bound.
    radius = _realized_radius(
        terms, factor, symmetric_filter=symmetric_filter, roundings=2
    )
    scale = (max_spectral_radius / radius).clamp(max=1.0).to(factor)
    return tuple(scale * term for term in terms)


def _shift_into_bound(terms: Sequence[Tensor], factor: Tensor) -> tuple[Tensor, ...]:
    """Add decay to ``L_self`` if rounding could make a mode of a network grow.

    Parameters
    ----------
    terms : sequence of Tensor
        ``(L_self,)`` or ``(L_self, L_nbr)`` as assembled.
    factor : Tensor
        Lower-triangular ``T``.

    Returns
    -------
    tuple of Tensor
        The terms, unchanged unless the correction is needed.
    """
    shift = _realized_growth(terms, factor)[1].to(factor)
    identity = torch.eye(factor.shape[0], dtype=factor.dtype, device=factor.device)
    return (terms[0] - shift * identity, *terms[1:])


def _with_value(bound: Tensor, realized: Tensor) -> Tensor:
    """Replace the value of a bound by a measured one and keep its gradient.

    Parameters
    ----------
    bound : Tensor
        Bound computed from the parameters.
    realized : Tensor
        Bound measured on the assembled matrices.

    Returns
    -------
    Tensor
        ``realized``, with the gradient of ``bound``.
    """
    return bound + (realized.to(bound) - bound.detach())


def metric_factor(metric_raw: Tensor) -> Tensor:
    """Build the lower-triangular factor ``T`` with a positive diagonal.

    Parameters
    ----------
    metric_raw : Tensor
        Unconstrained ``(d, d)`` parameters; the diagonal is exponentiated.

    Returns
    -------
    Tensor
        Invertible lower-triangular matrix.
    """
    return torch.tril(metric_raw, diagonal=-1) + torch.diag(
        torch.exp(torch.diagonal(metric_raw))
    )


def contraction_from_skew(skew_params: Tensor) -> Tensor:
    """Return the leading ``d × d`` block of a ``2d × 2d`` rotation.

    Parameters
    ----------
    skew_params : Tensor
        Unconstrained ``(2d, 2d)`` parameters.

    Returns
    -------
    Tensor
        Matrix with spectral norm at most one.
    """
    width = skew_params.shape[0] // 2
    return cayley_orthogonal(skew_params)[:width, :width]


def skew_from_contraction(contraction: Tensor) -> Tensor:
    """Return parameters whose :func:`contraction_from_skew` is ``contraction``.

    Parameters
    ----------
    contraction : Tensor
        Square matrix with spectral norm below one.

    Returns
    -------
    Tensor
        Skew-symmetric ``(2d, 2d)`` parameters.
    """
    width = contraction.shape[0]
    left, values, right = torch.linalg.svd(contraction)
    defect = torch.sqrt((1.0 - values**2).clamp_min(0.0))
    left_defect = (left * defect) @ left.T
    right_defect = (right.T * defect) @ right
    rotation = torch.cat(
        [
            torch.cat([contraction, -left_defect], dim=1),
            torch.cat([right_defect, contraction.T], dim=1),
        ]
    )
    identity = torch.eye(2 * width, dtype=contraction.dtype, device=contraction.device)
    return torch.linalg.solve((rotation + identity).T, (rotation - identity).T).T


def _to_metric(matrix: Tensor, factor: Tensor) -> Tensor:
    """Return ``T^{-1} M T`` for lower-triangular ``T``.

    Parameters
    ----------
    matrix : Tensor
        Square matrix ``M``.
    factor : Tensor
        Lower-triangular ``T``.

    Returns
    -------
    Tensor
        Similar matrix.
    """
    # The solver returns column-major storage, which ``torch.kron`` rejects.
    return torch.linalg.solve_triangular(
        factor, matrix @ factor, upper=False
    ).contiguous()


def assemble_stable_matrix(
    skew_params: Tensor, metric_raw: Tensor, max_spectral_radius: float
) -> Tensor:
    """Assemble ``K = r T^{-1} C T``.

    Parameters
    ----------
    skew_params : Tensor
        ``(2d, 2d)`` parameters of the contraction ``C``.
    metric_raw : Tensor
        ``(d, d)`` parameters of ``T``.
    max_spectral_radius : float
        Upper limit on the spectral radius.

    Returns
    -------
    Tensor
        Matrix with spectral radius below ``max_spectral_radius``.
    """
    radius = strict_spectral_bound(max_spectral_radius)
    factor = metric_factor(metric_raw)
    matrix = radius * _to_metric(contraction_from_skew(skew_params), factor)
    return _scale_into_bound(
        [matrix], factor, max_spectral_radius, symmetric_filter=True
    )[0]


def stable_parameters_from_matrix(
    matrix: Tensor, max_spectral_radius: float = 1.0
) -> tuple[Tensor, Tensor]:
    """Return ``(skew_params, metric_raw)`` that reproduce a stable matrix.

    Parameters
    ----------
    matrix : Tensor
        Real square matrix with spectral radius below the strict bound.
    max_spectral_radius : float, optional
        Upper limit used by the parameterization. Default is ``1.0``.

    Returns
    -------
    tuple of Tensor
        Parameters accepted by :func:`assemble_stable_matrix`.

    Raises
    ------
    ValueError
        If the spectral radius is not below the strict bound.
    """
    radius = strict_spectral_bound(max_spectral_radius)
    scaled = matrix / radius
    spectral_radius = float(_linalg.eigvals(scaled).abs().max())
    if spectral_radius >= 1.0:
        msg = (
            "matrix is not strictly stable at this bound: spectral radius "
            f"{spectral_radius * radius:.6g} >= {radius:.6g}"
        )
        raise ValueError(msg)
    # Smith doubling for A' X A - X = -I.
    metric = torch.eye(matrix.shape[0], dtype=matrix.dtype, device=matrix.device)
    power = scaled
    for _ in range(64):
        update = power.T @ metric @ power
        metric = metric + update
        power = power @ power
        if float(update.norm()) <= torch.finfo(matrix.dtype).eps * float(metric.norm()):
            break
    # X = T'T with T lower triangular: reverse, factor, reverse back.
    factor = torch.linalg.cholesky(metric.flip(0, 1)).flip(0, 1).T
    contraction = torch.linalg.solve_triangular(
        factor.T, (factor @ scaled).T, upper=True
    ).T
    metric_raw = torch.tril(factor, diagonal=-1) + torch.diag(
        torch.log(torch.diagonal(factor))
    )
    return skew_from_contraction(contraction), metric_raw


def _initial_contraction(
    like: Tensor, init_mode: InitMode, init_scale: float
) -> Tensor:
    """Return a starting contraction for the requested initialization.

    Parameters
    ----------
    like : Tensor
        ``(d, d)`` tensor supplying shape, dtype, and device.
    init_mode : InitMode
        Initialization strategy.
    init_scale : float
        Rotation noise and relative gap from the bound.

    Returns
    -------
    Tensor
        Matrix with spectral norm below one.

    Raises
    ------
    ValueError
        If ``init_mode`` is unknown.
    """
    identity = torch.eye(like.shape[0], dtype=like.dtype, device=like.device)
    if init_mode == "identity":
        return (1.0 - 1e-3) * identity
    if init_mode == "identity_noise":
        gap = min(max(init_scale, 1e-3), 0.5)
        return (1.0 - gap) * _linalg.matrix_exp(skew_noise(like, init_scale))
    if init_mode == "xavier":
        draw = nn.init.xavier_uniform_(torch.empty_like(like))
        return 0.9 * draw / _linalg.spectral_norm(draw)
    msg = f"Unknown init_mode: {init_mode!r}"
    raise ValueError(msg)


def reset_stable_parameters(
    skew_params: Tensor,
    metric_raw: Tensor,
    *,
    init_mode: InitMode,
    init_scale: float,
) -> None:
    """Reinitialize the parameters of a stable matrix in place.

    Parameters
    ----------
    skew_params : Tensor
        ``(2d, 2d)`` contraction parameters.
    metric_raw : Tensor
        ``(d, d)`` metric parameters, reset to ``T = I``.
    init_mode : InitMode
        Initialization strategy.
    init_scale : float
        Noise scale.
    """
    with torch.no_grad():
        metric_raw.zero_()
        skew_params.copy_(
            skew_from_contraction(
                _initial_contraction(metric_raw, init_mode, init_scale)
            )
        )


def stable_bound(
    skew_params: Tensor, metric_raw: Tensor, max_spectral_radius: float
) -> Tensor:
    """Return the certified bound ``r ‖C‖_2`` on the spectral radius.

    When rounding matters, the bound is measured on the assembled matrix instead.

    Parameters
    ----------
    skew_params : Tensor
        Contraction parameters.
    metric_raw : Tensor
        Parameters of ``T``.
    max_spectral_radius : float
        Upper limit on the spectral radius.

    Returns
    -------
    Tensor
        Scalar bound.
    """
    norm = _linalg.spectral_norm(contraction_from_skew(skew_params))
    matrix = assemble_stable_matrix(skew_params, metric_raw, max_spectral_radius)
    realized = _realized_radius(
        [matrix], metric_factor(metric_raw), symmetric_filter=True
    )
    return _with_value(strict_spectral_bound(max_spectral_radius) * norm, realized)


def assemble_stable_generator(
    skew_params: Tensor, dissipation: Tensor, metric_raw: Tensor
) -> Tensor:
    """Assemble the Hurwitz generator ``L = (J - R) Q``.

    Parameters
    ----------
    skew_params : Tensor
        ``(d, d)`` parameters; ``J`` is their skew-symmetric part.
    dissipation : Tensor
        ``(d, d)`` parameters ``G`` with ``R = G G' + eps I``.
    metric_raw : Tensor
        ``(d, d)`` parameters of ``T`` with ``Q = T' T``.

    Returns
    -------
    Tensor
        Matrix whose eigenvalues all have negative real part.
    """
    factor = metric_factor(metric_raw)
    generator = _structure(skew_params, dissipation) @ (factor.T @ factor)
    return _shift_into_bound([generator], factor)[0]


def _structure(skew_params: Tensor, dissipation: Tensor) -> Tensor:
    """Return ``J - R`` with ``J`` skew-symmetric and ``R`` positive definite.

    Parameters
    ----------
    skew_params : Tensor
        Parameters of ``J``.
    dissipation : Tensor
        Parameters ``G`` of ``R = G G' + eps I``.

    Returns
    -------
    Tensor
        Matrix with negative-definite symmetric part.
    """
    identity = torch.eye(
        dissipation.shape[0], dtype=dissipation.dtype, device=dissipation.device
    )
    skew = 0.5 * (skew_params - skew_params.T)
    return skew - dissipation @ dissipation.T - _DISSIPATION_FLOOR * identity


def reset_stable_generator(
    skew_params: Tensor,
    dissipation: Tensor,
    metric_raw: Tensor,
    *,
    init_mode: InitMode,
    init_scale: float,
) -> None:
    """Reinitialize a stable generator near ``L = 0`` in place.

    Parameters
    ----------
    skew_params, dissipation, metric_raw : Tensor
        Parameters of :func:`assemble_stable_generator`.
    init_mode : InitMode
        Initialization strategy.
    init_scale : float
        Rotation noise and starting decay rate.

    Raises
    ------
    ValueError
        If ``init_mode`` is unknown.
    """
    decay = max(init_scale, 1e-3)
    with torch.no_grad():
        metric_raw.zero_()
        dissipation.copy_(torch.eye(dissipation.shape[0]) * decay**0.5)
        if init_mode == "identity":
            skew_params.zero_()
        elif init_mode == "identity_noise":
            skew_params.copy_(skew_noise(skew_params, init_scale))
        elif init_mode == "xavier":
            nn.init.xavier_uniform_(skew_params)
        else:
            msg = f"Unknown init_mode: {init_mode!r}"
            raise ValueError(msg)


def stable_generator_bound(
    skew_params: Tensor, dissipation: Tensor, metric_raw: Tensor
) -> Tensor:
    """Return a certified upper bound on the largest real part.

    ``L`` is similar to ``T (J - R) T'``, whose symmetric part is
    ``-T R T'``, so no eigenvalue has real part above
    ``-lambda_min(T R T')``.

    Parameters
    ----------
    skew_params, dissipation, metric_raw : Tensor
        Parameters of :func:`assemble_stable_generator`.

    Returns
    -------
    Tensor
        Negative scalar bound.
    """
    factor = metric_factor(metric_raw)
    similar = factor @ _structure(skew_params, dissipation) @ factor.T
    bound = _linalg.eigvalsh(0.5 * (similar + similar.T)).max()
    generator = assemble_stable_generator(skew_params, dissipation, metric_raw)
    return _with_value(bound, _realized_growth([generator], factor)[0])


def is_undirected_topology(
    edge_index: Tensor, num_nodes: int, edge_weight: Tensor | None = None
) -> bool:
    """Return whether weights are non-negative and every edge has an equal reverse.

    Under these conditions the normalized adjacency has its spectrum in
    ``[-1, 1]``, which the ``"stable"`` bound relies on.

    Parameters
    ----------
    edge_index : Tensor
        Edge index with shape ``(2, E)``.
    num_nodes : int
        Number of nodes.
    edge_weight : Tensor or None, optional
        Edge weights with shape ``(E,)``.

    Returns
    -------
    bool
        ``True`` for symmetric non-negative topologies, including empty ones.
        Reverse weights may differ by a relative ``1e-5``.
    """
    if edge_index.numel() == 0:
        return True
    weight = (
        torch.ones(edge_index.shape[1], device=edge_index.device)
        if edge_weight is None
        else edge_weight.detach()
    )
    if bool((weight < 0).any()):
        return False
    source, target = edge_index
    # Forward edges count +w and reversed ones -w; an undirected graph cancels.
    keys = torch.cat([source * num_nodes + target, target * num_nodes + source])
    _, group = torch.unique(keys, return_inverse=True)
    empty = torch.zeros(int(group.max()) + 1, dtype=weight.dtype, device=weight.device)
    balance = empty.index_add(0, group, torch.cat([weight, -weight]))
    total = empty.index_add(0, group, torch.cat([weight, weight]))
    return bool((balance.abs() <= 1e-5 * total).all())


class _VersionedFactors(nn.Module):
    """Assemble a tuple of matrices once per set of parameter values."""

    def __init__(self) -> None:
        """Start with an empty cache."""
        super().__init__()
        self._assembled = MatrixCache()

    def clear_assembled_cache(self) -> None:
        """Forget the assembled matrix so the next read builds a fresh graph.

        Loss evaluations call this first. Reusing a matrix whose graph was
        already freed by ``backward`` would fail under gradient accumulation.
        """
        self._assembled.clear()

    def matrices(self) -> tuple[Tensor, ...]:
        """Return the assembled factor matrices.

        Returns
        -------
        tuple of Tensor
            Self factor first, then the coupling factors.
        """
        parameters = tuple(self.parameters())
        cached = self._assembled.get(parameters)
        if cached is not None:
            return cached
        return self._assembled.put(self._assemble(), parameters)

    def _assemble(self) -> tuple[Tensor, ...]:
        """Assemble the factor matrices from the parameters.

        Returns
        -------
        tuple of Tensor
            Factor matrices.
        """
        raise NotImplementedError


class StableGraphFactors(_VersionedFactors):
    """Matrices ``(K_self, K_1, …)`` of a network that are stable together.

    Parameters
    ----------
    latent_dim : int
        Latent width ``d``.
    num_couplings : int
        Number of coupling factors beside ``K_self``.
    max_spectral_radius : float
        Upper limit ``r`` on ``ρ(K_eff)``.
    shared_symmetric_filter : bool
        ``True`` when there is at most one coupling and its graph filter is
        symmetric with spectrum in ``[-1, 1]``. This selects the tight split;
        otherwise the terms share a norm budget.
    init_mode : InitMode
        Initialization of ``K_self``. Couplings start near zero.
    init_scale : float
        Noise scale.
    """

    def __init__(
        self,
        latent_dim: int,
        num_couplings: int,
        max_spectral_radius: float,
        *,
        shared_symmetric_filter: bool,
        init_mode: InitMode,
        init_scale: float,
    ) -> None:
        """Allocate and initialize the parameters.

        Parameters
        ----------
        latent_dim, num_couplings : int
            Latent width and number of couplings.
        max_spectral_radius : float
            Upper limit on ``ρ(K_eff)``.
        shared_symmetric_filter : bool
            Whether to use the tight split, as described in the class.
        init_mode, init_scale
            Initialization of ``K_self``.
        """
        super().__init__()
        self.num_couplings = num_couplings
        self.max_spectral_radius = max_spectral_radius
        self.shared_symmetric_filter = shared_symmetric_filter
        self.init_mode = init_mode
        self.init_scale = init_scale
        terms = num_couplings + 1
        self.skews = nn.Parameter(torch.zeros(terms, 2 * latent_dim, 2 * latent_dim))
        self.metric_raw = nn.Parameter(torch.zeros(latent_dim, latent_dim))
        if not shared_symmetric_filter:
            self.budget_logits = nn.Parameter(torch.zeros(terms))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Start near the per-node map with small couplings."""
        with torch.no_grad():
            self.metric_raw.zero_()
            for index in range(self.skews.shape[0]):
                start = _initial_contraction(
                    self.metric_raw,
                    self.init_mode,
                    self.init_scale,
                )
                self.skews[index].copy_(skew_from_contraction(start))
            if not self.shared_symmetric_filter:
                self.budget_logits.zero_()
                self.budget_logits[0] = 4.0

    def _contractions(self) -> list[Tensor]:
        """Return the contraction of every term.

        Returns
        -------
        list of Tensor
            Matrices with spectral norm at most one.
        """
        return [contraction_from_skew(skew) for skew in self.skews]

    def _assemble(self) -> tuple[Tensor, ...]:
        """Assemble ``(K_self, K_1, …)``.

        Returns
        -------
        tuple of Tensor
            Factor matrices.
        """
        radius = strict_spectral_bound(self.max_spectral_radius)
        factor = metric_factor(self.metric_raw)
        contractions = self._contractions()
        if self.shared_symmetric_filter:
            if self.num_couplings == 0:
                split = contractions
            else:
                plus, minus = contractions
                split = [0.5 * (plus + minus), 0.5 * (plus - minus)]
        else:
            budget = torch.softmax(self.budget_logits, dim=0)
            split = [
                share * contraction
                for share, contraction in zip(budget, contractions, strict=True)
            ]
        return _scale_into_bound(
            [radius * _to_metric(term, factor) for term in split],
            factor,
            self.max_spectral_radius,
            symmetric_filter=self.shared_symmetric_filter,
        )

    def certified_bound(self) -> Tensor:
        """Return a bound on ``ρ(K_eff)`` that holds for every admissible graph.

        Returns
        -------
        Tensor
            Scalar below ``max_spectral_radius``.
        """
        radius = strict_spectral_bound(self.max_spectral_radius)
        norms = torch.stack([_linalg.spectral_norm(c) for c in self._contractions()])
        if self.shared_symmetric_filter:
            bound = radius * norms.max()
        else:
            bound = radius * (torch.softmax(self.budget_logits, dim=0) * norms).sum()
        realized = _realized_radius(
            self.matrices(),
            metric_factor(self.metric_raw),
            symmetric_filter=self.shared_symmetric_filter,
        )
        return _with_value(bound, realized)

    def transient_factor(self) -> Tensor:
        """Return ``cond(T)``, which bounds ``‖K_eff^k‖ / ρ_bound^k``.

        The bound is for the symmetric filter. Random-walk filters multiply it
        by ``sqrt(d_max / d_min)``, the ratio of the largest to the smallest
        node degree.

        When this factor times the floating-point precision approaches ``1e-4``, the
        matrices are scaled down to keep the bound. Use double precision then.

        Returns
        -------
        Tensor
            Scalar at least one.
        """
        factor = metric_factor(self.metric_raw)
        return torch.linalg.cond(_linalg.on_solver_device(factor)).to(factor)


class StableGraphGenerators(_VersionedFactors):
    """Generators ``(L_self, L_nbr)`` of a network that are stable together.

    Uses two generators ``(J - R) Q`` with the same ``Q``. All eigenvalues of
    ``L_self + μ L_nbr`` then have negative real part, with one Lyapunov function
    for every ``μ`` in ``[-1, 1]``.

    Parameters
    ----------
    latent_dim : int
        Latent width ``d``.
    init_mode : InitMode
        Initialization of ``L_self``. ``L_nbr`` starts near zero.
    init_scale : float
        Rotation noise and starting decay rate.
    """

    def __init__(
        self, latent_dim: int, *, init_mode: InitMode, init_scale: float
    ) -> None:
        """Allocate and initialize the parameters.

        Parameters
        ----------
        latent_dim : int
            Latent width ``d``.
        init_mode, init_scale
            Initialization of ``L_self``.
        """
        super().__init__()
        self.init_mode = init_mode
        self.init_scale = init_scale
        self.skews = nn.Parameter(torch.zeros(2, latent_dim, latent_dim))
        self.dissipations = nn.Parameter(torch.zeros(2, latent_dim, latent_dim))
        self.metric_raw = nn.Parameter(torch.zeros(latent_dim, latent_dim))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Start both generators near zero."""
        self.clear_assembled_cache()
        for index in range(2):
            reset_stable_generator(
                self.skews.data[index],
                self.dissipations.data[index],
                self.metric_raw.data,
                init_mode=self.init_mode,
                init_scale=self.init_scale,
            )

    def _assemble(self) -> tuple[Tensor, ...]:
        """Assemble ``(L_self, L_nbr)``.

        Returns
        -------
        tuple of Tensor
            Factor generators.
        """
        factor = metric_factor(self.metric_raw)
        plus, minus = (
            _structure(skew, dissipation) @ (factor.T @ factor)
            for skew, dissipation in zip(self.skews, self.dissipations, strict=True)
        )
        return _shift_into_bound([0.5 * (plus + minus), 0.5 * (plus - minus)], factor)

    def certified_bound(self) -> Tensor:
        """Return a bound on ``max Re λ(L_eff)`` for every undirected graph.

        Returns
        -------
        Tensor
            Negative scalar.
        """
        bound = torch.stack(
            [
                stable_generator_bound(skew, dissipation, self.metric_raw)
                for skew, dissipation in zip(self.skews, self.dissipations, strict=True)
            ]
        ).max()
        factor = metric_factor(self.metric_raw)
        return _with_value(bound, _realized_growth(self.matrices(), factor)[0])
