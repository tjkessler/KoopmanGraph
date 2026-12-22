"""Residual dynamic mode decomposition (ResDMD) on a fixed dictionary.

For each eigenpair of an EDMD matrix, ResDMD measures how well the eigenfunction
:math:`g` satisfies :math:`\\mathcal{K}g=\\lambda g` on data. A mode with a small
residual is supported by the data. A mode with a large residual comes from the choice of
dictionary. With growing data the residual converges to
:math:`\\|(\\mathcal{K}-\\lambda)g\\|/\\|g\\|` for the infinite-dimensional Koopman
operator.

You supply the values of the dictionary: raw states, polynomial or radial features, or
encodings from a frozen encoder. To test the modes of a trained model directly, use
:func:`~koopman_graph.analysis.spectral_residuals`, which measures residuals in the
learned latent space and is a different quantity.

The number of transition pairs ``n`` must exceed the rank ``r`` of the dictionary. With
``n <= r``, least squares reproduces every target exactly and the in-sample residual is
zero for any data, including noise. :func:`~koopman_graph.analysis.resdmd` then reports
``+inf`` residuals, trusts no mode, and warns. Held-out pairs, node pooling, or a
smaller ``rank`` make the residual informative again.

References
----------
Colbrook, M. J. and Townsend, A. (2023/2024). Rigorous data-driven computation
of spectral properties of Koopman operators for dynamical systems.
*Communications on Pure and Applied Mathematics*, 77(1), 221–283.
https://doi.org/10.1002/cpa.22125 (``ColbrookTownsend2023ResDMD``)

Colbrook, M. J., Ayton, L. J., and Szőke, M. (2023). Residual dynamic mode
decomposition: robust and verified Koopmanism. *Journal of Fluid Mechanics*,
955, A21. https://doi.org/10.1017/jfm.2022.1052
(``Colbrook2023ResidualDMD``)
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from koopman_graph import _linalg
from koopman_graph.analysis._galerkin import (
    _validate_pair_shapes,
    _validate_regularization,
)

__all__ = [
    "ResDMDReport",
    "resdmd",
    "resdmd_from_encodings",
]


@dataclass(frozen=True)
class ResDMDReport:
    """Eigenvalues and residuals of an EDMD matrix on a fixed dictionary.

    Attributes
    ----------
    eigenvalues : Tensor
        Complex eigenvalues with shape ``(k,)``, largest magnitude first.
    residuals : Tensor
        Non-negative residuals with shape ``(k,)``. ``+inf`` marks a mode that the data
        cannot assess: every mode when ``vacuous`` is ``True``, or a mode that the
        held-out pairs do not excite.
    eigenvectors : Tensor
        Dictionary coefficients of the eigenfunctions, complex with shape ``(m, k)``,
        one column per eigenvalue.
    num_pairs : int
        Number of transition pairs used to fit the EDMD matrix.
    tolerance : float
        Largest residual accepted by :meth:`trustworthy_mask`.
    rank : int or None
        Dimension of the retained dictionary subspace. ``None`` when a report is built
        without it.
    vacuous : bool
        ``True`` when ``num_pairs <= rank`` and there are no held-out pairs, so the
        in-sample residual would be zero for any data.
    held_out : bool
        Whether residuals were evaluated on pairs not used in the fit.
    """

    eigenvalues: Tensor
    residuals: Tensor
    eigenvectors: Tensor
    num_pairs: int
    tolerance: float
    rank: int | None = None
    vacuous: bool = False
    held_out: bool = False

    def trustworthy_mask(self) -> Tensor:
        """Return which modes have a residual of at most ``tolerance``.

        Returns
        -------
        Tensor
            Boolean tensor with shape ``(k,)``. All ``False`` when
            ``vacuous`` is ``True``.
        """
        if self.vacuous:
            return torch.zeros_like(self.residuals, dtype=torch.bool)
        return self.residuals <= self.tolerance


def resdmd(
    psi0: Tensor,
    psi1: Tensor,
    *,
    tolerance: float = 1e-2,
    regularization: float = 0.0,
    num_modes: int | None = None,
    rank: int | None = None,
    rcond: float | None = None,
    heldout_psi0: Tensor | None = None,
    heldout_psi1: Tensor | None = None,
) -> ResDMDReport:
    """Compute ResDMD residuals for the modes of an EDMD fit.

    For an eigenpair :math:`(\\lambda, g)` the residual is

    .. math::

        \\mathrm{res}(\\lambda, g)^2 =
        \\frac{\\|\\Psi_1 g-\\lambda\\Psi_0 g\\|_2^2}{\\|\\Psi_0 g\\|_2^2}
        =
        \\frac{g^{H}
        (G_{11} - \\lambda G_{01}^{H} - \\bar{\\lambda} G_{01}
        + |\\lambda|^{2} G_{00}) g}
        {g^{H} G_{00} g}.

    The left form is evaluated, because the right one loses precision to cancellation.
    Read the residual as a relative error per step: 0.01 means that the eigenfunction
    advances by :math:`\\lambda` up to 1 percent.

    In-sample residuals are optimistic when ``num_pairs`` is only slightly larger than
    the dictionary. Pass held-out pairs in that case. For modes of a trained model use
    :func:`~koopman_graph.analysis.spectral_residuals`.

    The EDMD problem is solved on the leading left singular vectors of ``psi0``.
    Directions with a singular value below ``rcond * s_max`` (unused or collinear
    features) are dropped, so at most ``min(num_pairs, m)`` eigenpairs are returned.

    Parameters
    ----------
    psi0 : Tensor
        Observables at time ``t`` with shape ``(num_pairs, m)``.
    psi1 : Tensor
        Observables at time ``t + 1`` with the same shape as ``psi0``.
    tolerance : float, optional
        Largest residual accepted by :meth:`ResDMDReport.trustworthy_mask`. Default is
        ``1e-2``.
    regularization : float, optional
        Tikhonov strength ``ε >= 0`` in the EDMD matrix ``A = (G00 + εI)⁺ G01``.
        Residuals do not include it. Default is ``0.0``.
    num_modes : int or None, optional
        Number of eigenpairs of largest magnitude to keep. ``None`` (default) keeps all.
    rank : int or None, optional
        Largest dimension of the retained dictionary subspace. Set it when ``num_pairs``
        does not exceed the dictionary size. ``None`` (default) keeps the numerical
        rank.
    rcond : float or None, optional
        Relative singular-value cutoff that defines the numerical rank. ``None``
        (default) uses ``max(num_pairs, m)`` times the machine epsilon of ``psi0``.
    heldout_psi0, heldout_psi1 : Tensor or None, optional
        Transition pairs with shape ``(num_heldout, m)`` not used in the fit. When
        given, eigenpairs come from ``psi0`` and ``psi1`` and residuals from these
        pairs. Default is ``None``.

    Returns
    -------
    ResDMDReport
        Eigenvalues in order of descending magnitude, with residuals and eigenvectors.

    Raises
    ------
    ValueError
        If pair shapes are invalid, ``tolerance`` or ``regularization`` is negative,
        ``num_modes`` or ``rank`` is outside ``1..m``, only one held-out matrix is
        given, or ``psi0`` is zero.

    Warns
    -----
    UserWarning
        If ``num_pairs`` does not exceed the retained rank and no held-out pairs are
        given. Residuals are then ``+inf`` and no mode is trusted.
    """
    if tolerance < 0.0:
        msg = f"tolerance must be ≥ 0, got {tolerance}"
        raise ValueError(msg)
    _validate_pair_shapes(psi0, psi1)
    _validate_regularization(regularization)
    num_pairs, dict_dim = int(psi0.shape[0]), int(psi0.shape[1])
    for name, value in (("num_modes", num_modes), ("rank", rank)):
        if value is not None and (value < 1 or value > dict_dim):
            msg = f"{name} must lie in 1..{dict_dim} when set; got {value}"
            raise ValueError(msg)
    if (heldout_psi0 is None) != (heldout_psi1 is None):
        msg = "heldout_psi0 and heldout_psi1 must be given together"
        raise ValueError(msg)
    if heldout_psi0 is not None and heldout_psi1 is not None:
        _validate_pair_shapes(heldout_psi0, heldout_psi1)
        if int(heldout_psi0.shape[1]) != dict_dim:
            msg = (
                f"held-out pairs must have dictionary width {dict_dim}, "
                f"got {int(heldout_psi0.shape[1])}"
            )
            raise ValueError(msg)

    psi0, psi1 = _linalg.on_solver_device(psi0), _linalg.on_solver_device(psi1)
    if heldout_psi0 is not None and heldout_psi1 is not None:
        heldout_psi0 = _linalg.on_solver_device(heldout_psi0)
        heldout_psi1 = _linalg.on_solver_device(heldout_psi1)
    dtype = torch.complex128 if psi0.is_complex() else torch.float64
    left = psi0.to(dtype)
    right = psi1.to(dtype)
    basis, singular_values, coefficients = torch.linalg.svd(left, full_matrices=False)
    peak = float(singular_values[0])
    if not math.isfinite(peak) or peak <= 0.0:
        msg = "psi0 must contain a finite, nonzero observable"
        raise ValueError(msg)
    if rcond is None:
        rcond = max(num_pairs, dict_dim) * float(torch.finfo(psi0.dtype).eps)
    kept = int((singular_values > rcond * peak).sum())
    kept = kept if rank is None else min(kept, rank)
    basis = basis[:, :kept]
    singular_values = singular_values[:kept]
    # Columns of ``lift`` express the orthonormal coordinates psi0 @ lift.
    lift = coefficients[:kept].mH / singular_values

    # (G00 + eps I)^+ G01 written in those orthonormal coordinates.
    shrinkage = singular_values.square() / (singular_values.square() + regularization)
    edmd = shrinkage.unsqueeze(1) * (basis.mH @ (right @ lift))
    eigenvalues, vectors = _linalg.eig(edmd.to(torch.complex128))
    order = torch.argsort(eigenvalues.abs(), descending=True)
    if num_modes is not None:
        order = order[:num_modes]
    eigenvalues = eigenvalues[order]
    eigenvectors = lift.to(torch.complex128) @ vectors[:, order]

    held_out = heldout_psi0 is not None and heldout_psi1 is not None
    vacuous = not held_out and num_pairs <= kept
    if vacuous:
        warnings.warn(
            f"ResDMD residuals are uninformative: {num_pairs} transition "
            f"pairs do not exceed the dictionary rank {kept}, so any data "
            "fits exactly. Residuals are set to +inf and no mode is trusted. "
            "Use more pairs, pool nodes (resdmd_from_encodings), lower rank=, "
            "or pass held-out pairs.",
            UserWarning,
            stacklevel=2,
        )
        residuals = torch.full(
            (int(eigenvalues.shape[0]),),
            math.inf,
            dtype=torch.float64,
            device=psi0.device,
        )
    elif heldout_psi0 is not None and heldout_psi1 is not None:
        residuals = _snapshot_residuals(
            heldout_psi0, heldout_psi1, eigenvalues, eigenvectors
        )
    else:
        residuals = _snapshot_residuals(left, right, eigenvalues, eigenvectors)

    return ResDMDReport(
        eigenvalues=eigenvalues,
        residuals=residuals,
        eigenvectors=eigenvectors,
        num_pairs=num_pairs,
        tolerance=float(tolerance),
        rank=kept,
        vacuous=vacuous,
        held_out=held_out,
    )


def resdmd_from_encodings(
    encodings: Tensor | Sequence[Tensor],
    *,
    pool_nodes: bool = True,
    heldout_encodings: Tensor | Sequence[Tensor] | None = None,
    tolerance: float = 1e-2,
    regularization: float = 0.0,
    num_modes: int | None = None,
    rank: int | None = None,
    rcond: float | None = None,
) -> ResDMDReport:
    """Compute ResDMD residuals from encoded trajectories.

    A per-node operator applies one :math:`d\\times d` map to every node, so its
    dictionary has width ``d`` and each node contributes its own transition pairs, ``(T
    - 1) * N`` in total. For an operator that couples nodes, set ``pool_nodes=False``:
    the dictionary then has width ``N * d`` and only ``T - 1`` pairs, so the residual is
    informative only when ``T - 1 > N * d`` or with held-out trajectories.

    Parameters
    ----------
    encodings : Tensor or sequence of Tensor
        Latent states with shape ``(T, N, d)`` or ``(T, d)``, or one such tensor per
        trajectory. Pairs never cross from one trajectory to the next.
    pool_nodes : bool, optional
        ``True`` (default) treats nodes as samples of a dictionary of width ``d``.
        ``False`` flattens each snapshot to ``N * d`` columns. Both give the same result
        for ``(T, d)`` input.
    heldout_encodings : Tensor or sequence of Tensor or None, optional
        Trajectories used only to evaluate residuals. Default is ``None``.
    tolerance, regularization, num_modes, rank, rcond
        Passed to :func:`~koopman_graph.analysis.resdmd`.

    Returns
    -------
    ResDMDReport
        Residuals of the pooled or flattened dictionary.

    Raises
    ------
    ValueError
        If no trajectory is given, a trajectory has fewer than two snapshots, or its
        shape is neither ``(T, d)`` nor ``(T, N, d)``.
    """
    psi0, psi1 = _encoding_pairs(encodings, pool_nodes=pool_nodes)
    held0: Tensor | None = None
    held1: Tensor | None = None
    if heldout_encodings is not None:
        held0, held1 = _encoding_pairs(heldout_encodings, pool_nodes=pool_nodes)
    return resdmd(
        psi0,
        psi1,
        tolerance=tolerance,
        regularization=regularization,
        num_modes=num_modes,
        rank=rank,
        rcond=rcond,
        heldout_psi0=held0,
        heldout_psi1=held1,
    )


def _encoding_pairs(
    encodings: Tensor | Sequence[Tensor],
    *,
    pool_nodes: bool,
) -> tuple[Tensor, Tensor]:
    """Stack the transition pairs of one or more trajectories.

    Parameters
    ----------
    encodings : Tensor or sequence of Tensor
        Trajectories with shape ``(T, N, d)`` or ``(T, d)``.
    pool_nodes : bool
        Treat nodes as samples (``True``) or as dictionary columns.

    Returns
    -------
    tuple of Tensor
        Source and target rows, each ``(num_pairs, m)``.

    Raises
    ------
    ValueError
        If a trajectory layout is invalid or no trajectory is given.
    """
    trajectories = [encodings] if isinstance(encodings, Tensor) else list(encodings)
    if not trajectories:
        msg = "encodings must contain at least one trajectory"
        raise ValueError(msg)
    sources: list[Tensor] = []
    targets: list[Tensor] = []
    for trajectory in trajectories:
        if trajectory.ndim not in {2, 3}:
            msg = (
                "encodings must have shape (T, d) or (T, N, d), "
                f"got {tuple(trajectory.shape)}"
            )
            raise ValueError(msg)
        if trajectory.shape[0] < 2:
            msg = (
                "each trajectory needs at least two snapshots, "
                f"got T={int(trajectory.shape[0])}"
            )
            raise ValueError(msg)
        frames = trajectory.detach()
        if not pool_nodes:
            frames = frames.reshape(frames.shape[0], -1)
        width = frames.shape[-1]
        sources.append(frames[:-1].reshape(-1, width))
        targets.append(frames[1:].reshape(-1, width))
    return torch.cat(sources, dim=0), torch.cat(targets, dim=0)


def _snapshot_residuals(
    psi0: Tensor,
    psi1: Tensor,
    eigenvalues: Tensor,
    eigenvectors: Tensor,
) -> Tensor:
    """Compute ``‖Ψ₁g − λΨ₀g‖ / ‖Ψ₀g‖`` for each eigenpair.

    Parameters
    ----------
    psi0, psi1 : Tensor
        Transition pairs with shape ``(num_pairs, m)``.
    eigenvalues : Tensor
        Eigenvalues with shape ``(k,)``.
    eigenvectors : Tensor
        Coefficient columns with shape ``(m, k)``.

    Returns
    -------
    Tensor
        Residuals with shape ``(k,)``. ``+inf`` when ``Ψ₀g`` is zero up to rounding, so
        the pairs do not excite that mode.
    """
    source = psi0.to(torch.complex128)
    current = source @ eigenvectors
    advanced = psi1.to(torch.complex128) @ eigenvectors
    numerator = torch.linalg.vector_norm(advanced - current * eigenvalues, dim=0)
    denominator = torch.linalg.vector_norm(current, dim=0)
    floor = (
        max(psi0.shape)
        * torch.finfo(psi0.dtype).eps
        * torch.linalg.matrix_norm(source)
        * torch.linalg.vector_norm(eigenvectors, dim=0)
    )
    excited = denominator > floor
    return torch.where(
        excited,
        numerator / torch.where(excited, denominator, torch.ones_like(denominator)),
        torch.full_like(numerator, math.inf),
    )
