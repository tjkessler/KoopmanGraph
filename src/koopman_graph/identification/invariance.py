"""How well a set of observables can support a linear model.

A linear operator can advance the observables of an encoder exactly only if their span
is invariant: the dynamics map it into itself. The rows of ``Psi_0`` and ``Psi_1`` are
encodings of consecutive snapshots, and their column spans are the sampled versions of
the observable subspace :math:`\\mathcal{S}` and of :math:`\\mathcal{K}\\mathcal{S}`.
The invariance proximity of Haseli and Cortés is the sine of the largest principal angle
between them,

.. math::

    \\eta
    =
    \\sin\\theta_{\\max}(\\mathcal{S},\\mathcal{K}\\mathcal{S})
    =
    \\max_{f\\in\\mathcal{S}}
    \\frac{\\|\\mathcal{K}f-P_{\\mathcal{S}}\\mathcal{K}f\\|}
         {\\|\\mathcal{K}f\\|},

the worst relative one-step error of the best linear model on :math:`\\mathcal{S}`. It
is 0 when the subspace is invariant on the sampled transitions. It depends on the
encoder and the data, not on the fitted ``K``, for which the report gives the same
worst-case ratio.

References
----------
Haseli, M. & Cortés, J. (2023). Invariance proximity: closed-form
error bounds for finite-dimensional Koopman-based models.
arXiv:2311.13033.
(``HaseliCortes2023``)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from koopman_graph import _linalg

__all__ = [
    "SINGULAR_VALUE_REL_CUTOFF",
    "SubspaceInvarianceReport",
    "subspace_invariance_report",
]

SINGULAR_VALUE_REL_CUTOFF = 1e-8
_MIN_HELDOUT_TIMES = 4


@dataclass(frozen=True)
class SubspaceInvarianceReport:
    """Invariance of the encoded observables and error of the fitted operator.

    Both numbers are relative errors without unit, computed on the sampled transitions.
    A high ``leakage`` means that no linear operator fits well: change the encoder, add
    delays, or increase ``latent_dim``. A low ``leakage`` with a high ``operator_error``
    means that ``K`` is the problem: fit it by least squares.

    Attributes
    ----------
    leakage : float
        Invariance proximity :math:`\\eta=\\sin\\theta_{\\max}` in ``[0, 1]``. 0 means
        invariant on this data.
    n_samples : int
        Number of transitions, counting nodes separately.
    rank : int
        Numerical rank of the encodings.
    held_out : bool
        Whether only the last half of the sequence was used.
    operator_error : float or None
        Largest relative one-step error of the given ``K``,
        :math:`\\max_f\\|\\Psi_1f-\\Psi_0K^{\\top}f\\|/\\|\\Psi_1f\\|` over observables
        with :math:`\\Psi_1f\\neq 0`. It is never below ``leakage``. ``None`` when not
        computed.
    """

    leakage: float
    n_samples: int
    rank: int
    held_out: bool
    operator_error: float | None = None

    def __post_init__(self) -> None:
        """Check the values and counts.

        Raises
        ------
        ValueError
            If ``leakage`` or ``operator_error`` is negative or not finite, or a count
            is invalid.
        """
        if self.operator_error is not None and (
            not math.isfinite(float(self.operator_error)) or self.operator_error < 0.0
        ):
            msg = (
                "operator_error must be a finite non-negative float, "
                f"got {self.operator_error!r}"
            )
            raise ValueError(msg)
        if isinstance(self.leakage, bool) or not isinstance(self.leakage, (int, float)):
            msg = f"leakage must be a finite float, got {type(self.leakage).__name__}"
            raise ValueError(msg)
        if not math.isfinite(float(self.leakage)) or self.leakage < 0.0:
            msg = f"leakage must be a finite non-negative float, got {self.leakage!r}"
            raise ValueError(msg)
        if isinstance(self.n_samples, bool) or not isinstance(self.n_samples, int):
            msg = (
                f"n_samples must be a positive int, got {type(self.n_samples).__name__}"
            )
            raise ValueError(msg)
        if self.n_samples < 1:
            msg = f"n_samples must be >= 1, got {self.n_samples}"
            raise ValueError(msg)
        if isinstance(self.rank, bool) or not isinstance(self.rank, int):
            msg = f"rank must be a positive int, got {type(self.rank).__name__}"
            raise ValueError(msg)
        if self.rank < 1:
            msg = f"rank must be >= 1, got {self.rank}"
            raise ValueError(msg)
        if type(self.held_out) is not bool:
            msg = f"held_out must be a bool, got {type(self.held_out).__name__}"
            raise ValueError(msg)


def _as_time_major(encodings: Tensor) -> Tensor:
    """Check that encodings have time first and latent width last.

    Parameters
    ----------
    encodings : Tensor
        Encodings with shape ``(T, d)`` or ``(T, N, d)``.

    Returns
    -------
    Tensor
        The same tensor.

    Raises
    ------
    ValueError
        If the tensor has another number of dimensions.
    """
    if encodings.ndim not in {2, 3}:
        msg = (
            "encodings must have shape (T, d) or (T, N, d), "
            f"got {tuple(encodings.shape)}"
        )
        raise ValueError(msg)
    return encodings


def _select_window(encodings: Tensor, held_out: bool) -> Tensor:
    """Return all snapshots or only the last half.

    Parameters
    ----------
    encodings : Tensor
        Encodings with time on the first axis.
    held_out : bool
        Keep only ``encodings[T // 2 :]``.

    Returns
    -------
    Tensor
        Selected snapshots.

    Raises
    ------
    ValueError
        If ``held_out`` is ``True`` and there are fewer than 4 snapshots.
    """
    n_times = encodings.shape[0]
    if not held_out:
        if n_times < 1:
            msg = "encodings must contain at least one snapshot"
            raise ValueError(msg)
        return encodings
    if n_times < _MIN_HELDOUT_TIMES:
        msg = (
            "held_out=True requires at least "
            f"{_MIN_HELDOUT_TIMES} snapshots, got {n_times}"
        )
        raise ValueError(msg)
    return encodings[n_times // 2 :]


def _orthonormal_factor(rows: Tensor, *, eps: float) -> tuple[Tensor, Tensor]:
    """Return an orthonormal basis of the column span of a sample matrix.

    Parameters
    ----------
    rows : Tensor
        Samples with shape ``(n_samples, d)``.
    eps : float
        Machine precision of the original data.

    Returns
    -------
    tuple of Tensor
        ``(Q, C)`` with ``Q = rows @ C`` orthonormal, shapes
        ``(n_samples, rank)`` and ``(d, rank)``.

    Raises
    ------
    ValueError
        If all singular values are below the cutoff.
    """
    left, singular_values, vh = torch.linalg.svd(rows, full_matrices=False)
    peak = float(singular_values[0].item()) if singular_values.numel() else 0.0
    if not math.isfinite(peak) or peak <= 0.0:
        msg = "encoding basis is degenerate (no positive singular value)"
        raise ValueError(msg)
    cutoff = max(SINGULAR_VALUE_REL_CUTOFF, max(rows.shape) * eps) * peak
    rank = int((singular_values > cutoff).sum().item())
    if rank < 1:
        msg = (
            "encoding basis rank is 0 after relative SVD cutoff "
            f"{SINGULAR_VALUE_REL_CUTOFF:g}"
        )
        raise ValueError(msg)
    return left[:, :rank], vh[:rank].mT / singular_values[:rank]


def subspace_invariance_report(
    encodings: Tensor,
    matrix: Tensor,
    *,
    held_out: bool = True,
) -> SubspaceInvarianceReport:
    """Measure how close the encoded observables are to an invariant subspace.

    The leakage :math:`\\eta` is the sine of the largest principal angle between the
    spans of the encodings before and after one step. Each node at each time is one
    sample. ``matrix`` enters only ``operator_error``.

    :func:`~koopman_graph.analysis.spectral_residuals` complements this measure: it says
    which modes of the fitted operator the data support.

    Parameters
    ----------
    encodings : Tensor
        Latent states with shape ``(T, d)`` or ``(T, N, d)``.
    matrix : Tensor
        Operator ``K`` with shape ``(d, d)``, in the convention ``psi_next = psi @
        K.T``.
    held_out : bool, optional
        Use only the last half of the sequence, which needs ``T >= 4``. Set it to
        ``False`` when the whole sequence was not used for training. Default is
        ``True``.

    Returns
    -------
    SubspaceInvarianceReport
        Leakage, error of ``K``, number of samples, and rank.

    Raises
    ------
    ValueError
        If shapes do not match, there are too few snapshots, the encodings are zero, or
        there are not more samples than the rank of the encodings. In the last case the
        leakage would be 0 for any data.
    TypeError
        If ``held_out`` is not a ``bool``.
    """
    if type(held_out) is not bool:
        msg = f"held_out must be a bool, got {type(held_out).__name__}"
        raise TypeError(msg)
    encodings = _as_time_major(encodings)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        msg = f"matrix must be square 2-D, got shape {tuple(matrix.shape)}"
        raise ValueError(msg)
    latent_dim = encodings.shape[-1]
    if matrix.shape[0] != latent_dim:
        msg = (
            "matrix trailing width must match encodings, "
            f"got K {tuple(matrix.shape)} vs latent_dim {latent_dim}"
        )
        raise ValueError(msg)
    window = _select_window(encodings, held_out)
    if window.shape[0] < 2:
        msg = (
            "invariance report requires at least two snapshots to form "
            f"transitions, got {int(window.shape[0])}"
        )
        raise ValueError(msg)
    eps = float(torch.finfo(encodings.dtype).eps)
    frames = _linalg.on_solver_device(window.detach()).to(torch.float64)
    source = frames[:-1].reshape(-1, latent_dim)
    target = frames[1:].reshape(-1, latent_dim)
    if source.shape[0] < 1:
        msg = "invariance report requires at least one encoding row"
        raise ValueError(msg)
    source_basis, _ = _orthonormal_factor(source, eps=eps)
    rank = int(source_basis.shape[1])
    n_samples = int(source.shape[0])
    if n_samples <= rank:
        msg = (
            f"invariance proximity needs more node×transition rows than the "
            f"encoding rank, got {n_samples} rows and rank {rank}: every "
            "target would be reproduced exactly"
        )
        raise ValueError(msg)
    target_basis, target_coefficients = _orthonormal_factor(target, eps=eps)
    # Unit vectors of span(Psi_1) are target_basis @ c with ||c|| = 1, so both
    # worst-case ratios are spectral norms.
    projected = source_basis @ (source_basis.mT @ target_basis)
    leakage = torch.linalg.matrix_norm(target_basis - projected, ord=2)
    mapped = source @ matrix.detach().T.to(source.device).to(source.dtype)
    operator_error = torch.linalg.matrix_norm(
        target_basis - mapped @ target_coefficients, ord=2
    )
    return SubspaceInvarianceReport(
        leakage=min(float(leakage.item()), 1.0),
        n_samples=n_samples,
        rank=rank,
        held_out=held_out,
        operator_error=float(operator_error.item()),
    )
