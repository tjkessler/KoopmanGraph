"""Choose the dimension of a latent space from encoded data.

Encodings are projected onto their leading :math:`r` singular directions, and each
candidate :math:`r` is scored by VAMP-2 (Wu and Noé, 2020), by its ResDMD residuals, or
by its held-out one-step error with a penalty for instability. No model is trained. To
search the ``latent_dim`` of an encoder by training a model for each value, use Ray Tune
through :mod:`koopman_graph.tuning`.

References
----------
Wu, H. & Noé, F. (2020). Variational approach for learning Markov
processes from time series data. *Journal of Nonlinear Science*,
30(1), 23–66. https://doi.org/10.1007/s00332-019-09567-y
(``Wu2020VAMP``)

Colbrook, M. J. and Townsend, A. (2023/2024). Rigorous data-driven
computation of spectral properties of Koopman operators for dynamical
systems. *Communications on Pure and Applied Mathematics*, 77(1),
221–283. https://doi.org/10.1002/cpa.22125
(``ColbrookTownsend2023ResDMD``)

Hoffmann, M., Scherer, M., Hempel, T., Mardt, A., de Silva, B.,
Husic, B. E., Klus, S., Wu, H., Kutz, J. N., Brunton, S. L. & Noé, F.
(2022). Deeptime: a Python library for machine learning dynamical
models from time series data. *Machine Learning: Science and
Technology*, 3(1), 015009. https://doi.org/10.1088/2632-2153/ac3de0
(``deeptime2021``)
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor

from koopman_graph import _linalg
from koopman_graph.identification.config import IdentificationConfig
from koopman_graph.identification.invariance import SINGULAR_VALUE_REL_CUTOFF
from koopman_graph.identification.protocol import LatentPairs
from koopman_graph.identification.solvers import identify_operator

__all__ = [
    "DEFAULT_ELBOW_TOLERANCE",
    "DEFAULT_RANK_RIDGE",
    "DEFAULT_STABILITY_PENALTY",
    "LatentRankCriterion",
    "LatentRankReport",
    "VAMP2_PLATEAU_RELATIVE",
    "select_latent_rank",
]

LatentRankCriterion = Literal["vamp2", "resdmd_elbow", "stability_penalized"]

DEFAULT_ELBOW_TOLERANCE = 1e-2
DEFAULT_RANK_RIDGE = 1e-4
DEFAULT_STABILITY_PENALTY = 1.0
VAMP2_PLATEAU_RELATIVE = 1e-3
_MIN_HELDOUT_TIMES = 4
_CRITERIA = frozenset({"vamp2", "resdmd_elbow", "stability_penalized"})


@dataclass(frozen=True)
class LatentRankReport:
    """Rank chosen by :func:`~koopman_graph.identification.select_latent_rank`.

    Attributes
    ----------
    selected_rank : int
        The chosen rank.
    criterion : {"vamp2", "resdmd_elbow", "stability_penalized"}
        Rule used to choose it.
    candidates : tuple of int
        Ranks that were scored, in increasing order.
    scores : tuple of float
        Score of each rank in ``candidates``: the VAMP-2 score (higher is better), the
        largest ResDMD residual, or the penalized held-out error (lower is better).
    rejected_alternatives : tuple of str
        Ranks that were not scored, because they exceed the numerical rank or leave too
        few samples to assess a ResDMD residual.
    numerical_rank : int
        Rank of the encodings up to rounding.
    n_samples : int
        Number of transitions used to fit, counting nodes separately.
    """

    selected_rank: int
    criterion: LatentRankCriterion
    candidates: tuple[int, ...]
    scores: tuple[float, ...]
    rejected_alternatives: tuple[str, ...]
    numerical_rank: int
    n_samples: int

    def __post_init__(self) -> None:
        """Check ranks, scores, and counts.

        Raises
        ------
        ValueError
            If a rank, count, or score is invalid.
        """
        if self.criterion not in _CRITERIA:
            msg = (
                f"criterion must be one of {sorted(_CRITERIA)}, got {self.criterion!r}"
            )
            raise ValueError(msg)
        if type(self.selected_rank) is not int or self.selected_rank < 1:
            msg = f"selected_rank must be an int >= 1, got {self.selected_rank!r}"
            raise ValueError(msg)
        if type(self.numerical_rank) is not int or self.numerical_rank < 1:
            msg = f"numerical_rank must be an int >= 1, got {self.numerical_rank!r}"
            raise ValueError(msg)
        if type(self.n_samples) is not int or self.n_samples < 1:
            msg = f"n_samples must be an int >= 1, got {self.n_samples!r}"
            raise ValueError(msg)
        if len(self.candidates) != len(self.scores) or len(self.candidates) < 1:
            msg = "candidates and scores must be non-empty and the same length"
            raise ValueError(msg)
        if self.selected_rank not in self.candidates:
            msg = (
                f"selected_rank {self.selected_rank} is not among scored "
                f"candidates {self.candidates}"
            )
            raise ValueError(msg)
        for rank in self.candidates:
            if type(rank) is not int or rank < 1:
                msg = f"candidates must be positive ints, got {rank!r}"
                raise ValueError(msg)
        for score in self.scores:
            if isinstance(score, bool) or not isinstance(score, (int, float)):
                msg = f"scores must be finite floats, got {type(score).__name__}"
                raise ValueError(msg)
            if not math.isfinite(float(score)):
                msg = f"scores must be finite, got {score!r}"
                raise ValueError(msg)
        if not isinstance(self.rejected_alternatives, tuple) or any(
            not isinstance(name, str) or name == ""
            for name in self.rejected_alternatives
        ):
            msg = "rejected_alternatives must be a tuple of non-empty strings"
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


def _as_time_major(encodings: Tensor, *, name: str) -> Tensor:
    """Check that encodings have time first and latent width last.

    Parameters
    ----------
    encodings : Tensor
        Encodings with shape ``(T, d)`` or ``(T, N, d)``.
    name : str
        Argument name used in the error message.

    Returns
    -------
    Tensor
        The same tensor.

    Raises
    ------
    ValueError
        If the shape is different or ``T < 2``.
    """
    if encodings.ndim not in {2, 3}:
        msg = (
            f"{name} must have shape (T, d) or (T, N, d), got {tuple(encodings.shape)}"
        )
        raise ValueError(msg)
    if not encodings.is_floating_point():
        msg = f"{name} must be floating-point, got {encodings.dtype}"
        raise ValueError(msg)
    if int(encodings.shape[0]) < 2:
        msg = (
            f"{name} requires T >= 2 consecutive encodings, got T={encodings.shape[0]}"
        )
        raise ValueError(msg)
    if int(encodings.shape[-1]) < 1:
        msg = f"{name} requires trailing width d >= 1, got d={encodings.shape[-1]}"
        raise ValueError(msg)
    return encodings


def _lag_pairs(encodings: Tensor) -> tuple[Tensor, Tensor]:
    """Stack all transitions as rows.

    Parameters
    ----------
    encodings : Tensor
        Encodings with shape ``(T, d)`` or ``(T, N, d)``.

    Returns
    -------
    tuple of Tensor
        Rows before and after each step, both with shape ``((T-1) N, d)``.
    """
    width = encodings.shape[-1]
    return encodings[:-1].reshape(-1, width), encodings[1:].reshape(-1, width)


def _right_singular_basis(rows: Tensor) -> Tensor:
    """Return the leading right singular vectors of a set of encodings.

    Parameters
    ----------
    rows : Tensor
        Stacked samples with shape ``(n_samples, d)``.

    Returns
    -------
    Tensor
        Vectors in rows, shape ``(rank, d)``.

    Raises
    ------
    ValueError
        If all singular values are below the cutoff.
    """
    _, singular_values, vh = torch.linalg.svd(rows, full_matrices=False)
    peak = float(singular_values[0].item()) if singular_values.numel() else 0.0
    if not math.isfinite(peak) or peak <= 0.0:
        msg = "encoding basis is degenerate (no positive singular value)"
        raise ValueError(msg)
    cutoff = SINGULAR_VALUE_REL_CUTOFF * peak
    rank = int((singular_values > cutoff).sum().item())
    if rank < 1:
        msg = (
            "encoding basis rank is 0 after relative SVD cutoff "
            f"{SINGULAR_VALUE_REL_CUTOFF:g}"
        )
        raise ValueError(msg)
    return vh[:rank]


def _project(encodings: Tensor, basis: Tensor) -> Tensor:
    """Project encodings onto a set of directions.

    Parameters
    ----------
    encodings : Tensor
        Encodings with last axis ``d``.
    basis : Tensor
        Directions in rows, shape ``(r, d)``.

    Returns
    -------
    Tensor
        Encodings with last axis ``r``.
    """
    return encodings @ basis.to(dtype=encodings.dtype, device=encodings.device).T


def _parse_candidates(candidates: Sequence[int]) -> tuple[int, ...]:
    """Return the distinct candidate ranks in increasing order.

    Parameters
    ----------
    candidates : sequence of int
        Ranks to consider.

    Returns
    -------
    tuple of int
        Distinct ranks in increasing order.

    Raises
    ------
    ValueError
        If ``candidates`` is empty or contains anything but positive integers.
    """
    if isinstance(candidates, (str, bytes)) or not isinstance(candidates, Sequence):
        msg = "candidates must be a sequence of positive ints"
        raise ValueError(msg)
    parsed: list[int] = []
    for rank in candidates:
        if type(rank) is not int or rank < 1:
            msg = f"candidates must be positive ints, got {rank!r}"
            raise ValueError(msg)
        parsed.append(rank)
    if not parsed:
        msg = "candidates must be a non-empty sequence of positive ints"
        raise ValueError(msg)
    return tuple(sorted(set(parsed)))


def _spectral_radius(matrix: Tensor) -> float:
    """Compute the spectral radius of a matrix.

    Parameters
    ----------
    matrix : Tensor
        Square matrix.

    Returns
    -------
    float
        Largest eigenvalue magnitude.

    Raises
    ------
    ValueError
        If it is not finite.
    """
    radius = float(_linalg.eigvals(matrix).abs().max().real.item())
    if not math.isfinite(radius):
        msg = f"spectral radius is non-finite, got {radius!r}"
        raise ValueError(msg)
    return radius


def _vamp2_score(left: Tensor, right: Tensor) -> float:
    """Compute the VAMP-2 score of a set of transitions.

    Parameters
    ----------
    left, right : Tensor
        Rows before and after each step.

    Returns
    -------
    float
        VAMP-2 score.
    """
    from koopman_graph.baselines.vamp2 import vamp2_score

    return float(vamp2_score(left, right).item())


def _resdmd_max_residual(
    train: tuple[Tensor, Tensor],
    heldout: tuple[Tensor, Tensor] | None,
) -> float:
    """Compute the largest ResDMD residual of a set of transitions.

    Parameters
    ----------
    train : tuple of Tensor
        Rows before and after each step, used to fit the modes.
    heldout : tuple of Tensor or None
        Rows used to evaluate the residuals. ``None`` uses ``train``.

    Returns
    -------
    float
        Largest residual over the modes.
    """
    from koopman_graph.analysis.resdmd import resdmd

    report = resdmd(
        *train,
        heldout_psi0=None if heldout is None else heldout[0],
        heldout_psi1=None if heldout is None else heldout[1],
    )
    return float(report.residuals.max().item())


def _stability_score(
    train_left: Tensor,
    train_right: Tensor,
    score_left: Tensor,
    score_right_ambient: Tensor,
    basis_r: Tensor,
    *,
    ridge: float,
    penalty: float,
) -> float:
    """Compute the held-out one-step error plus a penalty for instability.

    Parameters
    ----------
    train_left, train_right : Tensor
        Projected rows used to fit the operator.
    score_left : Tensor
        Projected held-out rows before each step.
    score_right_ambient : Tensor
        Held-out rows after each step, before projection.
    basis_r : Tensor
        Leading ``r`` directions in rows, shape ``(r, d)``.
    ridge : float
        Ridge weight.
    penalty : float
        Weight on ``max(0, ρ(K) - 1)``.

    Returns
    -------
    float
        Error in the full latent space plus penalty.

    Raises
    ------
    ValueError
        If the least-squares fit does not return a dense matrix.
    """
    snapshot = identify_operator(
        LatentPairs(z_t=train_left, z_next=train_right),
        IdentificationConfig(solver="ridge", ridge=ridge),
    )
    matrix = snapshot.matrix
    if matrix is None:
        msg = "identify_operator must return a dense matrix"
        raise ValueError(msg)
    predicted = (score_left @ matrix.T) @ basis_r.to(
        dtype=score_left.dtype,
        device=score_left.device,
    )
    mse = float((predicted - score_right_ambient).square().mean().item())
    excess = max(0.0, _spectral_radius(matrix) - 1.0)
    return mse + penalty * excess


def _pick_rank(
    candidates: tuple[int, ...],
    scores: tuple[float, ...],
    *,
    criterion: LatentRankCriterion,
    elbow_tolerance: float = DEFAULT_ELBOW_TOLERANCE,
) -> int:
    """Apply the selection rule of a criterion.

    Parameters
    ----------
    candidates, scores : tuple
        Ranks and their scores.
    criterion : str
        Scoring rule.
    elbow_tolerance : float, optional
        Largest residual accepted by ``"resdmd_elbow"``.

    Returns
    -------
    int
        The chosen rank.
    """
    if criterion == "vamp2":
        peak = max(scores)
        floor = (1.0 - VAMP2_PLATEAU_RELATIVE) * peak
        eligible = [
            rank
            for rank, score in zip(candidates, scores, strict=True)
            if score >= floor
        ]
        return min(eligible)
    if criterion == "resdmd_elbow":
        resolved = [
            rank
            for rank, score in zip(candidates, scores, strict=True)
            if score <= elbow_tolerance
        ]
        if resolved:
            return max(resolved)
    best = scores[0]
    chosen = candidates[0]
    for rank, score in zip(candidates[1:], scores[1:], strict=True):
        if score < best:
            best = score
            chosen = rank
    return chosen


def select_latent_rank(
    z_pairs: Tensor,
    candidates: Sequence[int],
    *,
    criterion: LatentRankCriterion,
    validation_z: Tensor | None = None,
    ridge: float = DEFAULT_RANK_RIDGE,
    stability_penalty: float = DEFAULT_STABILITY_PENALTY,
    elbow_tolerance: float = DEFAULT_ELBOW_TOLERANCE,
) -> LatentRankReport:
    """Choose the dimension of a latent space among several candidates.

    Parameters
    ----------
    z_pairs : Tensor
        Encodings with shape ``(T, d)`` or ``(T, N, d)`` and ``T >= 2``.
    candidates : sequence of int
        Ranks to compare. Those above the numerical rank of the encodings are left out.
    criterion : {"vamp2", "resdmd_elbow", "stability_penalized"}
        Rule for choosing the rank.

        * ``"vamp2"``: the smallest rank with a VAMP-2 score within a relative distance
          :data:`VAMP2_PLATEAU_RELATIVE` of the best. The score never uses the graph.
          It does not penalize noise dimensions: with noisy channels it tends to pick
          the largest candidate, so look for the bend in the scores instead.
        * ``"resdmd_elbow"``: the largest rank whose modes all have a ResDMD residual of
          at most ``elbow_tolerance``. Genuine modes keep the residuals small, and a
          noise direction raises the largest one to order one. If no rank qualifies, as
          with strong process noise, the rank with the smallest residual is chosen.
        * ``"stability_penalized"``, the best choice for noisy data: the rank with the
          lowest held-out one-step error
          plus ``stability_penalty * max(0, ρ(K) - 1)``. The error is measured in the
          full latent space, so ranks can be compared.
    validation_z : Tensor or None, optional
        Held-out encodings with the same nodes and latent width. ``"vamp2"`` and
        ``"resdmd_elbow"`` are evaluated on them when given, and on ``z_pairs``
        otherwise. ``"stability_penalized"`` holds out the last half of ``z_pairs`` when
        they are missing, which needs ``T >= 4``. Default is ``None``.
    ridge : float, optional
        Ridge weight of the operator fitted for ``"stability_penalized"``. Default is
        ``1e-4``.
    stability_penalty : float, optional
        Weight of the penalty for a spectral radius above 1. Default is ``1.0``.
    elbow_tolerance : float, optional
        Largest residual accepted by ``"resdmd_elbow"``. Default is ``1e-2``.

    Returns
    -------
    LatentRankReport
        Chosen rank, scores of all candidates, and those left out.

    Raises
    ------
    ValueError
        If a shape or argument is invalid, or no candidate can be scored.
        ``"resdmd_elbow"`` without ``validation_z`` also needs ranks below the number of
        transitions.
    """
    if criterion not in _CRITERIA:
        msg = f"criterion must be one of {sorted(_CRITERIA)}, got {criterion!r}"
        raise ValueError(msg)
    if not _finite_float(float(ridge)) or float(ridge) < 0.0:
        msg = f"ridge must be a finite non-negative float, got {ridge}"
        raise ValueError(msg)
    if not _finite_float(float(stability_penalty)) or float(stability_penalty) < 0.0:
        msg = (
            "stability_penalty must be a finite non-negative float, "
            f"got {stability_penalty}"
        )
        raise ValueError(msg)

    if not _finite_float(float(elbow_tolerance)) or float(elbow_tolerance) < 0.0:
        msg = (
            "elbow_tolerance must be a finite non-negative float, "
            f"got {elbow_tolerance}"
        )
        raise ValueError(msg)

    train = _as_time_major(z_pairs, name="z_pairs")
    ranks = _parse_candidates(candidates)
    score_encodings = train
    fit_encodings = train
    if validation_z is not None:
        held = _as_time_major(validation_z, name="validation_z")
        if held.shape[1:] != train.shape[1:]:
            msg = (
                "validation_z trailing layout must match z_pairs, "
                f"got {tuple(held.shape)} vs {tuple(train.shape)}"
            )
            raise ValueError(msg)
        score_encodings = held
    elif criterion == "stability_penalized":
        n_times = int(train.shape[0])
        if n_times < _MIN_HELDOUT_TIMES:
            msg = (
                "stability_penalized without validation_z requires "
                f"T >= {_MIN_HELDOUT_TIMES}, got T={n_times}"
            )
            raise ValueError(msg)
        split = n_times // 2
        fit_encodings = train[:split]
        score_encodings = train[split:]

    basis = _right_singular_basis(fit_encodings.reshape(-1, fit_encodings.shape[-1]))
    numerical_rank = int(basis.shape[0])
    train_left_full, train_right_full = _lag_pairs(_project(fit_encodings, basis))
    n_samples = int(train_left_full.shape[0])
    ceiling = numerical_rank
    if criterion == "resdmd_elbow" and validation_z is None:
        # With rank >= n_samples the in-sample residual is zero for any data.
        ceiling = min(ceiling, n_samples - 1)
    scored_ranks = tuple(rank for rank in ranks if rank <= ceiling)
    rejected = tuple(str(rank) for rank in ranks if rank > ceiling)
    if not scored_ranks:
        msg = (
            "no candidate rank is at most the numerical encoding rank "
            f"{numerical_rank} (usable rank {ceiling}); candidates={ranks}"
        )
        raise ValueError(msg)

    scores: list[float] = []
    score_left_full, score_right_full = _lag_pairs(_project(score_encodings, basis))
    _, score_right_ambient = _lag_pairs(score_encodings)
    for rank in scored_ranks:
        train_left = train_left_full[:, :rank]
        train_right = train_right_full[:, :rank]
        score_left = score_left_full[:, :rank]
        score_right = score_right_full[:, :rank]
        if criterion == "vamp2":
            scores.append(_vamp2_score(score_left, score_right))
        elif criterion == "resdmd_elbow":
            heldout = None if validation_z is None else (score_left, score_right)
            scores.append(_resdmd_max_residual((train_left, train_right), heldout))
        else:
            scores.append(
                _stability_score(
                    train_left,
                    train_right,
                    score_left,
                    score_right_ambient,
                    basis[:rank],
                    ridge=float(ridge),
                    penalty=float(stability_penalty),
                )
            )

    score_tuple = tuple(scores)
    selected = _pick_rank(
        scored_ranks,
        score_tuple,
        criterion=criterion,
        elbow_tolerance=float(elbow_tolerance),
    )
    return LatentRankReport(
        selected_rank=selected,
        criterion=criterion,
        candidates=scored_ranks,
        scores=score_tuple,
        rejected_alternatives=rejected,
        numerical_rank=numerical_rank,
        n_samples=n_samples,
    )
