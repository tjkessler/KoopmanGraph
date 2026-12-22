"""Error measures for operators fitted by least squares."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import Tensor

from koopman_graph import _linalg
from koopman_graph.identification.protocol import LatentPairs, OperatorSnapshot
from koopman_graph.identification.report import (
    IdentificationReport,
    MetricBlock,
    SpectralReliabilityBlock,
    StabilityBlock,
)

__all__ = [
    "DEFAULT_IDENTIFICATION_ROLLOUT_HORIZON",
    "build_identification_report",
]

DEFAULT_IDENTIFICATION_ROLLOUT_HORIZON = 5


def _flatten_trailing(z_t: Tensor, z_next: Tensor) -> tuple[Tensor, Tensor]:
    """Flatten encodings to one row per sample.

    Parameters
    ----------
    z_t : Tensor
        Encodings before the step.
    z_next : Tensor
        Encodings after the step, with the same shape.

    Returns
    -------
    tuple of Tensor
        Both with shape ``(n_samples, d)``.
    """
    width = z_t.shape[-1]
    return z_t.reshape(-1, width), z_next.reshape(-1, width)


def _measured_pairs(encodings: LatentPairs, measured: Tensor | None) -> LatentPairs:
    """Leave out the pairs with a missing reading on either side.

    Parameters
    ----------
    encodings : LatentPairs
        Pairs of consecutive encodings with shape ``(T - 1, N, d)``.
    measured : Tensor or None
        Which nodes were measured, with shape ``(T, N)``. ``None`` keeps all pairs.

    Returns
    -------
    LatentPairs
        The remaining pairs with shape ``(n_samples, d)``.
    """
    if measured is None:
        return encodings
    keep = measured[:-1] & measured[1:]
    return LatentPairs(z_t=encodings.z_t[keep], z_next=encodings.z_next[keep])


def _one_step_mse(encodings: LatentPairs, matrix: Tensor) -> MetricBlock:
    """Compute the one-step mean squared error of ``z @ K.T``.

    Parameters
    ----------
    encodings : LatentPairs
        Pairs of consecutive encodings.
    matrix : Tensor
        Operator ``K`` with shape ``(d, d)``.

    Returns
    -------
    MetricBlock
        Error averaged over all entries, and their number.
    """
    left, right = _flatten_trailing(encodings.z_t, encodings.z_next)
    residual = left @ matrix.T - right
    squared = residual.square()
    n_samples = int(squared.numel())
    mse = float(squared.mean().item()) if n_samples else 0.0
    return MetricBlock(mse=mse, n_samples=n_samples)


def _rollout_mse(
    encodings: LatentPairs,
    matrix: Tensor,
    horizon: int,
    measured: Tensor | None = None,
) -> MetricBlock:
    """Compute the mean squared error of a forecast from the first encoding.

    The pairs are read as one trajectory along the first axis. Use shape ``(T - 1, N,
    d)`` for several nodes, because each row of a ``(T - 1, d)`` tensor counts as one
    time.

    Parameters
    ----------
    encodings : LatentPairs
        Pairs of consecutive encodings.
    matrix : Tensor
        Operator ``K`` with shape ``(d, d)``.
    horizon : int
        Largest number of steps.
    measured : Tensor or None, optional
        Which nodes were measured, with shape ``(T, N)``. Only nodes measured at the
        start and at the compared time count. ``None`` counts all.

    Returns
    -------
    MetricBlock
        Error averaged over all steps and entries, empty without transitions.
    """
    stacked = torch.cat([encodings.z_t[:1], encodings.z_next], dim=0)
    n_times = stacked.shape[0]
    steps = min(horizon, n_times - 1)
    if steps < 1:
        return MetricBlock()
    predicted = stacked[0]
    total = stacked.new_zeros(())
    n_samples = 0
    for step in range(1, steps + 1):
        predicted = predicted @ matrix.T
        err = (predicted - stacked[step]).square()
        if measured is not None:
            err = err[measured[0] & measured[step]]
        total = total + err.sum()
        n_samples += int(err.numel())
    mse = float((total / n_samples).item()) if n_samples else 0.0
    return MetricBlock(mse=mse, n_samples=n_samples)


def _mean_metric(blocks: Sequence[MetricBlock]) -> MetricBlock:
    """Average error blocks, weighted by their number of values.

    Parameters
    ----------
    blocks : sequence of MetricBlock
        One block per trajectory. Empty blocks are skipped.

    Returns
    -------
    MetricBlock
        Combined error, empty when all blocks are.
    """
    weighted = 0.0
    n_total = 0
    for block in blocks:
        if block.mse is None or block.n_samples is None or block.n_samples == 0:
            continue
        weighted += block.mse * block.n_samples
        n_total += block.n_samples
    if n_total == 0:
        return MetricBlock()
    return MetricBlock(mse=weighted / n_total, n_samples=n_total)


def _spectral_reliability(
    blocks: Sequence[LatentPairs],
    *,
    tolerance: float,
) -> SpectralReliabilityBlock:
    """Compute the largest ResDMD residual of latent pairs.

    Without more pairs than latent dimensions the residual cannot be assessed. The
    result is then ``polluted=True`` and ``residual_max=None``.

    Parameters
    ----------
    blocks : sequence of LatentPairs
        Pairs of consecutive encodings, used together.
    tolerance : float
        Largest accepted residual.

    Returns
    -------
    SpectralReliabilityBlock
        Largest residual, and whether it exceeds ``tolerance``.

    Raises
    ------
    ValueError
        If the largest residual is negative or not finite.
    """
    from koopman_graph.analysis.resdmd import resdmd

    left_parts = []
    right_parts = []
    for block in blocks:
        left, right = _flatten_trailing(block.z_t, block.z_next)
        left_parts.append(left)
        right_parts.append(right)
    psi0 = torch.cat(left_parts, dim=0)
    psi1 = torch.cat(right_parts, dim=0)
    report = resdmd(psi0, psi1, tolerance=tolerance)
    if report.vacuous:
        return SpectralReliabilityBlock(residual_max=None, polluted=True)
    residual_max = float(report.residuals.max().real.item())
    if not math.isfinite(residual_max) or residual_max < 0.0:
        msg = (
            "ResDMD residual_max must be a finite non-negative float, "
            f"got {residual_max!r}"
        )
        raise ValueError(msg)
    return SpectralReliabilityBlock(
        residual_max=residual_max,
        polluted=residual_max > tolerance,
    )


def build_identification_report(
    encodings: LatentPairs | Sequence[LatentPairs],
    snapshot: OperatorSnapshot,
    *,
    rollout_horizon: int = DEFAULT_IDENTIFICATION_ROLLOUT_HORIZON,
    gate_resdmd: bool = False,
    residual_tolerance: float = 1e-2,
    measured: Sequence[Tensor | None] | None = None,
) -> IdentificationReport:
    """Measure the errors and spectral radius of a fitted per-node operator.

    Fills ``one_step``, ``rollout``, and ``stability`` of the report, and ``spectral``
    when ``gate_resdmd`` is ``True``. All errors are in latent space.

    Parameters
    ----------
    encodings : LatentPairs or sequence of LatentPairs
        Pairs to measure the errors on, one object per trajectory. The errors are
        in-sample when these pairs were used for fitting.
    snapshot : OperatorSnapshot
        Fitted operator with ``matrix`` set.
    rollout_horizon : int, optional
        Largest number of forecast steps. Default is ``5``.
    gate_resdmd : bool, optional
        Also compute the largest ResDMD residual. Default is ``False``.
    residual_tolerance : float, optional
        Residual above which the spectrum counts as polluted. Default is ``1e-2``.
    measured : sequence of (Tensor or None), optional
        For each trajectory, which nodes were measured, as a boolean mask with shape
        ``(T, N)``. Missing readings do not count in the errors. Default counts all.

    Returns
    -------
    IdentificationReport
        Errors and spectral radius.

    Raises
    ------
    ValueError
        If ``snapshot.matrix`` is missing, ``rollout_horizon`` is below 1,
        ``residual_tolerance`` is invalid, or ``measured`` has the wrong length.
    TypeError
        If ``gate_resdmd`` is not a ``bool``.
    """
    if type(gate_resdmd) is not bool:
        msg = f"gate_resdmd must be a bool, got {type(gate_resdmd).__name__}"
        raise TypeError(msg)
    if rollout_horizon < 1:
        msg = f"rollout_horizon must be >= 1, got {rollout_horizon}"
        raise ValueError(msg)
    if isinstance(residual_tolerance, bool) or not isinstance(
        residual_tolerance, (int, float)
    ):
        msg = (
            "residual_tolerance must be a finite float, got "
            f"{type(residual_tolerance).__name__}"
        )
        raise ValueError(msg)
    if not math.isfinite(float(residual_tolerance)) or float(residual_tolerance) < 0.0:
        msg = (
            "residual_tolerance must be a finite non-negative float, "
            f"got {residual_tolerance!r}"
        )
        raise ValueError(msg)
    matrix = snapshot.matrix
    if matrix is None:
        msg = "build_identification_report requires snapshot.matrix"
        raise ValueError(msg)
    radius = float(_linalg.eigvals(matrix).abs().max().real.item())
    if not math.isfinite(radius) or radius < 0.0:
        msg = f"spectral radius must be a finite non-negative float, got {radius!r}"
        raise ValueError(msg)
    blocks: tuple[LatentPairs, ...]
    if isinstance(encodings, LatentPairs):
        blocks = (encodings,)
    else:
        blocks = tuple(encodings)
        if not blocks:
            msg = "build_identification_report requires at least one LatentPairs"
            raise ValueError(msg)
    masks = (None,) * len(blocks) if measured is None else tuple(measured)
    if len(masks) != len(blocks):
        msg = f"measured has {len(masks)} entries for {len(blocks)} trajectories"
        raise ValueError(msg)
    pairs = [
        _measured_pairs(block, mask) for block, mask in zip(blocks, masks, strict=True)
    ]
    spectral = (
        _spectral_reliability(pairs, tolerance=float(residual_tolerance))
        if gate_resdmd
        else SpectralReliabilityBlock()
    )
    return IdentificationReport(
        one_step=_mean_metric([_one_step_mse(block, matrix) for block in pairs]),
        rollout=_mean_metric(
            [
                _rollout_mse(block, matrix, rollout_horizon, mask)
                for block, mask in zip(blocks, masks, strict=True)
            ]
        ),
        spectral=spectral,
        stability=StabilityBlock(spectral_radius=radius),
    )
