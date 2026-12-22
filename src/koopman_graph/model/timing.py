"""Conversion and checks of forecast times."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor


def resolve_time_increments(
    *,
    query_times: Sequence[float] | Sequence[Tensor] | None,
    step_deltas: Sequence[float] | Sequence[Tensor] | None,
) -> list[float]:
    """Convert query times or intervals to a list of positive intervals.

    Parameters
    ----------
    query_times : sequence of float or Tensor, or None
        Times measured from the start. Give either these or ``step_deltas``.
    step_deltas : sequence of float or Tensor, or None
        Positive intervals between forecasts.

    Returns
    -------
    list of float
        Positive intervals, one per forecast.

    Raises
    ------
    ValueError
        If both or neither are given, or if times are not positive and increasing.
    """
    if (query_times is None) == (step_deltas is None):
        msg = "exactly one of query_times or step_deltas must be provided"
        raise ValueError(msg)

    if step_deltas is not None:
        increments = [float(torch.as_tensor(value).item()) for value in step_deltas]
        if not increments or any(value <= 0 for value in increments):
            msg = "step_deltas must be non-empty and strictly positive"
            raise ValueError(msg)
        return increments

    assert query_times is not None
    times = [float(torch.as_tensor(value).item()) for value in query_times]
    if not times or any(value <= 0 for value in times):
        msg = "query_times must be non-empty and strictly positive"
        raise ValueError(msg)
    previous = 0.0
    increments = []
    for value in times:
        if value <= previous:
            msg = "query_times must be strictly increasing"
            raise ValueError(msg)
        increments.append(value - previous)
        previous = value
    return increments


def validate_uniform_discrete_increments(
    *,
    time_step: float,
    increments: Sequence[float],
) -> None:
    """Check that every interval equals the time step of a discrete model.

    Parameters
    ----------
    time_step : float
        Time step of the model.
    increments : sequence of float
        Requested intervals.

    Raises
    ------
    ValueError
        If an interval differs from ``time_step``. Irregular times need
        ``dynamics_mode="continuous"``.
    """
    # Allow for rounding of the times, but never for a sizable part of the step.
    tolerance = max(1e-4 * time_step, min(1e-6, 1e-2 * time_step))
    for value in increments:
        if abs(value - time_step) > tolerance:
            msg = (
                "discrete dynamics_mode requires uniform increments equal to "
                f"time_step={time_step}; got {value}. Use "
                "dynamics_mode='continuous' for irregular sampling."
            )
            raise ValueError(msg)
