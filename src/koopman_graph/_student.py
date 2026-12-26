"""Quantiles of Student's t distribution. SciPy is not among the required packages."""

from __future__ import annotations

import math
from collections.abc import Callable

__all__ = ["student_quantile"]


def student_quantile(probability: float, freedom: int) -> float:
    """Return a quantile of Student's t distribution.

    Parameters
    ----------
    probability : float
        Probability between 0.5 and 1.
    freedom : int
        Degrees of freedom, at least 1.

    Returns
    -------
    float
        The quantile.

    Raises
    ------
    ValueError
        If an argument is out of range.
    """
    if not 0.5 <= probability < 1.0 or freedom < 1:
        msg = f"need 0.5 <= probability < 1 and freedom >= 1, got {probability}, "
        msg += f"{freedom}"
        raise ValueError(msg)
    return _bisect(lambda point: _student_within(point, freedom), 2 * probability - 1)


def _bisect(share: Callable[[float], float], wanted: float) -> float:
    """Find the point at which a rising function reaches a value.

    Parameters
    ----------
    share : callable
        Function of a number ``>= 0`` that rises from 0 to 1.
    wanted : float
        The value.

    Returns
    -------
    float
        The point.
    """
    high = 1.0
    while share(high) < wanted:
        high *= 2.0
    low = 0.0
    for _ in range(200):
        middle = 0.5 * (low + high)
        if share(middle) < wanted:
            low = middle
        else:
            high = middle
    return 0.5 * (low + high)


def _student_within(point: float, freedom: int) -> float:
    """Return the probability that ``|T|`` stays below a point.

    Parameters
    ----------
    point : float
        The point.
    freedom : int
        Degrees of freedom.

    Returns
    -------
    float
        The probability, from the finite series for whole degrees of freedom.
    """
    angle = math.atan(point / math.sqrt(freedom))
    sine, square = math.sin(angle), math.cos(angle) ** 2
    odd = freedom % 2
    term = math.cos(angle) if odd else 1.0
    total = term if freedom > 1 else 0.0
    for order in range(3 if odd else 2, freedom - 1, 2):
        term *= square * (order - 1) / order
        total += term
    if odd:
        return 2 / math.pi * (angle + sine * total)
    return sine * total
