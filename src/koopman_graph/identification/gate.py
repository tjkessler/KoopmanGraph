"""Choose a dictionary by one-step error and ResDMD residual."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

__all__ = [
    "DEFAULT_RESDMD_GATE_TOLERANCE",
    "ResDMDGateCandidate",
    "ResDMDGateResult",
    "select_resdmd_gated",
]

# Same value as the default ``tolerance`` of koopman_graph.analysis.resdmd.
DEFAULT_RESDMD_GATE_TOLERANCE = 1e-2


@dataclass(frozen=True)
class ResDMDGateCandidate:
    """Scores of one candidate dictionary.

    Attributes
    ----------
    name : str
        Name of the candidate.
    mse : float
        One-step mean squared error on training data, finite and non-negative.
    residual_max : float
        Largest ResDMD residual over the modes, finite and non-negative. Compute it with
        :func:`~koopman_graph.analysis.resdmd`.
    """

    name: str
    mse: float
    residual_max: float

    def __post_init__(self) -> None:
        """Check the name and both scores.

        Raises
        ------
        ValueError
            If ``name`` is empty or a score is invalid.
        """
        if not isinstance(self.name, str) or self.name == "":
            msg = "name must be a non-empty str"
            raise ValueError(msg)
        for field, value in (("mse", self.mse), ("residual_max", self.residual_max)):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                msg = f"{field} must be a finite float, got {type(value).__name__}"
                raise ValueError(msg)
            if not math.isfinite(float(value)) or float(value) < 0.0:
                msg = f"{field} must be a finite non-negative float, got {value!r}"
                raise ValueError(msg)


@dataclass(frozen=True)
class ResDMDGateResult:
    """Dictionary chosen by :func:`~koopman_graph.identification.select_resdmd_gated`.

    Attributes
    ----------
    selected : str
        Name of the chosen candidate.
    rejected_alternatives : tuple of str
        Names of candidates whose residual exceeded the tolerance. Empty when ``gated``
        is ``False``.
    residual_tolerance : float
        Largest accepted residual.
    gated : bool
        Whether candidates were filtered by residual.
    """

    selected: str
    rejected_alternatives: tuple[str, ...]
    residual_tolerance: float
    gated: bool

    def __post_init__(self) -> None:
        """Check the fields.

        Raises
        ------
        ValueError
            If a field is invalid.
        """
        if not isinstance(self.selected, str) or self.selected == "":
            msg = "selected must be a non-empty str"
            raise ValueError(msg)
        if not isinstance(self.rejected_alternatives, tuple):
            msg = "rejected_alternatives must be a tuple of str"
            raise ValueError(msg)
        if any(
            not isinstance(name, str) or name == ""
            for name in self.rejected_alternatives
        ):
            msg = "rejected_alternatives entries must be non-empty strings"
            raise ValueError(msg)
        if isinstance(self.residual_tolerance, bool) or not isinstance(
            self.residual_tolerance, (int, float)
        ):
            msg = (
                "residual_tolerance must be a finite float, got "
                f"{type(self.residual_tolerance).__name__}"
            )
            raise ValueError(msg)
        if (
            not math.isfinite(float(self.residual_tolerance))
            or float(self.residual_tolerance) < 0.0
        ):
            msg = (
                "residual_tolerance must be a finite non-negative float, "
                f"got {self.residual_tolerance!r}"
            )
            raise ValueError(msg)
        if type(self.gated) is not bool:
            msg = f"gated must be a bool, got {type(self.gated).__name__}"
            raise ValueError(msg)


def select_resdmd_gated(
    candidates: Sequence[ResDMDGateCandidate],
    *,
    residual_tolerance: float = DEFAULT_RESDMD_GATE_TOLERANCE,
    gate_resdmd: bool = True,
) -> ResDMDGateResult:
    """Choose the dictionary with the lowest error among those with reliable modes.

    A large dictionary can have a small one-step error and still contain modes that the
    data do not support. Candidates whose ``residual_max`` exceeds the tolerance are
    removed first, and the lowest ``mse`` among the others wins. Residuals mean most on
    held-out pairs (see :func:`~koopman_graph.analysis.resdmd`).

    Parameters
    ----------
    candidates : sequence of ResDMDGateCandidate
        Scored dictionaries with distinct names.
    residual_tolerance : float, optional
        Largest accepted residual. Default is ``1e-2``.
    gate_resdmd : bool, optional
        Filter by residual. ``False`` chooses by ``mse`` alone. Default is ``True``.

    Returns
    -------
    ResDMDGateResult
        Name of the chosen dictionary and of those removed.

    Raises
    ------
    TypeError
        If ``gate_resdmd`` is not a ``bool``.
    ValueError
        If ``candidates`` is empty, names repeat, the tolerance is invalid, or every
        candidate exceeds it.
    """
    if type(gate_resdmd) is not bool:
        msg = f"gate_resdmd must be a bool, got {type(gate_resdmd).__name__}"
        raise TypeError(msg)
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
    if not isinstance(candidates, Sequence) or isinstance(candidates, (str, bytes)):
        msg = "candidates must be a sequence of ResDMDGateCandidate"
        raise ValueError(msg)
    pool = tuple(candidates)
    if not pool:
        msg = "select_resdmd_gated requires at least one candidate"
        raise ValueError(msg)
    if any(not isinstance(item, ResDMDGateCandidate) for item in pool):
        msg = "candidates entries must be ResDMDGateCandidate"
        raise ValueError(msg)
    names = [item.name for item in pool]
    if len(set(names)) != len(names):
        msg = "candidate names must be unique"
        raise ValueError(msg)
    rejected: tuple[str, ...] = ()
    eligible = pool
    if gate_resdmd:
        rejected = tuple(
            item.name for item in pool if item.residual_max > residual_tolerance
        )
        eligible = tuple(
            item for item in pool if item.residual_max <= residual_tolerance
        )
        if not eligible:
            msg = (
                "ResDMD gate rejected every candidate "
                f"(residual_max > {residual_tolerance:g})"
            )
            raise ValueError(msg)
    selected = min(eligible, key=lambda item: (item.mse, item.name))
    return ResDMDGateResult(
        selected=selected.name,
        rejected_alternatives=rejected,
        residual_tolerance=float(residual_tolerance),
        gated=gate_resdmd,
    )
