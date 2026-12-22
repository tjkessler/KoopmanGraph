"""Results of a closed-form operator fit."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

__all__ = [
    "IdentificationReport",
    "InvarianceBlock",
    "MetricBlock",
    "SpectralReliabilityBlock",
    "StabilityBlock",
]


def _optional_finite_float(name: str, value: float | None) -> None:
    """Check that an optional number is finite.

    Parameters
    ----------
    name : str
        Field name used in the error message.
    value : float or None
        Number to check.

    Raises
    ------
    ValueError
        If ``value`` is not ``None`` and is NaN or infinite.
    """
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        msg = f"{name} must be a finite float or None, got {type(value).__name__}"
        raise ValueError(msg)
    if not math.isfinite(float(value)):
        msg = f"{name} must be a finite float or None, got {value!r}"
        raise ValueError(msg)


def _optional_nonneg_int(name: str, value: int | None) -> None:
    """Check that an optional count is a non-negative integer.

    Parameters
    ----------
    name : str
        Field name used in the error message.
    value : int or None
        Count to check.

    Raises
    ------
    ValueError
        If ``value`` is not ``None`` and is not a non-negative ``int``.
    """
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        msg = f"{name} must be a non-negative int or None, got {value!r}"
        raise ValueError(msg)


@dataclass(frozen=True)
class MetricBlock:
    """Mean squared error and the number of values behind it.

    Both are ``None`` when the error was not computed.

    Attributes
    ----------
    mse : float or None
        Mean squared error in latent or decoded coordinates, as named by the field of
        the report.
    n_samples : int or None
        Number of values averaged.
    """

    mse: float | None = None
    n_samples: int | None = None

    def __post_init__(self) -> None:
        """Check both fields.

        Raises
        ------
        ValueError
            If ``mse`` is not finite or ``n_samples`` is negative.
        """
        _optional_finite_float("mse", self.mse)
        _optional_nonneg_int("n_samples", self.n_samples)


@dataclass(frozen=True)
class InvarianceBlock:
    """Invariance of the latent space, if computed.

    ``fit`` leaves it empty. Compute the leakage with
    :func:`~koopman_graph.identification.subspace_invariance_report`.

    Attributes
    ----------
    leakage : float or None
        Invariance proximity :math:`\\eta=\\sin\\theta_{\\max}`, or ``None``.
    """

    leakage: float | None = None

    def __post_init__(self) -> None:
        """Check the leakage.

        Raises
        ------
        ValueError
            If ``leakage`` is not finite or negative.
        """
        _optional_finite_float("leakage", self.leakage)
        if self.leakage is not None and self.leakage < 0.0:
            msg = f"leakage must be non-negative, got {self.leakage!r}"
            raise ValueError(msg)


@dataclass(frozen=True)
class SpectralReliabilityBlock:
    """Largest ResDMD residual of the fitted operator.

    Filled when :class:`~koopman_graph.identification.IdentificationConfig` has
    ``gate_resdmd=True``.

    Attributes
    ----------
    residual_max : float or None
        Largest residual over the modes, or ``None`` when not computed or when there are
        too few pairs.
    polluted : bool or None
        ``True`` when the residual exceeds the tolerance or cannot be assessed, ``None``
        when not computed.
    """

    residual_max: float | None = None
    polluted: bool | None = None

    def __post_init__(self) -> None:
        """Check both fields.

        Raises
        ------
        ValueError
            If ``residual_max`` is not finite or ``polluted`` is not a boolean.
        """
        _optional_finite_float("residual_max", self.residual_max)
        if self.polluted is not None and type(self.polluted) is not bool:
            msg = f"polluted must be a bool or None, got {type(self.polluted).__name__}"
            raise ValueError(msg)


@dataclass(frozen=True)
class StabilityBlock:
    """Spectral radius of the fitted operator.

    Attributes
    ----------
    spectral_radius : float or None
        Largest eigenvalue magnitude :math:`\\rho(K)`, or ``None`` when not computed.
        Forecasts stay bounded when it is below 1.
    """

    spectral_radius: float | None = None

    def __post_init__(self) -> None:
        """Check the spectral radius.

        Raises
        ------
        ValueError
            If ``spectral_radius`` is not finite or negative.
        """
        _optional_finite_float("spectral_radius", self.spectral_radius)
        if self.spectral_radius is not None and self.spectral_radius < 0.0:
            msg = f"spectral_radius must be non-negative, got {self.spectral_radius!r}"
            raise ValueError(msg)


@dataclass(frozen=True)
class IdentificationReport:
    """Errors and stability of an operator fitted by least squares.

    After ``fit(..., identification=...)`` the model has this report as
    ``identification_report``, with ``one_step``, ``rollout``, and ``stability`` filled,
    and ``spectral`` if requested. The errors are measured in latent space on the
    training data. The other fields are free for your own use.

    Attributes
    ----------
    reconstruction : MetricBlock
        Error of decoding the encoded state.
    one_step : MetricBlock
        Error after one step.
    rollout : MetricBlock
        Error over several steps.
    closure : MetricBlock
        Error of a predicted graph.
    invariance : InvarianceBlock
        Invariance of the latent space.
    spectral : SpectralReliabilityBlock
        Largest ResDMD residual.
    stability : StabilityBlock
        Spectral radius.
    selected_rank : int or None
        Latent rank, if one was chosen.
    rejected_alternatives : tuple of str
        Names of candidates that were not chosen.
    """

    reconstruction: MetricBlock = field(default_factory=MetricBlock)
    one_step: MetricBlock = field(default_factory=MetricBlock)
    rollout: MetricBlock = field(default_factory=MetricBlock)
    closure: MetricBlock = field(default_factory=MetricBlock)
    invariance: InvarianceBlock = field(default_factory=InvarianceBlock)
    spectral: SpectralReliabilityBlock = field(default_factory=SpectralReliabilityBlock)
    stability: StabilityBlock = field(default_factory=StabilityBlock)
    selected_rank: int | None = None
    rejected_alternatives: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Check the rank and the list of names.

        Raises
        ------
        ValueError
            If ``selected_rank`` is negative or ``rejected_alternatives`` does not
            contain strings.
        """
        _optional_nonneg_int("selected_rank", self.selected_rank)
        if not isinstance(self.rejected_alternatives, Sequence) or isinstance(
            self.rejected_alternatives, (str, bytes)
        ):
            msg = "rejected_alternatives must be a sequence of strings"
            raise ValueError(msg)
        names = tuple(self.rejected_alternatives)
        if any(not isinstance(name, str) or name == "" for name in names):
            msg = "rejected_alternatives entries must be non-empty strings"
            raise ValueError(msg)
        if names != self.rejected_alternatives:
            object.__setattr__(self, "rejected_alternatives", names)
