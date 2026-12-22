"""Record of how a neural baseline is meant to be evaluated.

A :class:`ForecasterProtocol` names the lookback, horizon, split, and metric, and lists
how the baseline differs from its paper. The list may not be empty, because every
baseline here is a simplified version.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

ForecastMetric = Literal["mae", "rmse", "mape"]

_RATIO_SUM_ATOL = 1e-6
_ALLOWED_METRICS: frozenset[str] = frozenset({"mae", "rmse", "mape"})


class EmptyProtocolDeviationsError(ValueError):
    """Raised when a forecaster protocol lists no ``deviations``.

    Each neural baseline is a simplified version of a published model and has to say how
    it differs.
    """


@dataclass(frozen=True)
class ForecasterProtocol:
    """Evaluation setup of a neural baseline, and its differences from the paper.

    Parameters
    ----------
    name : str
        Short name, for example ``"stgcn"``.
    history_len : int
        Number of input snapshots.
    horizon : int
        Number of forecast steps to evaluate. ``fit`` trains on the next frame unless
        ``rollout_horizon`` is set.
    train_ratio, val_ratio, test_ratio : float
        Temporal split fractions; must each lie in ``(0, 1]`` and sum to ``1``
        within absolute tolerance ``1e-6``.
    metric : {"mae", "rmse", "mape"}
        Metric to report.
    deviations : tuple of str
        Differences from the paper. An empty tuple raises
        :class:`EmptyProtocolDeviationsError`.
    """

    name: str
    history_len: int
    horizon: int
    train_ratio: float
    val_ratio: float
    test_ratio: float
    metric: ForecastMetric
    deviations: tuple[str, ...]

    def __post_init__(self) -> None:
        """Check field ranges and that ``deviations`` is not empty.

        Raises
        ------
        ValueError
            If a field is out of range, or an entry of ``deviations`` is empty.
        TypeError
            If a ratio is not a number.
        EmptyProtocolDeviationsError
            If ``deviations`` is empty.
        """
        if not isinstance(self.name, str) or not self.name.strip():
            msg = "ForecasterProtocol.name must be a non-empty string"
            raise ValueError(msg)
        if int(self.history_len) < 1:
            msg = f"history_len must be >= 1, got {self.history_len}"
            raise ValueError(msg)
        if int(self.horizon) < 1:
            msg = f"horizon must be >= 1, got {self.horizon}"
            raise ValueError(msg)
        for label, ratio in (
            ("train_ratio", self.train_ratio),
            ("val_ratio", self.val_ratio),
            ("test_ratio", self.test_ratio),
        ):
            if not isinstance(ratio, (int, float)) or isinstance(ratio, bool):
                msg = f"{label} must be a float, got {type(ratio).__name__}"
                raise TypeError(msg)
            if not (0.0 < float(ratio) <= 1.0):
                msg = f"{label} must satisfy 0 < ratio <= 1, got {ratio}"
                raise ValueError(msg)
        ratio_sum = (
            float(self.train_ratio) + float(self.val_ratio) + float(self.test_ratio)
        )
        if abs(ratio_sum - 1.0) > _RATIO_SUM_ATOL:
            msg = (
                "train_ratio + val_ratio + test_ratio must equal 1 within "
                f"atol={_RATIO_SUM_ATOL}, got sum={ratio_sum}"
            )
            raise ValueError(msg)
        if self.metric not in _ALLOWED_METRICS:
            msg = f"metric must be one of 'mae', 'rmse', or 'mape', got {self.metric!r}"
            raise ValueError(msg)
        deviations = self.deviations
        if not isinstance(deviations, tuple):
            object.__setattr__(self, "deviations", tuple(deviations))
            deviations = self.deviations
        if len(deviations) == 0:
            msg = (
                "ForecasterProtocol.deviations must be non-empty; list how the "
                "model or its training differs from the published version"
            )
            raise EmptyProtocolDeviationsError(msg)
        for index, item in enumerate(deviations):
            if not isinstance(item, str) or not item.strip():
                msg = (
                    "ForecasterProtocol.deviations entries must be non-empty "
                    f"strings; index {index} is invalid"
                )
                raise ValueError(msg)


__all__ = [
    "EmptyProtocolDeviationsError",
    "ForecastMetric",
    "ForecasterProtocol",
]
