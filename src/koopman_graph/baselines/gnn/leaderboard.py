"""Evaluation protocols of the public traffic benchmarks.

:class:`LeaderboardProtocol` splits, scales, and scores a series the way the LibCity and
BasicTS benchmarks do, so results can be compared under the same rules.

References
----------
Wang, J., Jiang, J., Jiang, W., Li, C. & Zhao, W. X. (2021). LibCity:
An open library for traffic prediction. In *Proceedings of the 29th
International Conference on Advances in Geographic Information Systems*
(pp. 145–148). https://doi.org/10.1145/3474717.3483923
(``LibCity2021``)

Shao, Z., Wang, F., Xu, Y., Wei, W., Yu, C., Zhang, Z., Yao, D.,
Sun, T., Jin, G., Cao, X., Cong, G., Jensen, C. S. & Cheng, X. (2025).
Exploring progress in multivariate time series forecasting:
comprehensive benchmarking and heterogeneity analysis. *IEEE
Transactions on Knowledge and Data Engineering*, 37(1), 291–305.
https://doi.org/10.1109/TKDE.2024.3484454
(``BasicTS2024``)

Splits, horizons, and metrics follow these papers.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor

from koopman_graph.baselines.gnn.protocol import ForecastMetric
from koopman_graph.data import (
    GraphSnapshotSequence,
    ScaledTemporalSplit,
    StandardScaler,
    scaled_temporal_split,
    temporal_split,
)

if TYPE_CHECKING:
    from koopman_graph.metrics import EvaluationResult

_RATIO_SUM_ATOL = 1e-6
# PEMS03 / 04 / 07 / 08 in any common spelling (PEMS04, pems-d4, PeMSD8, "07").
_PEMS_FLOW_NAME = re.compile(r"^(?:pems[-_ ]?d?)?0?[3478]$", re.I)


@dataclass(frozen=True)
class LeaderboardProtocol:
    """Split, horizon, scaling, and metric of a traffic benchmark.

    Parameters
    ----------
    name : str
        Dataset or adapter identifier.
    history_len : int
        Lookback length (LibCity/BasicTS traffic default is 12).
    horizon : int
        Forecast horizon (default 12).
    train_ratio, val_ratio, test_ratio : float
        Temporal split fractions summing to 1.
    metric : {"mae", "rmse", "mape"}
        Primary reported metric.
    deviations : tuple of str, optional
        Notes on differences from the original protocol. May be empty.
    zscore : bool, optional
        Whether inputs are standardized with the statistics of the training part.
        Default True.
    null_value : float or None, optional
        Reading that encodes a missing target; excluded from the metrics.
        Default is ``0.0``. ``None`` keeps all targets.
    """

    name: str
    history_len: int
    horizon: int
    train_ratio: float
    val_ratio: float
    test_ratio: float
    metric: ForecastMetric
    deviations: tuple[str, ...] = ()
    zscore: bool = True
    null_value: float | None = 0.0

    def __post_init__(self) -> None:
        """Validate ratios and positive lengths.

        Raises
        ------
        ValueError
            If ``history_len`` or ``horizon`` is below 1, or the three ratios do not add
            up to 1.

        Notes
        -----
        Empty ``deviations`` is allowed for this protocol type.
        """
        if int(self.history_len) < 1 or int(self.horizon) < 1:
            raise ValueError("history_len and horizon must be positive")
        ratio_sum = (
            float(self.train_ratio) + float(self.val_ratio) + float(self.test_ratio)
        )
        if abs(ratio_sum - 1.0) > _RATIO_SUM_ATOL:
            raise ValueError(
                f"train_ratio + val_ratio + test_ratio must equal 1, got {ratio_sum}"
            )

    def split(self, sequence: GraphSnapshotSequence) -> ScaledTemporalSplit:
        """Split a series in time, and standardize it if ``zscore`` is set.

        Parameters
        ----------
        sequence : GraphSnapshotSequence
            Full series in physical units.

        Returns
        -------
        ScaledTemporalSplit
            The parts and the scaler fitted on the training part. With
            ``zscore=False`` the parts keep their units and the scaler does nothing.
        """
        if not self.zscore:
            parts = temporal_split(
                sequence,
                train_ratio=self.train_ratio,
                val_ratio=self.val_ratio,
                test_ratio=self.test_ratio,
                min_val_timesteps=1,
            )
            shape = (1, sequence.in_channels)
            reference = sequence[0].x
            val_start = parts.train.num_timesteps
            return ScaledTemporalSplit(
                train=parts.train,
                val=parts.val,
                test=parts.test,
                scaler=StandardScaler(
                    mean=reference.new_zeros(shape),
                    std=reference.new_ones(shape),
                    per="channel",
                ),
                val_start=val_start,
                test_start=val_start + parts.val.num_timesteps,
            )
        return scaled_temporal_split(
            sequence,
            train_ratio=self.train_ratio,
            val_ratio=self.val_ratio,
            test_ratio=self.test_ratio,
            per="channel",
            min_val_timesteps=1,
        )

    def evaluate(
        self,
        model: Any,
        split: ScaledTemporalSplit,
        *,
        horizons: Sequence[int] | None = None,
        **kwargs: Any,
    ) -> EvaluationResult:
        """Score a fitted model on the test part of a series.

        Every origin has ``history_len`` observed frames, errors are pooled
        over all windows and reported in physical units, and targets equal to
        ``null_value`` are ignored.

        Parameters
        ----------
        model : object
            Fitted forecaster with a ``predict`` method.
        split : ScaledTemporalSplit
            Output of :meth:`split`.
        horizons : sequence of int or None, optional
            Steps to report. ``None`` reports a quarter, half, and all of
            :attr:`horizon` (15 / 30 / 60 minutes for 12 five-minute steps).
        **kwargs
            More arguments for :func:`~koopman_graph.metrics.evaluate_forecast`.

        Returns
        -------
        EvaluationResult
            Pooled, masked errors in physical units.
        """
        from koopman_graph.metrics import evaluate_forecast

        if horizons is None:
            horizons = sorted(
                {max(1, self.horizon // 4), max(1, self.horizon // 2), self.horizon}
            )
        options: dict[str, Any] = {
            "history_len": self.history_len,
            "aggregation": "pooled",
            "scaler": split.scaler,
            "null_value": self.null_value,
        }
        options.update(kwargs)
        return evaluate_forecast(model, split.test, horizons=horizons, **options)


def metr_la_leaderboard_protocol() -> LeaderboardProtocol:
    """Return the METR-LA protocol: 12 steps in, 12 out, split 0.7/0.1/0.2.

    Returns
    -------
    LeaderboardProtocol
        The protocol, with features standardized on the training part.
    """
    return LeaderboardProtocol(
        name="metr-la",
        history_len=12,
        horizon=12,
        train_ratio=0.7,
        val_ratio=0.1,
        test_ratio=0.2,
        metric="mae",
        zscore=True,
    )


def pems_leaderboard_protocol(name: str = "pems-bay") -> LeaderboardProtocol:
    """Return the 12-step protocol of a PEMS dataset.

    PEMS-BAY speeds are split ``0.7 / 0.1 / 0.2``; the PEMS03/04/07/08 flow
    datasets are split ``0.6 / 0.2 / 0.2``.

    Parameters
    ----------
    name : str, optional
        Dataset label. Spellings such as ``"pems04"``, ``"PEMS-D4"``, and
        ``"04"`` select the flow split. Any other label selects the speed split.
        Default is ``"pems-bay"``.

    Returns
    -------
    LeaderboardProtocol
        The protocol of the named dataset.
    """
    is_flow = _PEMS_FLOW_NAME.match(name.strip()) is not None
    return LeaderboardProtocol(
        name=name,
        history_len=12,
        horizon=12,
        train_ratio=0.6 if is_flow else 0.7,
        val_ratio=0.2 if is_flow else 0.1,
        test_ratio=0.2,
        metric="mae",
        zscore=True,
    )


def multi_seed_summary(values: Sequence[float]) -> tuple[Tensor, Tensor]:
    """Return the mean and standard deviation of a score over several seeds.

    Parameters
    ----------
    values : sequence of float
        Per-seed scores.

    Returns
    -------
    tuple of Tensor
        ``(mean, std)`` as ``float64`` scalars. ``std`` is the sample standard deviation
        with divisor ``n - 1``, and 0 for a single value.

    Raises
    ------
    ValueError
        If ``values`` is empty.
    """
    tensor = torch.tensor(list(values), dtype=torch.float64)
    if tensor.numel() < 1:
        raise ValueError("values must be non-empty")
    std = tensor.std(unbiased=False) if tensor.numel() == 1 else tensor.std()
    return tensor.mean(), std
