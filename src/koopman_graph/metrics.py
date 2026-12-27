"""Scores of forecasts, next to the scores of simple references.

:func:`evaluate_forecast` scores any model with ``predict(graph, steps)``. Every result
includes the error of repeating the last observed value, so
``result.horizons[i].mae_skill`` tells whether the model is better than that.
:func:`reference_forecasts` scores historical averages and a linear filter in the same
way.
"""

from __future__ import annotations

import inspect
import math
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal

import torch
from torch import Tensor, nn
from torch_geometric.data import Data, HeteroData

from koopman_graph.data import (
    GraphSnapshotSequence,
    HeteroGraphSnapshotSequence,
    SnapshotSequence,
    resolve_hetero_sequence,
    resolve_rollout_start_indices,
    resolve_sequence,
)
from koopman_graph.data.missing import forward_fill
from koopman_graph.data.scaling import stack_loss_masks, stack_sequence_features
from koopman_graph.data.validation import warn_about_ignored_times
from koopman_graph.losses import masked_mse_loss
from koopman_graph.operators._kinds import graph_changes
from koopman_graph.protocols import TrainableKoopmanModel

if TYPE_CHECKING:
    from koopman_graph.data import StandardScaler

_EPS = 1e-8
# Allows for rounding when a missing-value code is scaled in float32 and back.
_NULL_ATOL = 1e-2
_ORIGIN_BATCH = 64

Aggregation = Literal["per_origin", "pooled"]
_AGGREGATIONS: tuple[str, ...] = ("per_origin", "pooled")


def mae(prediction: Tensor, target: Tensor) -> Tensor:
    """Return the mean absolute error.

    Parameters
    ----------
    prediction : Tensor
        Predicted values.
    target : Tensor
        Observed values with the same shape.

    Returns
    -------
    Tensor
        The error.
    """
    return torch.mean(torch.abs(prediction - target))


def rmse(prediction: Tensor, target: Tensor) -> Tensor:
    """Return the root mean squared error.

    Parameters
    ----------
    prediction : Tensor
        Predicted values.
    target : Tensor
        Observed values with the same shape.

    Returns
    -------
    Tensor
        The error.
    """
    return torch.sqrt(nn.functional.mse_loss(prediction, target))


def mape(
    prediction: Tensor,
    target: Tensor,
    *,
    eps: float = _EPS,
) -> Tensor:
    """Return the mean absolute percentage error, as a fraction.

    Observed values close to zero make it very large. Use the MAE for such data.

    Parameters
    ----------
    prediction : Tensor
        Predicted values.
    target : Tensor
        Observed values with the same shape.
    eps : float, optional
        Added to the denominator to avoid division by zero. Default is ``1e-8``.

    Returns
    -------
    Tensor
        The error. ``0.1`` means 10 percent.
    """
    return torch.mean(torch.abs((prediction - target) / (target.abs() + eps)))


def _masked_node_average(
    values: Tensor,
    mask: Tensor,
) -> Tensor:
    """Average one value per node over the observed nodes.

    Parameters
    ----------
    values : Tensor
        Values with shape ``(num_nodes,)``.
    mask : Tensor
        Boolean mask of the observed nodes, with shape ``(num_nodes,)``.

    Returns
    -------
    Tensor
        The average.
    """
    node_mask = mask.to(device=values.device, dtype=values.dtype)
    denom = node_mask.sum()
    if denom <= 0:
        return torch.zeros((), device=values.device, dtype=values.dtype)
    return (values.abs() * node_mask).sum() / denom


def masked_mae(prediction: Tensor, target: Tensor, mask: Tensor) -> Tensor:
    """Return the mean absolute error over the observed nodes.

    Parameters
    ----------
    prediction : Tensor
        Predicted node features with shape ``(num_nodes, feature_dim)``.
    target : Tensor
        Observed node features with the same shape.
    mask : Tensor
        Boolean mask of the observed nodes, with shape ``(num_nodes,)``.

    Returns
    -------
    Tensor
        The error. Zero if no node is observed.
    """
    return _masked_node_average((prediction - target).abs().mean(dim=-1), mask)


def masked_rmse(prediction: Tensor, target: Tensor, mask: Tensor) -> Tensor:
    """Return the root mean squared error over the observed nodes.

    Parameters
    ----------
    prediction : Tensor
        Predicted node features with shape ``(num_nodes, feature_dim)``.
    target : Tensor
        Observed node features with the same shape.
    mask : Tensor
        Boolean mask of the observed nodes, with shape ``(num_nodes,)``.

    Returns
    -------
    Tensor
        The error. Zero if no node is observed.
    """
    return torch.sqrt(masked_mse_loss(prediction, target, mask))


def masked_mape(
    prediction: Tensor,
    target: Tensor,
    mask: Tensor,
    *,
    eps: float = _EPS,
) -> Tensor:
    """Return the mean absolute percentage error over the observed nodes.

    Parameters
    ----------
    prediction : Tensor
        Predicted node features with shape ``(num_nodes, feature_dim)``.
    target : Tensor
        Observed node features with the same shape.
    mask : Tensor
        Boolean mask of the observed nodes, with shape ``(num_nodes,)``.
    eps : float, optional
        Added to the denominator to avoid division by zero.

    Returns
    -------
    Tensor
        The error, as a fraction. Zero if no node is observed.
    """
    per_node = ((prediction - target) / (target.abs() + eps)).abs().mean(dim=-1)
    return _masked_node_average(per_node, mask)


def _skill(error: float, reference: float) -> float:
    """Return by how much an error is smaller than that of a reference.

    Parameters
    ----------
    error : float
        Error of the model.
    reference : float
        Error of the reference.

    Returns
    -------
    float
        ``1 - error / reference``, or ``nan`` if the reference error is zero or
        undefined.
    """
    if not reference > 0.0:
        return math.nan
    return 1.0 - error / reference


@dataclass(frozen=True)
class HorizonMetrics:
    """Errors of forecasts at one horizon.

    Attributes
    ----------
    horizon : int
        Number of steps ahead.
    mae : float
        Mean absolute error, or ``nan`` if no target was observed.
    rmse : float
        Root mean squared error.
    mape : float
        Mean absolute percentage error, as a fraction.
    num_observed : int
        Number of values that were scored.
    hold_last_mae : float
        MAE of repeating the last observed value, on the same targets.
    hold_last_rmse : float
        RMSE of repeating the last observed value, on the same targets.
    """

    horizon: int
    mae: float
    rmse: float
    mape: float
    num_observed: int = 0
    hold_last_mae: float = math.nan
    hold_last_rmse: float = math.nan

    @property
    def mae_skill(self) -> float:
        """How much smaller the MAE is than that of repeating the last value.

        Returns
        -------
        float
            ``1 - mae / hold_last_mae``. Negative if the model is worse.
        """
        return _skill(self.mae, self.hold_last_mae)

    @property
    def rmse_skill(self) -> float:
        """How much smaller the RMSE is than that of repeating the last value.

        Returns
        -------
        float
            ``1 - rmse / hold_last_rmse``. Negative if the model is worse.
        """
        return _skill(self.rmse, self.hold_last_rmse)


@dataclass(frozen=True)
class EvaluationResult:
    """Errors of forecasts at several horizons.

    Attributes
    ----------
    horizons : tuple of HorizonMetrics
        Errors per horizon, in ascending order.
    aggregate_mae : float
        Mean of the MAE over the horizons.
    aggregate_rmse : float
        Mean of the RMSE over the horizons.
    aggregate_mape : float
        Mean of the MAPE over the horizons.
    num_origins : int
        Number of starting points.
    resdmd : ResDMDReport or None
        Residuals of the modes, with ``include_resdmd=True``.
    invariance : SubspaceInvarianceReport or None
        How closed the latent coordinates are, with ``include_invariance=True``.
    aggregation : {"per_origin", "pooled"}
        How the errors of the starting points were combined.
    units : {"input", "physical"}
        ``"physical"`` if a ``scaler`` was given.
    """

    horizons: tuple[HorizonMetrics, ...]
    aggregate_mae: float
    aggregate_rmse: float
    aggregate_mape: float
    num_origins: int
    resdmd: object | None = None
    invariance: object | None = None
    aggregation: str = "per_origin"
    units: str = "input"

    @property
    def mae_skill(self) -> float:
        """How much smaller the mean MAE is than that of repeating the last value.

        Returns
        -------
        float
            Skill of the MAE averaged over the horizons.
        """
        reference = [metric.hold_last_mae for metric in self.horizons]
        return _skill(self.aggregate_mae, sum(reference) / len(reference))

    @property
    def rmse_skill(self) -> float:
        """How much smaller the mean RMSE is than that of repeating the last value.

        Returns
        -------
        float
            Skill of the RMSE averaged over the horizons.
        """
        reference = [metric.hold_last_rmse for metric in self.horizons]
        return _skill(self.aggregate_rmse, sum(reference) / len(reference))

    def summary(self) -> str:
        """Return the errors as text.

        Returns
        -------
        str
            One line per horizon with MAE, RMSE, MAPE, and skill.
        """
        lines = [
            f"{'horizon':>7} {'MAE':>9} {'RMSE':>9} {'MAPE':>9} "
            f"{'hold-last MAE':>13} {'MAE skill':>9}"
        ]
        lines.extend(
            f"{metric.horizon:>7} {metric.mae:>9.4f} {metric.rmse:>9.4f} "
            f"{metric.mape:>9.4f} {metric.hold_last_mae:>13.4f} "
            f"{metric.mae_skill:>9.3f}"
            for metric in self.horizons
        )
        return "\n".join(lines)


@dataclass
class _ErrorAccumulator:
    """Sums of errors per horizon, collected over batches of starting points.

    Attributes
    ----------
    horizons : tuple of int
        Horizons to report.
    scaler : StandardScaler or None
        Converts forecasts to physical units. Targets already have them.
    """

    horizons: tuple[int, ...]
    scaler: StandardScaler | None = None
    _parts: dict[int, list[Tensor]] = field(default_factory=dict)

    def update(
        self,
        horizon: int,
        prediction: Tensor,
        target: Tensor,
        mask: Tensor | None,
    ) -> None:
        """Add the errors of a batch at one horizon.

        Parameters
        ----------
        horizon : int
            Number of steps ahead.
        prediction : Tensor
            Forecasts ``(num_origins, num_nodes, channels)`` in model units.
        target : Tensor
            Targets of the same shape, in physical units.
        mask : Tensor or None
            Observed targets, with shape ``(num_origins, num_nodes)``.
        """
        prediction = prediction.detach().cpu().double()
        target = target.detach().cpu().double()
        if self.scaler is not None:
            prediction = self.scaler.inverse_transform(prediction)
        weight = torch.ones_like(target)
        if mask is not None:
            weight = weight * mask.cpu().unsqueeze(-1)
        # Values that are not scored may be codes or NaN, so they are dropped.
        kept = weight > 0
        error = torch.where(kept, (prediction - target).abs(), 0.0)
        relative = torch.where(kept, error / (target.abs() + _EPS), 0.0)
        parts = torch.stack(
            [value.flatten(1).sum(dim=1) for value in (error, error**2, relative)]
            + [weight.flatten(1).sum(dim=1)]
        )
        self._parts.setdefault(horizon, []).append(parts)

    def reduce(self, horizon: int, aggregation: str) -> tuple[float, float, float, int]:
        """Return the errors at one horizon.

        Parameters
        ----------
        horizon : int
            Number of steps ahead.
        aggregation : {"per_origin", "pooled"}
            Average the errors of the starting points, or pool all values.

        Returns
        -------
        tuple
            ``(mae, rmse, mape, num_observed)``. Starting points without an observed
            target are skipped. The errors are ``nan`` if none remains.
        """
        parts = torch.cat(self._parts[horizon], dim=1)
        observed = int(parts[3].sum())
        if observed == 0:
            return math.nan, math.nan, math.nan, 0
        if aggregation == "pooled":
            parts = parts.sum(dim=1, keepdim=True)
        parts = parts[:, parts[3] > 0]
        absolute, squared, relative = parts[:3] / parts[3]
        return (
            float(absolute.mean()),
            float(squared.sqrt().mean()),
            float(relative.mean()),
            observed,
        )


def _hetero_eval_feature_vector(
    snapshot: HeteroData,
    node_types: Sequence[str],
) -> Tensor:
    """Join the features of all node types into one vector.

    Parameters
    ----------
    snapshot : HeteroData
        The snapshot.
    node_types : sequence of str
        Node types, in order.

    Returns
    -------
    Tensor
        Vector with ``Σ_τ N_τ · F_τ`` entries.

    Raises
    ------
    ValueError
        If a node type or its features are missing.
    """
    blocks: list[Tensor] = []
    present = set(snapshot.node_types)
    for name in node_types:
        if name not in present:
            msg = (
                f"HeteroData snapshot is missing node type {name!r}; "
                f"present types are {sorted(present)!r}"
            )
            raise ValueError(msg)
        features = snapshot[name].x
        if features is None:
            msg = f"HeteroData node type {name!r} is missing feature matrix x"
            raise ValueError(msg)
        blocks.append(features.reshape(-1))
    return torch.cat(blocks, dim=0)


def _validate_hetero_evaluate_surface(sequence: HeteroGraphSnapshotSequence) -> None:
    """Raise an error for heterogeneous sequences that cannot be scored.

    Parameters
    ----------
    sequence : HeteroGraphSnapshotSequence
        Sequence to score.

    Raises
    ------
    ValueError
        If the graph changes over time, or if there are controls or observation masks.
    """
    if sequence.is_dynamic_topology:
        msg = (
            "dynamic-topology HeteroGraphSnapshotSequence evaluate is "
            "unsupported; use static relation banks"
        )
        raise ValueError(msg)
    if sequence.has_controls:
        msg = (
            "controlled HeteroGraphSnapshotSequence evaluate is unsupported; "
            "omit control_inputs"
        )
        raise ValueError(msg)
    if sequence.has_observation_masks:
        msg = (
            "observation-masked HeteroGraphSnapshotSequence evaluate is "
            "unsupported; omit observation_masks"
        )
        raise ValueError(msg)


def _resolve_evaluate_sequence(
    sequence: SnapshotSequence | Sequence[Data] | Sequence[HeteroData],
) -> SnapshotSequence:
    """Convert the data to a snapshot sequence.

    Parameters
    ----------
    sequence : SnapshotSequence or sequence of Data or HeteroData
        Sequence, or list of snapshots.

    Returns
    -------
    GraphSnapshotSequence or HeteroGraphSnapshotSequence
        The sequence.

    Raises
    ------
    TypeError
        If the type is not supported.
    ValueError
        If the list is empty.
    """
    if isinstance(sequence, (GraphSnapshotSequence, HeteroGraphSnapshotSequence)):
        return sequence
    if isinstance(sequence, Sequence) and not isinstance(sequence, (str, bytes)):
        if not sequence:
            msg = "evaluate sequence must contain at least one snapshot"
            raise ValueError(msg)
        first = sequence[0]
        if isinstance(first, HeteroData):
            return resolve_hetero_sequence(sequence)  # type: ignore[arg-type]
        if isinstance(first, Data):
            return resolve_sequence(sequence)  # type: ignore[arg-type]
    msg = (
        "evaluate_forecast expects GraphSnapshotSequence, "
        "HeteroGraphSnapshotSequence, or a non-empty sequence of Data / "
        f"HeteroData; got {type(sequence).__name__}"
    )
    raise TypeError(msg)


def _identity_resdmd(model: TrainableKoopmanModel, sequence: GraphSnapshotSequence):
    """Compute ResDMD residuals of the latent coordinates.

    For a per-node operator, the nodes count as separate samples of ``d`` coordinates.
    Otherwise there are ``N·d`` coordinates, and the sequence must have more transitions
    than that; if not, the report has ``vacuous=True``.

    Parameters
    ----------
    model : TrainableKoopmanModel
        Model with ``encode``.
    sequence : GraphSnapshotSequence
        Snapshots to encode.

    Returns
    -------
    object or None
        A :class:`~koopman_graph.analysis.ResDMDReport`, or ``None`` if the model has no
        encoder or there are fewer than ``n_delays + 2`` snapshots.
    """
    encode = getattr(model, "encode", None)
    if encode is None or len(sequence) < getattr(model, "n_delays", 1) + 2:
        return None
    encode_at = getattr(model, "encode_at", None)
    was_training = getattr(model, "training", None)
    if was_training is not None:
        model.eval()
    try:
        with torch.no_grad():
            # The first states of a delay model see zeros instead of a history.
            rows = [
                encode(sequence[index])
                if encode_at is None
                else encode_at(sequence, index)
                for index in range(getattr(model, "n_delays", 1) - 1, len(sequence))
            ]
    finally:
        if was_training is not None:
            model.train(was_training)
    from koopman_graph.analysis.resdmd import resdmd_from_encodings

    networked = any(
        getattr(model, flag, False)
        for flag in (
            "uses_graph_koopman",
            "uses_continuous_graph_koopman",
            "uses_hypergraph_koopman",
        )
    )
    return resdmd_from_encodings(torch.stack(rows), pool_nodes=not networked)


def _dense_pernode_discrete_k(model: TrainableKoopmanModel) -> Tensor:
    """Return the matrix of a per-node operator, or raise an error.

    Parameters
    ----------
    model : TrainableKoopmanModel
        The model.

    Returns
    -------
    Tensor
        Matrix with shape ``(d, d)``.

    Raises
    ------
    ValueError
        If the operator is not a discrete
        :class:`~koopman_graph.operators.KoopmanOperator` with ``"dense"``
        parameterization and without control.
    """
    from koopman_graph.operators import KoopmanOperator

    kind = getattr(model, "koopman_kind", "pernode")
    if kind != "pernode":
        msg = (
            "subspace invariance currently supports discrete per-node "
            f"KoopmanOperator only, got koopman_kind={kind!r}"
        )
        raise ValueError(msg)
    if getattr(model, "dynamics_mode", "discrete") != "discrete":
        msg = "subspace invariance requires dynamics_mode='discrete'"
        raise ValueError(msg)
    if getattr(model, "n_delays", 1) != 1:
        msg = (
            "subspace invariance does not support delay embeddings "
            f"(n_delays={getattr(model, 'n_delays', None)})"
        )
        raise ValueError(msg)
    if int(getattr(model, "control_dim", 0)) != 0:
        msg = (
            "subspace invariance does not support controlled models "
            f"(control_dim={getattr(model, 'control_dim', None)})"
        )
        raise ValueError(msg)
    koopman = model.koopman
    if not isinstance(koopman, KoopmanOperator):
        msg = (
            "subspace invariance currently supports discrete per-node "
            f"KoopmanOperator only, got {type(koopman).__name__}"
        )
        raise ValueError(msg)
    if koopman.parameterization != "dense":
        msg = (
            "subspace invariance requires parameterization='dense', "
            f"got {koopman.parameterization!r}"
        )
        raise ValueError(msg)
    if koopman.control_dim != 0:
        msg = (
            "subspace invariance does not support controlled operators "
            f"(control_dim={koopman.control_dim})"
        )
        raise ValueError(msg)
    return koopman.K


def _encode_invariance_latents(
    model: TrainableKoopmanModel,
    sequence: GraphSnapshotSequence,
) -> Tensor:
    """Encode every snapshot of a sequence.

    Parameters
    ----------
    model : TrainableKoopmanModel
        Model with ``encode_at`` or ``encode``.
    sequence : GraphSnapshotSequence
        Snapshots to encode.

    Returns
    -------
    Tensor
        Latent states with shape ``(T, N, d)``, without the first ``n_delays - 1``.

    Raises
    ------
    ValueError
        If the model has no encoder.
    """
    encode_at = getattr(model, "encode_at", None)
    encode = getattr(model, "encode", None)
    if encode_at is None and encode is None:
        msg = "subspace invariance requires model.encode or model.encode_at"
        raise ValueError(msg)
    stacked = []
    # The first states of a delay model see zeros instead of a history: leave them out.
    for index in range(getattr(model, "n_delays", 1) - 1, sequence.num_timesteps):
        if encode_at is not None:
            stacked.append(encode_at(sequence, index))
        else:
            stacked.append(encode(sequence[index]))
    return torch.stack(stacked, dim=0)


def _identity_invariance(model: TrainableKoopmanModel, sequence: GraphSnapshotSequence):
    """Measure how closed the latent coordinates are under the dynamics.

    Parameters
    ----------
    model : TrainableKoopmanModel
        Discrete model with ``koopman="pernode"``.
    sequence : GraphSnapshotSequence
        Snapshots to encode.

    Returns
    -------
    SubspaceInvarianceReport
        The report.

    Raises
    ------
    ValueError
        If the operator is of another kind, or the latent states are degenerate.
    """
    matrix = _dense_pernode_discrete_k(model)
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            encodings = _encode_invariance_latents(model, sequence)
    finally:
        model.train(was_training)
    from koopman_graph.identification import subspace_invariance_report

    return subspace_invariance_report(encodings, matrix, held_out=True)


def _pack_evaluation_result(
    errors: _ErrorAccumulator,
    hold_last: _ErrorAccumulator | None,
    num_origins: int,
    aggregation: str,
    resdmd: object | None = None,
    invariance: object | None = None,
) -> EvaluationResult:
    """Collect the errors in an :class:`EvaluationResult`.

    Parameters
    ----------
    errors : _ErrorAccumulator
        Errors of the model.
    hold_last : _ErrorAccumulator or None
        Errors of repeating the last value.
    num_origins : int
        Number of starting points.
    aggregation : {"per_origin", "pooled"}
        How the errors of the starting points are combined.
    resdmd : object or None, optional
        Residuals of the modes.
    invariance : object or None, optional
        How closed the latent coordinates are.

    Returns
    -------
    EvaluationResult
        The result.
    """
    metrics = []
    for horizon in errors.horizons:
        mae_value, rmse_value, mape_value, observed = errors.reduce(
            horizon, aggregation
        )
        reference = (math.nan, math.nan)
        if hold_last is not None:
            reference = hold_last.reduce(horizon, aggregation)[:2]
        metrics.append(
            HorizonMetrics(
                horizon=horizon,
                mae=mae_value,
                rmse=rmse_value,
                mape=mape_value,
                num_observed=observed,
                hold_last_mae=reference[0],
                hold_last_rmse=reference[1],
            )
        )
    count = len(metrics)
    return EvaluationResult(
        horizons=tuple(metrics),
        aggregate_mae=sum(metric.mae for metric in metrics) / count,
        aggregate_rmse=sum(metric.rmse for metric in metrics) / count,
        aggregate_mape=sum(metric.mape for metric in metrics) / count,
        num_origins=num_origins,
        resdmd=resdmd,
        invariance=invariance,
        aggregation=aggregation,
        units="input" if errors.scaler is None else "physical",
    )


def _validate_horizons(horizons: Sequence[int], aggregation: str) -> tuple[int, ...]:
    """Sort the horizons and check the options.

    Parameters
    ----------
    horizons : sequence of int
        Requested horizons.
    aggregation : str
        Requested way to combine errors.

    Returns
    -------
    tuple of int
        Sorted unique horizons.

    Raises
    ------
    ValueError
        If ``horizons`` is empty or has a value below 1, or ``aggregation`` is unknown.
    """
    if not horizons:
        msg = "horizons must contain at least one step"
        raise ValueError(msg)
    ordered = tuple(sorted(set(horizons)))
    if any(horizon < 1 for horizon in ordered):
        msg = f"all horizons must be >= 1, got {list(ordered)}"
        raise ValueError(msg)
    if aggregation not in _AGGREGATIONS:
        msg = f"aggregation must be one of {_AGGREGATIONS}, got {aggregation!r}"
        raise ValueError(msg)
    return ordered


def _resolve_origins(
    sequence: SnapshotSequence,
    *,
    max_horizon: int,
    start_indices: Sequence[int] | None,
    history_len: int | None,
) -> list[int]:
    """Return the starting points of the forecasts.

    Parameters
    ----------
    sequence : SnapshotSequence
        Sequence to score.
    max_horizon : int
        Longest horizon.
    start_indices : sequence of int or None
        Requested starting points.
    history_len : int or None
        Number of observed snapshots needed at each of them.

    Returns
    -------
    list of int
        Positions in ``sequence``.

    Raises
    ------
    ValueError
        If no starting point has enough history, or a requested one has not.
    """
    origins = resolve_rollout_start_indices(
        sequence,
        horizon=max_horizon,
        rollout_start_indices="all" if start_indices is None else start_indices,
    )
    if history_len is None:
        return origins
    if history_len < 1:
        msg = f"history_len must be >= 1, got {history_len}"
        raise ValueError(msg)
    usable = [origin for origin in origins if origin >= history_len - 1]
    if start_indices is not None and len(usable) < len(origins):
        msg = (
            f"every start index must be >= history_len - 1 = {history_len - 1}, "
            f"got {min(origins)}"
        )
        raise ValueError(msg)
    if not usable:
        msg = (
            f"sequence of {sequence.num_timesteps} timesteps is too short for "
            f"history_len={history_len} and horizon={max_horizon}"
        )
        raise ValueError(msg)
    return usable


def evaluate_forecast(
    model: TrainableKoopmanModel,
    sequence: SnapshotSequence | Sequence[Data] | Sequence[HeteroData],
    *,
    horizons: Sequence[int] = (3, 6, 12),
    start_indices: Sequence[int] | None = None,
    include_resdmd: bool = False,
    include_invariance: bool = False,
    topology_policy: str = "auto",
    history_len: int | None = None,
    aggregation: Aggregation = "per_origin",
    scaler: StandardScaler | None = None,
    null_value: float | None = None,
    origin_batch_size: int | None = None,
) -> EvaluationResult:
    """Score forecasts from many starting points against the data.

    The model forecasts from every possible starting point. At each horizon, the errors
    are averaged over the starting points, next to the error of repeating the last
    observed value. Missing readings and absent nodes are not scored.

    For a heterogeneous sequence, the features of all node types are scored together.
    Its graph must be fixed, and it must have no controls or observation masks.

    Parameters
    ----------
    model : object
        Any model with ``predict(graph, steps)``, for example a
        :class:`~koopman_graph.model.GraphKoopmanModel` or a baseline.
    sequence : GraphSnapshotSequence, HeteroGraphSnapshotSequence, or sequence
        Data to compare with. A list of ``Data`` or ``HeteroData`` also works.
        Timestamps are ignored: the snapshot ``h`` steps ahead is compared with a
        forecast over ``h * model.time_step``. A continuous model gets a warning when
        they disagree. For irregular sampling, score ``predict_at`` yourself.
    horizons : sequence of int, optional
        Numbers of steps ahead to score. Default is ``(3, 6, 12)``.
    start_indices : sequence of int or None, optional
        Positions of the starting points. ``None`` uses all that leave room for the
        longest horizon and have ``history_len`` snapshots.
    include_resdmd : bool, optional
        Also compute ResDMD residuals, which show how well each mode is supported by the
        data. Default is ``False``. Not available for heterogeneous sequences, where
        this option, ``topology_policy``, and ``origin_batch_size`` are ignored.
    include_invariance : bool, optional
        Also measure how closed the latent coordinates are under the dynamics; see
        :func:`~koopman_graph.identification.subspace_invariance_report`. Default is
        ``False``. Works for discrete per-node operators with ``"dense"``
        parameterization.
    topology_policy : {"auto", "recursive", "hold_last"}, optional
        Edges used in the forecasts. By default (``"auto"``), forecasts use predicted
        edges for a model with ``graph_dynamics`` and ``recursive_training=True``, and
        the recorded future edges otherwise. ``"hold_last"`` keeps the edges of the
        starting point.
    history_len : int or None, optional
        Number of observed snapshots, the starting one included, that every model may
        use. Set it to the same value for all models that you compare, for example
        ``12`` for traffic data, so that they are scored on the same starting points.
        ``None`` gives each model the history it asks for, padded at the start of the
        sequence.
    aggregation : {"per_origin", "pooled"}, optional
        ``"per_origin"`` (default) computes the error per starting point and averages.
        ``"pooled"`` averages all values before taking the root, as LibCity and BasicTS
        do. For fully observed targets the pooled RMSE is at least as large.
    scaler : StandardScaler or None, optional
        Scaler of the data. Errors are then in the original units. Not for heterogeneous
        sequences.
    null_value : float or None, optional
        Value that marks a missing reading, in physical units (``0.0`` for traffic
        data). A node with this value in any feature is not scored. Values within
        ``0.01`` of it also count as missing.
    origin_batch_size : int or None, optional
        Number of starting points per call, for speed. Used for discrete per-node models
        of :class:`~koopman_graph.model.GraphKoopmanModel`. Forecasts stay the same if
        the encoder and decoder treat separate graphs separately, as those in
        :mod:`koopman_graph.nn` do, except the mass-conserving and linear-conserving
        decoders. Models with ``predict_batch`` are always batched.

    Returns
    -------
    EvaluationResult
        MAE, RMSE, and MAPE per horizon and averaged, with those of repeating the last
        value.

    Raises
    ------
    ValueError
        If a horizon is invalid, the sequence is too short, or an option is not
        available for the data or the model.
    TypeError
        If ``sequence`` has an unsupported type.

    Examples
    --------
    >>> from koopman_graph.baselines import GraphDMDBaseline
    >>> from koopman_graph.data import temporal_split
    >>> from koopman_graph.datasets import SyntheticDynamicGraphBenchmark
    >>> from koopman_graph.metrics import evaluate_forecast
    >>> sequence = SyntheticDynamicGraphBenchmark.generate(
    ...     num_nodes=10, num_timesteps=60, seed=0
    ... )
    >>> split = temporal_split(sequence)
    >>> model = GraphDMDBaseline(adjacency="symmetric").fit(split.train)
    >>> result = evaluate_forecast(model, split.test, horizons=(1, 3))
    >>> [metrics.horizon for metrics in result.horizons]
    [1, 3]
    >>> result.horizons[0].mae < 1e-4
    True
    """
    sorted_horizons = _validate_horizons(horizons, aggregation)
    resolved = _resolve_evaluate_sequence(sequence)
    if getattr(model, "is_continuous", False):
        warn_about_ignored_times(resolved, float(model.time_step), "evaluate")
    if isinstance(resolved, HeteroGraphSnapshotSequence):
        if include_invariance:
            msg = (
                "include_invariance is unsupported for hetero evaluate; "
                "use a discrete dense per-node KoopmanOperator"
            )
            raise ValueError(msg)
        if scaler is not None or null_value is not None or history_len is not None:
            msg = (
                "scaler, null_value, and history_len are unsupported for hetero "
                "evaluate; score homogeneous sequences or scale features upstream"
            )
            raise ValueError(msg)
        return _evaluate_hetero_forecast(
            model,
            resolved,
            horizons=sorted_horizons,
            start_indices=start_indices,
            aggregation=aggregation,
        )
    return _evaluate_homogeneous_forecast(
        model,
        resolved,
        horizons=sorted_horizons,
        start_indices=start_indices,
        include_resdmd=include_resdmd,
        include_invariance=include_invariance,
        topology_policy=topology_policy,
        history_len=history_len,
        aggregation=aggregation,
        scaler=scaler,
        null_value=null_value,
        origin_batch_size=origin_batch_size,
    )


def _model_lookback(model: object, history_len: int | None) -> int:
    """Return how many observed snapshots a model uses at a starting point.

    Parameters
    ----------
    model : object
        The model. Its attributes ``history_len``, ``n_delays``, and ``delays`` are
        read.
    history_len : int or None
        Largest number allowed.

    Returns
    -------
    int
        Number of snapshots, the starting one included.
    """
    own = max(
        int(getattr(model, "history_len", 1) or 1),
        int(getattr(model, "n_delays", 1) or 1),
        int(getattr(model, "delays", 1) or 1),
    )
    return own if history_len is None else min(own, history_len)


def _supports_union(model: object, sequence: GraphSnapshotSequence) -> bool:
    """Return whether several starting points can be forecast in one call.

    Parameters
    ----------
    model : object
        The model.
    sequence : GraphSnapshotSequence
        Sequence to score.

    Returns
    -------
    bool
        ``True`` for a discrete per-node model without control, on a fixed graph without
        presence masks or operating conditions.
    """
    return (
        getattr(model, "koopman_kind", None) == "pernode"
        and getattr(model, "dynamics_mode", None) == "discrete"
        and int(getattr(model, "control_dim", 0)) == 0
        and getattr(model, "learn_topology", None) is None
        and getattr(model, "graph_dynamics", None) is None
        and not sequence.is_dynamic_topology
        and not sequence.has_presence_masks
        and not sequence.has_hyperedges
        and not sequence.has_parameter_trajectory
    )


def _predict_union(
    model: Any,
    history: Tensor,
    steps: int,
    edge_index: Tensor,
    edge_weight: Tensor | None,
) -> Tensor:
    """Forecast from several starting points in one call.

    Parameters
    ----------
    model : object
        Model accepted by :func:`_supports_union`.
    history : Tensor
        Observed snapshots ``(batch, length, num_nodes, channels)``.
    steps : int
        Number of steps.
    edge_index : Tensor
        Edges of the graph.
    edge_weight : Tensor or None
        Edge weights.

    Returns
    -------
    Tensor
        Forecasts ``(batch, steps, num_nodes, channels)``.
    """
    batch, length, nodes, channels = history.shape
    offsets = torch.arange(batch).repeat_interleave(edge_index.shape[1]) * nodes
    union_index = edge_index.cpu().repeat(1, batch) + offsets
    union_weight = None if edge_weight is None else edge_weight.cpu().repeat(batch)
    frames = [
        Data(
            x=history[:, step].reshape(batch * nodes, channels),
            edge_index=union_index,
            edge_weight=union_weight,
        )
        for step in range(length)
    ]
    options = {"history": frames[:-1]} if length > 1 else {}
    predictions = model.predict(frames[-1], steps=steps, **options)
    stacked = torch.stack([snapshot.x for snapshot in predictions])
    return stacked.reshape(steps, batch, nodes, -1).transpose(0, 1)


def _predict_origin(
    model: Any,
    sequence: GraphSnapshotSequence,
    start: int,
    *,
    steps: int,
    lookback: int,
    topology_policy: str,
) -> Tensor:
    """Forecast from one starting point with ``model.predict``.

    Parameters
    ----------
    model : object
        Model with ``predict``.
    sequence : GraphSnapshotSequence
        Sequence to score.
    start : int
        Position of the starting point.
    steps : int
        Number of steps.
    lookback : int
        Number of observed snapshots given to the model, the starting one included.
    topology_policy : str
        Source of future edges.

    Returns
    -------
    Tensor
        Forecasts ``(steps, num_nodes, channels)``.
    """
    controls = None
    if int(getattr(model, "control_dim", 0)) > 0:
        controls = sequence.rollout_controls(start, steps)
    edge_kinds = bool(getattr(model, "edge_kinds", False))
    inject_oracle = graph_changes(sequence, edge_kinds=edge_kinds)
    if inject_oracle:
        from koopman_graph.nn.predicted_topology import resolve_topology_policy

        resolved_policy = resolve_topology_policy(model, topology_policy)
        if topology_policy == "hold_last" or resolved_policy == "recursive":
            inject_oracle = False
    future_topologies = None
    if inject_oracle:
        future_topologies = [sequence[start + step] for step in range(1, steps + 1)]
    accepted = inspect.signature(model.predict).parameters
    takes_any = any(p.kind is p.VAR_KEYWORD for p in accepted.values())
    if not getattr(model, "supports_future_topologies", True):
        future_topologies = None
    # Any ``predict(graph, steps)`` can be scored. Future edges are passed to models
    # that accept them, and controls to all if the sequence has them.
    options: dict[str, object] = {}
    for name, schedule in (
        ("controls", controls),
        ("future_topologies", future_topologies),
    ):
        required = schedule is not None and (name == "controls" or takes_any)
        if name in accepted or required:
            options[name] = schedule
    if sequence.presence_masks is not None:
        options["future_presence"] = sequence.presence_masks[
            start + 1 : start + steps + 1
        ]
    if "topology_policy" in accepted:
        options["topology_policy"] = topology_policy
    trajectory = sequence.parameter_trajectory
    if trajectory is not None and "parameters" in accepted:
        options["parameters"] = [trajectory[start + step] for step in range(steps)]
    if lookback > 1 and "history" in accepted:
        options["history"] = [
            sequence[index] for index in range(max(0, start - lookback + 1), start)
        ]
    predictions = model.predict(sequence[start], steps=steps, **options)
    return torch.stack([snapshot.x.detach().cpu() for snapshot in predictions])


def _iterate_forecasts(
    model: Any,
    sequence: GraphSnapshotSequence,
    features: Tensor,
    origins: Sequence[int],
    *,
    steps: int,
    lookback: int,
    topology_policy: str,
    origin_batch_size: int | None,
) -> Iterator[tuple[Tensor, Tensor]]:
    """Yield forecasts for batches of starting points.

    Parameters
    ----------
    model : object
        The model.
    sequence : GraphSnapshotSequence
        Sequence to score.
    features : Tensor
        Features ``(T, N, C)``.
    origins : sequence of int
        Starting points.
    steps, lookback, topology_policy
        As in :func:`_predict_origin`.
    origin_batch_size : int or None
        Number of starting points per call.

    Yields
    ------
    tuple of Tensor
        Starting points ``(B,)`` and forecasts ``(B, steps, N, C)``.
    """
    index = torch.as_tensor(list(origins), dtype=torch.long)
    vectorized = (
        hasattr(model, "predict_batch")
        and not sequence.is_dynamic_topology
        and not sequence.has_presence_masks
    )
    union = (
        not vectorized
        and (origin_batch_size or 1) > 1
        and _supports_union(model, sequence)
    )
    if not vectorized and not union:
        for start in origins:
            forecast = _predict_origin(
                model,
                sequence,
                start,
                steps=steps,
                lookback=lookback,
                topology_policy=topology_policy,
            )
            yield torch.tensor([start]), forecast.unsqueeze(0)
        return
    edge_index, edge_weight = sequence.edge_index, sequence.edge_weight
    # Starting points with a short history are grouped by its length.
    lengths = (index + 1).clamp_max(lookback)
    size = _ORIGIN_BATCH if origin_batch_size is None else origin_batch_size
    for length in lengths.unique().tolist():
        for batch in index[lengths == length].split(size):
            frames = batch.unsqueeze(1) + torch.arange(1 - length, 1)
            window = features[frames]
            if vectorized:
                forecast = model.predict_batch(window, steps, edge_index, edge_weight)
            else:
                forecast = _predict_union(model, window, steps, edge_index, edge_weight)
            yield batch, forecast


def _score_forecasts(
    forecasts: Iterator[tuple[Tensor, Tensor]],
    errors: _ErrorAccumulator,
    features: Tensor,
    mask: Tensor | None,
) -> None:
    """Add the errors of forecasts to the sums.

    Parameters
    ----------
    forecasts : iterator of tuple
        Starting points ``(B,)`` and forecasts ``(B, steps, N, C)``.
    errors : _ErrorAccumulator
        Sums to update.
    features : Tensor
        Data ``(T, N, C)``.
    mask : Tensor or None
        Observed values ``(T, N)``.
    """
    for origins, forecast in forecasts:
        for horizon in errors.horizons:
            target = origins + horizon
            errors.update(
                horizon,
                forecast[:, horizon - 1],
                features[target],
                None if mask is None else mask[target],
            )


def _physical_series(
    sequence: GraphSnapshotSequence,
    scaler: StandardScaler | None,
    null_value: float | None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Return the data in physical units, with gaps filled from the past.

    Parameters
    ----------
    sequence : GraphSnapshotSequence
        Data, scaled if ``scaler`` is given.
    scaler : StandardScaler or None
        Converts the data to physical units.
    null_value : float or None
        Value that marks a missing reading, in physical units.

    Returns
    -------
    tuple of Tensor
        ``(features, filled, mask)`` in double precision. ``mask`` marks observed values
        and has shape ``(T, N)``.
    """
    features = stack_sequence_features(sequence).detach().cpu().double()
    if scaler is not None:
        features = scaler.inverse_transform(features)
    mask = stack_loss_masks(sequence)
    observed = (
        torch.ones(features.shape[:2], dtype=torch.bool) if mask is None else mask.cpu()
    )
    if null_value is not None:
        present = (features - null_value).abs() > _NULL_ATOL
        observed = observed & present.all(dim=-1)
    return features, forward_fill(features, observed), observed


def _hold_last_errors(
    horizons: tuple[int, ...],
    features: Tensor,
    filled: Tensor,
    mask: Tensor,
    origins: Sequence[int],
) -> _ErrorAccumulator:
    """Return the errors of repeating the last observed value.

    A node without any reading so far has no last value and is left out.

    Parameters
    ----------
    horizons : tuple of int
        Horizons to report.
    features : Tensor
        Data ``(T, N, C)`` in physical units.
    filled : Tensor
        The same with gaps filled from the past.
    mask : Tensor
        Observed values ``(T, N)``.
    origins : sequence of int
        Starting points.

    Returns
    -------
    _ErrorAccumulator
        The errors.
    """
    errors = _ErrorAccumulator(horizons)
    seen = mask.cummax(dim=0).values
    for batch in torch.as_tensor(list(origins)).split(_ORIGIN_BATCH):
        for horizon in horizons:
            target = batch + horizon
            errors.update(
                horizon, filled[batch], features[target], mask[target] & seen[batch]
            )
    return errors


def _evaluate_homogeneous_forecast(
    model: TrainableKoopmanModel,
    sequence: GraphSnapshotSequence,
    *,
    horizons: tuple[int, ...],
    start_indices: Sequence[int] | None,
    include_resdmd: bool = False,
    include_invariance: bool = False,
    topology_policy: str = "auto",
    history_len: int | None = None,
    aggregation: str = "per_origin",
    scaler: StandardScaler | None = None,
    null_value: float | None = None,
    origin_batch_size: int | None = None,
) -> EvaluationResult:
    """Score forecasts for a sequence with one node type.

    Parameters
    ----------
    model : TrainableKoopmanModel
        The model.
    sequence : GraphSnapshotSequence
        Data to compare with.
    horizons : tuple of int
        Sorted unique horizons.
    start_indices : sequence of int or None
        Starting points, or ``None`` for all.
    include_resdmd : bool, optional
        Whether to compute ResDMD residuals.
    include_invariance : bool, optional
        Whether to measure how closed the latent coordinates are.
    topology_policy : {"auto", "recursive", "hold_last"}, optional
        Source of future edges.
    history_len, aggregation, scaler, null_value, origin_batch_size
        As in :func:`evaluate_forecast`.

    Returns
    -------
    EvaluationResult
        The errors.
    """
    if include_invariance:
        _dense_pernode_discrete_k(model)
    origins = _resolve_origins(
        sequence,
        max_horizon=horizons[-1],
        start_indices=start_indices,
        history_len=history_len,
    )
    inputs = stack_sequence_features(sequence).detach().cpu()
    targets, filled, observed = _physical_series(sequence, scaler, null_value)
    errors = _ErrorAccumulator(horizons, scaler)

    was_training = getattr(model, "training", None)
    if was_training is not None:
        model.eval()
    try:
        with torch.no_grad():
            _score_forecasts(
                _iterate_forecasts(
                    model,
                    sequence,
                    inputs,
                    origins,
                    steps=horizons[-1],
                    lookback=_model_lookback(model, history_len),
                    topology_policy=topology_policy,
                    origin_batch_size=origin_batch_size,
                ),
                errors,
                targets,
                observed,
            )
    finally:
        if was_training is not None:
            model.train(was_training)

    report = _identity_resdmd(model, sequence) if include_resdmd else None
    invariance = _identity_invariance(model, sequence) if include_invariance else None
    return _pack_evaluation_result(
        errors,
        _hold_last_errors(horizons, targets, filled, observed, origins),
        len(origins),
        aggregation,
        resdmd=report,
        invariance=invariance,
    )


def _evaluate_hetero_forecast(
    model: TrainableKoopmanModel,
    sequence: HeteroGraphSnapshotSequence,
    *,
    horizons: tuple[int, ...],
    start_indices: Sequence[int] | None,
    aggregation: str = "per_origin",
) -> EvaluationResult:
    """Score forecasts for a heterogeneous sequence.

    Parameters
    ----------
    model : TrainableKoopmanModel
        Model with ``koopman="hetero_graph"``.
    sequence : HeteroGraphSnapshotSequence
        Data to compare with.
    horizons : sequence of int
        Sorted unique horizons.
    start_indices : sequence of int or None
        Starting points, or ``None`` for all.
    aggregation : {"per_origin", "pooled"}, optional
        How the errors of the starting points are combined. Default is ``"per_origin"``.

    Returns
    -------
    EvaluationResult
        The errors of the features of all node types together.

    Raises
    ------
    ValueError
        If the model uses delay embedding.
    TypeError
        If the model is not built for ``HeteroData``, or its forecasts are not
        ``HeteroData``.
    """
    _validate_hetero_evaluate_surface(sequence)
    n_delays = int(getattr(model, "n_delays", 1))
    if n_delays > 1:
        msg = (
            "delay embedding (n_delays > 1) is unsupported for hetero evaluate_forecast"
        )
        raise ValueError(msg)
    if not bool(getattr(model, "uses_hetero_koopman", False)):
        msg = (
            "HeteroGraphSnapshotSequence evaluate requires "
            "koopman='hetero_graph' (uses_hetero_koopman)"
        )
        raise TypeError(msg)

    max_horizon = horizons[-1]
    origins = resolve_rollout_start_indices(
        sequence,
        horizon=max_horizon,
        rollout_start_indices="all" if start_indices is None else start_indices,
    )
    node_types = sequence.node_type_names

    errors = _ErrorAccumulator(horizons)
    hold_last = _ErrorAccumulator(horizons)

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for start in origins:
                initial_graph = sequence[start]
                predictions = model.predict(initial_graph, steps=max_horizon)
                last = _hetero_eval_feature_vector(initial_graph, node_types)
                for horizon in horizons:
                    pred_snap = predictions[horizon - 1]
                    target_snap = sequence[start + horizon]
                    if not isinstance(pred_snap, HeteroData):
                        msg = (
                            "hetero evaluate_forecast expects predict() to "
                            f"return HeteroData; got {type(pred_snap).__name__}"
                        )
                        raise TypeError(msg)
                    pred = _hetero_eval_feature_vector(pred_snap, node_types)
                    target = _hetero_eval_feature_vector(target_snap, node_types)
                    target = target.view(1, -1, 1)
                    errors.update(horizon, pred.view(1, -1, 1), target, None)
                    hold_last.update(horizon, last.view(1, -1, 1), target, None)
    finally:
        model.train(was_training)

    return _pack_evaluation_result(errors, hold_last, len(origins), aggregation)


def reference_forecasts(
    train: GraphSnapshotSequence,
    test: GraphSnapshotSequence,
    horizons: Sequence[int] = (3, 6, 12),
    *,
    history_len: int = 12,
    season_length: int | None = None,
    test_offset: int | None = None,
    start_indices: Sequence[int] | None = None,
    aggregation: Aggregation = "per_origin",
    scaler: StandardScaler | None = None,
    null_value: float | None = None,
    num_hops: int = 2,
    ridge: float = 1.0,
) -> dict[str, EvaluationResult]:
    """Score simple forecasts as a reference for a model.

    They are fitted on ``train`` and scored as in :func:`evaluate_forecast`, so you can
    put them in one table with your model. Pass the same ``history_len`` to both: its
    default is ``12`` here and ``None`` there, which gives different starting points.

    Parameters
    ----------
    train : GraphSnapshotSequence
        Training data.
    test : GraphSnapshotSequence
        Test data with the same nodes and the same fixed graph.
    horizons : sequence of int, optional
        Numbers of steps ahead. Default is ``(3, 6, 12)``.
    history_len : int, optional
        Number of observed snapshots per starting point, and number of lags of the
        linear filter. Default is ``12``.
    season_length : int or None, optional
        Length of a season in steps, for example ``2016`` for a week of five-minute
        readings. With ``None``, the historical average is the training mean of each
        node.
    test_offset : int or None, optional
        Number of steps from the first training snapshot to the first test snapshot, as
        in ``test_start`` of :class:`~koopman_graph.data.ScaledTemporalSplit`. Required
        with ``season_length``, to compare the right times of the season.
    start_indices : sequence of int or None, optional
        Starting points in ``test``. ``None`` uses all possible ones.
    aggregation : {"per_origin", "pooled"}, optional
        How the errors of the starting points are combined. Default is ``"per_origin"``.
    scaler : StandardScaler or None, optional
        Scaler of both parts. Errors are then in the original units.
    null_value : float or None, optional
        Value that marks a missing reading, in physical units.
    num_hops : int, optional
        Number of hops of the linear filter in each edge direction. Default is ``2``.
    ridge : float, optional
        Ridge weight of the linear filter. Default is ``1.0``.

    Returns
    -------
    dict of str to EvaluationResult
        Results for ``"hold_last"`` (repeat the last value), ``"damped_persistence"``
        (last value pulled toward the mean), ``"historical_average"``, and
        ``"linear_graph_filter"`` (linear regression on lags of the node and its
        neighbors).

    Raises
    ------
    ValueError
        If ``season_length`` is not positive or ``test_offset`` is missing, or if the
        data are too short.

    Examples
    --------
    >>> from koopman_graph.data import temporal_split
    >>> from koopman_graph.datasets import SyntheticDynamicGraphBenchmark
    >>> from koopman_graph.metrics import reference_forecasts
    >>> sequence = SyntheticDynamicGraphBenchmark.generate(
    ...     num_nodes=10, num_timesteps=80, noise_std=0.1, seed=0
    ... )
    >>> split = temporal_split(sequence)
    >>> scores = reference_forecasts(
    ...     split.train, split.test, horizons=(1, 3), history_len=2
    ... )
    >>> sorted(scores)
    ['damped_persistence', 'historical_average', 'hold_last', 'linear_graph_filter']
    >>> hold_last, linear = scores["hold_last"], scores["linear_graph_filter"]
    >>> linear.horizons[0].mae < hold_last.horizons[0].mae
    True
    """
    from koopman_graph.baselines.gnn.references import (
        LinearGraphFilter,
        ReferenceInputs,
        damped_persistence,
        historical_average,
        random_walk_transitions,
    )

    ordered = _validate_horizons(horizons, aggregation)
    if season_length is not None:
        if season_length < 1:
            msg = f"season_length must be >= 1, got {season_length}"
            raise ValueError(msg)
        if test_offset is None:
            msg = "season_length requires test_offset (steps from train to test start)"
            raise ValueError(msg)
    season = 1 if season_length is None else int(season_length)
    offset = 0 if test_offset is None else int(test_offset)
    origins = _resolve_origins(
        test,
        max_horizon=ordered[-1],
        start_indices=start_indices,
        history_len=history_len,
    )
    _, train_filled, train_mask = _physical_series(train, scaler, null_value)
    target, test_filled, test_mask = _physical_series(test, scaler, null_value)
    # A sensor without a reading at the start of the test data has no last value.
    count = train_mask.sum(dim=0).clamp_min(1)[:, None]
    node_mean = torch.where(train_mask[..., None], train_filled, 0.0).sum(dim=0) / count
    unseen = ~test_mask.cummax(dim=0).values
    test_filled = torch.where(unseen[..., None], node_mean, test_filled)
    inputs = ReferenceInputs(
        train=train_filled,
        train_mask=train_mask,
        test=test_filled,
        origins=torch.as_tensor(origins, dtype=torch.long),
        transitions=random_walk_transitions(
            train.edge_index, train.edge_weight, train.num_nodes
        ),
    )
    linear = LinearGraphFilter(
        inputs,
        history_len=history_len,
        num_hops=num_hops,
        ridge=ridge,
        season_length=season,
        test_offset=offset,
    )
    last = test_filled[inputs.origins]
    rows: dict[str, Callable[[int], Tensor]] = {
        "hold_last": lambda horizon: last,
        "damped_persistence": lambda horizon: damped_persistence(inputs, horizon),
        "historical_average": lambda horizon: historical_average(
            inputs, horizon, season_length=season, test_offset=offset
        ),
        "linear_graph_filter": linear.predict,
    }
    accumulated: dict[str, _ErrorAccumulator] = {}
    for name, forecast in rows.items():
        errors = _ErrorAccumulator(ordered)
        for horizon in ordered:
            index = inputs.origins + horizon
            errors.update(horizon, forecast(horizon), target[index], test_mask[index])
        accumulated[name] = errors
    results = {}
    for name, errors in accumulated.items():
        packed = _pack_evaluation_result(
            errors, accumulated["hold_last"], len(origins), aggregation
        )
        results[name] = replace(packed, units="input" if scaler is None else "physical")
    return results
