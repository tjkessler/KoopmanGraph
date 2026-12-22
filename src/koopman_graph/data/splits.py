"""Contiguous temporal train / validation / test splits."""

from __future__ import annotations

from dataclasses import dataclass

from koopman_graph.data.containers import GraphSnapshotSequence
from koopman_graph.data.scaling import ScalerAxis, StandardScaler


@dataclass(frozen=True)
class TemporalSplit:
    """Training, validation, and test parts of a sequence.

    Attributes
    ----------
    train : GraphSnapshotSequence
        Earliest contiguous snapshots used for training.
    val : GraphSnapshotSequence
        Middle contiguous snapshots used for validation.
    test : GraphSnapshotSequence
        Latest contiguous snapshots held out for evaluation.
    """

    train: GraphSnapshotSequence
    val: GraphSnapshotSequence
    test: GraphSnapshotSequence


@dataclass(frozen=True)
class ScaledTemporalSplit(TemporalSplit):
    """Training, validation, and test parts, standardized on the training part.

    Attributes
    ----------
    train, val, test : GraphSnapshotSequence
        Standardized contiguous slices.
    scaler : StandardScaler
        Scaler fitted on ``train`` only. Pass it to
        :func:`~koopman_graph.metrics.evaluate_forecast` to report errors in
        the original units.
    val_start : int
        Index of the first validation snapshot in the source sequence.
    test_start : int
        Index of the first test snapshot in the source sequence.
    """

    scaler: StandardScaler
    val_start: int
    test_start: int


def scaled_temporal_split(
    sequence: GraphSnapshotSequence,
    *,
    train_ratio: float = 0.7,
    val_ratio: float = 0.1,
    test_ratio: float = 0.2,
    per: ScalerAxis = "node",
    min_train_timesteps: int = 2,
    min_val_timesteps: int = 2,
    min_test_timesteps: int = 1,
) -> ScaledTemporalSplit:
    """Split a sequence in time, then standardize it with training statistics.

    Splitting before fitting keeps validation and test statistics out of the
    scaler. Unobserved or absent rows are ignored when the statistics are
    computed.

    Parameters
    ----------
    sequence : GraphSnapshotSequence
        Full sequence in physical units.
    train_ratio, val_ratio, test_ratio : float, optional
        Split fractions; must sum to ``1``. Defaults are ``0.7``, ``0.1``,
        and ``0.2``.
    per : {"node", "channel"}, optional
        Scaler granularity. Default is ``"node"``.
    min_train_timesteps, min_val_timesteps, min_test_timesteps : int, optional
        Forwarded to :func:`temporal_split`.

    Returns
    -------
    ScaledTemporalSplit
        Standardized slices, the fitted scaler, and the slice offsets.

    Examples
    --------
    >>> import torch
    >>> from koopman_graph import GraphSnapshotSequence
    >>> from koopman_graph.data import scaled_temporal_split
    >>> edge_index = torch.tensor([[0, 1], [1, 0]])
    >>> series = 20 + 5 * torch.randn(
    ...     100, 2, 1, generator=torch.Generator().manual_seed(0)
    ... )
    >>> split = scaled_temporal_split(
    ...     GraphSnapshotSequence.from_arrays(series, edge_index)
    ... )
    >>> split.train.num_timesteps, split.val.num_timesteps, split.test.num_timesteps
    (70, 10, 20)
    >>> restored = split.scaler.inverse_transform(split.train[0].x)
    >>> torch.allclose(restored, series[0])
    True
    """
    split = temporal_split(
        sequence,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        min_train_timesteps=min_train_timesteps,
        min_val_timesteps=min_val_timesteps,
        min_test_timesteps=min_test_timesteps,
    )
    scaler = StandardScaler.fit(split.train, per=per)
    val_start = split.train.num_timesteps
    return ScaledTemporalSplit(
        train=scaler.transform_sequence(split.train),
        val=scaler.transform_sequence(split.val),
        test=scaler.transform_sequence(split.test),
        scaler=scaler,
        val_start=val_start,
        test_start=val_start + split.val.num_timesteps,
    )


def temporal_split(
    sequence: GraphSnapshotSequence,
    *,
    train_ratio: float = 0.7,
    val_ratio: float = 0.1,
    test_ratio: float = 0.2,
    min_train_timesteps: int = 2,
    min_val_timesteps: int = 2,
    min_test_timesteps: int = 1,
) -> TemporalSplit:
    """Split a sequence in time into training, validation, and test parts.

    The earliest snapshots go to training and the latest to testing. To standardize
    features as well, use :func:`scaled_temporal_split`.

    Parameters
    ----------
    sequence : GraphSnapshotSequence
        Full time-ordered snapshot sequence to split.
    train_ratio : float, optional
        Fraction of timesteps assigned to training. Default is ``0.7``.
    val_ratio : float, optional
        Fraction assigned to validation. Default is ``0.1``.
    test_ratio : float, optional
        Fraction assigned to test. Default is ``0.2``.
    min_train_timesteps : int, optional
        Minimum training snapshots required. Default is ``2``.
    min_val_timesteps : int, optional
        Minimum validation snapshots required. Default is ``2``.
    min_test_timesteps : int, optional
        Minimum test snapshots required. Default is ``1``.

    Returns
    -------
    TemporalSplit
        Contiguous train, validation, and test sequences sharing topology.

    Raises
    ------
    ValueError
        If ratios do not sum to ``1.0``, any minimum is violated, the
        sequence is too short for the requested split, or a slice contains no
        observed reading (it would lie entirely inside an outage).
    """
    ratio_sum = train_ratio + val_ratio + test_ratio
    if abs(ratio_sum - 1.0) > 1e-6:
        msg = f"train_ratio + val_ratio + test_ratio must equal 1.0, got {ratio_sum}"
        raise ValueError(msg)
    if min_train_timesteps < 2:
        msg = f"min_train_timesteps must be >= 2, got {min_train_timesteps}"
        raise ValueError(msg)
    if min_val_timesteps < 1 or min_test_timesteps < 1:
        msg = "min_val_timesteps and min_test_timesteps must be >= 1"
        raise ValueError(msg)

    num_timesteps = sequence.num_timesteps
    min_required = min_train_timesteps + min_val_timesteps + min_test_timesteps
    if num_timesteps < min_required:
        msg = (
            f"sequence has {num_timesteps} timesteps but needs at least "
            f"{min_required} for the requested split"
        )
        raise ValueError(msg)

    train_end = int(num_timesteps * train_ratio)
    val_end = train_end + int(num_timesteps * val_ratio)
    train_end = max(train_end, min_train_timesteps)
    val_end = max(val_end, train_end + min_val_timesteps)
    if num_timesteps - val_end < min_test_timesteps:
        val_end = num_timesteps - min_test_timesteps

    train_snapshots = sequence.snapshots[:train_end]
    val_snapshots = sequence.snapshots[train_end:val_end]
    test_snapshots = sequence.snapshots[val_end:]

    if sequence.observation_masks is not None:
        for name, start, stop in (
            ("train", 0, train_end),
            ("validation", train_end, val_end),
            ("test", val_end, num_timesteps),
        ):
            if not bool(sequence.observation_masks[start:stop].any()):
                msg = (
                    f"{name} split [{start}, {stop}) contains no observed "
                    "reading; choose different ratios or a different window"
                )
                raise ValueError(msg)

    if len(train_snapshots) < min_train_timesteps:  # pragma: no cover - defensive
        msg = (
            f"train split has {len(train_snapshots)} timesteps, "
            f"expected at least {min_train_timesteps}"
        )
        raise ValueError(msg)
    if len(val_snapshots) < min_val_timesteps:
        msg = (
            f"validation split has {len(val_snapshots)} timesteps, "
            f"expected at least {min_val_timesteps}"
        )
        raise ValueError(msg)
    if len(test_snapshots) < min_test_timesteps:  # pragma: no cover - defensive
        msg = (
            f"test split has {len(test_snapshots)} timesteps, "
            f"expected at least {min_test_timesteps}"
        )
        raise ValueError(msg)

    return TemporalSplit(
        train=GraphSnapshotSequence(
            train_snapshots,
            allow_dynamic_topology=sequence.allow_dynamic_topology,
            control_inputs=(
                None
                if sequence.control_inputs is None
                else sequence.control_inputs[:train_end]
            ),
            timestamps=(
                None if sequence.timestamps is None else sequence.timestamps[:train_end]
            ),
            parameter_trajectory=(
                None
                if sequence.parameter_trajectory is None
                else sequence.parameter_trajectory[:train_end]
            ),
            observation_masks=(
                None
                if sequence.observation_masks is None
                else sequence.observation_masks[:train_end]
            ),
            presence_masks=(
                None
                if sequence.presence_masks is None
                else sequence.presence_masks[:train_end]
            ),
            entity_ids=sequence.entity_ids,
            allow_node_churn=sequence.allow_node_churn,
        ),
        val=GraphSnapshotSequence(
            val_snapshots,
            allow_dynamic_topology=sequence.allow_dynamic_topology,
            control_inputs=(
                None
                if sequence.control_inputs is None
                else sequence.control_inputs[train_end:val_end]
            ),
            timestamps=(
                None
                if sequence.timestamps is None
                else sequence.timestamps[train_end:val_end]
            ),
            parameter_trajectory=(
                None
                if sequence.parameter_trajectory is None
                else sequence.parameter_trajectory[train_end:val_end]
            ),
            observation_masks=(
                None
                if sequence.observation_masks is None
                else sequence.observation_masks[train_end:val_end]
            ),
            presence_masks=(
                None
                if sequence.presence_masks is None
                else sequence.presence_masks[train_end:val_end]
            ),
            entity_ids=sequence.entity_ids,
            allow_node_churn=sequence.allow_node_churn,
        ),
        test=GraphSnapshotSequence(
            test_snapshots,
            allow_dynamic_topology=sequence.allow_dynamic_topology,
            control_inputs=(
                None
                if sequence.control_inputs is None
                else sequence.control_inputs[val_end:]
            ),
            timestamps=(
                None if sequence.timestamps is None else sequence.timestamps[val_end:]
            ),
            parameter_trajectory=(
                None
                if sequence.parameter_trajectory is None
                else sequence.parameter_trajectory[val_end:]
            ),
            observation_masks=(
                None
                if sequence.observation_masks is None
                else sequence.observation_masks[val_end:]
            ),
            presence_masks=(
                None
                if sequence.presence_masks is None
                else sequence.presence_masks[val_end:]
            ),
            entity_ids=sequence.entity_ids,
            allow_node_churn=sequence.allow_node_churn,
        ),
    )
