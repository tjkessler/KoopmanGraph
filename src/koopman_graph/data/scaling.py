"""Feature scaling fitted on training data only.

Fitting a z-score on a whole series and splitting afterwards leaks the
validation and test means and variances into training. Fit
:class:`StandardScaler` on the training slice, or call
:func:`~koopman_graph.data.scaled_temporal_split`, which splits first.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

import torch
from torch import Tensor

from koopman_graph.data.containers import GraphSnapshotSequence

ScalerAxis = Literal["node", "channel"]
_SCALER_AXES: tuple[str, ...] = ("node", "channel")


def stack_sequence_features(sequence: GraphSnapshotSequence) -> Tensor:
    """Return the features of a sequence as one ``(time, nodes, features)`` tensor.

    Parameters
    ----------
    sequence : GraphSnapshotSequence
        Homogeneous snapshots with a shared feature layout.

    Returns
    -------
    Tensor
        Features with shape ``(num_timesteps, num_nodes, channels)``.
    """
    return torch.stack([snapshot.x for snapshot in sequence], dim=0)


def stack_loss_masks(sequence: GraphSnapshotSequence) -> Tensor | None:
    """Return which nodes count in a loss, for every snapshot.

    Parameters
    ----------
    sequence : GraphSnapshotSequence
        Homogeneous snapshots.

    Returns
    -------
    Tensor or None
        Boolean mask ``(num_timesteps, num_nodes)``, or ``None`` when the
        sequence carries neither presence nor observation masks.
    """
    observed = sequence.observation_masks
    present = sequence.presence_masks
    if observed is None or present is None:
        return present if observed is None else observed
    return observed & present


def replace_sequence_features(
    sequence: GraphSnapshotSequence,
    features: Tensor,
) -> GraphSnapshotSequence:
    """Return a copy of ``sequence`` with new node features.

    Parameters
    ----------
    sequence : GraphSnapshotSequence
        Source snapshots; topology, masks, controls, and metadata are kept.
    features : Tensor
        Replacement features with shape ``(num_timesteps, num_nodes, channels)``.

    Returns
    -------
    GraphSnapshotSequence
        Sequence sharing topology with ``sequence``. The input is not mutated.

    Raises
    ------
    ValueError
        If the leading dimensions of ``features`` do not match ``sequence``.
    """
    expected = (sequence.num_timesteps, sequence.num_nodes)
    if features.ndim != 3 or tuple(features.shape[:2]) != expected:
        msg = (
            f"features must have shape {(*expected, 'C')}, got {tuple(features.shape)}"
        )
        raise ValueError(msg)
    snapshots = []
    for index, snapshot in enumerate(sequence):
        updated = copy.copy(snapshot)
        updated.x = features[index]
        snapshots.append(updated)
    return GraphSnapshotSequence(
        snapshots,
        allow_dynamic_topology=sequence.allow_dynamic_topology,
        control_inputs=sequence.control_inputs,
        timestamps=sequence.timestamps,
        parameter_trajectory=sequence.parameter_trajectory,
        observation_masks=sequence.observation_masks,
        presence_masks=sequence.presence_masks,
        entity_ids=sequence.entity_ids,
        allow_node_churn=sequence.allow_node_churn,
    )


def _masked_moments(values: Tensor, weight: Tensor, dims: tuple[int, ...]) -> tuple:
    """Return the masked mean, population standard deviation, and count.

    Parameters
    ----------
    values : Tensor
        Values with shape ``(T, N, C)`` in double precision.
    weight : Tensor
        ``0`` / ``1`` weights with the shape of ``values``.
    dims : tuple of int
        Dimensions to reduce (kept with length one).

    Returns
    -------
    tuple of Tensor
        ``(mean, std, count)``; empty reductions give zeros.
    """
    # Unobserved entries are often NaN, and NaN * 0 is NaN.
    values = torch.where(weight > 0, values, torch.zeros_like(values))
    count = weight.sum(dim=dims, keepdim=True)
    safe = count.clamp_min(1.0)
    mean = (values * weight).sum(dim=dims, keepdim=True) / safe
    variance = ((values - mean) ** 2 * weight).sum(dim=dims, keepdim=True) / safe
    return mean, variance.sqrt(), count


@dataclass(frozen=True)
class StandardScaler:
    """Subtract the mean and divide by the standard deviation of the training data.

    Attributes
    ----------
    mean : Tensor
        Mean with shape ``(num_nodes, channels)`` (``per="node"``) or
        ``(1, channels)`` (``per="channel"``).
    std : Tensor
        Standard deviation with the shape of ``mean``.
    per : {"node", "channel"}
        Whether statistics are kept per node or pooled over nodes. LibCity and
        BasicTS use the pooled form; per-node scaling also removes each
        sensor's own level.
    """

    mean: Tensor
    std: Tensor
    per: str = "node"

    @classmethod
    def fit(
        cls,
        values: Tensor | GraphSnapshotSequence,
        mask: Tensor | None = None,
        *,
        per: ScalerAxis = "node",
        eps: float = 1e-6,
    ) -> StandardScaler:
        """Fit the scaler on training values.

        Parameters
        ----------
        values : Tensor or GraphSnapshotSequence
            Training features ``(num_timesteps, num_nodes, channels)``. A
            sequence contributes its own present-and-observed mask.
        mask : Tensor or None, optional
            Boolean mask ``(num_timesteps, num_nodes)``; unobserved rows are
            ignored. Combined with the sequence mask when both exist.
        per : {"node", "channel"}, optional
            Statistic granularity. Default is ``"node"``.
        eps : float, optional
            Standard deviations at or below ``eps`` fall back to the pooled
            value, then to ``1``. Default is ``1e-6``.

        Returns
        -------
        StandardScaler
            Fitted scaler. A node without any observed training reading uses
            the pooled channel statistics.

        Raises
        ------
        ValueError
            If shapes are invalid, ``per`` is unknown, or nothing is observed.
        """
        if per not in _SCALER_AXES:
            msg = f"per must be one of {_SCALER_AXES}, got {per!r}"
            raise ValueError(msg)
        if isinstance(values, GraphSnapshotSequence):
            sequence_mask = stack_loss_masks(values)
            values = stack_sequence_features(values)
            if sequence_mask is not None:
                mask = sequence_mask if mask is None else sequence_mask & mask.bool()
        if values.ndim != 3:
            msg = f"values must have shape (T, N, C), got {tuple(values.shape)}"
            raise ValueError(msg)
        if mask is not None and tuple(mask.shape) != tuple(values.shape[:2]):
            msg = (
                f"mask must have shape {tuple(values.shape[:2])}, "
                f"got {tuple(mask.shape)}"
            )
            raise ValueError(msg)
        double = values.detach().double()
        weight = (
            torch.ones_like(double)
            if mask is None
            else mask.to(double).unsqueeze(-1).expand_as(double)
        )
        mean, std, count = _masked_moments(double, weight, (0, 1))
        if not bool((count > 0).all()):
            msg = "cannot fit a scaler without any observed training value"
            raise ValueError(msg)
        std = torch.where(std > eps, std, torch.ones_like(std))
        if per == "node":
            pooled_mean, pooled_std = mean, std
            mean, std, count = _masked_moments(double, weight, (0,))
            mean = torch.where(count > 0, mean, pooled_mean)
            std = torch.where(std > eps, std, pooled_std)
        dtype = values.dtype if values.is_floating_point() else torch.float32
        return cls(mean=mean[0].to(dtype), std=std[0].to(dtype), per=per)

    def _statistics(self, values: Tensor) -> tuple[Tensor, Tensor]:
        """Return statistics on the device and dtype of ``values``.

        Parameters
        ----------
        values : Tensor
            Features whose trailing dimensions are ``(num_nodes, channels)``.

        Returns
        -------
        tuple of Tensor
            ``(mean, std)`` broadcastable to ``values``.

        Raises
        ------
        ValueError
            If the trailing dimensions do not match the fitted statistics.
        """
        nodes, channels = self.mean.shape
        trailing = tuple(values.shape[-2:])
        if values.ndim < 2 or trailing[1] != channels or nodes not in (1, trailing[0]):
            msg = (
                f"values must end in (num_nodes, channels) compatible with "
                f"{(nodes, channels)}, got {tuple(values.shape)}"
            )
            raise ValueError(msg)
        return self.mean.to(values), self.std.to(values)

    def transform(self, values: Tensor) -> Tensor:
        """Map physical values to standardized units.

        Parameters
        ----------
        values : Tensor
            Features with trailing dimensions ``(num_nodes, channels)``.

        Returns
        -------
        Tensor
            Standardized features.
        """
        mean, std = self._statistics(values)
        return (values - mean) / std

    def inverse_transform(self, values: Tensor) -> Tensor:
        """Map standardized values back to physical units.

        Parameters
        ----------
        values : Tensor
            Standardized features with trailing ``(num_nodes, channels)``.

        Returns
        -------
        Tensor
            Features in the units the scaler was fitted on.
        """
        mean, std = self._statistics(values)
        return values * std + mean

    def transform_sequence(
        self,
        sequence: GraphSnapshotSequence,
    ) -> GraphSnapshotSequence:
        """Standardize every snapshot of a sequence.

        Parameters
        ----------
        sequence : GraphSnapshotSequence
            Snapshots in physical units.

        Returns
        -------
        GraphSnapshotSequence
            Standardized copy with unchanged topology, masks, and metadata.
        """
        return replace_sequence_features(
            sequence, self.transform(stack_sequence_features(sequence))
        )

    def inverse_transform_sequence(
        self,
        sequence: GraphSnapshotSequence,
    ) -> GraphSnapshotSequence:
        """Map every snapshot of a sequence back to physical units.

        Parameters
        ----------
        sequence : GraphSnapshotSequence
            Standardized snapshots.

        Returns
        -------
        GraphSnapshotSequence
            Copy in physical units.
        """
        return replace_sequence_features(
            sequence, self.inverse_transform(stack_sequence_features(sequence))
        )

    def state_dict(self) -> dict[str, Any]:
        """Return a serializable copy of the fitted statistics.

        Returns
        -------
        dict
            ``mean``, ``std``, and ``per``; accepted by ``torch.save`` and by
            :meth:`from_state_dict`.
        """
        return {
            "mean": self.mean.detach().cpu().clone(),
            "std": self.std.detach().cpu().clone(),
            "per": self.per,
        }

    @classmethod
    def from_state_dict(cls, state: Mapping[str, Any]) -> StandardScaler:
        """Rebuild a scaler from :meth:`state_dict` output.

        Parameters
        ----------
        state : Mapping
            Mapping with ``mean``, ``std``, and optionally ``per``.

        Returns
        -------
        StandardScaler
            Restored scaler.
        """
        return cls(
            mean=torch.as_tensor(state["mean"]).clone(),
            std=torch.as_tensor(state["std"]).clone(),
            per=str(state.get("per", "node")),
        )


__all__ = [
    "ScalerAxis",
    "StandardScaler",
    "replace_sequence_features",
    "stack_loss_masks",
    "stack_sequence_features",
]
