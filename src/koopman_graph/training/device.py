"""Placement of models and data on a device."""

from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import Any

import torch
from torch import Tensor
from torch_geometric.data import Data, HeteroData

from koopman_graph.data import (
    GraphSnapshotSequence,
    HeteroGraphSnapshotSequence,
    SnapshotSequence,
)
from koopman_graph.graph_utils import snapshot_to_device
from koopman_graph.protocols import TrainableKoopmanModel


def resolve_device(
    model: TrainableKoopmanModel,
    device: str | torch.device | None,
) -> torch.device:
    """Return the device to train on.

    Parameters
    ----------
    model : TrainableKoopmanModel
        Model whose device is used if none is given.
    device : str, torch.device, or None
        Requested device. ``None`` means the device of the first parameter, or the CPU
        if there are no parameters.

    Returns
    -------
    torch.device
        The device.
    """
    if device is not None:
        return torch.device(device)
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def _tensor_or_mapping_to_device(
    value: Tensor | Mapping[str, Tensor] | None,
    device: torch.device,
) -> Tensor | dict[str, Tensor] | None:
    """Move a tensor, or a mapping of tensors, to a device.

    Parameters
    ----------
    value : Tensor or mapping of str to Tensor or None
        Value to move.
    device : torch.device
        Target device.

    Returns
    -------
    Tensor or dict of str to Tensor or None
        The value on the device.
    """
    if value is None:
        return None
    if isinstance(value, Mapping):
        return {key: tensor.to(device) for key, tensor in value.items()}
    return value.to(device)


def inputs_to_device(value: Any, device: torch.device) -> Any:
    """Copy the inputs of a forecast to a device.

    Parameters
    ----------
    value : Any
        Tensor, graph, sequence, or a list, tuple, or mapping of these. Other values are
        returned as they are.
    device : torch.device
        Target device.

    Returns
    -------
    Any
        The same structure on the device. Tensors that are already there are not copied.
    """
    if isinstance(value, Tensor):
        return value.to(device)
    if isinstance(value, (Data, HeteroData)):
        if all(
            item.device == device
            for store in value.stores
            for item in store.values()
            if isinstance(item, Tensor)
        ):
            return value
        return copy.copy(value).to(device)
    if isinstance(value, (GraphSnapshotSequence, HeteroGraphSnapshotSequence)):
        return sequence_to_device(value, device)
    if isinstance(value, Mapping):
        return {key: inputs_to_device(item, device) for key, item in value.items()}
    if type(value) in (list, tuple):
        return type(value)(inputs_to_device(item, device) for item in value)
    return value


def sequence_to_device(
    sequence: SnapshotSequence,
    device: torch.device,
) -> SnapshotSequence:
    """Copy a snapshot sequence to a device, with controls, times, and masks.

    Tensors that are already there are shared, not copied. Extra attributes of ``Data``
    snapshots are dropped.

    Parameters
    ----------
    sequence : GraphSnapshotSequence or HeteroGraphSnapshotSequence
        Sequence to copy.
    device : torch.device
        Target device.

    Returns
    -------
    GraphSnapshotSequence or HeteroGraphSnapshotSequence
        A sequence of the same type on the device.
    """
    moved_snapshots = [snapshot_to_device(snapshot, device) for snapshot in sequence]
    if isinstance(sequence, HeteroGraphSnapshotSequence):
        return HeteroGraphSnapshotSequence(
            moved_snapshots,  # type: ignore[arg-type]
            allow_dynamic_topology=sequence.allow_dynamic_topology,
            control_inputs=_tensor_or_mapping_to_device(
                sequence.control_inputs, device
            ),
            timestamps=sequence.timestamps,  # Read as Python numbers only.
            observation_masks=_tensor_or_mapping_to_device(
                sequence.observation_masks, device
            ),
            presence_masks=_tensor_or_mapping_to_device(
                sequence.presence_masks, device
            ),
            allow_node_churn=sequence.allow_node_churn,
        )
    return GraphSnapshotSequence(
        moved_snapshots,  # type: ignore[arg-type]
        allow_dynamic_topology=sequence.allow_dynamic_topology,
        control_inputs=(
            None
            if sequence.control_inputs is None
            else sequence.control_inputs.to(device)
        ),
        timestamps=sequence.timestamps,  # Read as Python numbers only.
        parameter_trajectory=(
            None
            if sequence.parameter_trajectory is None
            else sequence.parameter_trajectory.to(device)
        ),
        observation_masks=(
            None
            if sequence.observation_masks is None
            else sequence.observation_masks.to(device)
        ),
        presence_masks=(
            None
            if sequence.presence_masks is None
            else sequence.presence_masks.to(device)
        ),
        entity_ids=sequence.entity_ids,
        allow_node_churn=sequence.allow_node_churn,
    )
