"""Encoding of snapshots, with physics observables and delay windows."""

from __future__ import annotations

import copy
from collections.abc import Callable, Sequence

from torch import Tensor
from torch_geometric.data import Data, HeteroData

from koopman_graph.data import GraphSnapshotSequence
from koopman_graph.data.delay_windows import (
    apply_observation_mask_to_features,
    history_from_snapshots,
    stack_delay_features,
)
from koopman_graph.graph_utils import resolve_edge_index, resolve_edge_weight
from koopman_graph.observables import (
    PhysicsLiftingFn,
    PhysicsPosition,
    concatenate_observables,
    validate_physics_output,
)

from .validation import as_data

EncodeFn = Callable[
    [Tensor | Data | HeteroData, Tensor | None, Tensor | None],
    Tensor,
]


def encode_features(
    encoder: Callable[..., Tensor],
    x_or_data: Tensor | Data | HeteroData,
    edge_index: Tensor | None = None,
    edge_weight: Tensor | None = None,
    *,
    physics_lifting_fn: PhysicsLiftingFn | None = None,
    physics_dim: int = 0,
    physics_position: PhysicsPosition,
    prefer_explicit_topology: bool = False,
) -> Tensor:
    """Map node features to latent coordinates, with physics observables if set.

    Parameters
    ----------
    encoder : callable
        Encoder ``(x, edge_index, edge_weight) -> z``.
    x_or_data : Tensor, Data, or HeteroData
        Snapshot, node features, or a delay window.
    edge_index : Tensor or None, optional
        Edges. Required for tensor input. A relational encoder takes one edge set per
        relation.
    edge_weight : Tensor or None, optional
        Edge weights for tensor input.
    physics_lifting_fn : callable or None, optional
        Function that computes known observables from a snapshot.
    physics_dim : int, optional
        Number of these observables per node.
    physics_position : {"prepend"}
        Place of the physics observables in the latent vector.
    prefer_explicit_topology : bool, optional
        Use ``edge_index`` even for ``Data`` input, as needed for a learned graph.
        Default is ``False``, which reads the edges of the snapshot.

    Returns
    -------
    Tensor
        Latent coordinates with shape ``(num_nodes, latent_dim)``.

    Raises
    ------
    ValueError
        If node features or a delay window come without ``edge_index``, or physics
        observables are requested for a raw delay window or for ``HeteroData``, or do
        not have shape ``(num_nodes, physics_dim)``.
    """
    if isinstance(x_or_data, HeteroData):
        if physics_lifting_fn is not None:
            msg = (
                "physics-informed observables are unsupported with "
                "HeteroData / RelGraph encode paths"
            )
            raise ValueError(msg)
        return encoder(x_or_data, edge_index, edge_weight)

    if isinstance(x_or_data, Tensor) and x_or_data.ndim == 3:
        if edge_index is None:
            msg = "edge_index is required for delay-window tensor input"
            raise ValueError(msg)
        z_gnn = encoder(x_or_data, edge_index, edge_weight)
        if physics_lifting_fn is None:
            return z_gnn
        msg = (
            "physics-informed observables with raw delay-window tensors are "
            "unsupported; pass a Data snapshot or use encode_at"
        )
        raise ValueError(msg)

    if prefer_explicit_topology and edge_index is not None:
        if isinstance(x_or_data, Data):
            features = x_or_data.x
            z_gnn = encoder(features, edge_index, edge_weight)
            if physics_lifting_fn is None:
                return z_gnn
            snapshot = as_data(x_or_data, edge_index, edge_weight)
            physics_features = physics_lifting_fn(snapshot)
            validate_physics_output(
                physics_features,
                physics_dim=physics_dim,
                num_nodes=z_gnn.size(0),
            )
            return concatenate_observables(
                physics_features,
                z_gnn,
                position=physics_position,
            )
        z_gnn = encoder(x_or_data, edge_index, edge_weight)
        if physics_lifting_fn is None:
            return z_gnn
        snapshot = as_data(x_or_data, edge_index, edge_weight)
        physics_features = physics_lifting_fn(snapshot)
        validate_physics_output(
            physics_features,
            physics_dim=physics_dim,
            num_nodes=z_gnn.size(0),
        )
        return concatenate_observables(
            physics_features,
            z_gnn,
            position=physics_position,
        )

    edge_index = resolve_edge_index(x_or_data, edge_index)
    edge_weight = resolve_edge_weight(x_or_data, edge_weight)
    z_gnn = encoder(x_or_data, edge_index, edge_weight)
    if physics_lifting_fn is None:
        return z_gnn

    snapshot = as_data(x_or_data, edge_index, edge_weight)
    physics_features = physics_lifting_fn(snapshot)
    validate_physics_output(
        physics_features,
        physics_dim=physics_dim,
        num_nodes=z_gnn.size(0),
    )
    return concatenate_observables(
        physics_features,
        z_gnn,
        position=physics_position,
    )


def encode_rollout_origin(
    encode: EncodeFn,
    *,
    n_delays: int,
    x_or_data: Tensor | Data,
    edge_index: Tensor | None = None,
    edge_weight: Tensor | None = None,
    history: Sequence[Data] | None = None,
) -> tuple[Tensor, Tensor, Tensor | None]:
    """Encode the state from which a forecast starts.

    Parameters
    ----------
    encode : callable
        Same signature as :meth:`~koopman_graph.model.GraphKoopmanModel.encode`.
    n_delays : int
        Number of snapshots the encoder sees.
    x_or_data : Tensor or Data
        Snapshot or node features at the start.
    edge_index : Tensor or None, optional
        Edges for tensor input.
    edge_weight : Tensor or None, optional
        Edge weights for tensor input.
    history : sequence of Data or None, optional
        Earlier snapshots, oldest first. Missing ones are replaced by zeros.

    Returns
    -------
    tuple
        Latent coordinates, ``edge_index``, and ``edge_weight`` or ``None``.
    """
    if n_delays > 1 and isinstance(x_or_data, Data):
        past = list(history) if history is not None else []
        x_window, edge_resolved, weight_resolved, _ = history_from_snapshots(
            [*past, x_or_data],
            n_delays,
            pad=True,
        )
        z = encode(x_window, edge_resolved, weight_resolved)
        return z, edge_resolved, weight_resolved

    edge_resolved = resolve_edge_index(x_or_data, edge_index)
    weight_resolved = resolve_edge_weight(x_or_data, edge_weight)
    z = encode(x_or_data, edge_resolved, weight_resolved)
    return z, edge_resolved, weight_resolved


def encode_at_index(
    encoder: Callable[..., Tensor],
    encode: EncodeFn,
    sequence: GraphSnapshotSequence,
    index: int,
    *,
    n_delays: int,
    pad: bool = True,
    zero_unobserved: bool = True,
    physics_lifting_fn: PhysicsLiftingFn | None = None,
    physics_dim: int = 0,
    physics_position: PhysicsPosition,
) -> Tensor:
    """Encode one snapshot of a sequence, together with the history it needs.

    Parameters
    ----------
    encoder : callable
        Encoder of the model, used for delay windows.
    encode : callable
        Full encoding of one snapshot, used when ``n_delays == 1``.
    sequence : GraphSnapshotSequence
        Source trajectory.
    index : int
        Position of the snapshot, the last of the window.
    n_delays : int
        Number of snapshots the encoder sees.
    pad : bool, optional
        Use zeros for history before the start of the sequence. Default is ``True``.
    zero_unobserved : bool, optional
        Set features that the observation masks mark as missing to zero. Default is
        ``True``.
    physics_lifting_fn, physics_dim, physics_position
        Settings of the physics observables. They are computed from the newest snapshot.

    Returns
    -------
    Tensor
        Latent coordinates with shape ``(num_nodes, latent_dim)``.

    Raises
    ------
    ValueError
        If ``pad`` is ``False`` and there is not enough history.
    """
    if n_delays == 1:
        snapshot = sequence[index]
        x = snapshot.x
        if zero_unobserved and sequence.has_observation_masks:
            x = apply_observation_mask_to_features(
                x,
                sequence.observation_mask_at(index),
            )
            # Keep the other fields: hyperedges, faces, and positions may be needed.
            snapshot = copy.copy(snapshot)
            snapshot.x = x
        return encode(snapshot, None, None)

    x_window, edge_index, edge_weight, _history_mask = stack_delay_features(
        sequence,
        index,
        n_delays,
        pad=pad,
        zero_unobserved=zero_unobserved,
    )
    z_gnn = encoder(x_window, edge_index, edge_weight)
    if physics_lifting_fn is None:
        return z_gnn

    snapshot = sequence[index]
    if zero_unobserved and sequence.has_observation_masks:
        snapshot = copy.copy(snapshot)
        snapshot.x = apply_observation_mask_to_features(
            snapshot.x, sequence.observation_mask_at(index)
        )
    physics_features = physics_lifting_fn(snapshot)
    validate_physics_output(
        physics_features,
        physics_dim=physics_dim,
        num_nodes=z_gnn.size(0),
    )
    return concatenate_observables(
        physics_features,
        z_gnn,
        position=physics_position,
    )
