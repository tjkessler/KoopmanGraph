"""Snapshot sequences, splits, scaling, and sampling.

Put a time series of node features and its graph into a
:class:`~koopman_graph.GraphSnapshotSequence`.
:func:`~koopman_graph.data.scaled_temporal_split` then splits it in time and
standardizes it with statistics from the training part.
:class:`~koopman_graph.data.SeasonalProfile` removes a daily or weekly course.
:func:`~koopman_graph.data.missing_value_mask` marks missing readings, and
:class:`~koopman_graph.data.MultiTrajectory` holds several recordings.
"""

from koopman_graph.data._frames import snapshots_to_frame
from koopman_graph.data.batching import (
    BatchedGraphTrajectory,
    collate_graph_trajectories,
)
from koopman_graph.data.calendar import (
    diurnal_control_features,
    diurnal_phase_index,
)
from koopman_graph.data.conditioning import ConditioningContext, conditioning_at
from koopman_graph.data.containers import (
    GraphSnapshotSequence,
    HeteroGraphSnapshotSequence,
)
from koopman_graph.data.graph_state import (
    DEFAULT_CANDIDATE_K,
    GraphDynamicsConfig,
    GraphStateSnapshot,
    graph_dynamics_from_mapping,
    graph_state_at,
)
from koopman_graph.data.hetero_layout import (
    global_relation_edge_indices,
    latent_type_slices,
    latent_type_slices_from_dims,
    mask_hetero_snapshot_features,
    node_type_offsets,
    node_type_slices,
    offset_edge_index,
    snapshot_num_nodes_dict,
    stack_typed_features,
    stacked_latent_numel,
    unstack_typed_features,
    validate_latent_dims,
)
from koopman_graph.data.missing import (
    detect_network_outage,
    forward_fill,
    interpolate_missing,
    missing_value_mask,
)
from koopman_graph.data.partition import (
    cluster_node_partition,
    induced_cluster_subgraph,
    iter_cluster_subgraphs,
)
from koopman_graph.data.remap import EntityRemap, remap_node_features
from koopman_graph.data.rollout import (
    RolloutStartIndices,
    resolve_rollout_start_indices,
)
from koopman_graph.data.sampling import (
    NeighborWindowSampler,
    WindowLikeSampler,
    WindowOrigin,
    WindowSampler,
    build_window_index_list,
    resolve_window_sampler,
)
from koopman_graph.data.scaling import StandardScaler
from koopman_graph.data.seasonal import SeasonalProfile
from koopman_graph.data.splits import (
    ScaledTemporalSplit,
    TemporalSplit,
    scaled_temporal_split,
    temporal_split,
)
from koopman_graph.data.trajectories import (
    MultiTrajectory,
    SnapshotSequence,
    as_multi_trajectory,
    resolve_hetero_sequence,
    resolve_pair_delta_t,
    resolve_sequence,
)

__all__ = [
    "BatchedGraphTrajectory",
    "ConditioningContext",
    "DEFAULT_CANDIDATE_K",
    "EntityRemap",
    "GraphDynamicsConfig",
    "GraphSnapshotSequence",
    "GraphStateSnapshot",
    "HeteroGraphSnapshotSequence",
    "MultiTrajectory",
    "NeighborWindowSampler",
    "RolloutStartIndices",
    "ScaledTemporalSplit",
    "SeasonalProfile",
    "SnapshotSequence",
    "StandardScaler",
    "TemporalSplit",
    "WindowLikeSampler",
    "WindowOrigin",
    "WindowSampler",
    "as_multi_trajectory",
    "build_window_index_list",
    "collate_graph_trajectories",
    "cluster_node_partition",
    "conditioning_at",
    "detect_network_outage",
    "diurnal_control_features",
    "diurnal_phase_index",
    "forward_fill",
    "interpolate_missing",
    "induced_cluster_subgraph",
    "iter_cluster_subgraphs",
    "missing_value_mask",
    "remap_node_features",
    "global_relation_edge_indices",
    "graph_dynamics_from_mapping",
    "graph_state_at",
    "latent_type_slices",
    "latent_type_slices_from_dims",
    "mask_hetero_snapshot_features",
    "node_type_offsets",
    "node_type_slices",
    "offset_edge_index",
    "resolve_hetero_sequence",
    "resolve_pair_delta_t",
    "resolve_rollout_start_indices",
    "resolve_sequence",
    "resolve_window_sampler",
    "scaled_temporal_split",
    "snapshot_num_nodes_dict",
    "snapshots_to_frame",
    "stack_typed_features",
    "stacked_latent_numel",
    "temporal_split",
    "unstack_typed_features",
    "validate_latent_dims",
]
