Data and scaling
================

.. py:module:: koopman_graph.data
   :synopsis: Snapshot sequences, splits, and scaling.

.. py:currentmodule:: None

Put your snapshots in a :class:`~koopman_graph.GraphSnapshotSequence`: one node-feature array
of shape ``(time, nodes, features)`` and one graph. Then split in time and standardize with
statistics from the training part; :func:`~koopman_graph.data.scaled_temporal_split` does
both. The guide is :doc:`../data`.

Sequences
---------

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.GraphSnapshotSequence
   ~koopman_graph.data.HeteroGraphSnapshotSequence
   ~koopman_graph.MultiTrajectory
   ~koopman_graph.data.as_multi_trajectory
   ~koopman_graph.data.resolve_sequence
   ~koopman_graph.data.resolve_hetero_sequence
   ~koopman_graph.data.resolve_pair_delta_t
   ~koopman_graph.data.snapshots_to_frame

.. constants:: koopman_graph.data

   SnapshotSequence: Either kind of snapshot sequence.

Split and scale
---------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.data.temporal_split
   ~koopman_graph.data.TemporalSplit
   ~koopman_graph.data.scaled_temporal_split
   ~koopman_graph.data.ScaledTemporalSplit
   ~koopman_graph.data.StandardScaler
   ~koopman_graph.data.SeasonalProfile
   ~koopman_graph.data.scaling.stack_sequence_features
   ~koopman_graph.data.scaling.stack_loss_masks
   ~koopman_graph.data.scaling.replace_sequence_features

.. constants:: koopman_graph.data.scaling

   ScalerAxis: Whether statistics are computed per channel or per node and channel.

Missing readings
----------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.data.missing_value_mask
   ~koopman_graph.data.detect_network_outage
   ~koopman_graph.data.forward_fill
   ~koopman_graph.data.interpolate_missing

Time of day and other known inputs
----------------------------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.data.diurnal_control_features
   ~koopman_graph.data.diurnal_phase_index
   ~koopman_graph.data.ConditioningContext
   ~koopman_graph.data.conditioning_at

.. constants:: koopman_graph.data.calendar

   DEFAULT_HARMONICS: Default number of sine and cosine pairs per period.
   MAX_HARMONICS: Largest number of sine and cosine pairs per period.

Windows and batches for training
--------------------------------

Set these through arguments of ``fit`` in most cases. Sample neighborhoods or clusters when a
graph does not fit in memory.

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.data.WindowSampler
   ~koopman_graph.data.NeighborWindowSampler
   ~koopman_graph.data.WindowOrigin
   ~koopman_graph.data.build_window_index_list
   ~koopman_graph.data.resolve_window_sampler
   ~koopman_graph.data.resolve_rollout_start_indices
   ~koopman_graph.data.collate_graph_trajectories
   ~koopman_graph.data.BatchedGraphTrajectory
   ~koopman_graph.data.cluster_node_partition
   ~koopman_graph.data.induced_cluster_subgraph
   ~koopman_graph.data.iter_cluster_subgraphs

.. constants:: koopman_graph.data

   WindowLikeSampler: Either window sampler.
   RolloutStartIndices: How to choose the snapshots that rollouts start from.

Nodes and edges that change over time
-------------------------------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.data.GraphDynamicsConfig
   ~koopman_graph.data.GraphStateSnapshot
   ~koopman_graph.data.graph_dynamics_from_mapping
   ~koopman_graph.data.graph_state_at
   ~koopman_graph.data.EntityRemap
   ~koopman_graph.data.remap_node_features

.. constants:: koopman_graph.data

   DEFAULT_CANDIDATE_K: Default number of candidate edges per node for the sparse
     topology head.

.. constants:: koopman_graph.data.graph_state

   TopologyHeadKind: Available topology heads.
   TOPOLOGY_HEAD_KINDS: Accepted values of ``TopologyHeadKind``.

Layout of graphs with several node types
----------------------------------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.data.stack_typed_features
   ~koopman_graph.data.unstack_typed_features
   ~koopman_graph.data.node_type_offsets
   ~koopman_graph.data.node_type_slices
   ~koopman_graph.data.offset_edge_index
   ~koopman_graph.data.global_relation_edge_indices
   ~koopman_graph.data.snapshot_num_nodes_dict
   ~koopman_graph.data.mask_hetero_snapshot_features
   ~koopman_graph.data.latent_type_slices
   ~koopman_graph.data.latent_type_slices_from_dims
   ~koopman_graph.data.stacked_latent_numel
   ~koopman_graph.data.validate_latent_dims
