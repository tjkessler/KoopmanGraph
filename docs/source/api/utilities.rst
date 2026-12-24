Low-level graph and matrix utilities
====================================

.. py:module:: koopman_graph.graph_utils
   :synopsis: Graph and rollout utilities.

.. py:currentmodule:: None

The functions that the models are built from. Use them to write an operator, an encoder, or a
rollout of your own. The matrix-free functions are the ones to use when ``nodes * latent_dim``
is too large for a dense matrix; see :doc:`../matrix_free`.

Read a graph from a snapshot
----------------------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.graph_utils.resolve_graph_inputs
   ~koopman_graph.graph_utils.resolve_edge_index
   ~koopman_graph.graph_utils.resolve_edge_weight
   ~koopman_graph.graph_utils.snapshot_edge_weight
   ~koopman_graph.graph_utils.snapshot_hyperedge_index
   ~koopman_graph.graph_utils.snapshot_hyperedge_weight
   ~koopman_graph.graph_utils.snapshot_tail_index
   ~koopman_graph.graph_utils.snapshot_head_index
   ~koopman_graph.graph_utils.snapshot_to_device

Adjacency and Laplacian matrices
--------------------------------

A function ending in ``_matvec`` multiplies without forming the matrix.

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.graph_utils.node_degrees
   ~koopman_graph.graph_utils.degree_support_mask
   ~koopman_graph.graph_utils.symmetric_normalized_adjacency_edge_weights
   ~koopman_graph.graph_utils.graph_laplacian_matvec
   ~koopman_graph.graph_utils.scale_by_node
   ~koopman_graph.graph_utils.symmetric_normalized_adjacency_matvec
   ~koopman_graph.graph_utils.symmetric_normalized_laplacian_matvec
   ~koopman_graph.graph_utils.dense_symmetric_normalized_adjacency
   ~koopman_graph.graph_utils.dense_symmetric_normalized_laplacian
   ~koopman_graph.graph_utils.random_walk_normalized_adjacency_edge_weights
   ~koopman_graph.graph_utils.random_walk_normalized_adjacency_matvec
   ~koopman_graph.graph_utils.dense_random_walk_normalized_adjacency

.. constants:: koopman_graph.graph_utils

   RandomWalkDirection: Whether a walk follows edges or goes against them.

Hyperedges
----------

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.graph_utils.hyperedge_normalized_adjacency_matvec
   ~koopman_graph.graph_utils.hyperedge_forward_random_walk_matvec
   ~koopman_graph.graph_utils.hyperedge_dual_random_walk_matvec
   ~koopman_graph.graph_utils.dense_hyperedge_normalized_adjacency
   ~koopman_graph.graph_utils.dense_hyperedge_forward_random_walk_adjacency
   ~koopman_graph.graph_utils.dense_hyperedge_backward_random_walk_adjacency
   ~koopman_graph.graph_utils.dense_hyperedge_dual_random_walk_adjacency
   ~koopman_graph.graph_utils.dense_hyperedge_dual_random_walk_factors
   ~koopman_graph.graph_utils.hyperedge_two_section
   ~koopman_graph.graph_utils.clear_hyperedge_cache

Several edge types
------------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.graph_utils.relation_normalized_adjacency_matvec
   ~koopman_graph.graph_utils.dense_relation_normalized_adjacency
   ~koopman_graph.graph_utils.relation_degree_normalize
   ~koopman_graph.graph_utils.synthesize_reverse_edge_types
   ~koopman_graph.graph_utils.materialize_reverse_relation_edges

.. constants:: koopman_graph.graph_utils

   RelationNormalization: How the edges of one relation are normalized.
   RELATION_NORMALIZATION_MODES: Accepted values of ``RelationNormalization``.

Advance and decode latent states
--------------------------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.graph_utils.propagate_latent
   ~koopman_graph.graph_utils.inverse_propagate_latent
   ~koopman_graph.graph_utils.advance_and_decode
   ~koopman_graph.graph_utils.autoregressive_latent_rollout
   ~koopman_graph.graph_utils.autoregressive_hetero_latent_rollout
   ~koopman_graph.graph_utils.pack_rollout_snapshots
   ~koopman_graph.graph_utils.pack_hetero_rollout_snapshots
   ~koopman_graph.graph_utils.hold_last_topology_at
   ~koopman_graph.graph_utils.hold_last_relation_topology_at
   ~koopman_graph.graph_utils.snapshot_topology_at
   ~koopman_graph.graph_utils.call_topology_at
   ~koopman_graph.graph_utils.resolve_delta_t

.. constants:: koopman_graph.graph_utils

   TopologyAtFn: Returns the edges of a rollout step.
   RelationTopologyAtFn: Returns the edges of every relation at a rollout step.
   ControlAtFn: Returns the controls of a rollout step.
   ParametersAtFn: Returns the operator parameters of a rollout step.
   DeltaTAtFn: Returns the length of a rollout step.
   PresenceAtFn: Returns which nodes are present at a rollout step.
   DecoderFn: Decodes latent states on a graph.
   RelationDecoderFn: Decodes latent states on a graph with several edge types.

Symmetry
--------

Nodes that a graph symmetry maps onto each other can share parameters.

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.graph_utils.node_orbit_partition
   ~koopman_graph.graph_utils.validate_orbit_partition
   ~koopman_graph.graph_utils.identity_orbit_partition
   ~koopman_graph.graph_utils.node_orbit_index
   ~koopman_graph.graph_utils.assemble_orbit_self_blocks
   ~koopman_graph.graph_utils.apply_orbit_self
   ~koopman_graph.graph_utils.compute_isotypic_decomposition
   ~koopman_graph.graph_utils.IsotypicDecomposition

.. constants:: koopman_graph.graph_utils

   OrbitMethod: How node orbits are computed.
   OrbitPartition: Groups of equivalent nodes.
   IsotypicMethod: How the decomposition is computed.
   MAX_ISOTYPIC_NODES: Largest graph whose symmetry group is enumerated.

Matrix-free network operators
-----------------------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.operators.LinearOperatorProtocol
   ~koopman_graph.operators.MatrixFreeGraphLinearOperator
   ~koopman_graph.operators.PolynomialGraphLinearOperator
   ~koopman_graph.operators.MemoryEstimate
   ~koopman_graph.operators.EigResult
   ~koopman_graph.operators.apply_k_eff_graph
   ~koopman_graph.operators.apply_k_eff_hypergraph
   ~koopman_graph.operators.apply_k_eff_hetero
   ~koopman_graph.operators.invert_k_eff_graph
   ~koopman_graph.operators.invert_k_eff_hypergraph
   ~koopman_graph.operators.invert_k_eff_hetero
   ~koopman_graph.operators.MatrixFreeInverseResult
   ~koopman_graph.operators.spectrum_k_eff_graph
   ~koopman_graph.operators.spectrum_k_eff_hypergraph
   ~koopman_graph.operators.spectrum_k_eff_hetero
   ~koopman_graph.operators.MatrixFreeSpectrumResult
   ~koopman_graph.operators.sparse_leading_eigenvalues
   ~koopman_graph.operators.flatten_node_latents
   ~koopman_graph.operators.unflatten_node_latents

.. constants:: koopman_graph.operators

   MAX_DENSE_LINEAR_OPERATOR_SIZE: Largest ``nodes * latent_dim`` for which a dense
     matrix is formed.
   DEFAULT_MATRIX_FREE_INVERSE_TOL: Default relative residual of an iterative solve.
   DEFAULT_MATRIX_FREE_INVERSE_MAX_ITERS: Default number of iterations of an iterative
     solve.
   DEFAULT_MATRIX_FREE_SPECTRUM_TOL: Default tolerance of the eigenvalue iteration.
   DEFAULT_DISTRIBUTED_SPECTRUM_NUM_MODES: Default number of eigenvalues that
     ``spectrum`` computes without a dense matrix.
   DEFAULT_DISTRIBUTED_EIGREG_NUM_MODES: Default number of eigenvalues that the penalty
     uses without a dense matrix.

.. constants:: koopman_graph.operators.linear

   DEFAULT_EXPM_TAYLOR_TERMS: Default number of Taylor terms in a matrix-free
     exponential.

Exact spectra on a graph
------------------------

On a fixed graph the network matrix splits into one small matrix per adjacency eigenvalue, so
the exact spectrum is available even for large graphs (not for ``"dual_random_walk"``).

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.operators.kronecker_spectrum.spectrum_k_eff_kronecker_sum
   ~koopman_graph.operators.kronecker_spectrum.eigenvalues_k_eff_kronecker_sum
   ~koopman_graph.operators.kronecker_spectrum.spectrum_k_eff_kronecker_polynomial
   ~koopman_graph.operators.kronecker_spectrum.eigenvalues_k_eff_kronecker_polynomial
   ~koopman_graph.operators.kronecker_spectrum.spectrum_l_eff_kronecker_sum
   ~koopman_graph.operators.kronecker_spectrum.kronecker_sum_spectrum_eligible
   ~koopman_graph.operators.kronecker_spectrum.adjacency_factor_eigenvalues

.. constants:: koopman_graph.operators.kronecker_spectrum

   DEFAULT_KRONECKER_ADJ_RESIDUAL_TOL: Largest relative error accepted in the
     eigendecomposition of the adjacency.

Graph limits
------------

Sample graphs of any size from one kernel, or estimate the kernel from graphs, to study
transfer across sizes. The guide is :doc:`../graphon`.

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.operators.sample_graphon_adjacency
   ~koopman_graph.operators.estimate_graphon
   ~koopman_graph.operators.GraphonEstimate

.. constants:: koopman_graph.operators

   MAX_GRAPHON_NODES: Largest graph that ``estimate_graphon`` accepts.

.. constants:: koopman_graph.operators.graphon

   GraphonKernelFamily: Available kernels.

Polynomial filters
------------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.operators.polynomial_graph.apply_monomial_powers
   ~koopman_graph.operators.polynomial_graph.dense_polynomial_kronecker
   ~koopman_graph.operators.polynomial_graph.validate_filter_degree

Building blocks of operators
----------------------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.operators.discrete.identity_diag_raw
   ~koopman_graph.operators.discrete.identity_strict_diag_raw
   ~koopman_graph.operators.assemble_block_diagonal_generator
   ~koopman_graph.operators.spectral_output_dim
   ~koopman_graph.operators.normalize_auxiliary_hidden_dims
   ~koopman_graph.operators.stack_latent_window
   ~koopman_graph.operators.pad_latent_window
   ~koopman_graph.operators.normalize_local_hidden_dims
   ~koopman_graph.operators.van_loan_factors
   ~koopman_graph.operators.van_loan_generator_from_discrete
   ~koopman_graph.operators.matrix_log

.. constants:: koopman_graph.operators

   VAN_LOAN_WRITEBACK_ATOL: Tolerance in the tests that recover a generator from its step
     matrix. The library does not apply it.
