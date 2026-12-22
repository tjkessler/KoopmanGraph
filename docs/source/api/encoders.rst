Encoders and decoders
=====================

.. py:module:: koopman_graph.nn
   :synopsis: Encoders, decoders, and layers.

.. py:module:: koopman_graph.observables
   :synopsis: Physics features and incidence matrices.

.. py:currentmodule:: None

The encoder maps the features of each node, and of its neighbors, to a latent state in which
the dynamics are linear. The decoder maps back. Start with
:class:`~koopman_graph.GNNEncoder` and :class:`~koopman_graph.GNNDecoder`. Change them when
the graph has a feature that graph convolution ignores: direction, edge types, groups of
more than two nodes, or coordinates.

Ordinary graphs
---------------

GCN averages neighbors with fixed weights, GAT learns the weights, GraphSAGE separates a node
from its neighbors, diffusion convolution respects edge direction, and the graph Transformer
adds attention with optional edge features.

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.GNNEncoder
   ~koopman_graph.GNNDecoder
   ~koopman_graph.GATEncoder
   ~koopman_graph.GATDecoder
   ~koopman_graph.SAGEEncoder
   ~koopman_graph.SAGEDecoder
   ~koopman_graph.DiffConvEncoder
   ~koopman_graph.DiffConvDecoder
   ~koopman_graph.GraphTransformerEncoder
   ~koopman_graph.GraphTransformerDecoder

Several node or edge types
--------------------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.RelGraphEncoder
   ~koopman_graph.RelGraphDecoder
   ~koopman_graph.nn.HGTEncoder
   ~koopman_graph.nn.HGTDecoder
   ~koopman_graph.nn.RelGraphConv

Groups of nodes, faces, and cells
---------------------------------

Use these when interactions involve more than two nodes at once, or when signals live on
edges and faces.

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.HypergraphEncoder
   ~koopman_graph.HypergraphDecoder
   ~koopman_graph.SimplicialEncoder
   ~koopman_graph.SimplicialDecoder
   ~koopman_graph.CellComplexGNNEncoder
   ~koopman_graph.CellComplexGNNDecoder
   ~koopman_graph.SheafGNNEncoder
   ~koopman_graph.SheafGNNDecoder

Nodes with coordinates
----------------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.InvariantGeometryEncoder
   ~koopman_graph.E3EquivariantEncoder
   ~koopman_graph.nn.FourierNeuralOperatorEncoder
   ~koopman_graph.nn.invariant_geometry_features

.. constants:: koopman_graph.nn

   GEOM_CHANNELS: Number of geometry features that are appended to each node.

Partially observed systems
--------------------------

Stack past readings when one snapshot does not determine the next.

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.DelayEmbeddingEncoder
   ~koopman_graph.nn.delay.resolve_delay_encoder
   ~koopman_graph.nn.delay.stack_delay_features
   ~koopman_graph.nn.delay.flatten_delay_window
   ~koopman_graph.nn.delay.history_from_snapshots
   ~koopman_graph.nn.delay.apply_observation_mask_to_features

Node-wise dictionaries
----------------------

These do not mix neighbors, so all coupling stays in the operator. The joint state and
topology observer (:doc:`adaptation`) requires them with ``claim_homomorphism=True``.

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.nn.SeparableDictionaryEncoder
   ~koopman_graph.nn.SeparableDictionaryDecoder
   ~koopman_graph.nn.is_separable_dictionary

Decoders that respect constraints
---------------------------------

Wrap a decoder when its output must be positive or must conserve a sum.

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.nn.MassConservingDecoder
   ~koopman_graph.nn.LinearConservingDecoder
   ~koopman_graph.nn.PositivityDecoder
   ~koopman_graph.nn.constraint_decoders.project_linear_conservation

.. constants:: koopman_graph.nn.constraint_decoders

   DEFAULT_CONSERVATION_ATOL: Absolute tolerance for conserved sums in the tests. The library
     does not apply it.
   MassMethod: How the mass constraint is met: rescaling with a softmax, or an affine
     shift.
   PositivityMethod: Function that maps a channel to positive values.

Learned and predicted graphs
----------------------------

:class:`~koopman_graph.nn.AdaptiveAdjacency` learns one fixed extra graph. The topology heads
predict the graph of the next step from the current latent state.

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.nn.AdaptiveAdjacency
   ~koopman_graph.nn.SparseCandidateTopologyHead
   ~koopman_graph.nn.PredictedTopologyHead
   ~koopman_graph.nn.PresenceHead
   ~koopman_graph.nn.build_candidate_index
   ~koopman_graph.nn.build_supervision_index
   ~koopman_graph.nn.predicted_topology.candidate_edge_labels
   ~koopman_graph.nn.predicted_topology.decode_weighted_topology
   ~koopman_graph.nn.predicted_topology.make_recursive_topology_at
   ~koopman_graph.nn.predicted_topology.recursive_training_enabled
   ~koopman_graph.nn.predicted_topology.resolve_rollout_topology_at
   ~koopman_graph.nn.predicted_topology.resolve_topology_policy

.. constants:: koopman_graph.nn

   DEFAULT_TOPOLOGY_EMBEDDING_DIM: Default size of the node embeddings of
     ``AdaptiveAdjacency``.
   DENSE_TOPOLOGY_MAX_NODES: Largest graph that the dense topology head accepts.
   TopologyPolicy: Which graph a rollout uses after the last observed one.

.. constants:: koopman_graph.nn.predicted_topology

   DEFAULT_TOPOLOGY_HIDDEN_DIM: Default hidden width of the topology heads.
   TOPOLOGY_POLICIES: Accepted values of ``TopologyPolicy``.

Checks
------

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.nn.check_encoder_operator_receptive_field
   ~koopman_graph.nn.ReceptiveFieldReport
   ~koopman_graph.nn.ReceptiveFieldMismatchWarning

Physics features
----------------

Add known features, such as the graph Laplacian of the state, next to the learned latent
state. Choose one with ``physics_preset`` on the model, or pass your own ``physics_lifting_fn``.

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.observables.graph_laplacian_features
   ~koopman_graph.observables.graph_gradient_features
   ~koopman_graph.observables.graph_curvature_features
   ~koopman_graph.observables.polynomial_features
   ~koopman_graph.observables.make_polynomial_features
   ~koopman_graph.observables.hodge_gradient_features
   ~koopman_graph.observables.simplicial_one_laplacian_features
   ~koopman_graph.observables.concatenate_observables
   ~koopman_graph.observables.resolve_physics_lifting_fn
   ~koopman_graph.observables.resolve_physics_position
   ~koopman_graph.observables.validate_physics_output

Cell complexes and incidence matrices
-------------------------------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.nn.CellComplex
   ~koopman_graph.nn.boundary_operator
   ~koopman_graph.observables.boundary_incidence_b1
   ~koopman_graph.nn.boundary_incidence_b2
   ~koopman_graph.nn.hodge_laplacian
   ~koopman_graph.nn.hodge_laplacian_matvec
   ~koopman_graph.observables.simplicial_one_laplacian_matvec
   ~koopman_graph.observables.diagonal_sheaf_laplacian_matvec
   ~koopman_graph.observables.general_sheaf_laplacian_matvec
   ~koopman_graph.observables.coerce_face_index
   ~koopman_graph.nn.cell_complex_boundary_nilpotency
   ~koopman_graph.nn.bind_cochain_operator
   ~koopman_graph.nn.Order2CochainTeaching
   ~koopman_graph.nn.order2_cochain_teaching
   ~koopman_graph.nn.teaching_order2_triangle
   ~koopman_graph.nn.teaching_order3_tetrahedron

.. constants:: koopman_graph.nn

   MAX_CELL_COMPLEX_DEGREE: Highest cell dimension that ``CellComplex`` supports.

Layers and builders
-------------------

For writing your own encoder on the same layers.

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.nn.BaseGNNModule
   ~koopman_graph.nn.DiffusionConv
   ~koopman_graph.nn.build_gcn_convs
   ~koopman_graph.nn.build_gat_convs
   ~koopman_graph.nn.build_sage_convs
   ~koopman_graph.nn.build_diff_convs
   ~koopman_graph.nn.build_transformer_convs
   ~koopman_graph.nn.build_hypergraph_convs
   ~koopman_graph.nn.build_relgraph_convs
   ~koopman_graph.nn.build_hgt_convs
   ~koopman_graph.nn.bind_hypergraph_decoder
   ~koopman_graph.nn.bind_simplicial_decoder
   ~koopman_graph.nn.bind_sheaf_decoder
   ~koopman_graph.nn.bind_cell_complex_decoder
   ~koopman_graph.nn.validate_positive_dims
   ~koopman_graph.nn.validate_diffusion_steps
   ~koopman_graph.nn.validate_gat_attention
   ~koopman_graph.nn.validate_optional_edge_dim

.. constants:: koopman_graph.nn

   ActivationName: Accepted activation names.
