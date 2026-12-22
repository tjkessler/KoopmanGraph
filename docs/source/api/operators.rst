Koopman operators
=================

.. py:module:: koopman_graph.operators
   :synopsis: Koopman operators.

.. py:currentmodule:: None

The operator is the linear map that advances the latent state by one step. Pick one with
``koopman=...`` on :class:`~koopman_graph.GraphKoopmanModel`; build one yourself only to set
options the model does not expose. The default applies the same matrix to every node.
``koopman="graph"`` adds coupling between neighbors, has the same few parameters whatever the
graph size, and transfers to other graphs.

Discrete time
-------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.KoopmanOperator
   ~koopman_graph.GraphKoopmanOperator
   ~koopman_graph.HypergraphKoopmanOperator
   ~koopman_graph.operators.HeteroGraphKoopmanOperator
   ~koopman_graph.operators.HodgeKoopmanOperator
   ~koopman_graph.operators.CochainKoopmanOperator
   ~koopman_graph.operators.EquivariantKoopmanOperator

Continuous time
---------------

Use these for irregular sampling, or when you want growth rates per unit time.

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.ContinuousKoopmanOperator
   ~koopman_graph.ContinuousGraphKoopmanOperator
   ~koopman_graph.operators.ContinuousHeteroGraphKoopmanOperator
   ~koopman_graph.operators.AuxiliarySpectralNetwork
   ~koopman_graph.operators.DriftDiffusionKoopman

Dynamics that change
--------------------

Use these when one matrix cannot describe the whole record: several regimes, a slow drift, or
a known parameter.

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.operators.SwitchedKoopmanOperator
   ~koopman_graph.operators.MixtureKoopmanOperator
   ~koopman_graph.operators.ParametricKoopmanOperator
   ~koopman_graph.GlobalLocalKoopmanOperator
   ~koopman_graph.operators.leave_one_regime_out
   ~koopman_graph.operators.LeaveOneRegimeOutReport

Common interface
----------------

To supply your own operator, implement the members of
:class:`~koopman_graph.operators.KoopmanOperatorContract`.

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.operators.KoopmanOperatorContract
   ~koopman_graph.operators.CochainState
   ~koopman_graph.operators.BoundaryNilpotencyReport
   ~koopman_graph.operators.boundary_nilpotency
   ~koopman_graph.operators.continuous_hetero.relation_factor_key

Process noise
-------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.operators.attach_process_noise
   ~koopman_graph.operators.apply_process_noise
   ~koopman_graph.operators.maybe_apply_process_noise
   ~koopman_graph.operators.diagonal_process_covariance

Options and defaults
--------------------

.. constants:: koopman_graph.operators

   KoopmanKind: Built-in operators, as named by ``koopman=...``.
   Parameterization: How the matrix is parameterized. ``"stable"`` bounds the spectral
     radius and still allows oscillation.
   GeneratorParameterization: The same names. Continuous operators refuse the stochastic ones
     and ``"symplectic"``.
   DynamicsMode: Discrete steps, a continuous generator, or discrete steps with learned
     process noise.
   ControlMode: Whether controls add to the state or also multiply it.
   InitMode: How a dense matrix is initialized.
   GraphAdjacency: How the adjacency is normalized before it multiplies the neighbor
     factor.
   GraphSparsity: How inverses and spectra of a graph operator are computed. Discrete
     forward steps are the same.
   HypergraphSparsity: The same choices, for hypergraph operators.
   ContinuousGraphSparsity: The same choices, for continuous graph operators. Here
     ``"block_diagonal"`` also drops the coupling from the forward step.
   DEFAULT_NUM_MODES: Default number of modes of ``SwitchedKoopmanOperator``.
   DEFAULT_LOCAL_WINDOW: Default history length of the local correction.
   DEFAULT_LOCAL_RANK: Default rank of the local correction.
   DEFAULT_LOCAL_HIDDEN_DIMS: Default hidden widths of the local correction network.
   DEFAULT_AUXILIARY_HIDDEN_DIMS: Default hidden widths of ``AuxiliarySpectralNetwork``.
   DEFAULT_NILPOTENCY_ATOL: Tolerance when :math:`B_1 B_2 = 0` is checked.

.. constants:: koopman_graph.operators.parametric

   DEFAULT_PARAMETER_DIM: Default number of parameters the operator depends on.
   DEFAULT_WEIGHT_KIND: Default interpolation weights.
   WeightKind: Available interpolation weights.
   INTERPOLANT_SAFE_PARAMETERIZATIONS: Parameterizations whose convex combinations keep
     their constraint.

.. constants:: koopman_graph.operators.equivariant

   VECTOR_IRREP_DIM: Channels in one vector block.
   TENSOR_IRREP_L: Degree of the tensor block.
   TENSOR_IRREP_DIM: Channels in one tensor block.

.. constants:: koopman_graph.operators.continuous_hetero

   RELATION_TYING_MODES: Accepted values of ``RelationTying``.
   RelationTying: Whether each relation has its own factor or shares a basis.

.. constants:: koopman_graph.operators.graph_types

   DISCRETE_GRAPH_ADJACENCY_MODES: Accepted values of ``GraphAdjacency``.
   GRAPH_ADJACENCY_MODES: Those with a bound that holds for every graph, accepted by all operators.

.. constants:: koopman_graph.operators.stochastic_sde

   DEFAULT_DIFFUSION_RANK: Default rank of the diffusion matrix.
   DEFAULT_STEP_KIND: Default integration scheme.
