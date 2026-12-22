Stability
=========

A stable model cannot blow up in a long forecast. To get one, train with
``koopman_parameterization="stable"``. To check one you have, look at the spectral radius of
the assembled network matrix, not of the factors: the coupling can make a network unstable
even when each factor is stable.

Check a trained model
---------------------

:func:`~koopman_graph.analysis.build_joint_stability_certificate` and the bounds below act on
the assembled matrix, which must fit in memory. The Gershgorin bound is cheaper than the exact
eigenvalues but loose. For larger networks use ``"stable"``, whose bound needs no matrix.

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.analysis.schur_radius_bound
   ~koopman_graph.analysis.gershgorin_radius_bound
   ~koopman_graph.analysis.lyapunov_joint_bound
   ~koopman_graph.analysis.discrete_lyapunov_lmi
   ~koopman_graph.analysis.LyapunovLMIResult
   ~koopman_graph.analysis.JointStabilityCertificate
   ~koopman_graph.analysis.build_joint_stability_certificate
   ~koopman_graph.analysis.joint_stability.joint_certificate_from_assembled
   ~koopman_graph.analysis.joint_stability.require_joint_assembled_size
   ~koopman_graph.operators.StabilityCertificate
   ~koopman_graph.operators.build_stability_certificate
   ~koopman_graph.operators.joint_stability.common_norm_bound

.. constants:: koopman_graph.analysis

   MAX_JOINT_SCHUR_SIZE: Largest assembled matrix whose eigenvalues are computed.
   MAX_JOINT_LYAPUNOV_SIZE: Largest assembled matrix for the Lyapunov solve, which costs
     :math:`O(n^6)`.

.. constants:: koopman_graph.analysis.joint_stability

   JOINT_BOUND_KINDS: Accepted values of ``JointBoundKind``.
   JointBoundKind: Available bounds.

Build stable matrices
---------------------

These functions map free parameters to matrices with a bounded spectral radius.

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.operators.stable.StableGraphFactors
   ~koopman_graph.operators.stable.StableGraphGenerators
   ~koopman_graph.operators.stable.assemble_stable_matrix
   ~koopman_graph.operators.stable.assemble_stable_generator
   ~koopman_graph.operators.stable.stable_parameters_from_matrix
   ~koopman_graph.operators.stable.contraction_from_skew
   ~koopman_graph.operators.stable.skew_from_contraction
   ~koopman_graph.operators.stable.metric_factor
   ~koopman_graph.operators.stable.is_undirected_topology
   ~koopman_graph.operators.bounded_diagonal
   ~koopman_graph.operators.strict_diagonal_values
   ~koopman_graph.operators.strict_spectral_bound
   ~koopman_graph.operators.continuous.negative_strict_diagonal_values
   ~koopman_graph.operators.safe_diagonal_inverse
   ~koopman_graph.operators.cayley_orthogonal
   ~koopman_graph.operators.resolve_factory_stability_bound

.. constants:: koopman_graph.operators

   STABILITY_EPS_MARGIN: Distance kept between a bounded spectral radius and its bound.
   DISSIPATIVE_MIN_EIGENVALUE: Smallest decay rate allowed by the ``"dissipative"``
     parameterization.
