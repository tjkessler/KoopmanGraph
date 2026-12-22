Identification
==============

.. py:module:: koopman_graph.identification
   :synopsis: Closed-form operator identification.

.. py:currentmodule:: None

Identification solves for the operator by least squares on fixed latent states instead of
training it by gradient descent. Pass
:class:`~koopman_graph.identification.IdentificationConfig` to ``fit``, or call the solvers
on encodings you already have. The guide is :doc:`../identification`.

During fit
----------

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.identification.IdentificationConfig
   ~koopman_graph.identification.IdentificationReport
   ~koopman_graph.identification.MetricBlock
   ~koopman_graph.identification.InvarianceBlock
   ~koopman_graph.identification.SpectralReliabilityBlock
   ~koopman_graph.identification.StabilityBlock

.. constants:: koopman_graph.identification

   IdentificationSolver: Available solvers.
   IDENTIFICATION_SOLVERS: Accepted values of ``IdentificationSolver``.
   DEFAULT_IDENTIFICATION_ROLLOUT_HORIZON: Steps in the short rollout that a report
     scores.

Operators shared by all nodes
-----------------------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.identification.identify_operator
   ~koopman_graph.identification.apply_operator_snapshot
   ~koopman_graph.identification.ClosedFormBackend
   ~koopman_graph.identification.IdentificationBackend
   ~koopman_graph.identification.LatentPairs
   ~koopman_graph.identification.OperatorSnapshot
   ~koopman_graph.identification.build_identification_report

Graph operators
---------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.identification.identify_graph_operator
   ~koopman_graph.identification.graph_regression
   ~koopman_graph.identification.GraphRegression
   ~koopman_graph.identification.require_identifiable_graph_operator
   ~koopman_graph.identification.build_graph_identification_report
   ~koopman_graph.identification.identify_sparse_graph_factors
   ~koopman_graph.identification.SparseFactorReport

.. constants:: koopman_graph.identification.sparse_factors

   SparseFactorMethod: Sparse solvers: thresholded least squares or group lasso.
   SparseFactorGroup: Which entries are kept or removed together.
   DEFAULT_STLSQ_MAX_ITER: Default number of thresholding rounds.
   DEFAULT_GROUP_LASSO_MAX_ITER: Default number of group-lasso iterations.

Choose a dictionary and a rank
------------------------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.identification.subspace_invariance_report
   ~koopman_graph.identification.SubspaceInvarianceReport
   ~koopman_graph.identification.select_resdmd_gated
   ~koopman_graph.identification.ResDMDGateResult
   ~koopman_graph.identification.ResDMDGateCandidate
   ~koopman_graph.identification.select_latent_rank
   ~koopman_graph.identification.LatentRankReport

.. constants:: koopman_graph.identification

   DEFAULT_RESDMD_GATE_TOLERANCE: Largest residual a dictionary may have to pass the
     gate.

.. constants:: koopman_graph.identification.invariance

   SINGULAR_VALUE_REL_CUTOFF: Relative singular value below which a direction is treated
     as absent.

.. constants:: koopman_graph.identification.rank

   LatentRankCriterion: Rules for choosing the rank.
   DEFAULT_RANK_RIDGE: Default ridge penalty of the fits that are compared.
   DEFAULT_ELBOW_TOLERANCE: Default residual below which every mode of a rank counts as
     resolved.
   DEFAULT_STABILITY_PENALTY: Default weight on a spectral radius above one.
   VAMP2_PLATEAU_RELATIVE: Relative distance from the best VAMP-2 score within which the
     smallest rank is chosen.
