Uncertainty
===========

.. py:module:: koopman_graph.uq
   :synopsis: Prediction intervals.

.. py:currentmodule:: None

Start with conformal prediction when you have held-out sequences: it calibrates intervals to
the coverage you ask for, however accurate the model is. For the total of a network or a region,
and for a ``GraphDMDBaseline`` without held-out data, use
:class:`~koopman_graph.uq.JointForecastUQ`. Use an ensemble when you can afford several
fits, and the Laplace posterior for uncertainty in the operator itself.

Prediction intervals
--------------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.uq.ConformalKoopmanUQ
   ~koopman_graph.uq.JointForecastUQ
   ~koopman_graph.uq.SumForecast
   ~koopman_graph.uq.EnsembleGraphKoopmanModel
   ~koopman_graph.uq.BayesianKoopmanUQ
   ~koopman_graph.uq.LatentGaussianKoopmanUQ
   ~koopman_graph.uq.PredictionInterval
   ~koopman_graph.uq.LatentGaussianForecast
   ~koopman_graph.uq.LaplacePosterior
   ~koopman_graph.uq.LaplaceFactorSpec
   ~koopman_graph.uq.IntervalForecastModel

Check intervals and distributions
---------------------------------

Coverage alone rewards wide intervals. Report a score that also rewards narrow ones.

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.uq.empirical_coverage
   ~koopman_graph.uq.gaussian_crps
   ~koopman_graph.uq.gaussian_nll
   ~koopman_graph.uq.energy_score
   ~koopman_graph.uq.JointCoverageSpec
   ~koopman_graph.uq.require_shipped_coverage

.. constants:: koopman_graph.uq.coverage

   DEFAULT_COVERAGE_TARGET: Coverage that the conformal method provides: each node,
     feature, and step separately.
   DEFAULT_COVERAGE_ALPHA: Default miscoverage rate.
   DEFAULT_COVERAGE_BLOCK: Default handling of dependence in time.

Helpers
-------

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.uq.propagate_gaussian_covariance
   ~koopman_graph.uq.dense_nodewise_transition
   ~koopman_graph.uq.quantile_levels
   ~koopman_graph.uq.snapshot_with_features
   ~koopman_graph.uq.hetero_snapshot_with_features
