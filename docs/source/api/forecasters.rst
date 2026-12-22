Forecasting networks and reference forecasts
============================================

.. py:module:: koopman_graph.baselines.gnn
   :synopsis: Neural forecasting baselines.

.. py:currentmodule:: None

Models to compare a Koopman model with. Always report the reference forecasts: a method that
does not beat the linear graph filter has not learned the dynamics. The networks are compact
versions of the published architectures; ``baseline.protocol().deviations`` lists how each
differs from its paper.

Reference forecasts
-------------------

:func:`~koopman_graph.metrics.reference_forecasts` computes all of them for a train and test
split.

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.baselines.gnn.references.LinearGraphFilter
   ~koopman_graph.baselines.gnn.references.ReferenceInputs
   ~koopman_graph.baselines.gnn.references.damped_persistence
   ~koopman_graph.baselines.gnn.references.historical_average
   ~koopman_graph.baselines.gnn.references.random_walk_transitions

.. constants:: koopman_graph.baselines.gnn.references

   REFERENCE_NAMES: Names of the reference forecasts, in reporting order.

Neural forecasters
------------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.baselines.STGCNBaseline
   ~koopman_graph.baselines.DCRNNBaseline
   ~koopman_graph.baselines.GraphWaveNetBaseline
   ~koopman_graph.baselines.AGCRNBaseline
   ~koopman_graph.baselines.MTGNNBaseline
   ~koopman_graph.baselines.STGODEBaseline
   ~koopman_graph.baselines.GraphCastBaseline
   ~koopman_graph.baselines.gnn.STAEformerBaseline
   ~koopman_graph.baselines.gnn.SpatiotemporalSSMBaseline

.. constants:: koopman_graph.baselines.gnn

   TEACHING_BASELINES: All neural forecasters on this page.

Protocols
---------

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.baselines.gnn.ForecasterProtocol
   ~koopman_graph.baselines.gnn.EmptyProtocolDeviationsError
   ~koopman_graph.baselines.gnn.LeaderboardProtocol
   ~koopman_graph.baselines.gnn.metr_la_leaderboard_protocol
   ~koopman_graph.baselines.gnn.pems_leaderboard_protocol
   ~koopman_graph.baselines.gnn.multi_seed_summary

.. constants:: koopman_graph.baselines.gnn.protocol

   ForecastMetric: Metrics a protocol can name.
