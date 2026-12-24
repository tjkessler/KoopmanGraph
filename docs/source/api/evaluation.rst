Evaluation
==========

.. py:module:: koopman_graph.metrics
   :synopsis: Forecast error.

.. py:module:: koopman_graph.statistics
   :synopsis: Statistics of long runs.

.. py:module:: koopman_graph.robustness
   :synopsis: Corrupted readings.

.. py:currentmodule:: None

Score every model with :func:`~koopman_graph.metrics.evaluate_forecast` and put
:func:`~koopman_graph.metrics.reference_forecasts` next to it. For chaotic systems, where no
model tracks the true path for long, compare statistics of long runs instead.

Forecast error
--------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.metrics.evaluate_forecast
   ~koopman_graph.metrics.reference_forecasts
   ~koopman_graph.analysis.plot_forecast
   ~koopman_graph.metrics.EvaluationResult
   ~koopman_graph.metrics.HorizonMetrics
   ~koopman_graph.metrics.mae
   ~koopman_graph.metrics.rmse
   ~koopman_graph.metrics.mape
   ~koopman_graph.metrics.masked_mae
   ~koopman_graph.metrics.masked_rmse
   ~koopman_graph.metrics.masked_mape

Transfer to an unseen graph
---------------------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.analysis.evaluate_topology_transfer
   ~koopman_graph.analysis.TopologyTransferReport

.. constants:: koopman_graph.analysis

   TRANSFER_ADVANTAGE_EPSILON: Margin by which the graph operator must beat the per-node
     operator to count as transfer.

Long-run statistics
-------------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.statistics.compute_long_horizon_report
   ~koopman_graph.statistics.LongHorizonReport
   ~koopman_graph.statistics.largest_lyapunov_exponent
   ~koopman_graph.statistics.invariant_measure_distance
   ~koopman_graph.statistics.power_spectral_density
   ~koopman_graph.statistics.spectral_distance

Sensitivity to bad readings
---------------------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.robustness.corrupt_node_features
