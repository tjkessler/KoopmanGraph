API reference
=============

Import names from the path shown on each page, for example
``from koopman_graph.analysis import spectral_residuals``. The names used most are also
available from ``koopman_graph`` itself.

Start with these ten
--------------------

.. autosummary::
   :nosignatures:

   koopman_graph.GraphSnapshotSequence
   koopman_graph.data.scaled_temporal_split
   koopman_graph.baselines.GraphDMDBaseline
   koopman_graph.GraphKoopmanModel
   koopman_graph.GNNEncoder
   koopman_graph.GNNDecoder
   koopman_graph.metrics.evaluate_forecast
   koopman_graph.metrics.reference_forecasts
   koopman_graph.KoopmanSpectrum
   koopman_graph.analysis.spectral_residuals

They cover one complete study: load data, split and scale it, fit a least-squares model, train
a network if that helps, score both against reference forecasts, and check which modes the data
support. :doc:`quickstart` walks through it.

Everything else
---------------

Prepare data
   :doc:`api/data`, :doc:`api/datasets`, :doc:`api/reaction`

Fit without a network
   :doc:`api/baselines`, :doc:`api/density`, :doc:`api/identification`

Train a model
   :doc:`api/model`, :doc:`api/encoders`, :doc:`api/operators`, :doc:`api/training`,
   :doc:`api/distributed`

Judge a forecast
   :doc:`api/evaluation`, :doc:`api/forecasters`, :doc:`api/uncertainty`

Understand the dynamics
   :doc:`api/spectral`, :doc:`api/stability`

Use a fitted model
   :doc:`api/control`, :doc:`api/adaptation`

Record a benchmark, or build your own parts
   :doc:`api/benchmark`, :doc:`api/utilities`

.. py:module:: koopman_graph
   :synopsis: Forecasting models, encoders, and operators for dynamics on networks.

.. toctree::
   :hidden:

   api/model
   api/training
   api/encoders
   api/operators
   api/baselines
   api/density
   api/forecasters
   api/identification
   api/data
   api/datasets
   api/reaction
   api/evaluation
   api/spectral
   api/stability
   api/uncertainty
   api/control
   api/adaptation
   api/distributed
   api/benchmark
   api/utilities
