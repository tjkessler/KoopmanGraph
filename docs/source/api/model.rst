Model, saving, and export
=========================

.. py:module:: koopman_graph.model
   :synopsis: The model class and the pieces it is built from.

.. py:module:: koopman_graph.hierarchical
   :synopsis: Forecast on a pooled graph.

.. py:module:: koopman_graph.probabilistic
   :synopsis: Variational encoder.

.. py:module:: koopman_graph.serialization
   :synopsis: Save and load models.

.. py:module:: koopman_graph.export
   :synopsis: Export a fitted model.

.. py:module:: koopman_graph.cli
   :synopsis: Command line.

.. py:module:: koopman_graph.protocols
   :synopsis: Interfaces for your own models.

.. py:currentmodule:: None

:class:`~koopman_graph.GraphKoopmanModel` joins an encoder, a linear operator, and a
decoder. Call ``fit`` to train it, ``predict`` to forecast, ``evaluate`` to score it, and
``spectrum`` to read its modes. Start here once a least-squares fit
(:class:`~koopman_graph.baselines.GraphDMDBaseline`) is not accurate enough.

The model
---------

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.GraphKoopmanModel
   ~koopman_graph.model.UnidentifiedSpectrumWarning

Coarse and probabilistic variants
---------------------------------

Use the hierarchical model when the graph is too large to advance node by node: it pools
nodes, forecasts on the coarse graph, and interpolates back. The variational encoder gives
a distribution over latent states instead of a point.

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.hierarchical.HierarchicalGraphKoopmanModel
   ~koopman_graph.hierarchical.build_pool_layer
   ~koopman_graph.hierarchical.apply_pool_layer
   ~koopman_graph.hierarchical.PoolStep
   ~koopman_graph.hierarchical.ScatterUnpool
   ~koopman_graph.hierarchical.pool_control
   ~koopman_graph.hierarchical.pool_control_sequence
   ~koopman_graph.probabilistic.KoopmanVAEEncoder
   ~koopman_graph.probabilistic.VAELatent

Saving and loading
------------------

``model.save(path)`` and ``GraphKoopmanModel.load(path)`` cover most needs. These functions
are the pieces behind them.

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.serialization.save_checkpoint
   ~koopman_graph.serialization.load_checkpoint
   ~koopman_graph.serialization.build_checkpoint
   ~koopman_graph.serialization.build_model_config
   ~koopman_graph.serialization.reconstruct_model
   ~koopman_graph.serialization.snapshot_state_dict

Export for deployment
---------------------

Export freezes one graph into the module. The result maps node features to the next step's
node features.

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.export.export_inference_module
   ~koopman_graph.export.export_onnx
   ~koopman_graph.export.compress_operator_svd

Interfaces for your own models
------------------------------

Implement these methods and your class works with
:func:`~koopman_graph.metrics.evaluate_forecast`, the training loop, and the analysis tools.

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.protocols.ForecastModel
   ~koopman_graph.protocols.UncontrolledForecastModel
   ~koopman_graph.protocols.TrainableKoopmanModel
   ~koopman_graph.protocols.ModeShapeModel
   ~koopman_graph.protocols.SpectrumProvider
   ~koopman_graph.protocols.accepts_uncontrolled_data_predict

Command line
------------

The ``koopman-graph`` command is described in :doc:`../cli`. These functions load and check
its configuration files.

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.cli.main
   ~koopman_graph.cli.load_config
   ~koopman_graph.cli.load_train_config
   ~koopman_graph.cli.validate_train_config
   ~koopman_graph.cli.ConfigError

Package version
---------------

.. constants:: koopman_graph

   __version__: Installed version of the package.
