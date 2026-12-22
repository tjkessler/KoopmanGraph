Training
========

.. py:module:: koopman_graph.training
   :synopsis: Training loop, objectives, and callbacks.

.. py:module:: koopman_graph.losses
   :synopsis: Loss terms.

.. py:module:: koopman_graph.tracking
   :synopsis: Log training to files.

.. py:module:: koopman_graph.tuning
   :synopsis: Hyperparameter search.

.. py:currentmodule:: None

``GraphKoopmanModel.fit`` covers normal use. Pass :class:`~koopman_graph.training.LossWeights`
to change the objective, a schedule to change it over time, and callbacks to log or
checkpoint. The rest of this page is for people who write their own training loop.

Objective and schedules
-----------------------

Without weights, ``fit`` uses :func:`~koopman_graph.training.default_loss_weights`. A plain
``LossWeights()`` is the one-step loss alone, which does not determine the eigenvalues of
the operator.

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.training.LossWeights
   ~koopman_graph.training.default_loss_weights
   ~koopman_graph.training.constant_loss_weights
   ~koopman_graph.training.linear_ramp_loss_weights
   ~koopman_graph.training.resolve_loss_weights_for_epoch
   ~koopman_graph.training.ExtraLosses

.. constants:: koopman_graph.training

   DEFAULT_ROLLOUT_HORIZON: Rollout length, in steps, that ``fit`` uses when you give no
     loss weights and no horizon.
   LossWeightSchedule: A function from the epoch number to the loss weights of that
     epoch.

Results, callbacks, and logging
-------------------------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.training.FitHistory
   ~koopman_graph.training.mean_training_loss_breakdown
   ~koopman_graph.FitCallback
   ~koopman_graph.NoOpFitCallback
   ~koopman_graph.training.ResDMDFitCallback
   ~koopman_graph.tracking.CsvFitLogger
   ~koopman_graph.tracking.TensorBoardFitLogger

.. constants:: koopman_graph.tracking

   CSV_FIT_FIELDNAMES: Column names of the file that ``CsvFitLogger`` writes.

Warnings about the training data
--------------------------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.training.FeatureScaleWarning
   ~koopman_graph.training.AsymmetricTopologyWarning
   ~koopman_graph.losses.EigenvaluePenaltySkippedWarning
   ~koopman_graph.training.preflight.warn_about_feature_scale
   ~koopman_graph.training.preflight.warn_about_one_way_edges
   ~koopman_graph.training.preflight.warn_about_learned_edges

Loss terms
----------

Each class is one term of the training objective and can also be called on its own.

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.losses.masked_mse_loss
   ~koopman_graph.losses.ForwardConsistencyLoss
   ~koopman_graph.losses.BackwardConsistencyLoss
   ~koopman_graph.losses.LieConsistencyLoss
   ~koopman_graph.losses.PDEResidualLoss
   ~koopman_graph.losses.EigenvalueRegularizationLoss
   ~koopman_graph.losses.KoopmanSparsityLoss
   ~koopman_graph.losses.WorstCaseReconstructionLoss
   ~koopman_graph.losses.PersistenceRegularizer
   ~koopman_graph.losses.rollout_sequence_loss
   ~koopman_graph.losses.rollout_multi_start_loss

.. constants:: koopman_graph.losses

   MAX_ASSEMBLED_EIGREG_SIZE: Largest ``nodes * latent_dim`` for which the eigenvalue
     penalty of a network operator without a block form is evaluated. Above it the
     penalty is skipped with a warning.

The training loop
-----------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.training.run_fit_loop
   ~koopman_graph.training.train_one_epoch
   ~koopman_graph.training.train_windowed_epoch
   ~koopman_graph.training.eval_one_epoch
   ~koopman_graph.training.resolve_early_stopping_monitor
   ~koopman_graph.training.should_stop_early
   ~koopman_graph.training.resolve_lr_scheduler
   ~koopman_graph.training.resolve_training_sequences
   ~koopman_graph.training.resolve_validation_sequences
   ~koopman_graph.training.resolve_device
   ~koopman_graph.training.sequence_to_device
   ~koopman_graph.training.loop.prepare_training_amp
   ~koopman_graph.training.loop.bind_pending_orbit_ties

.. constants:: koopman_graph.training

   TrainingInput: What ``fit`` accepts as training data: one sequence, several, or a
     ``MultiTrajectory``.
   ValidationInput: What ``fit`` accepts as validation data.
   EarlyStoppingMonitor: Which loss early stopping watches. ``"auto"`` uses the
     validation loss when there is one.
   LRSchedulerFactory: A function that builds a learning-rate scheduler from the
     optimizer.

Loss computation on whole sequences
-----------------------------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.training.compute_training_loss
   ~koopman_graph.training.one_step_loss
   ~koopman_graph.training.compute_sequence_loss
   ~koopman_graph.training.objectives.compute_autoencoding_sequence_loss
   ~koopman_graph.training.compute_forward_consistency_sequence_loss
   ~koopman_graph.training.compute_backward_consistency_sequence_loss
   ~koopman_graph.training.compute_rollout_loss
   ~koopman_graph.training.compute_eigenvalue_regularization_loss
   ~koopman_graph.training.objectives.compute_graph_dynamics_losses
   ~koopman_graph.training.compute_batched_training_loss
   ~koopman_graph.training.validate_graph_batching_request
   ~koopman_graph.training.time_batching.StaticTopologyBatch
   ~koopman_graph.training.time_batching.compute_window_batch_loss

Hyperparameter search
---------------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.tuning.run_ray_tune
   ~koopman_graph.tuning.fit_history_metrics
   ~koopman_graph.tuning.example_lr_loguniform_space
   ~koopman_graph.tuning.example_lr_latent_dim_space
