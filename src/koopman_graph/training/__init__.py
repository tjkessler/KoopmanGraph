"""Loss weights, training loops, and callbacks behind ``GraphKoopmanModel.fit``.

Most users need only :class:`~koopman_graph.training.LossWeights`, which chooses the
loss terms, and :class:`~koopman_graph.training.FitHistory`, which ``fit`` returns.
:func:`~koopman_graph.training.linear_ramp_loss_weights` changes the weights during
training, and :class:`~koopman_graph.training.FitCallback` is the interface for logging.

For your own training loop, :func:`~koopman_graph.training.compute_training_loss`
returns the loss of a trajectory, and :func:`~koopman_graph.training.train_one_epoch`
takes one optimizer step. They work with every model that satisfies
:class:`~koopman_graph.protocols.TrainableKoopmanModel`.
"""

from koopman_graph.training.batched_objectives import (
    compute_batched_training_loss,
    validate_graph_batching_request,
)
from koopman_graph.training.callbacks import (
    FitCallback,
    NoOpFitCallback,
    ResDMDFitCallback,
)
from koopman_graph.training.device import resolve_device, sequence_to_device
from koopman_graph.training.epochs import (
    eval_one_epoch,
    train_one_epoch,
    train_windowed_epoch,
)
from koopman_graph.training.history import (
    EarlyStoppingMonitor,
    ExtraLosses,
    FitHistory,
    LossWeights,
    LossWeightSchedule,
    LRSchedulerFactory,
    TrainingInput,
    ValidationInput,
    mean_training_loss_breakdown,
)
from koopman_graph.training.inputs import (
    resolve_training_sequences,
    resolve_validation_sequences,
)
from koopman_graph.training.loop import (
    resolve_early_stopping_monitor,
    resolve_lr_scheduler,
    run_fit_loop,
    should_stop_early,
)
from koopman_graph.training.objectives import (
    compute_backward_consistency_sequence_loss,
    compute_eigenvalue_regularization_loss,
    compute_forward_consistency_sequence_loss,
    compute_rollout_loss,
    compute_sequence_loss,
    compute_training_loss,
    one_step_loss,
)
from koopman_graph.training.preflight import (
    AsymmetricTopologyWarning,
    FeatureScaleWarning,
    warn_about_feature_scale,
    warn_about_learned_edges,
    warn_about_one_way_edges,
)
from koopman_graph.training.schedules import (
    DEFAULT_ROLLOUT_HORIZON,
    constant_loss_weights,
    default_loss_weights,
    linear_ramp_loss_weights,
    resolve_loss_weights_for_epoch,
)

__all__ = [
    "EarlyStoppingMonitor",
    "ExtraLosses",
    "FitCallback",
    "FitHistory",
    "LRSchedulerFactory",
    "LossWeightSchedule",
    "LossWeights",
    "NoOpFitCallback",
    "ResDMDFitCallback",
    "TrainingInput",
    "ValidationInput",
    "compute_backward_consistency_sequence_loss",
    "compute_batched_training_loss",
    "compute_eigenvalue_regularization_loss",
    "compute_forward_consistency_sequence_loss",
    "compute_rollout_loss",
    "compute_sequence_loss",
    "compute_training_loss",
    "DEFAULT_ROLLOUT_HORIZON",
    "AsymmetricTopologyWarning",
    "FeatureScaleWarning",
    "constant_loss_weights",
    "default_loss_weights",
    "eval_one_epoch",
    "linear_ramp_loss_weights",
    "mean_training_loss_breakdown",
    "one_step_loss",
    "resolve_device",
    "resolve_early_stopping_monitor",
    "resolve_loss_weights_for_epoch",
    "resolve_lr_scheduler",
    "resolve_training_sequences",
    "resolve_validation_sequences",
    "run_fit_loop",
    "sequence_to_device",
    "should_stop_early",
    "train_one_epoch",
    "train_windowed_epoch",
    "validate_graph_batching_request",
]
