"""Loss functions for training Koopman models.

``fit`` uses them through :class:`~koopman_graph.training.LossWeights`. Import them from
here to build a training loop of your own.
"""

from koopman_graph.losses.consistency import (
    BackwardConsistencyLoss,
    ForwardConsistencyLoss,
    LieConsistencyLoss,
)
from koopman_graph.losses.persistence import PersistenceRegularizer
from koopman_graph.losses.physics import PDEResidualLoss
from koopman_graph.losses.reconstruction import (
    WorstCaseReconstructionLoss,
    masked_mse_loss,
)
from koopman_graph.losses.regularization import (
    MAX_ASSEMBLED_EIGREG_SIZE,
    EigenvaluePenaltySkippedWarning,
    EigenvalueRegularizationLoss,
    KoopmanSparsityLoss,
)
from koopman_graph.losses.rollout import (
    rollout_multi_start_loss,
    rollout_sequence_loss,
)

__all__ = [
    "BackwardConsistencyLoss",
    "EigenvaluePenaltySkippedWarning",
    "EigenvalueRegularizationLoss",
    "ForwardConsistencyLoss",
    "KoopmanSparsityLoss",
    "LieConsistencyLoss",
    "MAX_ASSEMBLED_EIGREG_SIZE",
    "PDEResidualLoss",
    "PersistenceRegularizer",
    "WorstCaseReconstructionLoss",
    "masked_mse_loss",
    "rollout_multi_start_loss",
    "rollout_sequence_loss",
]
