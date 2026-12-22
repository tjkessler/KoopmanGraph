"""Loss weights and the record of a training run."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Literal

import torch
from torch import Tensor
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torch_geometric.data import Data, HeteroData

from koopman_graph.data import (
    GraphSnapshotSequence,
    HeteroGraphSnapshotSequence,
    MultiTrajectory,
)

KnownDynamicsFn = Callable[[Data], Tensor]
PDEResidualFn = Callable[[Tensor, Data], Tensor]


@dataclass(frozen=True)
class ExtraLosses:
    """Known equations for the ``lie`` and ``pde`` loss terms.

    Pass them to ``fit``. They are not saved with the model.

    Attributes
    ----------
    lie_dynamics_fn : callable or None
        Known right-hand side: maps a snapshot to ``dx/dt``. Used by
        :class:`~koopman_graph.losses.LieConsistencyLoss`.
    pde_residual_fn : callable or None
        Maps decoded features and a snapshot to the residual of an equation, which is
        zero for an exact solution. Used by
        :class:`~koopman_graph.losses.PDEResidualLoss`.
    """

    lie_dynamics_fn: KnownDynamicsFn | None = None
    pde_residual_fn: PDEResidualFn | None = None


@dataclass(frozen=True)
class LossWeights:
    """Weights of the terms in the training loss.

    Terms that you do not set have weight zero, except ``reconstruction``.
    ``LossWeights()`` therefore trains on one-step prediction only, which does not
    determine the eigenvalues of ``K``: any invertible change of the latent coordinates
    gives the same predictions with another ``K``. If you want to interpret the
    spectrum, add ``forward`` or ``rollout``, or start from
    :func:`~koopman_graph.training.default_loss_weights`.

    Attributes
    ----------
    reconstruction : float
        One-step prediction: ``dec(K enc(x_t))`` against ``x_{t+1}``. Default is
        ``1.0``.
    forward : float
        Forward consistency in latent space: ``K z_t`` against ``z_{t+1}``.
    backward : float
        Backward consistency: ``z_t`` against ``K^{-1} z_{t+1}``.
    rollout : float
        Decoded multi-step forecasts against the data.
    eigenvalue : float
        Penalty on eigenvalues of ``K`` outside the unit circle, or with positive real
        part in continuous time. Always zero for ``"auxiliary_spectral"``. It trains the
        matrices of the operator, but not the graph of ``learn_topology``.
    lie : float
        Agreement of the generator with a known ``dx/dt``; needs ``extra_losses``.
    pde : float
        Residual of a known equation on the forecast; needs ``extra_losses``.
    sparsity : float
        Penalty on the size of the entries of ``K``, which favors a sparse matrix.
    worst_case : float
        Largest one-step prediction error over the nodes.
    vamp2 : float
        Negative VAMP-2 score of the latent coordinates, which favors slow ones. All
        nodes are flattened into one vector, so the graph is not used.
    autoencoding : float
        Autoencoding: ``dec(enc(x_t))`` against ``x_t``.
    normalize_forward : bool
        Multiply the forward term by the variance of the features over that of the
        latent coordinates, so that shrinking them does not reduce it. Default is
        ``False``.

    Examples
    --------
    Weight a rollout more heavily than one-step prediction:

    >>> from koopman_graph.training import LossWeights
    >>> weights = LossWeights(
    ...     reconstruction=1.0, autoencoding=1.0, forward=0.1, rollout=2.0
    ... )
    >>> weights.rollout
    2.0
    """

    reconstruction: float = 1.0
    forward: float = 0.0
    backward: float = 0.0
    rollout: float = 0.0
    eigenvalue: float = 0.0
    lie: float = 0.0
    pde: float = 0.0
    sparsity: float = 0.0
    worst_case: float = 0.0
    vamp2: float = 0.0
    autoencoding: float = 0.0
    normalize_forward: bool = False

    @property
    def constrains_latent_dynamics(self) -> bool:
        """Whether an active term ties ``K`` to the data.

        Returns
        -------
        bool
            ``True`` if the forward, backward, rollout, or Lie weight is not zero. If
            ``False``, the eigenvalues of ``K`` are not determined.
        """
        return any(
            weight != 0.0
            for weight in (self.forward, self.backward, self.rollout, self.lie)
        )


LossWeightSchedule = Callable[[int], LossWeights]
EarlyStoppingMonitor = Literal["auto", "train", "val"]
LRSchedulerFactory = Callable[[Optimizer], LRScheduler]
TrainingInput = (
    GraphSnapshotSequence
    | HeteroGraphSnapshotSequence
    | MultiTrajectory
    | Sequence[Data]
    | Sequence[HeteroData]
)
ValidationInput = TrainingInput | None


@dataclass(frozen=True)
class TrainingLossBreakdown:
    """Value of every loss term, and their weighted sum.

    All terms are unweighted except ``total``.

    Attributes
    ----------
    reconstruction : Tensor
        One-step prediction.
    forward : Tensor
        Forward consistency.
    backward : Tensor
        Backward consistency.
    rollout : Tensor
        Multi-step forecasts.
    eigenvalue : Tensor
        Eigenvalue penalty.
    lie : Tensor
        Agreement with known dynamics.
    pde : Tensor
        Residual of a known equation.
    sparsity : Tensor
        Sparsity penalty.
    worst_case : Tensor
        Largest prediction error over the nodes.
    vamp2 : Tensor
        Negative VAMP-2 score.
    topology : Tensor
        Cross-entropy of predicted edges.
    presence : Tensor
        Cross-entropy of predicted node presence. Zero without presence masks.
    autoencoding : Tensor
        Autoencoding.
    total : Tensor
        Weighted sum of all terms.
    """

    reconstruction: Tensor
    forward: Tensor
    backward: Tensor
    rollout: Tensor
    eigenvalue: Tensor
    total: Tensor
    lie: Tensor = field(default_factory=lambda: torch.tensor(0.0))
    pde: Tensor = field(default_factory=lambda: torch.tensor(0.0))
    sparsity: Tensor = field(default_factory=lambda: torch.tensor(0.0))
    worst_case: Tensor = field(default_factory=lambda: torch.tensor(0.0))
    vamp2: Tensor = field(default_factory=lambda: torch.tensor(0.0))
    topology: Tensor = field(default_factory=lambda: torch.tensor(0.0))
    presence: Tensor = field(default_factory=lambda: torch.tensor(0.0))
    autoencoding: Tensor = field(default_factory=lambda: torch.tensor(0.0))

    @classmethod
    def zeros(cls, device: torch.device) -> TrainingLossBreakdown:
        """Return a breakdown in which every term is zero.

        Parameters
        ----------
        device : torch.device
            Device of the tensors.

        Returns
        -------
        TrainingLossBreakdown
            The breakdown.
        """
        zero = torch.zeros((), device=device)
        return cls(
            reconstruction=zero,
            forward=zero,
            backward=zero,
            rollout=zero,
            eigenvalue=zero,
            total=zero,
            lie=zero,
            pde=zero,
            sparsity=zero,
            worst_case=zero,
            vamp2=zero,
            topology=zero,
            presence=zero,
            autoencoding=zero,
        )

    def to_floats(self) -> dict[str, float]:
        """Return all terms as Python floats.

        Returns
        -------
        dict of str to float
            One entry per term, plus ``total``.
        """
        return {
            "reconstruction": float(self.reconstruction.detach().cpu()),
            "forward": float(self.forward.detach().cpu()),
            "backward": float(self.backward.detach().cpu()),
            "rollout": float(self.rollout.detach().cpu()),
            "eigenvalue": float(self.eigenvalue.detach().cpu()),
            "lie": float(self.lie.detach().cpu()),
            "pde": float(self.pde.detach().cpu()),
            "sparsity": float(self.sparsity.detach().cpu()),
            "worst_case": float(self.worst_case.detach().cpu()),
            "vamp2": float(self.vamp2.detach().cpu()),
            "topology": float(self.topology.detach().cpu()),
            "presence": float(self.presence.detach().cpu()),
            "autoencoding": float(self.autoencoding.detach().cpu()),
            "total": float(self.total.detach().cpu()),
        }


def mean_training_loss_breakdown(
    breakdowns: Sequence[TrainingLossBreakdown],
) -> TrainingLossBreakdown:
    """Average the loss terms of several trajectories.

    Parameters
    ----------
    breakdowns : sequence of TrainingLossBreakdown
        One breakdown per trajectory.

    Returns
    -------
    TrainingLossBreakdown
        Mean of every term.

    Raises
    ------
    ValueError
        If ``breakdowns`` is empty.
    """
    if not breakdowns:
        msg = "breakdowns must contain at least one entry"
        raise ValueError(msg)
    count = len(breakdowns)
    return TrainingLossBreakdown(
        reconstruction=sum(b.reconstruction for b in breakdowns) / count,
        forward=sum(b.forward for b in breakdowns) / count,
        backward=sum(b.backward for b in breakdowns) / count,
        rollout=sum(b.rollout for b in breakdowns) / count,
        eigenvalue=sum(b.eigenvalue for b in breakdowns) / count,
        lie=sum(b.lie for b in breakdowns) / count,
        pde=sum(b.pde for b in breakdowns) / count,
        sparsity=sum(b.sparsity for b in breakdowns) / count,
        worst_case=sum(b.worst_case for b in breakdowns) / count,
        vamp2=sum(b.vamp2 for b in breakdowns) / count,
        topology=sum(b.topology for b in breakdowns) / count,
        presence=sum(b.presence for b in breakdowns) / count,
        autoencoding=sum(b.autoencoding for b in breakdowns) / count,
        total=sum(b.total for b in breakdowns) / count,
    )


@dataclass(frozen=True)
class FitHistory:
    """Loss per epoch, as returned by ``fit``.

    All per-term losses are unweighted. ``loss`` is their weighted sum.

    Attributes
    ----------
    loss : tuple of float
        Training loss.
    epochs : int
        Number of completed epochs. Smaller than requested if training stopped early.
    reconstruction_loss : tuple of float
        One-step prediction.
    forward_loss : tuple of float
        Forward consistency.
    backward_loss : tuple of float
        Backward consistency.
    rollout_loss : tuple of float
        Multi-step forecasts.
    eigenvalue_loss : tuple of float
        Eigenvalue penalty.
    lie_loss : tuple of float
        Agreement with known dynamics.
    pde_loss : tuple of float
        Residual of a known equation.
    sparsity_loss : tuple of float
        Sparsity penalty.
    worst_case_loss : tuple of float
        Largest prediction error over the nodes.
    vamp2_loss : tuple of float
        Negative VAMP-2 score.
    topology_loss : tuple of float
        Cross-entropy of predicted edges.
    presence_loss : tuple of float
        Cross-entropy of predicted node presence.
    autoencoding_loss : tuple of float
        Autoencoding.
    val_loss : tuple of float or None
        Validation loss, or ``None`` without validation data. The other ``val_`` fields
        follow the same rule.
    val_reconstruction_loss : tuple of float or None
        One-step prediction on validation data.
    val_forward_loss : tuple of float or None
        Forward consistency on validation data.
    val_backward_loss : tuple of float or None
        Backward consistency on validation data.
    val_rollout_loss : tuple of float or None
        Multi-step forecasts on validation data.
    val_eigenvalue_loss : tuple of float or None
        Eigenvalue penalty.
    val_lie_loss : tuple of float or None
        Agreement with known dynamics on validation data.
    val_pde_loss : tuple of float or None
        Residual of a known equation on validation data.
    val_sparsity_loss : tuple of float or None
        Sparsity penalty.
    val_worst_case_loss : tuple of float or None
        Largest prediction error over the nodes, on validation data.
    val_vamp2_loss : tuple of float or None
        Negative VAMP-2 score on validation data.
    val_topology_loss : tuple of float or None
        Cross-entropy of predicted edges on validation data.
    val_presence_loss : tuple of float or None
        Cross-entropy of predicted node presence on validation data.
    val_autoencoding_loss : tuple of float or None
        Autoencoding on validation data.
    stopped_early : bool
        Whether early stopping ended the training.
    best_epoch : int or None
        Epoch with the lowest watched loss, counted from zero. Recorded with
        ``restore_best_weights`` or ``checkpoint_path``, and otherwise ``None``.
    best_loss : float or None
        The loss of that epoch. A training loss is measured before the update of the
        epoch, and the weights that are restored or saved are the ones it was measured
        with. With windows it is an average over the epoch, and the weights are those at
        its end.
    """

    loss: tuple[float, ...]
    epochs: int
    reconstruction_loss: tuple[float, ...] = ()
    forward_loss: tuple[float, ...] = ()
    backward_loss: tuple[float, ...] = ()
    rollout_loss: tuple[float, ...] = ()
    eigenvalue_loss: tuple[float, ...] = ()
    lie_loss: tuple[float, ...] = ()
    pde_loss: tuple[float, ...] = ()
    sparsity_loss: tuple[float, ...] = ()
    worst_case_loss: tuple[float, ...] = ()
    vamp2_loss: tuple[float, ...] = ()
    topology_loss: tuple[float, ...] = ()
    presence_loss: tuple[float, ...] = ()
    val_loss: tuple[float, ...] | None = None
    val_reconstruction_loss: tuple[float, ...] | None = None
    val_forward_loss: tuple[float, ...] | None = None
    val_backward_loss: tuple[float, ...] | None = None
    val_rollout_loss: tuple[float, ...] | None = None
    val_eigenvalue_loss: tuple[float, ...] | None = None
    val_lie_loss: tuple[float, ...] | None = None
    val_pde_loss: tuple[float, ...] | None = None
    val_sparsity_loss: tuple[float, ...] | None = None
    val_worst_case_loss: tuple[float, ...] | None = None
    val_vamp2_loss: tuple[float, ...] | None = None
    val_topology_loss: tuple[float, ...] | None = None
    val_presence_loss: tuple[float, ...] | None = None
    stopped_early: bool = False
    best_epoch: int | None = None
    best_loss: float | None = None
    autoencoding_loss: tuple[float, ...] = ()
    val_autoencoding_loss: tuple[float, ...] | None = None
