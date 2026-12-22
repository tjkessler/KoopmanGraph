"""Default loss weights, and weights that change during training."""

from __future__ import annotations

from collections.abc import Sequence

from koopman_graph.data import RolloutStartIndices, SnapshotSequence
from koopman_graph.training.history import LossWeights, LossWeightSchedule

DEFAULT_ROLLOUT_HORIZON = 8
"""Rollout horizon ``fit`` uses when no loss weights or horizon are given."""


def default_loss_weights() -> LossWeights:
    """Return the loss weights that ``fit`` uses by default.

    One-step prediction, autoencoding, forward consistency, and a short rollout have
    weight one. Together they ask that the decoder undoes the encoder, that ``K`` maps
    each latent state to the next one, and that multi-step forecasts are accurate. This
    ties the eigenvalues of ``K`` to the data. Forward consistency is taken relative to
    the variance of the latent coordinates (``normalize_forward=True``), so shrinking
    them does not reduce it.

    Returns
    -------
    :class:`~koopman_graph.training.LossWeights`
        The weights.
    """
    return LossWeights(
        reconstruction=1.0,
        forward=1.0,
        rollout=1.0,
        autoencoding=1.0,
        normalize_forward=True,
    )


def resolve_default_rollout_plan(
    train_sequences: Sequence[SnapshotSequence],
    val_sequences: Sequence[SnapshotSequence] | None,
    *,
    loss_weights: LossWeights | None,
    loss_weight_schedule: LossWeightSchedule | None,
    rollout_horizon: int | None,
    rollout_start_indices: RolloutStartIndices,
    rollout_starts_per_epoch: int | None,
    windowed: bool,
) -> tuple[int | None, RolloutStartIndices]:
    """Choose the length and the starting points of the rollout loss.

    With the default loss on whole trajectories, forecasts have at most
    :data:`DEFAULT_ROLLOUT_HORIZON` steps and follow one another, so together they cover
    each trajectory up to a short rest. If the caller chose weights or a horizon, or
    trains on windows, the settings are returned unchanged.

    Parameters
    ----------
    train_sequences : sequence of SnapshotSequence
        Training trajectories.
    val_sequences : sequence of SnapshotSequence or None
        Validation trajectories.
    loss_weights, loss_weight_schedule
        Loss settings of the caller. Both ``None`` means the default loss.
    rollout_horizon, rollout_start_indices, rollout_starts_per_epoch
        Rollout settings of the caller.
    windowed : bool
        Whether training uses windows.

    Returns
    -------
    tuple
        ``(rollout_horizon, rollout_start_indices)`` to use.
    """
    uses_default_objective = loss_weights is None and loss_weight_schedule is None
    if (
        not uses_default_objective
        or rollout_horizon is not None
        or windowed
        or not train_sequences
    ):
        return rollout_horizon, rollout_start_indices
    if rollout_start_indices is None and rollout_starts_per_epoch is None:
        # Resolved per trajectory, so that a short one does not shorten the others.
        return DEFAULT_ROLLOUT_HORIZON, "tiled"
    lengths = [sequence.num_timesteps for sequence in train_sequences]
    lengths.extend(sequence.num_timesteps for sequence in val_sequences or ())
    shortest = min(lengths)
    if shortest < 2:
        return rollout_horizon, rollout_start_indices
    return min(DEFAULT_ROLLOUT_HORIZON, shortest - 1), rollout_start_indices


def constant_loss_weights(
    *,
    reconstruction: float = 1.0,
    forward: float = 0.0,
    backward: float = 0.0,
    rollout: float = 0.0,
    eigenvalue: float = 0.0,
    lie: float = 0.0,
    pde: float = 0.0,
    sparsity: float = 0.0,
    worst_case: float = 0.0,
    vamp2: float = 0.0,
    autoencoding: float = 0.0,
    normalize_forward: bool = False,
) -> LossWeights:
    """Return loss weights that are the same in every epoch.

    Equivalent to :class:`~koopman_graph.training.LossWeights`, where the terms are
    described.

    Parameters
    ----------
    reconstruction : float, optional
        One-step prediction. Default is ``1.0``.
    forward : float, optional
        Forward consistency. Default is ``0.0``.
    backward : float, optional
        Backward consistency. Default is ``0.0``.
    rollout : float, optional
        Multi-step forecasts. Default is ``0.0``.
    eigenvalue : float, optional
        Eigenvalue penalty. Default is ``0.0``.
    lie : float, optional
        Agreement with known dynamics. Default is ``0.0``.
    pde : float, optional
        Residual of a known equation. Default is ``0.0``.
    sparsity : float, optional
        Sparsity penalty. Default is ``0.0``.
    worst_case : float, optional
        Largest prediction error over the nodes. Default is ``0.0``.
    vamp2 : float, optional
        Negative VAMP-2 score. Default is ``0.0``.
    autoencoding : float, optional
        Autoencoding. Default is ``0.0``.
    normalize_forward : bool, optional
        Multiply the forward term by the variance of the features over that of the
        latent coordinates. Default is ``False``.

    Returns
    -------
    LossWeights
        The weights.
    """
    return LossWeights(
        reconstruction=reconstruction,
        forward=forward,
        backward=backward,
        rollout=rollout,
        eigenvalue=eigenvalue,
        lie=lie,
        pde=pde,
        sparsity=sparsity,
        worst_case=worst_case,
        vamp2=vamp2,
        autoencoding=autoencoding,
        normalize_forward=normalize_forward,
    )


def linear_ramp_loss_weights(
    start: LossWeights,
    end: LossWeights,
    ramp_epochs: int,
) -> LossWeightSchedule:
    """Change the loss weights linearly over the first epochs.

    Use it for ``loss_weight_schedule`` in ``fit``, for example to add the rollout term
    once one-step predictions are good.

    Parameters
    ----------
    start : LossWeights
        Weights in the first epoch.
    end : LossWeights
        Weights from epoch ``ramp_epochs - 1`` on.
    ramp_epochs : int
        Number of epochs of the change, at least 1.

    Returns
    -------
    callable
        Function from the epoch to :class:`~koopman_graph.training.LossWeights`.

    Raises
    ------
    ValueError
        If ``ramp_epochs < 1``.
    """
    if ramp_epochs < 1:
        msg = f"ramp_epochs must be >= 1, got {ramp_epochs}"
        raise ValueError(msg)

    def schedule(epoch: int) -> LossWeights:
        """Return the loss weights of one epoch.

        Parameters
        ----------
        epoch : int
            Epoch, counted from zero.

        Returns
        -------
        LossWeights
            The weights.
        """
        if ramp_epochs == 1 or epoch >= ramp_epochs - 1:
            return end
        t = epoch / (ramp_epochs - 1)
        return LossWeights(
            reconstruction=start.reconstruction
            + t * (end.reconstruction - start.reconstruction),
            forward=start.forward + t * (end.forward - start.forward),
            backward=start.backward + t * (end.backward - start.backward),
            rollout=start.rollout + t * (end.rollout - start.rollout),
            eigenvalue=start.eigenvalue + t * (end.eigenvalue - start.eigenvalue),
            lie=start.lie + t * (end.lie - start.lie),
            pde=start.pde + t * (end.pde - start.pde),
            sparsity=start.sparsity + t * (end.sparsity - start.sparsity),
            worst_case=start.worst_case + t * (end.worst_case - start.worst_case),
            vamp2=start.vamp2 + t * (end.vamp2 - start.vamp2),
            autoencoding=start.autoencoding
            + t * (end.autoencoding - start.autoencoding),
            normalize_forward=end.normalize_forward,
        )

    return schedule


def resolve_loss_weights_for_epoch(
    epoch: int,
    *,
    loss_weights: LossWeights | None,
    loss_weight_schedule: LossWeightSchedule | None,
) -> LossWeights:
    """Return the loss weights of one epoch.

    Parameters
    ----------
    epoch : int
        Epoch, counted from zero.
    loss_weights : LossWeights or None
        Fixed weights. If the schedule is ``None`` too, the result is
        :func:`~koopman_graph.training.default_loss_weights`.
    loss_weight_schedule : callable or None
        Function from the epoch to weights. Replaces ``loss_weights``.

    Returns
    -------
    LossWeights
        The weights.
    """
    if loss_weight_schedule is not None:
        return loss_weight_schedule(epoch)
    if loss_weights is not None:
        return loss_weights
    return default_loss_weights()
