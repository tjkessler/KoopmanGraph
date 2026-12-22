"""Training and forecasting shared by the neural baselines."""

from __future__ import annotations

import copy
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor, nn
from torch_geometric.data import Data

from koopman_graph.baselines.base import (
    check_initial_graph,
    check_training_data,
    copy_topology,
    require_static_topology,
)
from koopman_graph.baselines.gnn.protocol import ForecasterProtocol, ForecastMetric
from koopman_graph.data import GraphSnapshotSequence, resolve_sequence
from koopman_graph.data.scaling import stack_loss_masks
from koopman_graph.graph_utils import snapshot_edge_weight, snapshot_to_device
from koopman_graph.spectrum_types import KoopmanSpectrum

# Default evaluation setup, reported by protocol().
_TEACHING_TRAIN_RATIO = 0.7
_TEACHING_VAL_RATIO = 0.1
_TEACHING_TEST_RATIO = 0.2
_TEACHING_HORIZON = 12
_TEACHING_METRIC: ForecastMetric = "mae"

# Windows per optimizer step. Full-batch training would make one epoch a
# single Adam step, which leaves every baseline undertrained.
DEFAULT_BATCH_SIZE = 16

TrainingLoss = Literal["mse", "mae"]
_TRAINING_LOSSES: tuple[str, ...] = ("mse", "mae")

# Differences from published training scripts that all baselines share.
# Architecture-specific omissions stay on each baseline's ``protocol()``.
_COMMON_TEACHING_CONTRACT_DEVIATIONS: tuple[str, ...] = (
    "preprocessing: no LibCity / BasicTS Z-score or sensor normalization and "
    "no dataset-specific adjacency construction pipeline; callers supply "
    "GraphSnapshotSequence features and topology",
    "splits: protocol reports train/val/test = 0.7/0.1/0.2 "
    "(PEMS03/04/07/08 are conventionally split 0.6/0.2/0.2), but "
    "fit() does not slice the sequence — callers must apply splits themselves",
    "schedule: mini-batch Adam with a constant learning rate (default lr=1e-3) "
    "for a caller-chosen epoch count (default 40); early stopping needs a "
    "validation_sequence; no paper LR schedule, warmup, or curriculum",
    "loss: fit minimizes next-frame MSE on sliding windows unless "
    "rollout_horizon > 1 or loss='mae' is requested; multi-step training "
    "unrolls the next-frame map instead of using a direct multi-horizon head",
    "lookback: predict pads missing history by repeating the oldest available "
    "frame; pass history= for a true historical buffer",
)


@dataclass(frozen=True)
class ForecasterFitHistory:
    """Training record of a neural baseline.

    Attributes
    ----------
    loss : tuple of float
        Mean training loss per epoch.
    val_loss : tuple of float
        Validation loss per epoch; empty without a validation sequence.
    best_epoch : int
        Zero-based epoch whose weights the fitted model carries.
    optimizer_steps : int
        Number of Adam updates that were taken.
    stopped_early : bool
        Whether early stopping ended the run.
    """

    loss: tuple[float, ...]
    val_loss: tuple[float, ...]
    best_epoch: int
    optimizer_steps: int
    stopped_early: bool


def stack_node_features(sequence: GraphSnapshotSequence) -> Tensor:
    """Stack snapshot node features into a ``(T, N, C)`` tensor.

    Parameters
    ----------
    sequence : GraphSnapshotSequence
        Graph snapshots with shared feature layout.

    Returns
    -------
    Tensor
        Stacked features with shape ``(num_timesteps, num_nodes, in_channels)``.
    """
    return torch.stack([snapshot.x for snapshot in sequence], dim=0)


def dense_adjacency(
    edge_index: Tensor,
    edge_weight: Tensor | None,
    num_nodes: int,
) -> Tensor:
    """Build a dense adjacency matrix from sparse topology.

    Parameters
    ----------
    edge_index : Tensor
        COO edge index with shape ``(2, E)``.
    edge_weight : Tensor or None
        Optional edge weights with shape ``(E,)``. ``None`` uses ones.
    num_nodes : int
        Number of nodes.

    Returns
    -------
    Tensor
        Dense adjacency with shape ``(num_nodes, num_nodes)``.
    """
    weights = (
        torch.ones(edge_index.shape[1], dtype=torch.float32, device=edge_index.device)
        if edge_weight is None
        else edge_weight.to(dtype=torch.float32, device=edge_index.device)
    )
    adjacency = torch.zeros(
        (num_nodes, num_nodes),
        dtype=weights.dtype,
        device=edge_index.device,
    )
    adjacency.index_put_((edge_index[0], edge_index[1]), weights, accumulate=True)
    return adjacency


def random_walk_normalize(adjacency: Tensor) -> Tensor:
    """Row-normalize an adjacency matrix (``D^{-1} A``).

    Parameters
    ----------
    adjacency : Tensor
        Dense adjacency with shape ``(N, N)``.

    Returns
    -------
    Tensor
        Random-walk normalized adjacency.
    """
    degree = adjacency.sum(dim=1).clamp_min(1e-6)
    return adjacency / degree.unsqueeze(1)


def forecast_loss(
    prediction: Tensor,
    target: Tensor,
    mask: Tensor | None,
    *,
    kind: TrainingLoss = "mse",
) -> Tensor:
    """Average a pointwise loss over observed targets.

    Parameters
    ----------
    prediction, target : Tensor
        Values with shape ``(batch, steps, num_nodes, channels)``.
    mask : Tensor or None
        Boolean mask ``(batch, steps, num_nodes)``; ``False`` targets are
        ignored.
    kind : {"mse", "mae"}, optional
        Pointwise loss. Default is ``"mse"``.

    Returns
    -------
    Tensor
        Scalar loss; zero when nothing is observed.
    """
    error = prediction - target
    pointwise = error.abs() if kind == "mae" else error**2
    if mask is None:
        return pointwise.mean()
    weight = mask.to(pointwise).unsqueeze(-1).expand_as(pointwise)
    return (pointwise * weight).sum() / weight.sum().clamp_min(1.0)


@dataclass(frozen=True)
class _WindowSet:
    """Sliding training windows gathered lazily from one feature tensor.

    Attributes
    ----------
    features : Tensor
        Series with shape ``(num_timesteps, num_nodes, channels)``.
    mask : Tensor or None
        Observation mask ``(num_timesteps, num_nodes)``.
    starts : Tensor
        First history index of every usable window.
    history_len : int
        Lookback length.
    horizon : int
        Number of target frames.
    """

    features: Tensor
    mask: Tensor | None
    starts: Tensor
    history_len: int
    horizon: int

    @classmethod
    def build(
        cls,
        sequence: GraphSnapshotSequence,
        *,
        history_len: int,
        horizon: int,
        device: torch.device,
    ) -> _WindowSet:
        """Index every window that has at least one observed target.

        Parameters
        ----------
        sequence : GraphSnapshotSequence
            Source snapshots.
        history_len : int
            Lookback length.
        horizon : int
            Number of target frames.
        device : torch.device
            Device that holds the tensors.

        Returns
        -------
        _WindowSet
            Window index over the stacked features.
        """
        features = stack_node_features(sequence).to(device)
        mask = stack_loss_masks(sequence)
        count = max(0, features.shape[0] - history_len - horizon + 1)
        starts = torch.arange(count, device=device)
        if mask is not None:
            mask = mask.to(device)
            if count:
                observed = mask.any(dim=1).unfold(0, horizon, 1).any(dim=1)
                starts = starts[observed[history_len : history_len + count]]
        return cls(features, mask, starts, history_len, horizon)

    def __len__(self) -> int:
        """Return the number of usable windows.

        Returns
        -------
        int
            Window count.
        """
        return int(self.starts.numel())

    def gather(self, indices: Tensor) -> tuple[Tensor, Tensor, Tensor | None]:
        """Materialize a batch of windows.

        Parameters
        ----------
        indices : Tensor
            Positions into :attr:`starts`.

        Returns
        -------
        tuple
            History ``(B, history_len, N, C)``, targets ``(B, horizon, N, C)``,
            and the target mask ``(B, horizon, N)`` or ``None``.
        """
        starts = self.starts[indices].unsqueeze(1)
        length = self.history_len + self.horizon
        frames = starts + torch.arange(length, device=starts.device)
        window = self.features[frames]
        target_frames = frames[:, self.history_len :]
        mask = None if self.mask is None else self.mask[target_frames]
        return window[:, : self.history_len], window[:, self.history_len :], mask


class GNNForecasterBaseline(nn.Module, ABC):
    """Base class of the neural forecasters: ``fit``, ``predict``, and evaluation.

    Concrete models implement :meth:`predict_next` for one-step forecasting.
    Training uses mini-batches of sliding windows of length
    :attr:`history_len`; with ``rollout_horizon > 1`` the next-frame map is
    unrolled and every step enters the loss. Pass observed frames through
    ``predict(..., history=...)``; without them the lookback is padded by
    repeating the oldest available frame.

    Subclasses also implement :meth:`protocol`, which lists how the model differs from
    its paper.

    Attributes
    ----------
    in_channels : int
        Input node-feature dimension.
    hidden_channels : int
        Internal width.
    out_channels : int
        Output node-feature dimension.
    history_len : int
        Temporal lookback used during training and rollout.
    time_step : float
        Physical duration of one snapshot transition (metadata only).
    control_dim : int
        Always ``0``; these baselines are uncontrolled.
    fit_history : ForecasterFitHistory or None
        Training record of the last :meth:`fit` call.
    supports_future_topologies : bool
        Always ``False``. Forecasts keep the graph of the starting snapshot.
    """

    supports_future_topologies = False

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        *,
        history_len: int = 1,
        time_step: float = 1.0,
    ) -> None:
        """Initialize shared forecaster hyperparameters.

        Parameters
        ----------
        in_channels : int
            Input node-feature dimension.
        hidden_channels : int
            Internal width.
        out_channels : int
            Output node-feature dimension.
        history_len : int, optional
            Temporal lookback length. Default is ``1``.
        time_step : float, optional
            Physical duration of one snapshot transition. Default is ``1.0``.

        Raises
        ------
        ValueError
            If any dimension or ``time_step`` is invalid.
        """
        super().__init__()
        for name, value in {
            "in_channels": in_channels,
            "hidden_channels": hidden_channels,
            "out_channels": out_channels,
            "history_len": history_len,
        }.items():
            if value < 1:
                msg = f"{name} must be positive, got {value}"
                raise ValueError(msg)
        if time_step <= 0:
            msg = f"time_step must be positive, got {time_step}"
            raise ValueError(msg)
        self.in_channels = int(in_channels)
        self.hidden_channels = int(hidden_channels)
        self.out_channels = int(out_channels)
        self.history_len = int(history_len)
        self.time_step = float(time_step)
        self.control_dim = 0
        self.num_nodes: int | None = None
        self.fit_history: ForecasterFitHistory | None = None
        self._fitted = False
        self._topology: dict[str, Tensor] | None = None

    @abstractmethod
    def predict_next(
        self,
        history: Tensor,
        edge_index: Tensor,
        edge_weight: Tensor | None = None,
    ) -> Tensor:
        """Predict the next node-feature frame from a history window.

        Parameters
        ----------
        history : Tensor
            History with shape ``(history_len, num_nodes, in_channels)`` or a
            batched stack ``(batch, history_len, num_nodes, in_channels)``.
        edge_index : Tensor
            Graph connectivity.
        edge_weight : Tensor or None, optional
            Optional edge weights.

        Returns
        -------
        Tensor
            Next-step features with shape ``(num_nodes, out_channels)`` or
            ``(batch, num_nodes, out_channels)`` when ``history`` is batched.
        """

    @abstractmethod
    def protocol(self) -> ForecasterProtocol:
        """Return the evaluation protocol of this baseline.

        Returns
        -------
        ForecasterProtocol
            Lookback, horizon, split, metric, and the differences from the paper.
        """

    def _teaching_protocol(
        self,
        *,
        name: str,
        deviations: Sequence[str],
        horizon: int = _TEACHING_HORIZON,
        train_ratio: float = _TEACHING_TRAIN_RATIO,
        val_ratio: float = _TEACHING_VAL_RATIO,
        test_ratio: float = _TEACHING_TEST_RATIO,
        metric: Literal["mae", "rmse", "mape"] = _TEACHING_METRIC,
    ) -> ForecasterProtocol:
        """Build a :class:`ForecasterProtocol` using this model's lookback.

        Parameters
        ----------
        name : str
            Baseline identifier.
        deviations : sequence of str
            Differences in the architecture. The differences that all baselines share
            are added.
        horizon : int, optional
            Evaluation horizon. Default is ``12``.
        train_ratio, val_ratio, test_ratio : float, optional
            Split fractions. Default is ``0.7``, ``0.1``, ``0.2``.
        metric : {"mae", "rmse", "mape"}, optional
            Metric to report. Default is ``"mae"``.

        Returns
        -------
        ForecasterProtocol
            Validated frozen protocol.
        """
        merged = tuple(deviations) + _COMMON_TEACHING_CONTRACT_DEVIATIONS
        return ForecasterProtocol(
            name=name,
            history_len=self.history_len,
            horizon=horizon,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            metric=metric,
            deviations=merged,
        )

    def _allocate_nodes(self, num_nodes: int) -> None:  # noqa: B027
        """Allocate node-indexed parameters before the optimizer is built.

        Parameters
        ----------
        num_nodes : int
            Node count of the training graph. The default implementation does
            nothing.
        """

    def _bind_topology(  # noqa: B027
        self,
        edge_index: Tensor,
        edge_weight: Tensor | None,
        num_nodes: int,
    ) -> None:
        """Cache dense supports for repeated calls on one static graph.

        Parameters
        ----------
        edge_index : Tensor
            Graph connectivity.
        edge_weight : Tensor or None
            Optional edge weights.
        num_nodes : int
            Node count. The default implementation does nothing.
        """

    def _release_topology(self) -> None:  # noqa: B027
        """Drop supports cached by :meth:`_bind_topology`.

        Notes
        -----
        Called after every fit and forecast, so a stale graph is never reused.
        """

    def _unroll(
        self,
        history: Tensor,
        steps: int,
        edge_index: Tensor,
        edge_weight: Tensor | None,
    ) -> Tensor:
        """Apply the next-frame map autoregressively.

        Parameters
        ----------
        history : Tensor
            Batched lookback ``(batch, history_len, num_nodes, channels)``.
        steps : int
            Number of frames to generate.
        edge_index : Tensor
            Graph connectivity.
        edge_weight : Tensor or None
            Optional edge weights.

        Returns
        -------
        Tensor
            Forecasts ``(batch, steps, num_nodes, channels)``.
        """
        frames: list[Tensor] = []
        for _ in range(steps):
            next_frame = self.predict_next(history, edge_index, edge_weight)
            frames.append(next_frame)
            history = torch.cat([history[:, 1:], next_frame.unsqueeze(1)], dim=1)
        return torch.stack(frames, dim=1)

    def fit(
        self,
        sequence: GraphSnapshotSequence | Sequence[Data],
        *,
        epochs: int = 40,
        lr: float = 1e-3,
        batch_size: int | None = DEFAULT_BATCH_SIZE,
        device: torch.device | str | None = None,
        validation_sequence: GraphSnapshotSequence | Sequence[Data] | None = None,
        rollout_horizon: int = 1,
        loss: TrainingLoss = "mse",
        early_stopping_patience: int | None = None,
        max_grad_norm: float | None = None,
        windows_per_epoch: int | None = None,
    ) -> GNNForecasterBaseline:
        """Fit the forecaster on consecutive snapshot windows.

        Targets that the sequence marks as unobserved or absent do not
        contribute to the loss.

        Parameters
        ----------
        sequence : GraphSnapshotSequence or sequence of Data
            Training snapshots with fixed topology.
        epochs : int, optional
            Maximum number of passes over the windows. Default is ``40``.
        lr : float, optional
            Adam learning rate. Default is ``1e-3``.
        batch_size : int or None, optional
            Windows per Adam step. Default is ``16``. ``None`` uses the full
            batch, i.e. a single step per epoch.
        device : torch.device, str, or None, optional
            Training device. Defaults to the module parameter device.
        validation_sequence : GraphSnapshotSequence or sequence of Data, optional
            Held-out snapshots. When given, the weights with the lowest
            validation loss are restored after training.
        rollout_horizon : int, optional
            Number of unrolled forecast steps in the loss. Default is ``1``
            (next-frame training).
        loss : {"mse", "mae"}, optional
            Pointwise training loss. Default is ``"mse"``.
        early_stopping_patience : int or None, optional
            Stop after this many epochs without a better validation loss.
            Requires ``validation_sequence``. Default is ``None``.
        max_grad_norm : float or None, optional
            Global gradient-norm clip. Default is ``None``.
        windows_per_epoch : int or None, optional
            Draw at most this many random training windows per epoch, and
            score the validation loss on at most this many evenly spaced
            windows. ``None`` uses every window. Default is ``None``.

        Returns
        -------
        GNNForecasterBaseline
            ``self`` for sklearn-style chaining.

        Raises
        ------
        ValueError
            If the sequence is too short, has dynamic topology or missing
            values, feature dimensions do not match the constructor, or an
            option is invalid.

        Warns
        -----
        UserWarning
            If the sequence has controls, which are ignored, or uneven time steps.
        """
        resolved = resolve_sequence(sequence)
        check_training_data(resolved, uses_masks=True, uses_edge_weights=True)
        require_static_topology(resolved)
        self._validate_fit_options(
            resolved,
            epochs=epochs,
            lr=lr,
            batch_size=batch_size,
            rollout_horizon=rollout_horizon,
            loss=loss,
            early_stopping_patience=early_stopping_patience,
            windows_per_epoch=windows_per_epoch,
            has_validation=validation_sequence is not None,
        )
        self._allocate_nodes(resolved.num_nodes)
        train_device = (
            torch.device(device)
            if device is not None
            else next(self.parameters()).device
        )
        self.to(train_device)
        edge_index = resolved.edge_index.to(train_device)
        edge_weight = snapshot_edge_weight(resolved[0])
        if edge_weight is not None:
            edge_weight = edge_weight.to(train_device)
        windows = _WindowSet.build(
            resolved,
            history_len=self.history_len,
            horizon=rollout_horizon,
            device=train_device,
        )
        if len(windows) < 1:
            msg = "no training window has an observed target"
            raise ValueError(msg)
        validation = None
        if validation_sequence is not None:
            validation = _WindowSet.build(
                resolve_sequence(validation_sequence),
                history_len=self.history_len,
                horizon=rollout_horizon,
                device=train_device,
            )
            if len(validation) < 1:
                msg = (
                    "validation_sequence is too short for history_len="
                    f"{self.history_len} and rollout_horizon={rollout_horizon}, "
                    "or has no observed target"
                )
                raise ValueError(msg)
        self._bind_topology(edge_index, edge_weight, resolved.num_nodes)
        try:
            self.fit_history = self._run_epochs(
                windows,
                validation,
                edge_index,
                edge_weight,
                epochs=epochs,
                lr=lr,
                batch_size=batch_size,
                loss=loss,
                patience=early_stopping_patience,
                max_grad_norm=max_grad_norm,
                windows_per_epoch=windows_per_epoch,
            )
        finally:
            self._release_topology()

        self.num_nodes = resolved.num_nodes
        self._topology = {
            key: value.detach().cpu()
            for key, value in copy_topology(resolved[0]).items()
        }
        self._fitted = True
        self.eval()
        return self

    def _validate_fit_options(
        self,
        sequence: GraphSnapshotSequence,
        *,
        epochs: int,
        lr: float,
        batch_size: int | None,
        rollout_horizon: int,
        loss: str,
        early_stopping_patience: int | None,
        windows_per_epoch: int | None,
        has_validation: bool,
    ) -> None:
        """Check :meth:`fit` arguments against the model and the sequence.

        Parameters
        ----------
        sequence : GraphSnapshotSequence
            Resolved training sequence.
        epochs, lr, batch_size, rollout_horizon, loss
            Same meaning as in :meth:`fit`.
        early_stopping_patience, windows_per_epoch
            Same meaning as in :meth:`fit`.
        has_validation : bool
            Whether a validation sequence was passed.

        Raises
        ------
        ValueError
            If any argument is invalid.
        """
        if rollout_horizon < 1:
            msg = f"rollout_horizon must be >= 1, got {rollout_horizon}"
            raise ValueError(msg)
        required = self.history_len + rollout_horizon
        if sequence.num_timesteps < required:
            msg = (
                f"{type(self).__name__}.fit requires at least {required} "
                f"snapshots for history_len={self.history_len} and "
                f"rollout_horizon={rollout_horizon}, got {sequence.num_timesteps}"
            )
            raise ValueError(msg)
        if sequence.in_channels != self.in_channels:
            msg = (
                f"sequence in_channels={sequence.in_channels} does not match "
                f"model in_channels={self.in_channels}"
            )
            raise ValueError(msg)
        if epochs < 1:
            msg = f"epochs must be positive, got {epochs}"
            raise ValueError(msg)
        if lr <= 0:
            msg = f"lr must be positive, got {lr}"
            raise ValueError(msg)
        if batch_size is not None and batch_size < 1:
            msg = f"batch_size must be positive or None, got {batch_size}"
            raise ValueError(msg)
        if windows_per_epoch is not None and windows_per_epoch < 1:
            msg = f"windows_per_epoch must be positive or None, got {windows_per_epoch}"
            raise ValueError(msg)
        if loss not in _TRAINING_LOSSES:
            msg = f"loss must be one of {_TRAINING_LOSSES}, got {loss!r}"
            raise ValueError(msg)
        if early_stopping_patience is not None:
            if early_stopping_patience < 1:
                msg = (
                    "early_stopping_patience must be positive, got "
                    f"{early_stopping_patience}"
                )
                raise ValueError(msg)
            if not has_validation:
                msg = "early_stopping_patience requires a validation_sequence"
                raise ValueError(msg)
        if self.out_channels != self.in_channels:
            msg = (
                "out_channels must equal in_channels for autoregressive "
                f"training, got {self.out_channels} vs {self.in_channels}"
            )
            raise ValueError(msg)

    def _window_loss(
        self,
        windows: _WindowSet,
        indices: Tensor,
        edge_index: Tensor,
        edge_weight: Tensor | None,
        loss: TrainingLoss,
    ) -> Tensor:
        """Return the masked rollout loss of a batch of windows.

        Parameters
        ----------
        windows : _WindowSet
            Window index.
        indices : Tensor
            Selected windows.
        edge_index : Tensor
            Graph connectivity.
        edge_weight : Tensor or None
            Optional edge weights.
        loss : {"mse", "mae"}
            Pointwise loss.

        Returns
        -------
        Tensor
            Scalar loss.
        """
        history, target, mask = windows.gather(indices)
        prediction = self._unroll(history, windows.horizon, edge_index, edge_weight)
        return forecast_loss(prediction, target, mask, kind=loss)

    def _run_epochs(
        self,
        windows: _WindowSet,
        validation: _WindowSet | None,
        edge_index: Tensor,
        edge_weight: Tensor | None,
        *,
        epochs: int,
        lr: float,
        batch_size: int | None,
        loss: TrainingLoss,
        patience: int | None,
        max_grad_norm: float | None,
        windows_per_epoch: int | None,
    ) -> ForecasterFitHistory:
        """Run the optimization loop and restore the selected weights.

        Parameters
        ----------
        windows : _WindowSet
            Training windows.
        validation : _WindowSet or None
            Validation windows.
        edge_index : Tensor
            Graph connectivity.
        edge_weight : Tensor or None
            Optional edge weights.
        epochs, lr, batch_size, loss, max_grad_norm, windows_per_epoch
            Same meaning as in :meth:`fit`.
        patience : int or None
            Early-stopping patience in epochs.

        Returns
        -------
        ForecasterFitHistory
            Per-epoch losses and the selected epoch.
        """
        optimizer = torch.optim.Adam(self.parameters(), lr=lr)
        limit = windows_per_epoch or len(windows)
        count = min(len(windows), limit)
        size = count if batch_size is None else min(batch_size, count)
        val_indices: Tensor | None = None
        if validation is not None:
            val_count = min(len(validation), limit)
            val_indices = torch.linspace(0, len(validation) - 1, val_count).long()
            val_indices = val_indices.to(validation.starts.device)
        train_losses: list[float] = []
        val_losses: list[float] = []
        best_state: dict[str, Tensor] | None = None
        best_epoch = 0
        steps = 0
        stopped = False
        for epoch in range(epochs):
            self.train()
            total = 0.0
            order = torch.randperm(len(windows), device=windows.starts.device)
            for batch in order[:count].split(size):
                objective = self._window_loss(
                    windows, batch, edge_index, edge_weight, loss
                )
                optimizer.zero_grad()
                objective.backward()
                if max_grad_norm is not None:
                    nn.utils.clip_grad_norm_(self.parameters(), max_grad_norm)
                optimizer.step()
                steps += 1
                total += float(objective.detach()) * batch.numel()
            train_losses.append(total / count)
            if validation is None or val_indices is None:
                best_epoch = epoch
                continue
            self.eval()
            with torch.no_grad():
                val_total = sum(
                    float(
                        self._window_loss(
                            validation, batch, edge_index, edge_weight, loss
                        )
                    )
                    * batch.numel()
                    for batch in val_indices.split(max(size, DEFAULT_BATCH_SIZE))
                )
            val_losses.append(val_total / val_indices.numel())
            if best_state is None or val_losses[-1] < val_losses[best_epoch]:
                best_epoch = epoch
                best_state = copy.deepcopy(self.state_dict())
            elif patience is not None and epoch - best_epoch >= patience:
                stopped = True
                break
        if best_state is not None:
            self.load_state_dict(best_state)
        return ForecasterFitHistory(
            loss=tuple(train_losses),
            val_loss=tuple(val_losses),
            best_epoch=best_epoch,
            optimizer_steps=steps,
            stopped_early=stopped,
        )

    def predict_batch(
        self,
        history: Tensor,
        steps: int,
        edge_index: Tensor | None = None,
        edge_weight: Tensor | None = None,
    ) -> Tensor:
        """Forecast several independent windows in one vectorized pass.

        Parameters
        ----------
        history : Tensor
            Observed frames ``(batch, length, num_nodes, channels)``, oldest
            first. Shorter than :attr:`history_len`: the oldest frame is
            repeated. Longer: only the latest :attr:`history_len` are used.
        steps : int
            Number of future frames.
        edge_index : Tensor or None, optional
            Graph connectivity; defaults to the training graph.
        edge_weight : Tensor or None, optional
            Edge weights that belong to ``edge_index``.

        Returns
        -------
        Tensor
            Forecasts ``(batch, steps, num_nodes, channels)`` on the CPU.

        Raises
        ------
        RuntimeError
            If the baseline has not been fit.
        ValueError
            If ``steps`` or the shape of ``history`` is invalid.
        """
        self._check_fitted()
        if steps < 1:
            msg = f"steps must be >= 1, got {steps}"
            raise ValueError(msg)
        expected = (self.num_nodes, self.in_channels)
        if history.ndim != 4 or tuple(history.shape[2:]) != expected:
            msg = (
                f"history must have shape (batch, length, {self.num_nodes}, "
                f"{self.in_channels}), got {tuple(history.shape)}"
            )
            raise ValueError(msg)
        assert self._topology is not None  # guarded by _check_fitted
        if edge_index is None:
            edge_index = self._topology["edge_index"]
            edge_weight = self._topology.get("edge_weight")
        device = next(self.parameters()).device
        edge_index = edge_index.to(device)
        if edge_weight is not None:
            edge_weight = edge_weight.to(device)
        window = history.to(device)[:, -self.history_len :]
        missing = self.history_len - window.shape[1]
        if missing > 0:
            window = torch.cat(
                [window[:, :1].expand(-1, missing, -1, -1), window], dim=1
            )
        was_training = self.training
        self.eval()
        self._bind_topology(edge_index, edge_weight, int(window.shape[2]))
        try:
            with torch.no_grad():
                forecast = self._unroll(window, steps, edge_index, edge_weight)
        finally:
            self._release_topology()
            self.train(was_training)
        return forecast.detach().cpu()

    def predict(
        self,
        initial_graph: Data,
        steps: int,
        controls: Sequence[Tensor] | Tensor | None = None,
        future_topologies: Sequence[Data] | None = None,
        future_presence: Tensor | None = None,
        history: Sequence[Data] | Tensor | None = None,
    ) -> list[Data]:
        """Forecast ``steps`` snapshots by repeating the one-step prediction.

        Parameters
        ----------
        initial_graph : Data
            Latest observed snapshot.
        steps : int
            Number of future snapshots to predict.
        controls : ignored
            Must be ``None``; these baselines are uncontrolled.
        future_topologies : ignored
            Must be ``None``; topology is frozen from the fitted / initial graph.
        future_presence : Tensor or None, optional
            Must be ``None``. These baselines need every node at every step.
        history : sequence of Data, Tensor, or None, optional
            Observed frames that precede ``initial_graph``, oldest first (the
            convention of :meth:`~koopman_graph.model.GraphKoopmanModel.predict`).
            Tensors have shape ``(length, num_nodes, channels)``. Without
            history the lookback is filled by repeating ``initial_graph``.

        Returns
        -------
        list of Data
            Predicted snapshots of length ``steps``.

        Raises
        ------
        RuntimeError
            If the baseline has not been fit.
        ValueError
            If ``steps`` is invalid, controls/topologies/presence are provided,
            or the initial graph shape does not match fit-time metadata.
        """
        self._check_fitted()
        if steps < 1:
            msg = f"steps must be >= 1, got {steps}"
            raise ValueError(msg)
        if controls is not None:
            msg = f"{type(self).__name__} does not support controls"
            raise ValueError(msg)
        if future_topologies is not None:
            msg = (
                f"{type(self).__name__} does not support future_topologies; "
                "topology is frozen from the initial graph"
            )
            raise ValueError(msg)
        if future_presence is not None:
            msg = (
                f"{type(self).__name__} does not support future_presence; "
                "the GNN baselines treat every node as present"
            )
            raise ValueError(msg)
        assert self.num_nodes is not None  # guarded by _check_fitted
        check_initial_graph(
            initial_graph,
            num_nodes=self.num_nodes,
            in_channels=self.in_channels,
        )

        frames = initial_graph.x.unsqueeze(0)
        if history is not None and len(history) > 0:
            past = (
                history
                if isinstance(history, Tensor)
                else torch.stack([snapshot.x for snapshot in history])
            )
            frames = torch.cat([past.to(frames), frames], dim=0)
        graph = snapshot_to_device(initial_graph, next(self.parameters()).device)
        forecast = self.predict_batch(
            frames.unsqueeze(0),
            steps,
            graph.edge_index,
            snapshot_edge_weight(graph),
        )[0]
        topology = copy_topology(initial_graph)
        return [
            Data(x=frame, **{key: value.clone() for key, value in topology.items()})
            for frame in forecast
        ]

    def spectrum(self, *args: object, **kwargs: object) -> KoopmanSpectrum:
        """GNN forecasters have no linear Koopman operator spectrum.

        Parameters
        ----------
        args : object
            Ignored; accepted for signature compatibility with other baselines.
        kwargs : object
            Ignored; accepted for signature compatibility with other baselines.

        Returns
        -------
        KoopmanSpectrum
            Never returned; the method always raises.

        Raises
        ------
        RuntimeError
            Always. Use :class:`~koopman_graph.model.GraphKoopmanModel` or
            classical DMD/EDMD baselines for spectral analysis.
        """
        msg = (
            f"{type(self).__name__} has no linear Koopman operator spectrum; "
            "use GraphKoopmanModel or classical DMD/EDMD baselines for "
            "spectral analysis"
        )
        raise RuntimeError(msg)

    def _check_fitted(self) -> None:
        """Raise if :meth:`fit` has not been called.

        Raises
        ------
        RuntimeError
            If fit-time metadata is missing.
        """
        if not self._fitted or self.num_nodes is None:
            msg = f"{type(self).__name__} must be fit before prediction"
            raise RuntimeError(msg)
