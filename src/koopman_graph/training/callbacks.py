"""Hooks that ``fit`` calls during training."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, Literal, Protocol, runtime_checkable

from torch import Tensor

from koopman_graph.training.history import FitHistory, TrainingLossBreakdown


@runtime_checkable
class FitCallback(Protocol):
    """Interface of an object that follows training, for example a logger.

    Implement the three methods and pass the object to ``fit`` as ``callbacks=[...]``.
    Do not change the model or the optimizer in them. :mod:`koopman_graph.tracking` has
    callbacks for CSV files and TensorBoard.

    Notes
    -----
    An object that also has a method ``observe_encodings(encodings)`` receives the
    latent states ``(T, N, d)`` of the first training trajectory after every epoch.
    """

    def on_fit_start(self, *, model: Any, fit_kwargs: Mapping[str, Any]) -> None:
        """Handle the start of training.

        Parameters
        ----------
        model : Any
            The model about to be trained.
        fit_kwargs : Mapping[str, Any]
            Arguments of the training loop, such as the number of epochs. For
            information only.
        """
        ...

    def on_epoch_end(
        self,
        *,
        epoch: int,
        train_breakdown: TrainingLossBreakdown,
        val_breakdown: TrainingLossBreakdown | None,
        history_so_far: FitHistory | None,
    ) -> None:
        """Handle the end of an epoch.

        Parameters
        ----------
        epoch : int
            Epoch, counted from zero.
        train_breakdown : TrainingLossBreakdown
            Training loss terms of the epoch.
        val_breakdown : TrainingLossBreakdown or None
            Validation loss terms, or ``None`` without validation data.
        history_so_far : FitHistory or None
            Losses of all epochs so far, or ``None``.
        """
        ...

    def on_fit_end(self, *, history: FitHistory) -> None:
        """Handle the end of training, early stopping included.

        Parameters
        ----------
        history : FitHistory
            Losses of all epochs.
        """
        ...


class NoOpFitCallback:
    """Callback that does nothing.

    Notes
    -----
    Use it as a base class for callbacks that need only some of the methods.
    """

    def on_fit_start(self, *, model: Any, fit_kwargs: Mapping[str, Any]) -> None:
        """Do nothing.

        Parameters
        ----------
        model : Any
            Not used.
        fit_kwargs : Mapping[str, Any]
            Not used.
        """

    def on_epoch_end(
        self,
        *,
        epoch: int,
        train_breakdown: TrainingLossBreakdown,
        val_breakdown: TrainingLossBreakdown | None,
        history_so_far: FitHistory | None,
    ) -> None:
        """Do nothing.

        Parameters
        ----------
        epoch : int
            Not used.
        train_breakdown : TrainingLossBreakdown
            Not used.
        val_breakdown : TrainingLossBreakdown or None
            Not used.
        history_so_far : FitHistory or None
            Not used.
        """

    def on_fit_end(self, *, history: FitHistory) -> None:
        """Do nothing.

        Parameters
        ----------
        history : FitHistory
            Not used.
        """


class ResDMDFitCallback:
    """Follow the ResDMD residuals of the latent coordinates during training.

    A residual near zero means that the data support a mode; see
    :func:`~koopman_graph.analysis.resdmd`. With ``mode="gate"``, ``fit`` ends with a
    :class:`ValueError` if the largest residual was above ``tolerance`` after any epoch.

    Attributes
    ----------
    mode : {"observe", "gate"}
        ``"observe"`` only records. ``"gate"`` also raises an error.
    tolerance : float
        Largest acceptable residual.
    last_mean_residual : float or None
        Mean residual after the last epoch.
    last_residual_max : float or None
        Largest residual after the last epoch.
    polluted : bool or None
        Whether that residual exceeded ``tolerance``. Also ``True`` if there are too few
        transitions for the number of coordinates; both residuals are then ``None``.
    rejected : bool
        Whether ``mode="gate"`` found a residual that is too large.
    """

    def __init__(
        self,
        *,
        mode: Literal["observe", "gate"] = "observe",
        tolerance: float = 1e-2,
    ) -> None:
        """Create the callback.

        Parameters
        ----------
        mode : {"observe", "gate"}, optional
            ``"observe"`` (default) only records. ``"gate"`` also raises an error.
        tolerance : float, optional
            Largest acceptable residual. Default is ``1e-2``.

        Raises
        ------
        ValueError
            If ``mode`` is unknown or ``tolerance`` is invalid.
        """
        if mode not in {"observe", "gate"}:
            msg = f"mode must be 'observe' or 'gate', got {mode!r}"
            raise ValueError(msg)
        if isinstance(tolerance, bool) or not isinstance(tolerance, (int, float)):
            msg = f"tolerance must be a finite float, got {type(tolerance).__name__}"
            raise ValueError(msg)
        if not math.isfinite(float(tolerance)) or float(tolerance) < 0.0:
            msg = f"tolerance must be a finite non-negative float, got {tolerance!r}"
            raise ValueError(msg)
        self.mode: Literal["observe", "gate"] = mode
        self.tolerance = float(tolerance)
        self.last_mean_residual: float | None = None
        self.last_residual_max: float | None = None
        self.polluted: bool | None = None
        self.rejected = False
        self._pool_nodes = False

    def on_fit_start(self, *, model: Any, fit_kwargs: Mapping[str, Any]) -> None:
        """Forget earlier residuals.

        Parameters
        ----------
        model : Any
            Model being trained. For per-node operators the nodes count as separate
            samples.
        fit_kwargs : Mapping[str, Any]
            Not used.
        """
        del fit_kwargs
        self._pool_nodes = not any(
            getattr(model, flag, False)
            for flag in (
                "uses_graph_koopman",
                "uses_continuous_graph_koopman",
                "uses_hypergraph_koopman",
                "uses_hetero_koopman",
                "uses_continuous_hetero_koopman",
            )
        )
        self.last_mean_residual = None
        self.last_residual_max = None
        self.polluted = None
        self.rejected = False

    def on_epoch_end(
        self,
        *,
        epoch: int,
        train_breakdown: TrainingLossBreakdown,
        val_breakdown: TrainingLossBreakdown | None,
        history_so_far: FitHistory | None,
    ) -> None:
        """Do nothing, because :meth:`observe_encodings` computes the residuals.

        Parameters
        ----------
        epoch : int
            Not used.
        train_breakdown : TrainingLossBreakdown
            Not used.
        val_breakdown : TrainingLossBreakdown or None
            Not used.
        history_so_far : FitHistory or None
            Not used.
        """
        del epoch, train_breakdown, val_breakdown, history_so_far

    def on_fit_end(self, *, history: FitHistory) -> None:
        """Raise an error in gate mode if a residual was too large.

        Parameters
        ----------
        history : FitHistory
            Not used.

        Raises
        ------
        ValueError
            If ``mode="gate"`` and :attr:`rejected` is ``True``.
        """
        del history
        if self.mode == "gate" and self.rejected:
            peak = self.last_residual_max
            if peak is None:
                msg = (
                    "ResDMD gate rejected the fit: the training sequence has "
                    "too few transitions to assess the dictionary"
                )
                raise ValueError(msg)
            msg = (
                "ResDMD gate rejected the fit dictionary "
                f"(residual_max={peak!r} > tolerance={self.tolerance:g})"
            )
            raise ValueError(msg)

    def record(self, residual: float, *, residual_max: float | None = None) -> None:
        """Store a residual.

        Parameters
        ----------
        residual : float
            Mean residual.
        residual_max : float or None, optional
            Largest residual. Defaults to ``residual``.

        Raises
        ------
        ValueError
            If a residual is negative or not finite.
        """
        mean_residual = float(residual)
        peak = mean_residual if residual_max is None else float(residual_max)
        for name, value in (("residual", mean_residual), ("residual_max", peak)):
            if not math.isfinite(value) or value < 0.0:
                msg = f"{name} must be a finite non-negative float, got {value!r}"
                raise ValueError(msg)
        self.last_mean_residual = mean_residual
        self.last_residual_max = peak
        self.polluted = peak > self.tolerance
        if self.mode == "gate" and self.polluted:
            self.rejected = True

    def observe_encodings(self, encodings: Tensor) -> None:
        """Compute the residuals of a sequence of latent states.

        For per-node operators the nodes count as separate samples. Otherwise all nodes
        form one vector per time step. Sequences with fewer than three steps are
        skipped.

        Parameters
        ----------
        encodings : Tensor
            Latent states ``(T, N, d)`` or ``(T, m)``.

        Raises
        ------
        ValueError
            If the tensor has another number of dimensions.
        """
        if encodings.ndim not in {2, 3}:
            msg = (
                "encodings must have shape (T, d) or (T, N, d), "
                f"got {tuple(encodings.shape)}"
            )
            raise ValueError(msg)
        if encodings.shape[0] < 3:
            return
        from koopman_graph.analysis.resdmd import resdmd_from_encodings

        report = resdmd_from_encodings(
            encodings, pool_nodes=self._pool_nodes, tolerance=self.tolerance
        )
        if report.vacuous:
            self.last_mean_residual = None
            self.last_residual_max = None
            self.polluted = True
            self.rejected = self.rejected or self.mode == "gate"
            return
        residuals = report.residuals.real
        self.record(
            float(residuals.mean().item()),
            residual_max=float(residuals.max().item()),
        )
