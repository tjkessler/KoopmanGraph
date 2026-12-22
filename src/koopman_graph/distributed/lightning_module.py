"""Wrap a model for a Lightning ``Trainer``.

Use it when your project already trains with Lightning.
:func:`~koopman_graph.distributed.run_ddp_fit_loop` and
:func:`~koopman_graph.distributed.fit_with_fabric` also offer loss schedules and divide
windows over processes.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal

import torch
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler

from koopman_graph.data import (
    GraphSnapshotSequence,
    HeteroGraphSnapshotSequence,
    SnapshotSequence,
)
from koopman_graph.protocols import TrainableKoopmanModel
from koopman_graph.training import (
    DEFAULT_ROLLOUT_HORIZON,
    ExtraLosses,
    LossWeights,
    LRSchedulerFactory,
    compute_training_loss,
    default_loss_weights,
    mean_training_loss_breakdown,
)

__all__ = ["KoopmanLightningModule"]  # noqa: F822 — provided via __getattr__

_LIGHTNING_INSTALL_HINT = 'pip install "koopman-graph[lightning]"'
_MODULE_CLS: type[Any] | None = None
_SNAPSHOT_SEQUENCE_TYPES = (GraphSnapshotSequence, HeteroGraphSnapshotSequence)


def _import_lightning() -> Any:
    """Import ``lightning`` or explain how to install it.

    Returns
    -------
    module
        The ``lightning`` package.

    Raises
    ------
    ImportError
        If Lightning is not installed.
    """
    try:
        return importlib.import_module("lightning")
    except ImportError as exc:
        msg = (
            "Lightning is required for KoopmanLightningModule; "
            f"install with: {_LIGHTNING_INSTALL_HINT}"
        )
        raise ImportError(msg) from exc


def _as_sequence_batch(
    batch: SnapshotSequence | Sequence[SnapshotSequence],
) -> list[SnapshotSequence]:
    """Convert a batch to a list of snapshot sequences.

    Parameters
    ----------
    batch : SnapshotSequence or sequence of SnapshotSequence
        One window or a list of windows, as collated by a data loader.

    Returns
    -------
    list of SnapshotSequence
        The windows.

    Raises
    ------
    TypeError
        If ``batch`` contains anything but snapshot sequences.
    ValueError
        If ``batch`` is an empty list.
    """
    if isinstance(batch, _SNAPSHOT_SEQUENCE_TYPES):
        return [batch]
    if isinstance(batch, Sequence) and not isinstance(batch, (str, bytes)):
        sequences = list(batch)
        if not sequences:
            msg = "training batch must contain at least one SnapshotSequence"
            raise ValueError(msg)
        for item in sequences:
            if not isinstance(item, _SNAPSHOT_SEQUENCE_TYPES):
                msg = (
                    "KoopmanLightningModule batches must be SnapshotSequence "
                    "(GraphSnapshotSequence or HeteroGraphSnapshotSequence) "
                    f"or list thereof; got {type(item)!r}"
                )
                raise TypeError(msg)
        return sequences
    msg = (
        "KoopmanLightningModule batches must be SnapshotSequence "
        "(GraphSnapshotSequence or HeteroGraphSnapshotSequence) or "
        f"list thereof; got {type(batch)!r}"
    )
    raise TypeError(msg)


def _build_koopman_lightning_module() -> type[Any]:
    """Create the ``KoopmanLightningModule`` class once Lightning is imported.

    Returns
    -------
    type
        The class.
    """
    lightning = _import_lightning()

    class KoopmanLightningModule(lightning.LightningModule):
        """Lightning module around a Koopman model.

        The batches of the data loader are snapshot sequences, or lists of them. After
        training, use ``module.model`` or :meth:`export_format1_checkpoint`.
        """

        def __init__(
            self,
            model: TrainableKoopmanModel,
            *,
            loss_weights: LossWeights | None = None,
            extra_losses: ExtraLosses | None = None,
            lr: float = 1e-3,
            optimizer: Callable[..., Optimizer] = torch.optim.Adam,
            lr_scheduler: LRSchedulerFactory | None = None,
            rollout_horizon: int | None = None,
            rollout_start_indices: Sequence[int] | Literal["tiled"] | None = None,
            **optimizer_kwargs: Any,
        ) -> None:
            """Store the model and the training settings.

            Parameters
            ----------
            model : TrainableKoopmanModel
                Model to train.
            loss_weights : LossWeights or None, optional
                Weights of the loss terms. ``None`` uses
                :func:`~koopman_graph.training.default_loss_weights`.
            extra_losses : ExtraLosses or None, optional
                Known equations for the ``lie`` and ``pde`` loss terms.
            lr : float, optional
                Learning rate. Default is ``1e-3``.
            optimizer : callable, optional
                Optimizer class. Default is :class:`torch.optim.Adam`.
            lr_scheduler : callable or None, optional
                Function that builds a learning-rate scheduler from the optimizer.
            rollout_horizon : int or None, optional
                Steps per forecast in the rollout term. ``None`` means at most
                :data:`~koopman_graph.training.DEFAULT_ROLLOUT_HORIZON` with the default
                loss, and the full window otherwise.
            rollout_start_indices : sequence of int, "tiled", or None, optional
                Snapshots at which these forecasts start. ``None`` covers the window
                with consecutive forecasts under the default loss, and starts at the
                first snapshot only otherwise.
            **optimizer_kwargs
                More arguments for the optimizer.
            """
            super().__init__()
            self.model = model
            if (
                loss_weights is None
                and rollout_horizon is None
                and rollout_start_indices is None
            ):
                # Same rollout plan as GraphKoopmanModel.fit.
                rollout_horizon = DEFAULT_ROLLOUT_HORIZON
                rollout_start_indices = "tiled"
            self.loss_weights = (
                loss_weights if loss_weights is not None else default_loss_weights()
            )
            self.extra_losses = extra_losses
            self.lr = float(lr)
            self._optimizer_cls = optimizer
            self._lr_scheduler_factory = lr_scheduler
            self.rollout_horizon = rollout_horizon
            self.rollout_start_indices = rollout_start_indices
            self._optimizer_kwargs = optimizer_kwargs

        def _step_loss(
            self,
            batch: SnapshotSequence | Sequence[SnapshotSequence],
        ) -> tuple[torch.Tensor, int]:
            """Compute the mean loss of a batch.

            Parameters
            ----------
            batch : SnapshotSequence or sequence of SnapshotSequence
                One window or a list of windows.

            Returns
            -------
            loss : Tensor
                Total training loss, averaged over the windows.
            batch_size : int
                Number of windows, passed to Lightning for logging.
            """
            sequences = _as_sequence_batch(batch)
            breakdowns = [
                compute_training_loss(
                    self.model,
                    sequence,
                    self.loss_weights,
                    extra_losses=self.extra_losses,
                    rollout_horizon=self.rollout_horizon,
                    rollout_start_indices=self.rollout_start_indices,
                )
                for sequence in sequences
            ]
            return mean_training_loss_breakdown(breakdowns).total, len(sequences)

        def training_step(
            self,
            batch: SnapshotSequence | Sequence[SnapshotSequence],
            batch_idx: int,
        ) -> torch.Tensor:
            """Compute the training loss of a batch.

            Parameters
            ----------
            batch : SnapshotSequence or sequence of SnapshotSequence
                One window or a list of windows.
            batch_idx : int
                Not used.

            Returns
            -------
            Tensor
                Loss for the optimizer.
            """
            del batch_idx
            loss, batch_size = self._step_loss(batch)
            self.log(
                "train_loss",
                loss,
                on_step=False,
                on_epoch=True,
                prog_bar=True,
                batch_size=batch_size,
            )
            return loss

        def validation_step(
            self,
            batch: SnapshotSequence | Sequence[SnapshotSequence],
            batch_idx: int,
        ) -> torch.Tensor:
            """Compute the validation loss of a batch.

            Parameters
            ----------
            batch : SnapshotSequence or sequence of SnapshotSequence
                One window or a list of windows.
            batch_idx : int
                Not used.

            Returns
            -------
            Tensor
                Validation loss.
            """
            del batch_idx
            loss, batch_size = self._step_loss(batch)
            self.log(
                "val_loss",
                loss,
                on_step=False,
                on_epoch=True,
                prog_bar=True,
                batch_size=batch_size,
            )
            return loss

        def configure_optimizers(self) -> Optimizer | dict[str, Any]:
            """Create the optimizer and, if requested, the scheduler.

            Returns
            -------
            Optimizer or dict
                The optimizer, or a dictionary with optimizer and scheduler in the form
                that Lightning expects.

            Raises
            ------
            RuntimeError
                If the model still lacks parameters that depend on the graph. The
                optimizer would not train them.
            TypeError
                If the scheduler factory does not return a PyTorch scheduler.
            """
            koopman = getattr(self.model, "koopman", None)
            adaptive = getattr(self.model, "adaptive_topology", None)
            if (adaptive is not None and adaptive.source_embedding is None) or (
                getattr(koopman, "auto_orbits", False)
                and getattr(koopman, "orbit_partition", None) is None
            ):
                msg = (
                    "Models with learn_topology or koopman_auto_orbits create some "
                    "parameters for the first graph they see. Call "
                    "koopman_graph.training.loop.bind_pending_orbit_ties(model, "
                    "[sequence]) before training, or the optimizer misses them."
                )
                raise RuntimeError(msg)
            optim = self._optimizer_cls(
                self.model.parameters(),
                lr=self.lr,
                **self._optimizer_kwargs,
            )
            if self._lr_scheduler_factory is None:
                return optim
            scheduler = self._lr_scheduler_factory(optim)
            if not isinstance(scheduler, LRScheduler):
                msg = "lr_scheduler factory must return a torch LRScheduler"
                raise TypeError(msg)
            return {
                "optimizer": optim,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "interval": "epoch",
                },
            }

        def export_format1_checkpoint(self, path: str | Path) -> None:
            """Save the model as a KoopmanGraph checkpoint.

            Parameters
            ----------
            path : str or Path
                File to write. Load it with
                :meth:`~koopman_graph.model.GraphKoopmanModel.load`.
            """
            from koopman_graph.serialization import save_checkpoint

            # A single .pt file is easier to handle in Trainer hooks than a directory.
            save_checkpoint(self.model, path, format="legacy_pt")

    return KoopmanLightningModule


def __getattr__(name: str) -> Any:
    """Create ``KoopmanLightningModule`` on first use.

    Parameters
    ----------
    name : str
        Name requested from this module.

    Returns
    -------
    object
        The class.

    Raises
    ------
    AttributeError
        If ``name`` is another name.
    """
    global _MODULE_CLS
    if name == "KoopmanLightningModule":
        if _MODULE_CLS is None:
            _MODULE_CLS = _build_koopman_lightning_module()
        return _MODULE_CLS
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)


def __dir__() -> list[str]:
    """Return the names in this module.

    Returns
    -------
    list of str
        Sorted names, including ``KoopmanLightningModule``.
    """
    return sorted({*globals().keys(), *__all__})
