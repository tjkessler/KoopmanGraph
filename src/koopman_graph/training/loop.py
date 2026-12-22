"""The training loop behind ``GraphKoopmanModel.fit``."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal, cast

import torch
from torch import Tensor, nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler, ReduceLROnPlateau
from torch_geometric.data import HeteroData

from koopman_graph.data import (
    GraphSnapshotSequence,
    HeteroGraphSnapshotSequence,
    NeighborWindowSampler,
    RolloutStartIndices,
    SnapshotSequence,
    WindowLikeSampler,
    resolve_rollout_start_indices,
    resolve_window_sampler,
)
from koopman_graph.data.hetero_layout import (
    global_relation_edge_indices,
    snapshot_num_nodes_dict,
)
from koopman_graph.graph_utils import snapshot_hyperedge_index
from koopman_graph.nn.heterogeneous import resolve_multiplex_relation_inputs
from koopman_graph.operators import HypergraphKoopmanOperator
from koopman_graph.protocols import TrainableKoopmanModel
from koopman_graph.training.batched_objectives import validate_graph_batching_request
from koopman_graph.training.callbacks import FitCallback
from koopman_graph.training.device import resolve_device, sequence_to_device
from koopman_graph.training.epochs import (
    eval_one_epoch,
    prepare_training_amp,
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
)
from koopman_graph.training.objectives import clear_operator_caches
from koopman_graph.training.schedules import (
    resolve_default_rollout_plan,
    resolve_loss_weights_for_epoch,
)


def _build_fit_history(
    *,
    losses: list[float],
    reconstruction_losses: list[float],
    forward_losses: list[float],
    backward_losses: list[float],
    rollout_losses: list[float],
    eigenvalue_losses: list[float],
    lie_losses: list[float],
    pde_losses: list[float],
    sparsity_losses: list[float],
    worst_case_losses: list[float],
    vamp2_losses: list[float],
    topology_losses: list[float],
    presence_losses: list[float],
    autoencoding_losses: list[float],
    val_losses: list[float] | None,
    val_reconstruction_losses: list[float] | None,
    val_forward_losses: list[float] | None,
    val_backward_losses: list[float] | None,
    val_rollout_losses: list[float] | None,
    val_eigenvalue_losses: list[float] | None,
    val_lie_losses: list[float] | None,
    val_pde_losses: list[float] | None,
    val_sparsity_losses: list[float] | None,
    val_worst_case_losses: list[float] | None,
    val_vamp2_losses: list[float] | None,
    val_topology_losses: list[float] | None,
    val_presence_losses: list[float] | None,
    val_autoencoding_losses: list[float] | None,
    stopped_early: bool,
    best_epoch: int | None,
    best_loss: float | None,
) -> FitHistory:
    """Collect the losses of all epochs in a :class:`FitHistory`.

    Parameters
    ----------
    losses, reconstruction_losses, forward_losses : list of float
        Training losses per epoch.
    backward_losses, rollout_losses, eigenvalue_losses : list of float
        Training losses per epoch.
    lie_losses, pde_losses, sparsity_losses : list of float
        Training losses per epoch.
    worst_case_losses, vamp2_losses, topology_losses : list of float
        Training losses per epoch.
    presence_losses, autoencoding_losses : list of float
        Training losses per epoch.
    val_losses, val_reconstruction_losses, val_forward_losses : list of float or None
        Validation losses per epoch, or ``None`` without validation data.
    val_backward_losses, val_rollout_losses : list of float or None
        Validation losses per epoch, or ``None`` without validation data.
    val_eigenvalue_losses : list of float or None
        Validation losses per epoch, or ``None`` without validation data.
    val_lie_losses, val_pde_losses, val_sparsity_losses : list of float or None
        Validation losses per epoch, or ``None`` without validation data.
    val_worst_case_losses, val_vamp2_losses, val_topology_losses : list of float or None
        Validation losses per epoch, or ``None`` without validation data.
    val_presence_losses, val_autoencoding_losses : list of float or None
        Validation losses per epoch, or ``None`` without validation data.
    stopped_early : bool
        Whether early stopping ended the training.
    best_epoch : int or None
        Best epoch, if recorded.
    best_loss : float or None
        Its loss, if recorded.

    Returns
    -------
    FitHistory
        The history.
    """
    return FitHistory(
        loss=tuple(losses),
        epochs=len(losses),
        reconstruction_loss=tuple(reconstruction_losses),
        forward_loss=tuple(forward_losses),
        backward_loss=tuple(backward_losses),
        rollout_loss=tuple(rollout_losses),
        eigenvalue_loss=tuple(eigenvalue_losses),
        lie_loss=tuple(lie_losses),
        pde_loss=tuple(pde_losses),
        sparsity_loss=tuple(sparsity_losses),
        worst_case_loss=tuple(worst_case_losses),
        vamp2_loss=tuple(vamp2_losses),
        topology_loss=tuple(topology_losses),
        presence_loss=tuple(presence_losses),
        autoencoding_loss=tuple(autoencoding_losses),
        val_loss=None if val_losses is None else tuple(val_losses),
        val_reconstruction_loss=(
            None
            if val_reconstruction_losses is None
            else tuple(val_reconstruction_losses)
        ),
        val_forward_loss=(
            None if val_forward_losses is None else tuple(val_forward_losses)
        ),
        val_backward_loss=(
            None if val_backward_losses is None else tuple(val_backward_losses)
        ),
        val_rollout_loss=(
            None if val_rollout_losses is None else tuple(val_rollout_losses)
        ),
        val_eigenvalue_loss=(
            None if val_eigenvalue_losses is None else tuple(val_eigenvalue_losses)
        ),
        val_lie_loss=None if val_lie_losses is None else tuple(val_lie_losses),
        val_pde_loss=None if val_pde_losses is None else tuple(val_pde_losses),
        val_sparsity_loss=(
            None if val_sparsity_losses is None else tuple(val_sparsity_losses)
        ),
        val_worst_case_loss=(
            None if val_worst_case_losses is None else tuple(val_worst_case_losses)
        ),
        val_vamp2_loss=(None if val_vamp2_losses is None else tuple(val_vamp2_losses)),
        val_topology_loss=(
            None if val_topology_losses is None else tuple(val_topology_losses)
        ),
        val_presence_loss=(
            None if val_presence_losses is None else tuple(val_presence_losses)
        ),
        val_autoencoding_loss=(
            None if val_autoencoding_losses is None else tuple(val_autoencoding_losses)
        ),
        stopped_early=stopped_early,
        best_epoch=best_epoch,
        best_loss=best_loss,
    )


def _validate_identification_fit_request(
    model: TrainableKoopmanModel,
    train_sequences: Sequence[SnapshotSequence],
    identification: object,
    *,
    window_sampler: object | None,
    batch_graphs: bool,
) -> None:
    """Raise an error if the operator cannot be fitted by least squares.

    Parameters
    ----------
    model : TrainableKoopmanModel
        Model to train.
    train_sequences : sequence of SnapshotSequence
        Training trajectories.
    identification : object
        Expected :class:`~koopman_graph.identification.IdentificationConfig`.
    window_sampler : object or None
        Window sampler. Must be ``None``.
    batch_graphs : bool
        Must be ``False``.

    Raises
    ------
    TypeError
        If ``identification`` is not an ``IdentificationConfig``.
    ValueError
        If the operator, the data, or the training options do not support it.
    """
    from koopman_graph.identification import IdentificationConfig
    from koopman_graph.operators import KoopmanOperator

    if not isinstance(identification, IdentificationConfig):
        msg = (
            "identification must be IdentificationConfig or None, got "
            f"{type(identification).__name__}"
        )
        raise TypeError(msg)
    if window_sampler is not None:
        msg = (
            "fit(..., identification=...) does not support windowed sampling; "
            "use full-sequence fit (window_length=None, sampler=None)"
        )
        raise ValueError(msg)
    if batch_graphs:
        msg = (
            "fit(..., identification=...) is mutually exclusive with batch_graphs=True"
        )
        raise ValueError(msg)
    if any(
        isinstance(sequence, HeteroGraphSnapshotSequence)
        for sequence in train_sequences
    ):
        msg = "identification does not support HeteroGraphSnapshotSequence"
        raise ValueError(msg)
    if any(
        getattr(sequence, "allow_node_churn", False) for sequence in train_sequences
    ):
        msg = "identification does not support sequences with allow_node_churn=True"
        raise ValueError(msg)
    kind = getattr(model, "koopman_kind", "pernode")
    if kind not in {"pernode", "graph"}:
        msg = (
            "identification supports koopman='pernode' and koopman='graph', got "
            f"koopman_kind={kind!r}"
        )
        raise ValueError(msg)
    if getattr(model, "dynamics_mode", "discrete") != "discrete":
        msg = "identification requires dynamics_mode='discrete'"
        raise ValueError(msg)
    if getattr(model, "n_delays", 1) != 1:
        msg = (
            "identification does not support delay embeddings "
            f"(n_delays={getattr(model, 'n_delays', None)})"
        )
        raise ValueError(msg)
    if int(getattr(model, "control_dim", 0)) != 0:
        msg = (
            "identification does not support controlled models "
            f"(control_dim={getattr(model, 'control_dim', None)})"
        )
        raise ValueError(msg)
    if getattr(model, "adaptive_topology", None) is not None:
        msg = "identification does not support learned pairwise topology"
        raise ValueError(msg)
    koopman = model.koopman
    if kind == "graph":
        from koopman_graph.identification import require_identifiable_graph_operator

        require_identifiable_graph_operator(koopman)
        if identification.solver not in {"ridge", "alternating"}:
            msg = (
                "graph identification supports solver='ridge' or 'alternating', "
                f"got {identification.solver!r}"
            )
            raise ValueError(msg)
        return
    if not isinstance(koopman, KoopmanOperator):
        msg = (
            "identification currently supports discrete per-node "
            f"KoopmanOperator only, got {type(koopman).__name__}"
        )
        raise ValueError(msg)


def _encode_sequence_latents(
    model: TrainableKoopmanModel,
    sequence: SnapshotSequence,
) -> Tensor:
    """Encode every snapshot of a trajectory.

    Parameters
    ----------
    model : TrainableKoopmanModel
        Model with ``encode_at`` or ``encode``.
    sequence : SnapshotSequence
        Trajectory to encode.

    Returns
    -------
    Tensor
        Latent states with shape ``(T, N, d)``.
    """
    encode_at = getattr(model, "encode_at", None)
    stacked = []
    for index in range(sequence.num_timesteps):
        if encode_at is not None:
            stacked.append(encode_at(sequence, index))
        else:
            stacked.append(model.encode(sequence[index]))
    return torch.stack(stacked, dim=0)


def _observe_callback_encodings(
    callbacks: Sequence[object],
    model: TrainableKoopmanModel,
    sequence: SnapshotSequence,
) -> None:
    """Pass the latent states of a trajectory to the callbacks that ask for them.

    These are the callbacks with a method ``observe_encodings``. The states have shape
    ``(T, N, d)``.

    Parameters
    ----------
    callbacks : sequence of object
        Callbacks of the training.
    model : TrainableKoopmanModel
        Model that encodes.
    sequence : SnapshotSequence
        Trajectory to encode.
    """
    observers = [
        callback
        for callback in callbacks
        if callable(getattr(callback, "observe_encodings", None))
    ]
    if not observers:
        return
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            encodings = _encode_sequence_latents(model, sequence)
    finally:
        model.train(was_training)
    for callback in observers:
        callback.observe_encodings(encodings)


def _measured_nodes(sequence: SnapshotSequence) -> Tensor | None:
    """Return which nodes were present and measured at each time.

    Parameters
    ----------
    sequence : SnapshotSequence
        Trajectory with or without masks.

    Returns
    -------
    Tensor or None
        Boolean mask with shape ``(T, N)``, or ``None`` without masks.
    """
    if not isinstance(sequence, GraphSnapshotSequence) or not (
        sequence.has_presence_masks or sequence.has_observation_masks
    ):
        return None
    return torch.stack(
        [
            sequence.loss_mask_at(step).bool()  # type: ignore[union-attr]
            for step in range(sequence.num_timesteps)
        ]
    )


def _collect_identification_pairs(
    model: TrainableKoopmanModel,
    train_sequences: Sequence[SnapshotSequence],
):
    """Encode the training data as pairs of successive latent states.

    Parameters
    ----------
    model : TrainableKoopmanModel
        Model that encodes.
    train_sequences : sequence of SnapshotSequence
        Trajectories to encode.

    Returns
    -------
    tuple
        All pairs of measured nodes together, the pairs of each trajectory, both as
        :class:`~koopman_graph.identification.LatentPairs`, and for each trajectory
        which nodes were measured, with shape ``(T, N)``, or ``None`` for all.

    Raises
    ------
    ValueError
        If a trajectory has fewer than two snapshots.
    """
    from koopman_graph.identification import LatentPairs

    was_training = model.training
    model.eval()
    per_sequence: list[LatentPairs] = []
    measured: list[Tensor | None] = []
    try:
        with torch.no_grad():
            for sequence in train_sequences:
                if sequence.num_timesteps < 2:
                    msg = "identification requires at least two snapshots"
                    raise ValueError(msg)
                latents = _encode_sequence_latents(model, sequence)
                per_sequence.append(LatentPairs(z_t=latents[:-1], z_next=latents[1:]))
                measured.append(_measured_nodes(sequence))
    finally:
        model.train(was_training)
    joint = [
        (pairs.z_t.flatten(0, 1), pairs.z_next.flatten(0, 1))
        if keep is None
        else (
            pairs.z_t[keep[:-1] & keep[1:]],
            pairs.z_next[keep[:-1] & keep[1:]],
        )
        for pairs, keep in zip(per_sequence, measured, strict=True)
    ]
    return (
        LatentPairs(
            z_t=torch.cat([left for left, _ in joint]),
            z_next=torch.cat([right for _, right in joint]),
        ),
        tuple(per_sequence),
        tuple(measured),
    )


def _run_graph_identification_step(
    model: TrainableKoopmanModel,
    train_sequences: Sequence[SnapshotSequence],
    identification: object,
    *,
    attach_report: bool,
) -> None:
    """Fit all matrices of a graph operator by least squares.

    Parameters
    ----------
    model : TrainableKoopmanModel
        Model with a ``"dense"`` graph operator. It is overwritten.
    train_sequences : sequence of SnapshotSequence
        Training trajectories. Their graphs may differ.
    identification : object
        Settings, of which ``ridge`` is used.
    attach_report : bool
        Whether to store a report on the model.
    """
    from koopman_graph.identification import (
        DEFAULT_IDENTIFICATION_ROLLOUT_HORIZON,
        build_graph_identification_report,
        graph_regression,
        identify_graph_operator,
        require_identifiable_graph_operator,
    )

    koopman = require_identifiable_graph_operator(model.koopman)
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            trajectories = [
                (_encode_sequence_latents(model, sequence), sequence)
                for sequence in train_sequences
                if isinstance(sequence, GraphSnapshotSequence)
            ]
            factors = identify_graph_operator(
                [graph_regression(koopman, *pair) for pair in trajectories],
                ridge=float(getattr(identification, "ridge", 1e-4)),
            )
            for module, factor in zip(
                [koopman._self, *koopman._coupling_factors()], factors, strict=True
            ):
                module.K.copy_(factor)
            if attach_report:
                model.identification_report = (  # type: ignore[attr-defined]
                    build_graph_identification_report(
                        koopman,
                        trajectories,
                        rollout_horizon=DEFAULT_IDENTIFICATION_ROLLOUT_HORIZON,
                    )
                )
    finally:
        model.train(was_training)


def _run_identification_step(
    model: TrainableKoopmanModel,
    train_sequences: Sequence[SnapshotSequence],
    identification: object,
    *,
    attach_report: bool,
) -> None:
    """Fit the operator by least squares on the current latent states.

    Parameters
    ----------
    model : TrainableKoopmanModel
        Model whose operator is overwritten.
    train_sequences : sequence of SnapshotSequence
        Training trajectories.
    identification : object
        The :class:`~koopman_graph.identification.IdentificationConfig`.
    attach_report : bool
        Whether to store a report in ``model.identification_report``.

    Raises
    ------
    ValueError
        If ``identification.gate_resdmd`` is set for a graph operator.
    """
    from koopman_graph.identification import (
        apply_operator_snapshot,
        build_identification_report,
        identify_operator,
    )

    if getattr(model, "koopman_kind", "pernode") == "graph":
        if getattr(identification, "gate_resdmd", False):
            msg = (
                "gate_resdmd=True works for per-node operators only. For a graph "
                "operator, call koopman_graph.analysis.spectral_residuals on the "
                "fitted model."
            )
            raise ValueError(msg)
        _run_graph_identification_step(
            model, train_sequences, identification, attach_report=attach_report
        )
        return
    joint_pairs, per_sequence, measured = _collect_identification_pairs(
        model, train_sequences
    )
    snapshot = identify_operator(joint_pairs, identification)
    apply_operator_snapshot(model.koopman, snapshot)
    if attach_report:
        model.identification_report = build_identification_report(  # type: ignore[attr-defined]
            per_sequence,
            snapshot,
            gate_resdmd=bool(getattr(identification, "gate_resdmd", False)),
            measured=measured,
        )


__all__ = [
    "bind_pending_orbit_ties",
    "eval_one_epoch",
    "prepare_training_amp",
    "resolve_early_stopping_monitor",
    "resolve_lr_scheduler",
    "run_fit_loop",
    "should_stop_early",
    "train_one_epoch",
    "train_windowed_epoch",
]


def resolve_early_stopping_monitor(
    monitor: EarlyStoppingMonitor,
    *,
    has_validation: bool,
) -> Literal["train", "val"]:
    """Decide which loss early stopping watches.

    Parameters
    ----------
    monitor : {"auto", "train", "val"}
        Requested loss.
    has_validation : bool
        Whether there is validation data.

    Returns
    -------
    {"train", "val"}
        Loss to watch.

    Raises
    ------
    ValueError
        If ``monitor="val"`` and there is no validation data.
    """
    if monitor == "auto":
        return "val" if has_validation else "train"
    if monitor == "val" and not has_validation:
        msg = "early_stopping_monitor='val' requires validation_sequence"
        raise ValueError(msg)
    return monitor


def bind_pending_orbit_ties(
    model: nn.Module,
    train_sequences: Sequence[SnapshotSequence],
) -> None:
    """Create parameters that depend on the graph before the optimizer is built.

    These are the matrices of node groups with ``koopman_auto_orbits=True``, which
    follow from the first graph, and the node vectors of
    ``learn_topology="self_adaptive"``, which need the number of nodes. The optimizer
    does not train what is created later.

    Parameters
    ----------
    model : nn.Module
        Model to train.
    train_sequences : sequence of SnapshotSequence
        Training trajectories. The first snapshot supplies the graph. Several edge types
        are merged for one node type, and several node types get separate groups.

    Raises
    ------
    ValueError
        If the groups cannot be determined for this type of data.
    """
    if not train_sequences:
        return
    adaptive = getattr(model, "adaptive_topology", None)
    if adaptive is not None:
        adaptive.set_num_nodes(
            train_sequences[0].num_nodes, device=next(model.parameters()).device
        )
    koopman = getattr(model, "koopman", None)
    ensure = getattr(koopman, "ensure_orbit_binding", None)
    if koopman is None or ensure is None:
        return
    pending_symmetry = bool(getattr(koopman, "auto_orbits", False)) or bool(
        getattr(koopman, "isotypic_symmetry", False)
    )
    if not pending_symmetry:
        return
    if getattr(koopman, "orbit_partition", None) is not None:
        return
    if isinstance(train_sequences[0], HeteroGraphSnapshotSequence):
        snapshot = train_sequences[0][0]
        if not isinstance(snapshot, HeteroData):
            msg = (
                "hetero auto_orbits binding requires HeteroData snapshots; "
                f"got {type(snapshot).__name__}"
            )
            raise ValueError(msg)
        if bool(getattr(koopman, "is_typed", False)):
            typed_ensure = getattr(koopman, "ensure_typed_orbit_binding", None)
            if typed_ensure is None:
                msg = (
                    "typed hetero auto_orbits requires "
                    "ensure_typed_orbit_binding on the Koopman operator"
                )
                raise ValueError(msg)
            node_types = tuple(koopman.node_types)
            edge_types = tuple(koopman.edge_types)
            counts = snapshot_num_nodes_dict(snapshot, node_types)
            banks = global_relation_edge_indices(
                snapshot,
                edge_types,
                node_types,
                num_nodes_dict=counts,
            )
            typed_ensure(banks, counts)
            return
        # Relations are sorted by edge type, as in the encoder, and not named
        # ``r0``, ``r1`` as the operator does by default.
        _x, banks, _weights = resolve_multiplex_relation_inputs(
            snapshot,
            None,
            None,
            num_relations=int(koopman.num_relations),
        )
        nonempty = [bank for bank in banks if bank.numel() > 0]
        if nonempty:
            union = torch.cat(nonempty, dim=1)
        else:
            device = banks[0].device if banks else _x.device
            union = torch.zeros(2, 0, dtype=torch.long, device=device)
        ensure(int(_x.shape[0]), edge_index=union)
        return
    snapshot = train_sequences[0][0]
    if isinstance(snapshot, HeteroData):
        msg = (
            "auto_orbits / orbit binding requires homogeneous Data snapshots; "
            "got HeteroData"
        )
        raise ValueError(msg)
    hyperedges = snapshot_hyperedge_index(snapshot)
    # Hypergraph operators see the hyperedges only, so find the groups from them.
    couples_hyperedges = isinstance(koopman, HypergraphKoopmanOperator)
    ensure(
        int(snapshot.num_nodes),
        edge_index=None if couples_hyperedges else snapshot.edge_index,
        hyperedge_index=hyperedges,
    )


def resolve_lr_scheduler(
    lr_scheduler: LRScheduler | LRSchedulerFactory | None,
    optimizer: Optimizer,
) -> LRScheduler | None:
    """Return the learning-rate scheduler, building it if needed.

    Parameters
    ----------
    lr_scheduler : LRScheduler, callable, or None
        Scheduler, or function that builds one from the optimizer.
    optimizer : Optimizer
        Optimizer for that function.

    Returns
    -------
    LRScheduler or None
        The scheduler, if any.

    Raises
    ------
    ValueError
        If the scheduler belongs to another optimizer, on which it would have no effect
        here, or is a :class:`~torch.optim.lr_scheduler.ReduceLROnPlateau`.
    """
    if lr_scheduler is None:
        return None
    if not isinstance(lr_scheduler, LRScheduler):
        lr_scheduler = lr_scheduler(optimizer)
    if isinstance(lr_scheduler, ReduceLROnPlateau):
        msg = "lr_scheduler cannot be ReduceLROnPlateau, which needs the loss to step"
        raise ValueError(msg)
    if getattr(lr_scheduler, "optimizer", optimizer) is not optimizer:
        msg = (
            "lr_scheduler belongs to another optimizer. Training creates its own, so "
            "pass a function, for example lr_scheduler=lambda opt: StepLR(opt, 30)"
        )
        raise ValueError(msg)
    return lr_scheduler


def should_stop_early(
    *,
    epoch_loss: float,
    best_loss: float,
    epochs_without_improvement: int,
    patience: int,
    min_delta: float,
) -> tuple[bool, float, int]:
    """Update the state of early stopping after an epoch.

    Parameters
    ----------
    epoch_loss : float
        Loss of the epoch.
    best_loss : float
        Lowest loss so far.
    epochs_without_improvement : int
        Epochs since the last improvement.
    patience : int
        Number of such epochs after which to stop.
    min_delta : float
        Smallest decrease that counts as an improvement.

    Returns
    -------
    tuple
        Whether to stop, the lowest loss, and the epochs since the last improvement.
    """
    if epoch_loss < best_loss - min_delta:
        return False, epoch_loss, 0
    updated_count = epochs_without_improvement + 1
    return updated_count >= patience, best_loss, updated_count


def run_fit_loop(
    model: TrainableKoopmanModel,
    train_sequences: Sequence[SnapshotSequence],
    *,
    epochs: int = 100,
    lr: float = 1e-3,
    optimizer: Callable[..., Optimizer] = torch.optim.Adam,
    device: str | torch.device | None = None,
    loss_weights: LossWeights | None = None,
    loss_weight_schedule: LossWeightSchedule | None = None,
    extra_losses: ExtraLosses | None = None,
    rollout_horizon: int | None = None,
    rollout_start_indices: RolloutStartIndices = None,
    rollout_starts_per_epoch: int | None = None,
    rollout_start_seed: int | None = None,
    lr_scheduler: LRScheduler | LRSchedulerFactory | None = None,
    window_length: int | None = None,
    batch_size: int = 8,
    windows_per_epoch: int | None = None,
    window_seed: int | None = None,
    sampler: WindowLikeSampler | None = None,
    max_grad_norm: float | None = None,
    use_amp: bool = False,
    amp_dtype: torch.dtype | None = None,
    early_stopping_patience: int | None = None,
    early_stopping_min_delta: float = 0.0,
    early_stopping_monitor: Literal["train", "val"] = "train",
    val_sequences: Sequence[SnapshotSequence] | None = None,
    restore_best_weights: bool = False,
    checkpoint_path: str | Path | None = None,
    callbacks: Sequence[FitCallback] | None = None,
    batch_graphs: bool = False,
    identification: object | None = None,
    **optimizer_kwargs: Any,
) -> FitHistory:
    """Train a model for several epochs.

    This is the loop behind :meth:`~koopman_graph.model.GraphKoopmanModel.fit`, which
    checks the data first. Call ``fit`` unless you train a model class of your own.

    Each callback is called at the start, after every epoch, and at the end. Best
    weights are restored and checkpoints written before the final call.

    Parameters
    ----------
    model : TrainableKoopmanModel
        Model to train. It must satisfy
        :class:`~koopman_graph.protocols.TrainableKoopmanModel`.
    train_sequences : sequence of GraphSnapshotSequence
        Training trajectories.
    epochs : int, optional
        Number of epochs. Default is ``100``.
    lr : float, optional
        Learning rate. Default is ``1e-3``.
    optimizer : callable, optional
        Optimizer class. Default is :class:`torch.optim.Adam`.
    device : str, torch.device, or None, optional
        Where to train. ``None`` keeps the device of the model. The model stays there
        afterwards.
    loss_weights : LossWeights or None, optional
        Weights of the loss terms. ``None`` uses
        :func:`~koopman_graph.training.default_loss_weights`.
    loss_weight_schedule : callable or None, optional
        Function from the epoch to weights. Replaces ``loss_weights``.
    extra_losses : ExtraLosses or None, optional
        Known equations for the ``lie`` and ``pde`` terms.
    rollout_horizon : int or None, optional
        Steps per forecast in the rollout term. ``None`` means at most
        :data:`~koopman_graph.training.DEFAULT_ROLLOUT_HORIZON` (8) with the default
        loss on whole trajectories, and otherwise the full length of the trajectory or
        window.
    rollout_start_indices : sequence of int, "all", "tiled", or None, optional
        Where these forecasts start. ``"tiled"`` places them one after another. ``None``
        does the same with the default loss on whole trajectories, and otherwise uses
        the first snapshot.
    rollout_starts_per_epoch : int or None, optional
        Number of random starting points per epoch, used instead of
        ``rollout_start_indices``.
    rollout_start_seed : int or None, optional
        Seed of these random points. Epoch ``e`` uses ``rollout_start_seed + e``.
    lr_scheduler : LRScheduler or callable, optional
        Function that builds a scheduler from the optimizer, for example
        ``lambda opt: StepLR(opt, 30)``. An existing scheduler is refused, because
        training creates its own optimizer.
    window_length : int or None, optional
        Train on windows of this many snapshots. ``None`` trains on whole trajectories.
    batch_size : int, optional
        Windows per optimizer step. Default is ``8``.
    windows_per_epoch : int or None, optional
        Largest number of windows per epoch.
    window_seed : int or None, optional
        Seed for shuffling the windows.
    sampler : WindowSampler, NeighborWindowSampler, or None, optional
        Ready-made sampler, used instead of the window options. Its sequences are moved
        to the training device in place. A
        :class:`~koopman_graph.data.NeighborWindowSampler` does not support
        heterogeneous sequences.
    max_grad_norm : float or None, optional
        Largest gradient norm.
    use_amp : bool, optional
        Mixed precision on CUDA. Default is ``False``.
    amp_dtype : torch.dtype or None, optional
        Data type for mixed precision. Default is ``torch.float16``.
    early_stopping_patience : int or None, optional
        Stop after this many epochs without improvement. ``None`` never stops early.
    early_stopping_min_delta : float, optional
        Smallest decrease that counts as an improvement.
    early_stopping_monitor : {"train", "val"}, optional
        Loss to watch. Default is ``"train"``.
    val_sequences : sequence of GraphSnapshotSequence or None, optional
        Validation trajectories.
    restore_best_weights : bool, optional
        Return to the weights of the best epoch at the end.
    checkpoint_path : str, Path, or None, optional
        Save the model with the best weights to this file at the end.
    callbacks : sequence of FitCallback or None, optional
        Hooks called during training.
    batch_graphs : bool, optional
        Compute the one-step prediction of all trajectories in one batch. The loss is
        the same. Default is ``False``.
    identification : IdentificationConfig or None, optional
        Fit the operator by least squares in every epoch and train only the encoder and
        decoder by gradient steps. For ``"dense"`` ``"pernode"`` and ``"graph"``
        operators in discrete time. The report is stored in
        ``model.identification_report``.
    **optimizer_kwargs
        More arguments for the optimizer.

    Returns
    -------
    FitHistory
        Loss per epoch.

    Raises
    ------
    ValueError
        If ``early_stopping_monitor="val"`` without validation data, if options exclude
        each other, if the scheduler is refused, or if the operator does not support
        ``identification``.
    TypeError
        If ``identification`` is not an
        :class:`~koopman_graph.identification.IdentificationConfig`.
    """
    if early_stopping_monitor == "val" and val_sequences is None:
        msg = 'early_stopping_monitor="val" requires val_sequences'
        raise ValueError(msg)
    if sampler is not None and window_length is not None:
        msg = "pass sampler or window_length, not both"
        raise ValueError(msg)
    if batch_graphs and (sampler is not None or window_length is not None):
        msg = "batch_graphs=True is mutually exclusive with window_length and sampler"
        raise ValueError(msg)
    has_hetero_train = any(
        isinstance(sequence, HeteroGraphSnapshotSequence)
        for sequence in train_sequences
    )
    if has_hetero_train and isinstance(sampler, NeighborWindowSampler):
        msg = (
            "NeighborWindowSampler is homogeneous-only; "
            "HeteroGraphSnapshotSequence windowed fit requires WindowSampler "
            "or window_length=... (not neighbor-subgraph sampling)"
        )
        raise ValueError(msg)

    # Imported here because serialization imports this package.
    from koopman_graph.serialization import (
        build_model_config,
        save_checkpoint,
        snapshot_state_dict,
    )

    module = cast(nn.Module, model)
    train_device = resolve_device(model, device)
    module.to(train_device)
    train_sequences = [
        sequence_to_device(sequence, train_device) for sequence in train_sequences
    ]
    if val_sequences is not None:
        val_sequences = [
            sequence_to_device(sequence, train_device) for sequence in val_sequences
        ]

    if batch_graphs:
        validate_graph_batching_request(model, train_sequences)
        if val_sequences is not None:
            validate_graph_batching_request(model, val_sequences)

    # Parameters created after the optimizer would not be trained.
    bind_pending_orbit_ties(module, train_sequences)

    if sampler is not None:
        sampler.sequences = [
            sequence_to_device(sequence, train_device) for sequence in sampler.sequences
        ]
    window_sampler = resolve_window_sampler(
        train_sequences,
        window_length=window_length,
        batch_size=batch_size,
        windows_per_epoch=windows_per_epoch,
        window_seed=window_seed,
        sampler=sampler,
        distributed=False,
    )
    if checkpoint_path is not None:
        # Refuse a model that cannot be saved now, not after training.
        build_model_config(model)  # type: ignore[arg-type]
    rollout_horizon, rollout_start_indices = resolve_default_rollout_plan(
        train_sequences,
        val_sequences,
        loss_weights=loss_weights,
        loss_weight_schedule=loss_weight_schedule,
        rollout_horizon=rollout_horizon,
        rollout_start_indices=rollout_start_indices,
        rollout_starts_per_epoch=rollout_starts_per_epoch,
        windowed=window_sampler is not None,
    )
    # ``spectrum()`` warns if no epoch tied K to the data.
    operator_identified = identification is not None
    if identification is not None:
        _validate_identification_fit_request(
            model,
            train_sequences,
            identification,
            window_sampler=window_sampler,
            batch_graphs=batch_graphs,
        )
        koopman_ids = {id(parameter) for parameter in model.koopman.parameters()}
        trainable = [
            parameter
            for parameter in module.parameters()
            if parameter.requires_grad and id(parameter) not in koopman_ids
        ]
        if trainable:
            optim: Optimizer | None = optimizer(trainable, lr=lr, **optimizer_kwargs)
        else:
            if lr_scheduler is not None:
                msg = (
                    "identification fit with no trainable encoder/decoder "
                    "parameters cannot use lr_scheduler"
                )
                raise ValueError(msg)
            optim = None
    else:
        model.identification_report = None  # type: ignore[attr-defined]
        optim = optimizer(module.parameters(), lr=lr, **optimizer_kwargs)
    scheduler = None if optim is None else resolve_lr_scheduler(lr_scheduler, optim)
    amp_enabled, resolved_amp_dtype, grad_scaler = prepare_training_amp(
        use_amp,
        train_device,
        amp_dtype,
    )
    # The scaler is shared by all epochs, so its state is kept.
    amp_kwargs = {
        "use_amp": amp_enabled,
        "amp_dtype": resolved_amp_dtype,
        "grad_scaler": grad_scaler,
    }
    losses: list[float] = []
    reconstruction_losses: list[float] = []
    forward_losses: list[float] = []
    backward_losses: list[float] = []
    rollout_losses: list[float] = []
    eigenvalue_losses: list[float] = []
    lie_losses: list[float] = []
    pde_losses: list[float] = []
    sparsity_losses: list[float] = []
    worst_case_losses: list[float] = []
    vamp2_losses: list[float] = []
    topology_losses: list[float] = []
    presence_losses: list[float] = []
    autoencoding_losses: list[float] = []
    val_losses: list[float] | None = [] if val_sequences is not None else None
    val_reconstruction_losses: list[float] | None = (
        [] if val_sequences is not None else None
    )
    val_forward_losses: list[float] | None = [] if val_sequences is not None else None
    val_backward_losses: list[float] | None = [] if val_sequences is not None else None
    val_rollout_losses: list[float] | None = [] if val_sequences is not None else None
    val_eigenvalue_losses: list[float] | None = (
        [] if val_sequences is not None else None
    )
    val_lie_losses: list[float] | None = [] if val_sequences is not None else None
    val_pde_losses: list[float] | None = [] if val_sequences is not None else None
    val_sparsity_losses: list[float] | None = [] if val_sequences is not None else None
    val_worst_case_losses: list[float] | None = (
        [] if val_sequences is not None else None
    )
    val_vamp2_losses: list[float] | None = [] if val_sequences is not None else None
    val_topology_losses: list[float] | None = [] if val_sequences is not None else None
    val_presence_losses: list[float] | None = [] if val_sequences is not None else None
    val_autoencoding_losses: list[float] | None = (
        [] if val_sequences is not None else None
    )
    best_loss_for_stop = float("inf")
    best_loss: float | None = None
    best_epoch: int | None = None
    best_state_dict: dict[str, Tensor] | None = None
    track_best = restore_best_weights or checkpoint_path is not None
    epochs_without_improvement = 0
    stopped_early = False
    active_callbacks: Sequence[FitCallback] = () if callbacks is None else callbacks
    fit_kwargs: dict[str, Any] = {
        "epochs": epochs,
        "lr": lr,
        "device": train_device,
        "loss_weights": loss_weights,
        "loss_weight_schedule": loss_weight_schedule,
        "extra_losses": extra_losses,
        "rollout_horizon": rollout_horizon,
        "window_length": window_length,
        "batch_size": batch_size,
        "max_grad_norm": max_grad_norm,
        "use_amp": use_amp,
        "early_stopping_patience": early_stopping_patience,
        "early_stopping_min_delta": early_stopping_min_delta,
        "early_stopping_monitor": early_stopping_monitor,
        "restore_best_weights": restore_best_weights,
        "checkpoint_path": checkpoint_path,
        "has_val_sequences": val_sequences is not None,
        "batch_graphs": batch_graphs,
        "identification": identification is not None,
    }
    for callback in active_callbacks:
        callback.on_fit_start(model=model, fit_kwargs=fit_kwargs)

    # The training loss of a full-batch epoch belongs to the weights before its update.
    keep_weights_before_update = (
        track_best and early_stopping_monitor != "val" and window_sampler is None
    )
    for epoch in range(epochs):
        if identification is not None:
            _run_identification_step(
                model,
                train_sequences,
                identification,
                attach_report=False,
            )
        epoch_weights = resolve_loss_weights_for_epoch(
            epoch,
            loss_weights=loss_weights,
            loss_weight_schedule=loss_weight_schedule,
        )
        operator_identified = (
            operator_identified or epoch_weights.constrains_latent_dynamics
        )
        epoch_rollout_starts: list[int] | Literal["tiled"] | None = None
        if window_sampler is None:
            if rollout_start_indices == "tiled":
                epoch_rollout_starts = "tiled"
            else:
                epoch_rollout_starts = resolve_rollout_start_indices(
                    train_sequences[0],
                    horizon=(
                        train_sequences[0].num_timesteps - 1
                        if rollout_horizon is None
                        else rollout_horizon
                    ),
                    rollout_start_indices=rollout_start_indices,
                    rollout_starts_per_epoch=rollout_starts_per_epoch,
                    rollout_start_seed=rollout_start_seed,
                    epoch=epoch,
                )
            if keep_weights_before_update:
                measured_state_dict = snapshot_state_dict(module)
            if optim is None:
                breakdown = eval_one_epoch(
                    model,
                    train_sequences,
                    epoch_weights,
                    extra_losses=extra_losses,
                    rollout_horizon=rollout_horizon,
                    rollout_start_indices=epoch_rollout_starts,
                    batch_graphs=batch_graphs,
                )
            else:
                breakdown = train_one_epoch(
                    model,
                    train_sequences,
                    optim,
                    epoch_weights,
                    extra_losses=extra_losses,
                    max_grad_norm=max_grad_norm,
                    rollout_horizon=rollout_horizon,
                    rollout_start_indices=epoch_rollout_starts,
                    batch_graphs=batch_graphs,
                    **amp_kwargs,
                )
        else:
            if optim is None:
                msg = "windowed fit requires trainable parameters"
                raise ValueError(msg)
            breakdown = train_windowed_epoch(
                model,
                window_sampler,
                optim,
                epoch_weights,
                extra_losses=extra_losses,
                epoch=epoch,
                max_grad_norm=max_grad_norm,
                rollout_horizon=rollout_horizon,
                rollout_start_indices=rollout_start_indices,
                rollout_starts_per_epoch=rollout_starts_per_epoch,
                rollout_start_seed=rollout_start_seed,
                **amp_kwargs,
            )
        if scheduler is not None:
            scheduler.step()

        term_values = breakdown.to_floats()
        losses.append(term_values["total"])
        reconstruction_losses.append(term_values["reconstruction"])
        forward_losses.append(term_values["forward"])
        backward_losses.append(term_values["backward"])
        rollout_losses.append(term_values["rollout"])
        eigenvalue_losses.append(term_values["eigenvalue"])
        lie_losses.append(term_values["lie"])
        pde_losses.append(term_values["pde"])
        sparsity_losses.append(term_values["sparsity"])
        worst_case_losses.append(term_values["worst_case"])
        vamp2_losses.append(term_values["vamp2"])
        topology_losses.append(term_values["topology"])
        presence_losses.append(term_values["presence"])
        autoencoding_losses.append(term_values["autoencoding"])

        monitored_loss = term_values["total"]
        epoch_val_breakdown = None
        if val_sequences is not None:
            epoch_val_breakdown = eval_one_epoch(
                model,
                val_sequences,
                epoch_weights,
                extra_losses=extra_losses,
                rollout_horizon=rollout_horizon,
                rollout_start_indices=epoch_rollout_starts,
                batch_graphs=batch_graphs,
            )
            val_terms = epoch_val_breakdown.to_floats()
            assert val_losses is not None
            assert val_reconstruction_losses is not None
            assert val_forward_losses is not None
            assert val_backward_losses is not None
            assert val_rollout_losses is not None
            assert val_eigenvalue_losses is not None
            assert val_lie_losses is not None
            assert val_pde_losses is not None
            assert val_sparsity_losses is not None
            assert val_worst_case_losses is not None
            assert val_vamp2_losses is not None
            assert val_topology_losses is not None
            assert val_presence_losses is not None
            assert val_autoencoding_losses is not None
            val_losses.append(val_terms["total"])
            val_reconstruction_losses.append(val_terms["reconstruction"])
            val_forward_losses.append(val_terms["forward"])
            val_backward_losses.append(val_terms["backward"])
            val_rollout_losses.append(val_terms["rollout"])
            val_eigenvalue_losses.append(val_terms["eigenvalue"])
            val_lie_losses.append(val_terms["lie"])
            val_pde_losses.append(val_terms["pde"])
            val_sparsity_losses.append(val_terms["sparsity"])
            val_worst_case_losses.append(val_terms["worst_case"])
            val_vamp2_losses.append(val_terms["vamp2"])
            val_topology_losses.append(val_terms["topology"])
            val_presence_losses.append(val_terms["presence"])
            val_autoencoding_losses.append(val_terms["autoencoding"])
            if early_stopping_monitor == "val":
                monitored_loss = val_terms["total"]

        if track_best and (best_loss is None or monitored_loss < best_loss):
            best_loss = monitored_loss
            best_epoch = epoch
            best_state_dict = (
                measured_state_dict
                if keep_weights_before_update
                else snapshot_state_dict(module)
            )

        if active_callbacks:
            history_so_far = _build_fit_history(
                losses=losses,
                reconstruction_losses=reconstruction_losses,
                forward_losses=forward_losses,
                backward_losses=backward_losses,
                rollout_losses=rollout_losses,
                eigenvalue_losses=eigenvalue_losses,
                lie_losses=lie_losses,
                pde_losses=pde_losses,
                sparsity_losses=sparsity_losses,
                worst_case_losses=worst_case_losses,
                vamp2_losses=vamp2_losses,
                topology_losses=topology_losses,
                presence_losses=presence_losses,
                autoencoding_losses=autoencoding_losses,
                val_losses=val_losses,
                val_reconstruction_losses=val_reconstruction_losses,
                val_forward_losses=val_forward_losses,
                val_backward_losses=val_backward_losses,
                val_rollout_losses=val_rollout_losses,
                val_eigenvalue_losses=val_eigenvalue_losses,
                val_lie_losses=val_lie_losses,
                val_pde_losses=val_pde_losses,
                val_sparsity_losses=val_sparsity_losses,
                val_worst_case_losses=val_worst_case_losses,
                val_vamp2_losses=val_vamp2_losses,
                val_topology_losses=val_topology_losses,
                val_presence_losses=val_presence_losses,
                val_autoencoding_losses=val_autoencoding_losses,
                stopped_early=False,
                best_epoch=best_epoch,
                best_loss=best_loss,
            )
            _observe_callback_encodings(active_callbacks, model, train_sequences[0])
            for callback in active_callbacks:
                callback.on_epoch_end(
                    epoch=epoch,
                    train_breakdown=breakdown,
                    val_breakdown=epoch_val_breakdown,
                    history_so_far=history_so_far,
                )

        if early_stopping_patience is not None:
            stop, best_loss_for_stop, epochs_without_improvement = should_stop_early(
                epoch_loss=monitored_loss,
                best_loss=best_loss_for_stop,
                epochs_without_improvement=epochs_without_improvement,
                patience=early_stopping_patience,
                min_delta=early_stopping_min_delta,
            )
            if stop:
                stopped_early = True
                break

    if track_best and best_state_dict is not None:
        last_state_dict: dict[str, Tensor] | None = None
        if not restore_best_weights:
            last_state_dict = snapshot_state_dict(module)
        module.load_state_dict(best_state_dict)
        if checkpoint_path is not None:
            # A single ``.pt`` file, not a directory.
            save_checkpoint(
                model,  # type: ignore[arg-type]
                checkpoint_path,
                format="legacy_pt",
            )
        if not restore_best_weights and last_state_dict is not None:
            module.load_state_dict(last_state_dict)

    if identification is not None:
        _run_identification_step(
            model,
            train_sequences,
            identification,
            attach_report=True,
        )

    model.operator_identified = operator_identified  # type: ignore[attr-defined]
    history = _build_fit_history(
        losses=losses,
        reconstruction_losses=reconstruction_losses,
        forward_losses=forward_losses,
        backward_losses=backward_losses,
        rollout_losses=rollout_losses,
        eigenvalue_losses=eigenvalue_losses,
        lie_losses=lie_losses,
        pde_losses=pde_losses,
        sparsity_losses=sparsity_losses,
        worst_case_losses=worst_case_losses,
        vamp2_losses=vamp2_losses,
        topology_losses=topology_losses,
        presence_losses=presence_losses,
        autoencoding_losses=autoencoding_losses,
        val_losses=val_losses,
        val_reconstruction_losses=val_reconstruction_losses,
        val_forward_losses=val_forward_losses,
        val_backward_losses=val_backward_losses,
        val_rollout_losses=val_rollout_losses,
        val_eigenvalue_losses=val_eigenvalue_losses,
        val_lie_losses=val_lie_losses,
        val_pde_losses=val_pde_losses,
        val_sparsity_losses=val_sparsity_losses,
        val_worst_case_losses=val_worst_case_losses,
        val_vamp2_losses=val_vamp2_losses,
        val_topology_losses=val_topology_losses,
        val_presence_losses=val_presence_losses,
        val_autoencoding_losses=val_autoencoding_losses,
        stopped_early=stopped_early,
        best_epoch=best_epoch,
        best_loss=best_loss,
    )
    for callback in active_callbacks:
        callback.on_fit_end(history=history)
    # Stored matrices keep the last autograd graph, which blocks ``deepcopy``.
    clear_operator_caches(model.koopman)
    return history
