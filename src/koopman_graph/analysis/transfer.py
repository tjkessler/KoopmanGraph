"""Measure how a model trained on one graph forecasts on another.

:func:`~koopman_graph.analysis.evaluate_topology_transfer` trains a graph operator and a
per-node operator on the same data and scores both on a graph with a different number of
nodes. The per-node operator has no coupling between nodes, so the comparison shows
whether the learned coupling carries over to the new graph.

Three settings depend on the number of nodes and cannot be transferred:

* ``self_adaptive``: ``learn_topology="self_adaptive"``
* ``orbit_partition``: explicit orbit ties or ``koopman_auto_orbits``
* ``isotypic``: ``koopman_symmetry="isotypic"``

If the model you pass uses one of them, the evaluation runs without it and lists it in
:attr:`TopologyTransferReport.excluded_configs`.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import torch
from torch import nn

from koopman_graph.data import GraphSnapshotSequence, resolve_sequence
from koopman_graph.model import GraphKoopmanModel
from koopman_graph.model.online_adaptation import freeze_modules

# Smallest reduction in transfer MSE that counts as an advantage.
TRANSFER_ADVANTAGE_EPSILON: float = 1e-6

_SUPPORTED_CONTROLS: frozenset[str] = frozenset({"graph", "pernode"})
# Settings that depend on the number of nodes, as named in reports and errors.
_KNOWN_INCOMPATIBLE: tuple[str, ...] = (
    "self_adaptive",
    "orbit_partition",
    "isotypic",
)
_KNOWN_INCOMPATIBLE_SET: frozenset[str] = frozenset(_KNOWN_INCOMPATIBLE)
_TransferMode = Literal["zero_shot", "finetune_koopman"]

__all__ = [
    "TRANSFER_ADVANTAGE_EPSILON",
    "TopologyTransferReport",
    "evaluate_topology_transfer",
]


@dataclass(frozen=True)
class TopologyTransferReport:
    """Forecast errors on the training graph and on a new graph.

    Attributes
    ----------
    in_dist_mse : dict[str, float]
        Mean squared forecast error on held-out data from the training graph, for each
        operator kind (``"graph"``, ``"pernode"``).
    transfer_mse : dict[str, float]
        Mean squared forecast error on the new graph, for each operator kind.
    transfer_advantage : bool
        ``True`` when the graph operator beats the per-node operator on the new graph by
        more than :data:`TRANSFER_ADVANTAGE_EPSILON`.
    excluded_configs : tuple[str, ...]
        Settings of the model that were left out because they depend on the number of
        nodes: ``"self_adaptive"``, ``"orbit_partition"``, or ``"isotypic"``.
    transfer_mode : {"zero_shot", "finetune_koopman"}
        Whether the operator was used as trained or fine-tuned on the new graph.
    seed : int
        Random seed for initialization and training.
    steps : int
        Number of forecast steps scored.
    """

    in_dist_mse: Mapping[str, float]
    transfer_mse: Mapping[str, float]
    transfer_advantage: bool
    excluded_configs: tuple[str, ...]
    transfer_mode: _TransferMode
    seed: int
    steps: int


def evaluate_topology_transfer(
    model: GraphKoopmanModel,
    train_sequence: GraphSnapshotSequence | Sequence[Any],
    holdout_in_distribution: GraphSnapshotSequence | Sequence[Any],
    holdout_transfer: GraphSnapshotSequence | Sequence[Any],
    *,
    steps: int = 8,
    controls: tuple[str, ...] = ("graph", "pernode"),
    transfer_mode: _TransferMode = "zero_shot",
    seed: int = 0,
    epochs: int = 100,
    lr: float = 5e-3,
    device: str | torch.device = "cpu",
    request_excluded: tuple[str, ...] = (),
    burn_in_timesteps: int = 8,
    finetune_epochs: int = 20,
    finetune_lr: float | None = None,
    **fit_kwargs: Any,
) -> TopologyTransferReport:
    """Compare transfer to a new graph with and without node coupling.

    Trains one model per entry of ``controls`` on ``train_sequence`` and scores it on
    held-out data from the same graph and from a graph with another number of nodes. If
    ``transfer_advantage`` is ``False``, the learned coupling does not help on the new
    graph.

    ``model`` supplies only the architecture. Every operator kind starts from newly
    initialized weights, so weights already in ``model`` are not used.

    ``transfer_mode`` selects how the new graph is used:

    ``zero_shot``
        Score the trained models on the new graph as they are.
    ``finetune_koopman``
        Freeze the encoder and decoder, train the operator on the first
        ``burn_in_timesteps`` snapshots of ``holdout_transfer``, and score the rest.
        Every operator kind gets the same snapshots for fine-tuning.

    The snapshots for fine-tuning and for scoring do not overlap. The error on the
    training graph is measured before fine-tuning.

    ``self_adaptive``, ``orbit_partition``, and ``isotypic`` cannot be transferred. If
    ``model`` uses them, they are left out and listed in
    :attr:`TopologyTransferReport.excluded_configs`. Naming one in ``request_excluded``
    raises an error instead.

    Parameters
    ----------
    model : GraphKoopmanModel
        Model whose encoder, decoder, ``latent_dim``, ``time_step``, and operator
        settings are copied.
    train_sequence : GraphSnapshotSequence or sequence
        Training snapshots on a graph with :math:`N_1` nodes.
    holdout_in_distribution : GraphSnapshotSequence or sequence
        Held-out snapshots on the training graph.
    holdout_transfer : GraphSnapshotSequence or sequence
        Snapshots on a graph with another number of nodes. For ``"finetune_koopman"``
        they must cover ``burn_in_timesteps + steps + 1`` snapshots.
    steps : int, optional
        Number of forecast steps to score, starting from the first snapshot. Default is
        ``8``.
    controls : tuple of str, optional
        Operator kinds to train: ``"pernode"`` and ``"graph"``. Both are needed for the
        comparison. Default is ``("graph", "pernode")``.
    transfer_mode : {"zero_shot", "finetune_koopman"}, optional
        Whether to fine-tune on the new graph. Default is ``"zero_shot"``.
    seed : int, optional
        Random seed for initialization and training. Default is ``0``.
    epochs : int, optional
        Training epochs on the first graph. Default is ``100``.
    lr : float, optional
        Learning rate on the first graph. Default is ``5e-3``.
    device : str or torch.device, optional
        Device for training. Default is ``"cpu"``.
    request_excluded : tuple of str, optional
        Settings that must be transferred. Naming one of the three settings above raises
        an error, because none of them can be. Default is ``()``.
    burn_in_timesteps : int, optional
        Number of snapshots used for fine-tuning, at least 2. Ignored for
        ``"zero_shot"``. Default is ``8``.
    finetune_epochs : int, optional
        Epochs of fine-tuning. Default is ``20``.
    finetune_lr : float or None, optional
        Learning rate of fine-tuning. ``None`` (default) uses ``lr``.
    **fit_kwargs
        Further arguments for :meth:`~koopman_graph.model.GraphKoopmanModel.fit`, used
        in both phases.

    Returns
    -------
    TopologyTransferReport
        Errors per operator kind and whether the graph operator had an advantage.

    Raises
    ------
    ValueError
        If ``steps``, ``controls``, ``transfer_mode``, ``burn_in_timesteps``, or
        ``finetune_epochs`` is invalid, a held-out sequence is too short, or
        ``request_excluded`` is not empty.
    TypeError
        If ``model`` is not a :class:`~koopman_graph.model.GraphKoopmanModel`, or a
        sequence has several node types.
    """
    if not isinstance(model, GraphKoopmanModel):
        msg = (
            "model must be a GraphKoopmanModel architecture template, "
            f"got {type(model).__name__}"
        )
        raise TypeError(msg)
    if steps < 1:
        msg = f"steps must be >= 1, got {steps}"
        raise ValueError(msg)
    if transfer_mode not in ("zero_shot", "finetune_koopman"):
        msg = (
            "transfer_mode must be 'zero_shot' or 'finetune_koopman', "
            f"got {transfer_mode!r}"
        )
        raise ValueError(msg)

    _reject_requested_excluded(request_excluded)
    excluded_configs = _detect_excluded_configs(model)
    control_kinds = _validate_controls(controls)
    subject = next(kind for kind in control_kinds if kind != "pernode")

    train = _as_homogeneous_sequence(train_sequence, name="train_sequence")
    hold_in = _as_homogeneous_sequence(
        holdout_in_distribution, name="holdout_in_distribution"
    )
    hold_xfer = _as_homogeneous_sequence(holdout_transfer, name="holdout_transfer")
    _require_rollout_length(hold_in, steps=steps, name="holdout_in_distribution")

    if transfer_mode == "zero_shot":
        _require_rollout_length(hold_xfer, steps=steps, name="holdout_transfer")
        in_dist_mse, transfer_mse = _run_zero_shot(
            model,
            train,
            hold_in,
            hold_xfer,
            control_kinds=control_kinds,
            steps=steps,
            seed=seed,
            epochs=epochs,
            lr=lr,
            device=device,
            fit_kwargs=fit_kwargs,
        )
    else:
        burn_in, scored = _split_burn_in_and_score(
            hold_xfer,
            burn_in_timesteps=burn_in_timesteps,
            steps=steps,
        )
        resolved_finetune_lr = lr if finetune_lr is None else finetune_lr
        in_dist_mse, transfer_mse = _run_finetune_koopman(
            model,
            train,
            hold_in,
            burn_in,
            scored,
            control_kinds=control_kinds,
            steps=steps,
            seed=seed,
            epochs=epochs,
            lr=lr,
            device=device,
            finetune_epochs=finetune_epochs,
            finetune_lr=resolved_finetune_lr,
            fit_kwargs=fit_kwargs,
        )

    advantage = bool(
        transfer_mse[subject] < transfer_mse["pernode"] - TRANSFER_ADVANTAGE_EPSILON
    )
    return TopologyTransferReport(
        in_dist_mse=in_dist_mse,
        transfer_mse=transfer_mse,
        transfer_advantage=advantage,
        excluded_configs=excluded_configs,
        transfer_mode=transfer_mode,
        seed=seed,
        steps=steps,
    )


def _run_zero_shot(
    template: GraphKoopmanModel,
    train: GraphSnapshotSequence,
    hold_in: GraphSnapshotSequence,
    hold_xfer: GraphSnapshotSequence,
    *,
    control_kinds: tuple[str, ...],
    steps: int,
    seed: int,
    epochs: int,
    lr: float,
    device: str | torch.device,
    fit_kwargs: Mapping[str, Any],
) -> tuple[dict[str, float], dict[str, float]]:
    """Train on the first graph and score both held-out sequences.

    Parameters
    ----------
    template : GraphKoopmanModel
        Model that supplies the architecture.
    train : GraphSnapshotSequence
        Training snapshots.
    hold_in : GraphSnapshotSequence
        Held-out snapshots on the training graph.
    hold_xfer : GraphSnapshotSequence
        Snapshots on the new graph.
    control_kinds : tuple of str
        Operator kinds to train and score.
    steps : int
        Number of forecast steps to score.
    seed : int
        Random seed for initialization and training.
    epochs : int
        Training epochs.
    lr : float
        Learning rate for training.
    device : str or torch.device
        Device for training.
    fit_kwargs : mapping
        Further arguments for ``fit``.

    Returns
    -------
    tuple of dict[str, float]
        Errors on the training graph and on the new graph, by operator kind.
    """
    in_dist_mse: dict[str, float] = {}
    transfer_mse: dict[str, float] = {}
    for kind in control_kinds:
        torch.manual_seed(seed)
        fitted = _build_control_model(template, koopman=kind)
        fitted.fit(train, epochs=epochs, lr=lr, device=device, **fit_kwargs)
        in_dist_mse[kind] = _rollout_mse(fitted, hold_in, steps=steps)
        transfer_mse[kind] = _rollout_mse(fitted, hold_xfer, steps=steps)
    return in_dist_mse, transfer_mse


def _run_finetune_koopman(
    template: GraphKoopmanModel,
    train: GraphSnapshotSequence,
    hold_in: GraphSnapshotSequence,
    burn_in: GraphSnapshotSequence,
    scored: GraphSnapshotSequence,
    *,
    control_kinds: tuple[str, ...],
    steps: int,
    seed: int,
    epochs: int,
    lr: float,
    device: str | torch.device,
    finetune_epochs: int,
    finetune_lr: float,
    fit_kwargs: Mapping[str, Any],
) -> tuple[dict[str, float], dict[str, float]]:
    """Train on the first graph, fine-tune the operator on the second, and score.

    Parameters
    ----------
    template : GraphKoopmanModel
        Model that supplies the architecture.
    train : GraphSnapshotSequence
        Training snapshots.
    hold_in : GraphSnapshotSequence
        Held-out snapshots on the training graph, scored before fine-tuning.
    burn_in : GraphSnapshotSequence
        First snapshots on the new graph, used for fine-tuning.
    scored : GraphSnapshotSequence
        Later snapshots on the new graph, used for scoring.
    control_kinds : tuple of str
        Operator kinds to train and score.
    steps : int
        Number of forecast steps to score.
    seed : int
        Random seed for initialization and training.
    epochs : int
        Training epochs on the first graph.
    lr : float
        Learning rate on the first graph.
    device : str or torch.device
        Device for training.
    finetune_epochs : int
        Epochs of fine-tuning, at least 1.
    finetune_lr : float
        Learning rate of fine-tuning.
    fit_kwargs : mapping
        Further arguments for ``fit``.

    Returns
    -------
    tuple of dict[str, float]
        Errors on the training graph and on the new graph, by operator kind.

    Raises
    ------
    ValueError
        If ``finetune_epochs`` is below 1.
    """
    if finetune_epochs < 1:
        msg = f"finetune_epochs must be >= 1, got {finetune_epochs}"
        raise ValueError(msg)

    in_dist_mse: dict[str, float] = {}
    transfer_mse: dict[str, float] = {}
    for kind in control_kinds:
        torch.manual_seed(seed)
        fitted = _build_control_model(template, koopman=kind)
        fitted.fit(train, epochs=epochs, lr=lr, device=device, **fit_kwargs)
        in_dist_mse[kind] = _rollout_mse(fitted, hold_in, steps=steps)

        freeze_modules((fitted.encoder, fitted.decoder))
        fitted.fit(
            burn_in,
            epochs=finetune_epochs,
            lr=finetune_lr,
            device=device,
            **fit_kwargs,
        )
        transfer_mse[kind] = _rollout_mse(fitted, scored, steps=steps)
    return in_dist_mse, transfer_mse


def _split_burn_in_and_score(
    holdout_transfer: GraphSnapshotSequence,
    *,
    burn_in_timesteps: int,
    steps: int,
) -> tuple[GraphSnapshotSequence, GraphSnapshotSequence]:
    """Split a sequence into snapshots for fine-tuning and for scoring.

    Parameters
    ----------
    holdout_transfer : GraphSnapshotSequence
        Snapshots on the new graph.
    burn_in_timesteps : int
        Number of snapshots for fine-tuning, at least 2.
    steps : int
        Number of forecast steps to score.

    Returns
    -------
    tuple[GraphSnapshotSequence, GraphSnapshotSequence]
        ``(burn_in, scored)``, consecutive and without overlap.

    Raises
    ------
    ValueError
        If ``burn_in_timesteps`` is below 2, or ``holdout_transfer`` has fewer than
        ``burn_in_timesteps + steps + 1`` snapshots.
    """
    if burn_in_timesteps < 2:
        msg = (
            f"burn_in_timesteps must be >= 2 for fine-tune pairs, "
            f"got {burn_in_timesteps}"
        )
        raise ValueError(msg)

    n = len(holdout_transfer)
    need = burn_in_timesteps + steps + 1
    if n < need:
        msg = (
            "holdout_transfer must contain at least "
            "burn_in_timesteps + steps + 1 snapshots for a disjoint scored "
            f"suffix (need {need}, got {n})"
        )
        raise ValueError(msg)

    # The two slices share no snapshot; the length check above keeps both usable.
    burn_in = holdout_transfer.slice(0, burn_in_timesteps)
    scored = holdout_transfer.slice(burn_in_timesteps, n)
    _require_rollout_length(scored, steps=steps, name="scored transfer holdout")
    return burn_in, scored


def _validate_controls(controls: tuple[str, ...]) -> tuple[str, ...]:
    """Check the operator kinds to compare.

    Parameters
    ----------
    controls : tuple of str
        Requested operator kinds. Must include ``"pernode"`` and one other kind.

    Returns
    -------
    tuple of str
        The same kinds.

    Raises
    ------
    ValueError
        If ``controls`` lacks ``"pernode"``, lists no other kind, or contains an unknown
        kind.
    """
    if not controls:
        msg = "controls must be a non-empty tuple of operator kind strings"
        raise ValueError(msg)
    if "pernode" not in controls:
        msg = (
            "controls must include the mandatory 'pernode' control; "
            f"got {controls!r}. Omitting pernode is rejected rather than "
            "silently added so callers cannot hide the control comparison."
        )
        raise ValueError(msg)
    if all(kind == "pernode" for kind in controls):
        msg = (
            "controls must include at least one subject kind besides "
            f"'pernode'; got {controls!r}"
        )
        raise ValueError(msg)
    unknown = sorted({kind for kind in controls if kind not in _SUPPORTED_CONTROLS})
    if unknown:
        supported = ", ".join(sorted(_SUPPORTED_CONTROLS))
        msg = f"unsupported control kind(s) {unknown!r}; supported kinds: {supported}"
        raise ValueError(msg)
    return controls


def _reject_requested_excluded(request_excluded: tuple[str, ...]) -> None:
    """Raise when a setting that cannot be transferred is requested.

    Parameters
    ----------
    request_excluded : tuple of str
        Names of the requested settings.

    Raises
    ------
    ValueError
        If any name is given, whether known or unknown.
    """
    if not request_excluded:
        return
    unknown = sorted(
        {name for name in request_excluded if name not in _KNOWN_INCOMPATIBLE_SET}
    )
    if unknown:
        known = ", ".join(_KNOWN_INCOMPATIBLE)
        msg = (
            f"request_excluded contains unknown name(s) {unknown!r}; "
            f"known incompatible configurations: {known}"
        )
        raise ValueError(msg)
    for name in request_excluded:
        if name in _KNOWN_INCOMPATIBLE_SET:
            msg = (
                f"incompatible configuration {name!r} cannot transfer across "
                f"a change in node count N; omit request_excluded={name!r} "
                "and rely on excluded_configs listing when the setting is "
                "present on the template"
            )
            raise ValueError(msg)


def _detect_excluded_configs(model: GraphKoopmanModel) -> tuple[str, ...]:
    """List the settings of a model that depend on the number of nodes.

    Parameters
    ----------
    model : GraphKoopmanModel
        Model to inspect.

    Returns
    -------
    tuple of str
        Names of the settings, as used in reports.
    """
    found: list[str] = []
    if getattr(model, "learn_topology", None) == "self_adaptive":
        found.append("self_adaptive")

    koopman = getattr(model, "koopman", None)
    isotypic = bool(getattr(koopman, "isotypic_symmetry", False))
    if isotypic:
        # Isotypic models also set auto_orbits; report them only once.
        found.append("isotypic")
    else:
        has_orbit = getattr(koopman, "orbit_partition", None) is not None
        has_auto_orbits = bool(getattr(koopman, "auto_orbits", False))
        if has_orbit or has_auto_orbits:
            found.append("orbit_partition")

    return tuple(name for name in _KNOWN_INCOMPATIBLE if name in found)


def _as_homogeneous_sequence(
    sequence: GraphSnapshotSequence | Sequence[Any],
    *,
    name: str,
) -> GraphSnapshotSequence:
    """Convert the input to a sequence with one node type.

    Parameters
    ----------
    sequence : GraphSnapshotSequence or sequence
        Snapshots, as a sequence object or a list.
    name : str
        Argument name used in the error message.

    Returns
    -------
    GraphSnapshotSequence
        The snapshots as a sequence object.

    Raises
    ------
    TypeError
        If the snapshots have several node types.
    """
    resolved = resolve_sequence(sequence)
    if not isinstance(resolved, GraphSnapshotSequence):
        msg = (
            f"{name} must resolve to GraphSnapshotSequence for topology "
            f"transfer evaluation; got {type(resolved).__name__}"
        )
        raise TypeError(msg)
    return resolved


def _require_rollout_length(
    sequence: GraphSnapshotSequence,
    *,
    steps: int,
    name: str,
) -> None:
    """Check that a sequence is long enough to score ``steps`` steps.

    Parameters
    ----------
    sequence : GraphSnapshotSequence
        Sequence to check.
    steps : int
        Number of forecast steps to score.
    name : str
        Argument name used in the error message.

    Raises
    ------
    ValueError
        If the sequence has fewer than ``steps + 1`` snapshots.
    """
    if len(sequence) < steps + 1:
        msg = (
            f"{name} must contain at least steps + 1 snapshots "
            f"(need {steps + 1}, got {len(sequence)})"
        )
        raise ValueError(msg)


def _build_control_model(
    template: GraphKoopmanModel,
    *,
    koopman: str,
) -> GraphKoopmanModel:
    """Build a newly initialized model with another operator kind.

    Parameters
    ----------
    template : GraphKoopmanModel
        Model that supplies the architecture.
    koopman : str
        Operator kind of the new model.

    Returns
    -------
    GraphKoopmanModel
        Model with new encoder, decoder, and operator weights.
    """
    encoder = copy.deepcopy(template.encoder)
    decoder = copy.deepcopy(template.decoder)
    _reinitialize_parameters(encoder)
    _reinitialize_parameters(decoder)
    return GraphKoopmanModel(
        encoder,
        decoder,
        latent_dim=template.latent_dim,
        time_step=template.time_step,
        dynamics_mode=template.dynamics_mode,
        koopman=koopman,  # type: ignore[arg-type]
        control_dim=template.control_dim,
        control_mode=template.control_mode,
        bilinear_rank=template.bilinear_rank,
        n_delays=template.n_delays,
        physics_dim=template.physics_dim,
        physics_preset=template.physics_preset,
        physics_lifting_fn=template.physics_lifting_fn,
        physics_position=template.physics_position,
        **_operator_options(template, koopman),
    )


def _operator_options(template: GraphKoopmanModel, koopman: str) -> dict[str, Any]:
    """Return the template's operator settings that apply to another kind.

    Parameters
    ----------
    template : GraphKoopmanModel
        Model whose settings are copied.
    koopman : str
        Operator kind of the rebuilt model.

    Returns
    -------
    dict
        Arguments for the operator. Coupling settings are left out for kinds without
        coupling.
    """
    names = {
        "init_mode": "koopman_init_mode",
        "init_scale": "koopman_init_scale",
        "parameterization": "koopman_parameterization",
        "max_spectral_radius": "koopman_max_spectral_radius",
    }
    if koopman in {"graph", "continuous_graph"}:
        names |= {
            "adjacency": "koopman_adjacency",
            "filter_degree": "koopman_filter_degree",
            "sparsity": "koopman_sparsity",
        }
    return {
        argument: getattr(template.koopman, name)
        for name, argument in names.items()
        if hasattr(template.koopman, name)
    }


def _reinitialize_parameters(module: nn.Module) -> None:
    """Call ``reset_parameters`` on every submodule that has it.

    Parameters
    ----------
    module : nn.Module
        Module to reinitialize.

    Raises
    ------
    TypeError
        If a submodule has parameters and no ``reset_parameters``, because it would keep
        trained weights.
    """

    def _reset(sub: nn.Module) -> None:
        """Reset one submodule if it supports it.

        Parameters
        ----------
        sub : nn.Module
            Submodule to reset.

        Raises
        ------
        TypeError
            If it has parameters and cannot be reset.
        """
        reset = getattr(sub, "reset_parameters", None)
        if callable(reset):
            reset()
        elif sub._parameters and not isinstance(
            sub, (nn.ParameterList, nn.ParameterDict)
        ):
            msg = (
                f"{type(sub).__name__} has parameters but no reset_parameters(), so it "
                "would keep the weights of the trained model"
            )
            raise TypeError(msg)

    module.apply(_reset)


@torch.no_grad()
def _rollout_mse(
    model: GraphKoopmanModel,
    sequence: GraphSnapshotSequence,
    *,
    steps: int,
) -> float:
    """Compute the mean squared error of one forecast.

    Parameters
    ----------
    model : GraphKoopmanModel
        Fitted model.
    sequence : GraphSnapshotSequence
        Snapshots, at least ``steps + 1``. The forecast starts from the first.
    steps : int
        Number of forecast steps.

    Returns
    -------
    float
        Mean squared error averaged over the steps.

    Raises
    ------
    ValueError
        If a predicted or observed snapshot has no node features.
    """
    model.eval()
    controls = (
        [sequence.control_at(step) for step in range(steps)]
        if sequence.has_controls
        else None
    )
    preds = model.predict(sequence[0], steps, controls=controls)
    errors: list[torch.Tensor] = []
    for horizon in range(steps):
        target = sequence[horizon + 1].x
        pred = preds[horizon].x
        if pred is None or target is None:
            msg = (
                "rollout MSE requires non-None node features on predictions "
                f"and targets (horizon={horizon + 1})"
            )
            raise ValueError(msg)
        errors.append(torch.mean((pred - target.to(pred.device)) ** 2))
    return float(torch.stack(errors).mean().item())
