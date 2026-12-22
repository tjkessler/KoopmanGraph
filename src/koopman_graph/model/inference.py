"""Forecasting, evaluation, and spectrum of a trained model."""

from __future__ import annotations

import warnings
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor, nn
from torch_geometric.data import Data, HeteroData

from koopman_graph.data import (
    GraphSnapshotSequence,
    HeteroGraphSnapshotSequence,
    SnapshotSequence,
    resolve_sequence,
)
from koopman_graph.graph_utils import (
    autoregressive_latent_rollout,
    hold_last_topology_at,
    pack_rollout_snapshots,
    snapshot_hyperedge_index,
    snapshot_hyperedge_weight,
)
from koopman_graph.metrics import (
    EvaluationResult,
    _dense_pernode_discrete_k,
    _encode_invariance_latents,
    evaluate_forecast,
)
from koopman_graph.operators import (
    ContinuousGraphKoopmanOperator,
    ContinuousHeteroGraphKoopmanOperator,
    GraphKoopmanOperator,
    HeteroGraphKoopmanOperator,
    HypergraphKoopmanOperator,
)
from koopman_graph.operators.contract import KoopmanOperatorContract
from koopman_graph.operators.stochastic import suspend_process_noise
from koopman_graph.spectrum_types import (
    KoopmanSpectrum,
    compute_generator_spectrum,
    compute_spectrum,
    discrete_spectrum_at_delta_t,
    discretize_generator_spectrum,
)

from .timing import resolve_time_increments, validate_uniform_discrete_increments
from .validation import validate_controls

if TYPE_CHECKING:
    from koopman_graph.identification import SubspaceInvarianceReport


class UnidentifiedSpectrumWarning(UserWarning):
    """Training did not determine the eigenvalues of ``K``.

    :meth:`~koopman_graph.model.GraphKoopmanModel.spectrum` warns when the last ``fit``
    had no forward, backward, rollout, or Lie term. One-step predictions stay the same
    when the latent coordinates are changed by any invertible matrix and ``K`` is
    changed to match, so the reported eigenvalues say nothing about the data. Refit with
    the default loss.
    """


def warn_if_spectrum_unidentified(model: object, *, stacklevel: int = 3) -> None:
    """Warn when the last ``fit`` left the eigenvalues undetermined.

    Parameters
    ----------
    model : object
        The model. Untrained and loaded models do not warn.
    stacklevel : int, optional
        Stack level for the warning. Default is ``3``.
    """
    if getattr(model, "operator_identified", None) is not False:
        return
    warnings.warn(
        "The last fit() trained on one-step prediction without a forward, "
        "backward, rollout, or Lie term, so the eigenvalues of K are not "
        "determined by the data. Refit with the default objective "
        "(loss_weights=None) or add a forward or rollout weight before "
        "interpreting the spectrum.",
        UnidentifiedSpectrumWarning,
        stacklevel=stacklevel,
    )


EncodeRolloutOriginFn = Callable[
    ...,
    tuple[Tensor, Tensor, Tensor | None],
]


def compute_model_spectrum(
    koopman: KoopmanOperatorContract,
    *,
    uses_graph_koopman: bool,
    is_continuous: bool,
    time_step: float,
    delta_t: float | None = None,
    edge_index: Tensor | None = None,
    num_nodes: int | None = None,
    edge_weight: Tensor | None = None,
    uses_hypergraph_koopman: bool = False,
    uses_continuous_graph_koopman: bool = False,
    uses_hetero_koopman: bool = False,
    uses_continuous_hetero_koopman: bool = False,
    hyperedge_index: Tensor | None = None,
    hyperedge_weight: Tensor | None = None,
    edge_indices: Sequence[Tensor] | None = None,
    edge_weights: Sequence[Tensor | None] | None = None,
    num_nodes_dict: Mapping[str, int] | None = None,
) -> KoopmanSpectrum:
    """Compute the spectrum of the model's operator.

    Parameters
    ----------
    koopman : KoopmanOperatorContract
        The operator.
    uses_graph_koopman : bool
        Whether it is a :class:`~koopman_graph.operators.GraphKoopmanOperator`.
    is_continuous : bool
        Whether the model is continuous in time.
    time_step : float
        Time per step, for the rates of discrete models.
    delta_t : float or None, optional
        For continuous models, the interval of the step map to analyze. ``None``
        analyzes the generator.
    edge_index, num_nodes, edge_weight
        Graph, required for graph operators.
    uses_hypergraph_koopman : bool, optional
        Whether it is a :class:`~koopman_graph.operators.HypergraphKoopmanOperator`.
    uses_continuous_graph_koopman : bool, optional
        Whether it is a
        :class:`~koopman_graph.operators.ContinuousGraphKoopmanOperator`.
    uses_hetero_koopman : bool, optional
        Whether it is a discrete or continuous operator with several edge types.
    uses_continuous_hetero_koopman : bool, optional
        Whether it is the continuous one of these.
    hyperedge_index, hyperedge_weight
        Hyperedges, required for hypergraph operators.
    edge_indices, edge_weights, num_nodes_dict
        Edges per relation and nodes per type, required for operators with several edge
        types.

    Returns
    -------
    KoopmanSpectrum
        Eigenvalues, eigenvectors, and rates, slowest-decaying mode first.

    Raises
    ------
    ValueError
        If the operator needs a graph and none was given, or its parameterization is
        ``"auxiliary_spectral"``.
    """
    if uses_continuous_hetero_koopman:
        if edge_indices is None or num_nodes is None:
            msg = (
                "edge_indices and num_nodes are required for "
                "GraphKoopmanModel.spectrum when koopman='hetero_graph' with "
                "dynamics_mode='continuous' (topology-coupled effective "
                "generator); the per-node contract matrix L_self is not a "
                "substitute"
            )
            raise ValueError(msg)
        assert isinstance(koopman, ContinuousHeteroGraphKoopmanOperator)
        generator = koopman.spectrum(
            edge_indices,
            num_nodes,
            edge_weights=edge_weights,
            num_nodes_dict=num_nodes_dict,
        )
        if delta_t is None:
            return generator
        return discretize_generator_spectrum(generator, delta_t)
    if uses_hetero_koopman:
        if edge_indices is None or num_nodes is None:
            msg = (
                "edge_indices and num_nodes are required for "
                "GraphKoopmanModel.spectrum when koopman='hetero_graph' "
                "(topology-coupled effective operator); the per-node "
                "contract matrix K_self is not a substitute"
            )
            raise ValueError(msg)
        assert isinstance(koopman, HeteroGraphKoopmanOperator)
        return koopman.spectrum(
            edge_indices,
            num_nodes,
            edge_weights=edge_weights,
            time_step=time_step,
            num_nodes_dict=num_nodes_dict,
        )
    if uses_continuous_graph_koopman:
        if edge_index is None or num_nodes is None:
            msg = (
                "edge_index and num_nodes are required for "
                "GraphKoopmanModel.spectrum when koopman='continuous_graph' "
                "(topology-coupled effective generator); the per-node "
                "contract matrix L_self is not a substitute"
            )
            raise ValueError(msg)
        assert isinstance(koopman, ContinuousGraphKoopmanOperator)
        generator = koopman.spectrum(
            edge_index,
            num_nodes,
            edge_weight=edge_weight,
        )
        if delta_t is None:
            return generator
        return discretize_generator_spectrum(generator, delta_t)
    if uses_hypergraph_koopman:
        if hyperedge_index is None or num_nodes is None:
            msg = (
                "hyperedge_index and num_nodes are required for "
                "GraphKoopmanModel.spectrum when koopman='hypergraph' "
                "(topology-coupled effective operator); the per-node "
                "contract matrix K_self is not a substitute"
            )
            raise ValueError(msg)
        assert isinstance(koopman, HypergraphKoopmanOperator)
        return koopman.spectrum(
            hyperedge_index,
            num_nodes,
            hyperedge_weight=hyperedge_weight,
            time_step=time_step,
        )
    if uses_graph_koopman:
        if edge_index is None or num_nodes is None:
            msg = (
                "edge_index and num_nodes are required for "
                "GraphKoopmanModel.spectrum when koopman='graph' "
                "(topology-coupled effective operator); the per-node "
                "contract matrix K_self is not a substitute"
            )
            raise ValueError(msg)
        assert isinstance(koopman, GraphKoopmanOperator)
        return koopman.spectrum(
            edge_index,
            num_nodes,
            edge_weight=edge_weight,
            time_step=time_step,
        )
    if is_continuous:
        if koopman.parameterization == "auxiliary_spectral":
            msg = (
                "GraphKoopmanModel.spectrum is unavailable for "
                "koopman_parameterization='auxiliary_spectral' (state-dependent "
                "generator); use model.koopman.generator_at(z) / "
                "instantaneous_spectrum(z), or compute_generator_spectrum on "
                "a frozen L(z)"
            )
            raise ValueError(msg)
        if delta_t is None:
            return compute_generator_spectrum(koopman.matrix)
        return discrete_spectrum_at_delta_t(koopman.matrix, delta_t)
    return compute_spectrum(koopman.matrix, time_step)


def resolve_future_presence_at(
    future_presence: Tensor | Sequence[Tensor] | None,
    *,
    steps: int,
    num_nodes: int,
) -> Callable[[int], Tensor | None] | None:
    """Return a function that gives the present nodes at each forecast step.

    Parameters
    ----------
    future_presence : Tensor, sequence of Tensor, or None
        Present nodes, as a tensor ``(steps, num_nodes)`` or one mask ``(num_nodes,)``
        per step. ``None`` means that all nodes are present.
    steps : int
        Number of forecast steps.
    num_nodes : int
        Number of nodes, present or not.

    Returns
    -------
    callable or None
        Function from the step to a mask, or ``None``.

    Raises
    ------
    ValueError
        If shapes or lengths do not match.
    """
    if future_presence is None:
        return None
    if isinstance(future_presence, Tensor):
        if future_presence.ndim != 2 or future_presence.shape != (steps, num_nodes):
            msg = (
                "future_presence tensor must have shape "
                f"(steps={steps}, num_nodes={num_nodes}), "
                f"got {tuple(future_presence.shape)}"
            )
            raise ValueError(msg)
        schedule = future_presence.bool()

        def _presence_at(step: int) -> Tensor:
            return schedule[step]

        return _presence_at

    if len(future_presence) != steps:
        msg = (
            f"future_presence length {len(future_presence)} does not match "
            f"steps={steps}"
        )
        raise ValueError(msg)
    masks = []
    for index, mask in enumerate(future_presence):
        if mask.ndim != 1 or int(mask.shape[0]) != num_nodes:
            msg = (
                f"future_presence[{index}] must have shape ({num_nodes},), "
                f"got {tuple(mask.shape)}"
            )
            raise ValueError(msg)
        masks.append(mask.bool())

    def _presence_at_seq(step: int) -> Tensor:
        """Return the present nodes at one step.

        Parameters
        ----------
        step : int
            Step, counted from zero.

        Returns
        -------
        Tensor
            Boolean mask with shape ``(num_nodes,)``.
        """
        return masks[step]

    return _presence_at_seq


def latent_decode_rollout(
    koopman: KoopmanOperatorContract,
    decoder: nn.Module,
    encode_rollout_origin: EncodeRolloutOriginFn,
    *,
    x_or_data: Tensor | Data,
    steps: int,
    control_dim: int,
    default_delta_t: float,
    edge_index: Tensor | None = None,
    edge_weight: Tensor | None = None,
    controls: Sequence[Tensor] | None = None,
    future_topologies: Sequence[Data] | None = None,
    future_presence: Tensor | Sequence[Tensor] | None = None,
    step_deltas: Sequence[float] | Sequence[Tensor] | None = None,
    history: Sequence[Data] | None = None,
    hyperedge_index: Tensor | None = None,
    hyperedge_weight: Tensor | None = None,
    topology_policy: str = "auto",
    topology_model: nn.Module | None = None,
    parameters: Sequence[Tensor] | None = None,
) -> list[tuple[Tensor, Tensor, Tensor | None]]:
    """Encode once, then repeat the linear step and decode after each one.

    Parameters
    ----------
    koopman, decoder : nn.Module
        Operator and decoder of the model.
    encode_rollout_origin : callable
        Same signature as
        :meth:`~koopman_graph.model.GraphKoopmanModel.encode_rollout_origin`.
    x_or_data : Tensor or Data
        Snapshot or node features at the start.
    steps : int
        Number of steps, at least 1.
    control_dim : int
        Number of control inputs of the model.
    default_delta_t : float
        Interval of each step when ``step_deltas`` is omitted.
    edge_index, edge_weight, controls, future_topologies, step_deltas, history
        As in :meth:`~koopman_graph.model.GraphKoopmanModel.predict` and ``predict_at``.
    future_presence : Tensor, sequence of Tensor, or None, optional
        Which nodes are present at each step; see :func:`resolve_future_presence_at`.
        Absent nodes keep their last state.
    hyperedge_index, hyperedge_weight
        Hyperedges for hypergraph operators. Read from ``x_or_data`` when omitted.
    topology_policy : {"auto", "recursive", "hold_last"}, optional
        Source of future edges when ``future_topologies`` is not given. ``"auto"``
        (default) uses predicted edges if ``topology_model`` was built for it, and
        otherwise keeps the last known ones.
    topology_model : nn.Module or None, optional
        Model that predicts edges. ``None`` keeps the last known ones.
    parameters : sequence of Tensor or None, optional
        One operating condition per step, for ``koopman="parametric"``.

    Returns
    -------
    list of tuple
        For each step: decoded features, ``edge_index``, and ``edge_weight`` or
        ``None``.

    Raises
    ------
    ValueError
        If ``steps < 1``, or if controls or intervals do not match.
    """
    if steps < 1:
        msg = f"steps must be >= 1, got {steps}"
        raise ValueError(msg)

    validate_controls(control_dim=control_dim, controls=controls, steps=steps)
    if step_deltas is not None and len(step_deltas) != steps:
        msg = f"expected {steps} step_deltas for rollout, got {len(step_deltas)}"
        raise ValueError(msg)
    if parameters is not None and len(parameters) != steps:
        msg = f"expected {steps} parameters for rollout, got {len(parameters)}"
        raise ValueError(msg)

    z, edge_index, edge_weight = encode_rollout_origin(
        x_or_data,
        edge_index=edge_index,
        edge_weight=edge_weight,
        history=history,
    )
    tail_index = None
    head_index = None
    if isinstance(x_or_data, Data):
        if hyperedge_index is None:
            hyperedge_index = snapshot_hyperedge_index(x_or_data)
            if hyperedge_weight is None:
                hyperedge_weight = snapshot_hyperedge_weight(x_or_data)
        from koopman_graph.graph_utils import (
            snapshot_head_index,
            snapshot_tail_index,
        )

        tail_index = snapshot_tail_index(x_or_data)
        head_index = snapshot_head_index(x_or_data)

    initial_features = None
    if isinstance(x_or_data, Data):
        initial_features = x_or_data.x
    elif isinstance(x_or_data, Tensor) and x_or_data.ndim == 2:
        initial_features = x_or_data
    presence_at = resolve_future_presence_at(
        future_presence,
        steps=steps,
        num_nodes=int(z.shape[0]),
    )

    control_at = None if controls is None else (lambda step: controls[step])
    parameters_at = None if parameters is None else (lambda step: parameters[step])
    delta_t_at = None if step_deltas is None else (lambda step: step_deltas[step])
    if topology_model is None:
        topology_at = hold_last_topology_at(
            edge_index,
            edge_weight,
            future_topologies,
        )
    else:
        from koopman_graph.nn.predicted_topology import resolve_rollout_topology_at

        topology_at = resolve_rollout_topology_at(
            topology_model,
            edge_index,
            edge_weight,
            future_topologies,
            topology_policy,
        )
    return autoregressive_latent_rollout(
        koopman,
        decoder,
        z,
        steps=steps,
        topology_at=topology_at,
        control_at=control_at,
        parameters_at=parameters_at,
        delta_t_at=delta_t_at,
        presence_at=presence_at,
        initial_features=initial_features,
        default_delta_t=default_delta_t,
        hyperedge_index=hyperedge_index,
        hyperedge_weight=hyperedge_weight,
        tail_index=tail_index,
        head_index=head_index,
    )


def rollout_noise_context(
    model: nn.Module, *, sample: bool
) -> AbstractContextManager[None]:
    """Return the context that switches process noise on or off in a forecast.

    Parameters
    ----------
    model : nn.Module
        The model.
    sample : bool
        ``True`` draws one random path. ``False`` follows the mean of the latent state.

    Returns
    -------
    context manager
        Context in which to run the forecast.
    """
    return nullcontext() if sample else suspend_process_noise(model.koopman)


def predict_snapshots(
    model: nn.Module,
    rollout_fn: Callable[..., list[tuple[Tensor, Tensor, Tensor | None]]],
    initial_graph: Tensor | Data,
    steps: int,
    *,
    edge_index: Tensor | None = None,
    edge_weight: Tensor | None = None,
    controls: Sequence[Tensor] | None = None,
    future_topologies: Sequence[Data] | None = None,
    future_presence: Tensor | Sequence[Tensor] | None = None,
    history: Sequence[Data] | None = None,
    topology_policy: str = "auto",
    parameters: Sequence[Tensor] | None = None,
    sample: bool = False,
) -> list[Data]:
    """Forecast in evaluation mode and return the snapshots.

    Parameters
    ----------
    model : nn.Module
        The model. Its training mode is restored afterwards.
    rollout_fn : callable
        The model's ``_rollout`` method.
    initial_graph : Tensor or Data
        Snapshot or node features ``(num_nodes, channels)`` at the start.
    steps : int
        Number of steps, at least 1.
    edge_index : Tensor or None
        Edges ``(2, E)``, for tensor input.
    edge_weight : Tensor or None
        Edge weights ``(E,)``.
    controls : sequence of Tensor or None
        One control input per step, for controlled models.
    future_topologies : sequence of Data or None
        Known future edges, one graph per step. The last one is held.
    future_presence : Tensor, sequence of Tensor, or None
        Which nodes are present at each step.
    history : sequence of Data or None, optional
        Earlier snapshots, oldest first, for models with delays.
    topology_policy : {"auto", "recursive", "hold_last"}, optional
        Source of future edges.
    parameters : sequence of Tensor or None, optional
        One operating condition per step, for ``koopman="parametric"``.
    sample : bool, optional
        ``True`` draws one random path from a stochastic operator. ``False`` (default)
        follows the mean.

    Returns
    -------
    list of Data
        The forecasts, one per step.
    """
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad(), rollout_noise_context(model, sample=sample):
            rollout = rollout_fn(
                initial_graph,
                steps,
                edge_index,
                edge_weight,
                controls=controls,
                future_topologies=future_topologies,
                future_presence=future_presence,
                history=history,
                topology_policy=topology_policy,
                parameters=parameters,
            )
    finally:
        model.train(was_training)
    return pack_rollout_snapshots(rollout)


def predict_at_snapshots(
    model: nn.Module,
    rollout_fn: Callable[..., list[tuple[Tensor, Tensor, Tensor | None]]],
    initial_graph: Tensor | Data,
    *,
    is_continuous: bool,
    time_step: float,
    query_times: Sequence[float] | Sequence[Tensor] | None = None,
    step_deltas: Sequence[float] | Sequence[Tensor] | None = None,
    edge_index: Tensor | None = None,
    edge_weight: Tensor | None = None,
    controls: Sequence[Tensor] | None = None,
    future_topologies: Sequence[Data] | None = None,
    future_presence: Tensor | Sequence[Tensor] | None = None,
    topology_policy: str = "auto",
) -> list[Data]:
    """Forecast at chosen times.

    Parameters
    ----------
    model : nn.Module
        The model. Its training mode is restored afterwards.
    rollout_fn : callable
        The model's ``_rollout`` method.
    initial_graph : Tensor or Data
        Snapshot at time 0.
    is_continuous : bool
        Whether the model accepts arbitrary intervals.
    time_step : float
        The only interval that a discrete model accepts.
    query_times : sequence of float or Tensor or None
        Positive, increasing times after the start. Give either these or
        ``step_deltas``.
    step_deltas : sequence of float or Tensor or None
        Positive intervals between forecasts.
    edge_index : Tensor or None
        Edges ``(2, E)``, for tensor input.
    edge_weight : Tensor or None
        Edge weights ``(E,)``.
    controls : sequence of Tensor or None
        One control input per interval, for controlled models.
    future_topologies : sequence of Data or None
        Known future edges, one graph per interval. The last one is held.
    future_presence : Tensor, sequence of Tensor, or None
        Which nodes are present at each step.
    topology_policy : {"auto", "recursive", "hold_last"}, optional
        Source of future edges.

    Returns
    -------
    list of Data
        The forecasts, one per requested time.

    Raises
    ------
    ValueError
        If both or neither of ``query_times`` and ``step_deltas`` are given, times are
        not positive and increasing, or a discrete model gets an interval other than
        ``time_step``.
    """
    increments = resolve_time_increments(
        query_times=query_times,
        step_deltas=step_deltas,
    )
    if not is_continuous:
        validate_uniform_discrete_increments(
            time_step=time_step,
            increments=increments,
        )

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad(), rollout_noise_context(model, sample=False):
            rollout = rollout_fn(
                initial_graph,
                len(increments),
                edge_index,
                edge_weight,
                controls=controls,
                future_topologies=future_topologies,
                future_presence=future_presence,
                step_deltas=increments,
                topology_policy=topology_policy,
            )
    finally:
        model.train(was_training)
    return pack_rollout_snapshots(rollout)


def evaluate_sequence(
    model: object,
    sequence: SnapshotSequence | Sequence[Data] | Sequence[HeteroData],
    *,
    horizons: Sequence[int] = (3, 6, 12),
    start_indices: Sequence[int] | None = None,
    include_resdmd: bool = False,
    include_invariance: bool = False,
    topology_policy: str = "auto",
    **options: Any,
) -> EvaluationResult:
    """Score forecasts from many starting points against the data.

    Parameters
    ----------
    model : object
        Model accepted by :func:`~koopman_graph.metrics.evaluate_forecast`.
    sequence : GraphSnapshotSequence, HeteroGraphSnapshotSequence, or sequence
        Held-out snapshots.
    horizons : sequence of int, optional
        Numbers of steps ahead to score. Default is ``(3, 6, 12)``.
    start_indices : sequence of int or None, optional
        Positions of the starting snapshots. ``None`` uses all possible ones.
    include_resdmd : bool, optional
        Also report ResDMD residuals. Default is ``False``.
    include_invariance : bool, optional
        Also report how closed the latent coordinates are. Default is ``False``.
    topology_policy : {"auto", "recursive", "hold_last"}, optional
        Source of future edges.
    **options
        More arguments of :func:`~koopman_graph.metrics.evaluate_forecast`.

    Returns
    -------
    EvaluationResult
        Per-horizon and aggregate MAE, RMSE, and MAPE.

    Raises
    ------
    ValueError
        If the sequence has no room for the longest horizon, or an option is not
        available for the data or the model.
    """
    return evaluate_forecast(
        model,  # type: ignore[arg-type]
        sequence,
        horizons=horizons,
        start_indices=start_indices,
        include_resdmd=include_resdmd,
        include_invariance=include_invariance,
        topology_policy=topology_policy,
        **options,
    )


def sequence_subspace_invariance(
    model: object,
    sequence: SnapshotSequence | Sequence[Data] | Sequence[HeteroData],
    *,
    held_out: bool = True,
) -> SubspaceInvarianceReport:
    """Encode snapshots and measure how closed the coordinates are under the dynamics.

    See :func:`~koopman_graph.identification.subspace_invariance_report`.

    Parameters
    ----------
    model : GraphKoopmanModel
        Discrete model with ``koopman="pernode"`` and ``"dense"`` parameterization,
        without control inputs or delays.
    sequence : GraphSnapshotSequence or sequence of Data
        Snapshots to encode, not heterogeneous.
    held_out : bool, optional
        Use only the last half of the sequence. Default is ``True``.

    Returns
    -------
    SubspaceInvarianceReport
        The measure :math:`\\eta`, the error of the operator, the number of samples, and
        the rank.

    Raises
    ------
    ValueError
        If the sequence is heterogeneous or too short, or the model is of another kind.
    TypeError
        If ``held_out`` is not a bool.
    """
    if isinstance(sequence, HeteroGraphSnapshotSequence):
        msg = "subspace invariance does not support HeteroGraphSnapshotSequence"
        raise ValueError(msg)
    if not isinstance(sequence, GraphSnapshotSequence):
        if (
            isinstance(sequence, Sequence)
            and not isinstance(sequence, (str, bytes))
            and sequence
            and isinstance(sequence[0], HeteroData)
        ):
            msg = "subspace invariance does not support HeteroData sequences"
            raise ValueError(msg)
        sequence = resolve_sequence(sequence)  # type: ignore[arg-type]
    matrix = _dense_pernode_discrete_k(model)  # type: ignore[arg-type]
    was_training = bool(getattr(model, "training", False))
    eval_fn = getattr(model, "eval", None)
    train_fn = getattr(model, "train", None)
    if eval_fn is not None:
        eval_fn()
    try:
        with torch.no_grad():
            encodings = _encode_invariance_latents(model, sequence)  # type: ignore[arg-type]
    finally:
        if train_fn is not None:
            train_fn(was_training)
    from koopman_graph.identification import subspace_invariance_report

    return subspace_invariance_report(encodings, matrix, held_out=held_out)
