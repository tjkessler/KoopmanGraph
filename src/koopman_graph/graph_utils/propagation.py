"""Step latent states forward and backward, and roll out forecasts.

:func:`~koopman_graph.graph_utils.propagate_latent` applies any operator for one step.
:func:`~koopman_graph.graph_utils.autoregressive_latent_rollout` repeats it and decodes
each step. The rollout asks a function ``topology_at(step)`` for the graph of each step:
:func:`~koopman_graph.graph_utils.hold_last_topology_at` keeps the last known graph, as
in a forecast, and :func:`~koopman_graph.graph_utils.snapshot_topology_at` uses the
graphs of recorded snapshots, as in training.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping, Sequence

import torch
from torch import Tensor
from torch_geometric.data import Data, HeteroData

from koopman_graph.graph_utils.topology import snapshot_edge_weight
from koopman_graph.operators.contract import KoopmanOperatorContract

# Name used in type hints of losses and adaptation.
KoopmanPropagator = KoopmanOperatorContract

DecoderFn = Callable[[Tensor, Tensor, Tensor | None], Tensor]
RelationDecoderFn = Callable[
    [Tensor, Sequence[Tensor], Sequence[Tensor | None] | None],
    Tensor | dict[str, Tensor],
]
TopologyAtFn = Callable[..., tuple[Tensor, Tensor | None]]
RelationTopologyAtFn = Callable[[int], tuple[list[Tensor], list[Tensor | None]]]
ControlAtFn = Callable[[int], Tensor | None]
ParametersAtFn = Callable[[int], Tensor | None]
DeltaTAtFn = Callable[[int], float | Tensor | None]
PresenceAtFn = Callable[[int], Tensor | None]


def call_topology_at(
    topology_at: TopologyAtFn,
    step: int,
    latent: Tensor,
) -> tuple[Tensor, Tensor | None]:
    """Call ``topology_at`` with the arguments it accepts.

    Parameters
    ----------
    topology_at : callable
        ``topology_at(step)`` or ``topology_at(step, latent)``.
    step : int
        Step of the rollout, starting at ``0``.
    latent : Tensor
        Current latent states. Passed on only if the function takes two positional
        arguments, even if the second one has a default.

    Returns
    -------
    tuple[Tensor, Tensor or None]
        Edge index and edge weights for the step.
    """
    try:
        signature = inspect.signature(topology_at)
    except (TypeError, ValueError):
        return topology_at(step)
    positional = [
        parameter
        for parameter in signature.parameters.values()
        if parameter.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )
    ]
    if len(positional) >= 2:
        return topology_at(step, latent)
    return topology_at(step)


def resolve_delta_t(
    delta_t: float | Tensor | None,
    *,
    default_delta_t: float | Tensor = 1.0,
) -> float | Tensor:
    """Return the length of a step, or the default if none is given.

    Parameters
    ----------
    delta_t : float, Tensor, or None
        Length of the step.
    default_delta_t : float or Tensor, optional
        Value to use when ``delta_t`` is ``None``. Default is ``1.0``.
        :class:`~koopman_graph.GraphKoopmanModel` passes its ``time_step``.

    Returns
    -------
    float or Tensor
        ``delta_t`` or the default. The value is not checked.
    """
    if delta_t is None:
        return default_delta_t
    return delta_t


def _topology_kwargs_for(
    method: Callable[..., Tensor],
    *,
    edge_index: Tensor | None,
    edge_weight: Tensor | None,
    hyperedge_index: Tensor | None = None,
    hyperedge_weight: Tensor | None = None,
    tail_index: Tensor | None = None,
    head_index: Tensor | None = None,
    latent_window: Tensor | None = None,
    edge_indices: Sequence[Tensor] | None = None,
    edge_weights: Sequence[Tensor | None] | None = None,
    num_nodes_dict: Mapping[str, int] | None = None,
    parameters: Tensor | None = None,
    phase_index: int | None = None,
) -> dict[
    str,
    Tensor
    | None
    | Sequence[Tensor]
    | Sequence[Tensor | None]
    | Mapping[str, int]
    | int,
]:
    """Return the keyword arguments that ``method`` accepts.

    Operators take different graph arguments. Arguments that a method does not declare
    are left out, so operators written by users need only the ones they use.

    Parameters
    ----------
    method : callable
        Method ``advance`` or ``inverse_advance`` of an operator.
    edge_index : Tensor or None
        Edge index with shape ``(2, num_edges)``.
    edge_weight : Tensor or None
        Edge weights with shape ``(num_edges,)``.
    hyperedge_index : Tensor or None, optional
        Pairs of node and hyperedge with shape ``(2, nnz)``.
    hyperedge_weight : Tensor or None, optional
        Weights with shape ``(num_hyperedges,)``.
    tail_index, head_index : Tensor or None, optional
        Pairs of tail or head node and hyperedge.
    latent_window : Tensor or None, optional
        Latent history for :class:`~koopman_graph.GlobalLocalKoopmanOperator`.
    edge_indices : sequence of Tensor or None, optional
        One edge index per relation.
    edge_weights : sequence of Tensor or None, optional
        One tensor of edge weights per relation.
    num_nodes_dict : mapping of str to int or None, optional
        Number of nodes of each type.
    parameters : Tensor or None, optional
        Parameter for :class:`~koopman_graph.operators.ParametricKoopmanOperator`.
    phase_index : int or None, optional
        Mode for :class:`~koopman_graph.operators.SwitchedKoopmanOperator`.

    Returns
    -------
    dict
        Keyword arguments for ``method``.
    """
    params = inspect.signature(method).parameters
    accepts_var_kw = any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD for parameter in params.values()
    )
    kwargs: dict[
        str,
        Tensor
        | None
        | Sequence[Tensor]
        | Sequence[Tensor | None]
        | Mapping[str, int]
        | int,
    ] = {}
    if accepts_var_kw or "edge_index" in params:
        kwargs["edge_index"] = edge_index
        if accepts_var_kw or "edge_weight" in params:
            kwargs["edge_weight"] = edge_weight
    if accepts_var_kw or "hyperedge_index" in params:
        kwargs["hyperedge_index"] = hyperedge_index
        if accepts_var_kw or "hyperedge_weight" in params:
            kwargs["hyperedge_weight"] = hyperedge_weight
    if accepts_var_kw or "tail_index" in params:
        kwargs["tail_index"] = tail_index
    if accepts_var_kw or "head_index" in params:
        kwargs["head_index"] = head_index
    if accepts_var_kw or "edge_indices" in params:
        kwargs["edge_indices"] = edge_indices
        if accepts_var_kw or "edge_weights" in params:
            kwargs["edge_weights"] = edge_weights
    if accepts_var_kw or "latent_window" in params:
        kwargs["latent_window"] = latent_window
    if "num_nodes_dict" in params:
        kwargs["num_nodes_dict"] = num_nodes_dict
    if accepts_var_kw or "parameters" in params:
        kwargs["parameters"] = parameters
    if accepts_var_kw or "phase_index" in params:
        kwargs["phase_index"] = phase_index
    return kwargs


def propagate_latent(
    koopman: KoopmanPropagator,
    z: Tensor,
    *,
    control: Tensor | None = None,
    delta_t: float | Tensor | None = None,
    default_delta_t: float | Tensor = 1.0,
    edge_index: Tensor | None = None,
    edge_weight: Tensor | None = None,
    hyperedge_index: Tensor | None = None,
    hyperedge_weight: Tensor | None = None,
    tail_index: Tensor | None = None,
    head_index: Tensor | None = None,
    latent_window: Tensor | None = None,
    edge_indices: Sequence[Tensor] | None = None,
    edge_weights: Sequence[Tensor | None] | None = None,
    num_nodes_dict: Mapping[str, int] | None = None,
    parameters: Tensor | None = None,
    phase_index: int | None = None,
) -> Tensor:
    """Advance latent states by one step with any operator.

    Calls ``koopman.advance`` with the graph arguments it accepts and leaves out the
    others.

    Parameters
    ----------
    koopman : KoopmanOperatorContract
        Operator that takes the step.
    z : Tensor
        Latent states with last dimension ``latent_dim``.
    control : Tensor or None, optional
        Control for this step.
    delta_t : float, Tensor, or None, optional
        Length of the step in continuous time. Ignored in discrete time.
    default_delta_t : float or Tensor, optional
        Length to use when ``delta_t`` is ``None``. Default is ``1.0``.
    edge_index : Tensor or None, optional
        Edge index with shape ``(2, num_edges)``.
    edge_weight : Tensor or None, optional
        Edge weights with shape ``(num_edges,)``.
    hyperedge_index : Tensor or None, optional
        Pairs of node and hyperedge with shape ``(2, nnz)``.
    hyperedge_weight : Tensor or None, optional
        Weights with shape ``(num_hyperedges,)``.
    tail_index, head_index : Tensor or None, optional
        Pairs of tail or head node and hyperedge.
    latent_window : Tensor or None, optional
        Latent history for :class:`~koopman_graph.GlobalLocalKoopmanOperator`.
    edge_indices : sequence of Tensor or None, optional
        One edge index per relation.
    edge_weights : sequence of Tensor or None, optional
        One tensor of edge weights per relation.
    num_nodes_dict : mapping of str to int or None, optional
        Number of nodes of each type.
    parameters : Tensor or None, optional
        Parameter for :class:`~koopman_graph.operators.ParametricKoopmanOperator`.
    phase_index : int or None, optional
        Mode for :class:`~koopman_graph.operators.SwitchedKoopmanOperator`.

    Returns
    -------
    Tensor
        Next latent states with the shape of ``z``.
    """
    interval = resolve_delta_t(delta_t, default_delta_t=default_delta_t)
    return koopman.advance(
        z,
        interval,
        control=control,
        **_topology_kwargs_for(
            koopman.advance,
            edge_index=edge_index,
            edge_weight=edge_weight,
            hyperedge_index=hyperedge_index,
            hyperedge_weight=hyperedge_weight,
            tail_index=tail_index,
            head_index=head_index,
            latent_window=latent_window,
            edge_indices=edge_indices,
            edge_weights=edge_weights,
            num_nodes_dict=num_nodes_dict,
            parameters=parameters,
            phase_index=phase_index,
        ),
    )


def inverse_propagate_latent(
    koopman: KoopmanPropagator,
    z: Tensor,
    *,
    control: Tensor | None = None,
    delta_t: float | Tensor | None = None,
    default_delta_t: float | Tensor = 1.0,
    inverse_matrix: Tensor | None = None,
    edge_index: Tensor | None = None,
    edge_weight: Tensor | None = None,
    hyperedge_index: Tensor | None = None,
    hyperedge_weight: Tensor | None = None,
    tail_index: Tensor | None = None,
    head_index: Tensor | None = None,
    latent_window: Tensor | None = None,
    edge_indices: Sequence[Tensor] | None = None,
    edge_weights: Sequence[Tensor | None] | None = None,
    num_nodes_dict: Mapping[str, int] | None = None,
    parameters: Tensor | None = None,
    phase_index: int | None = None,
) -> Tensor:
    """Recover the latent states before one step with any operator.

    Calls ``koopman.inverse_advance`` with the graph arguments it accepts and leaves out
    the others.

    Parameters
    ----------
    koopman : KoopmanOperatorContract
        Operator that took the step.
    z : Tensor
        Latent states after the step.
    control : Tensor or None, optional
        Control applied during the step.
    delta_t : float, Tensor, or None, optional
        Length of the step in continuous time. Ignored in discrete time.
    default_delta_t : float or Tensor, optional
        Length to use when ``delta_t`` is ``None``. Default is ``1.0``.
    inverse_matrix : Tensor or None, optional
        Precomputed inverse matrix.
    edge_index : Tensor or None, optional
        Edge index with shape ``(2, num_edges)``.
    edge_weight : Tensor or None, optional
        Edge weights with shape ``(num_edges,)``.
    hyperedge_index : Tensor or None, optional
        Pairs of node and hyperedge with shape ``(2, nnz)``.
    hyperedge_weight : Tensor or None, optional
        Weights with shape ``(num_hyperedges,)``.
    tail_index, head_index : Tensor or None, optional
        Pairs of tail or head node and hyperedge.
    latent_window : Tensor or None, optional
        Latent history for :class:`~koopman_graph.GlobalLocalKoopmanOperator`.
    edge_indices : sequence of Tensor or None, optional
        One edge index per relation.
    edge_weights : sequence of Tensor or None, optional
        One tensor of edge weights per relation.
    num_nodes_dict : mapping of str to int or None, optional
        Number of nodes of each type.
    parameters : Tensor or None, optional
        Parameter for :class:`~koopman_graph.operators.ParametricKoopmanOperator`.
    phase_index : int or None, optional
        Mode for :class:`~koopman_graph.operators.SwitchedKoopmanOperator`.

    Returns
    -------
    Tensor
        Latent states before the step.
    """
    interval = resolve_delta_t(delta_t, default_delta_t=default_delta_t)
    return koopman.inverse_advance(
        z,
        interval,
        control=control,
        inverse_matrix=inverse_matrix,
        **_topology_kwargs_for(
            koopman.inverse_advance,
            edge_index=edge_index,
            edge_weight=edge_weight,
            latent_window=latent_window,
            edge_indices=edge_indices,
            edge_weights=edge_weights,
            hyperedge_index=hyperedge_index,
            hyperedge_weight=hyperedge_weight,
            tail_index=tail_index,
            head_index=head_index,
            num_nodes_dict=num_nodes_dict,
            parameters=parameters,
            phase_index=phase_index,
        ),
    )


def advance_and_decode(
    koopman: KoopmanPropagator,
    decoder: DecoderFn,
    z: Tensor,
    edge_index: Tensor,
    edge_weight: Tensor | None = None,
    *,
    control: Tensor | None = None,
    delta_t: float | Tensor | None = None,
    default_delta_t: float | Tensor = 1.0,
    hyperedge_index: Tensor | None = None,
    hyperedge_weight: Tensor | None = None,
    tail_index: Tensor | None = None,
    head_index: Tensor | None = None,
    latent_window: Tensor | None = None,
    parameters: Tensor | None = None,
    phase_index: int | None = None,
) -> tuple[Tensor, Tensor]:
    """Advance latent states by one step and decode them to node features.

    The graph is used by the operator and by the decoder. A hypergraph decoder must
    already hold its hyperedges.

    Parameters
    ----------
    koopman : KoopmanOperatorContract
        Operator that takes the step.
    decoder : callable
        Function ``decoder(z, edge_index, edge_weight)`` that returns node features.
    z : Tensor
        Latent states before the step.
    edge_index : Tensor
        Edge index with shape ``(2, num_edges)``.
    edge_weight : Tensor or None, optional
        Edge weights with shape ``(num_edges,)``.
    control : Tensor or None, optional
        Control for this step.
    delta_t : float, Tensor, or None, optional
        Length of the step in continuous time.
    default_delta_t : float or Tensor, optional
        Length to use when ``delta_t`` is ``None``. Default is ``1.0``.
    hyperedge_index : Tensor or None, optional
        Pairs of node and hyperedge with shape ``(2, nnz)``.
    hyperedge_weight : Tensor or None, optional
        Weights with shape ``(num_hyperedges,)``.
    tail_index, head_index : Tensor or None, optional
        Pairs of tail or head node and hyperedge.
    latent_window : Tensor or None, optional
        Latent history for :class:`~koopman_graph.GlobalLocalKoopmanOperator`.
    parameters : Tensor or None, optional
        Parameter for :class:`~koopman_graph.operators.ParametricKoopmanOperator`.
    phase_index : int or None, optional
        Mode for :class:`~koopman_graph.operators.SwitchedKoopmanOperator`.

    Returns
    -------
    tuple[Tensor, Tensor]
        Next latent states and the decoded node features.
    """
    z_next = propagate_latent(
        koopman,
        z,
        control=control,
        delta_t=delta_t,
        default_delta_t=default_delta_t,
        edge_index=edge_index,
        edge_weight=edge_weight,
        hyperedge_index=hyperedge_index,
        hyperedge_weight=hyperedge_weight,
        tail_index=tail_index,
        head_index=head_index,
        latent_window=latent_window,
        parameters=parameters,
        phase_index=phase_index,
    )
    prediction = decoder(z_next, edge_index, edge_weight)
    return z_next, prediction


def hold_last_topology_at(
    edge_index: Tensor,
    edge_weight: Tensor | None = None,
    future_topologies: Sequence[Data] | None = None,
) -> TopologyAtFn:
    """Return a function that gives the last known graph at each rollout step.

    Step ``i`` uses ``future_topologies[i]`` if it exists. Later steps keep the last
    graph used. :meth:`~koopman_graph.GraphKoopmanModel.predict` works this way.

    Parameters
    ----------
    edge_index : Tensor
        Edge index at the start, with shape ``(2, num_edges)``.
    edge_weight : Tensor or None, optional
        Edge weights at the start.
    future_topologies : sequence of Data or None, optional
        Graphs of the first steps, if known. Their node features are not used.

    Returns
    -------
    callable
        Function ``topology_at(step)`` that returns edge index and edge weights.
    """
    current_edge_index = edge_index
    current_edge_weight = edge_weight

    def topology_at(step: int) -> tuple[Tensor, Tensor | None]:
        """Return the graph of one rollout step.

        Parameters
        ----------
        step : int
            Step of the rollout, starting at ``0``.

        Returns
        -------
        tuple[Tensor, Tensor or None]
            Edge index and edge weights.
        """
        nonlocal current_edge_index, current_edge_weight
        if future_topologies is not None and step < len(future_topologies):
            snapshot = future_topologies[step]
            current_edge_index = snapshot.edge_index
            current_edge_weight = snapshot_edge_weight(snapshot)
        return current_edge_index, current_edge_weight

    return topology_at


def snapshot_topology_at(snapshots: Sequence[Data]) -> TopologyAtFn:
    """Return a function that gives the graph of a recorded snapshot at each step.

    Training uses it, so that each step is decoded on the graph of its target.

    Parameters
    ----------
    snapshots : sequence of Data
        One graph per rollout step.

    Returns
    -------
    callable
        Function ``topology_at(step)`` that returns edge index and edge weights.
    """

    def topology_at(step: int) -> tuple[Tensor, Tensor | None]:
        """Return the graph of the snapshot at ``step``.

        Parameters
        ----------
        step : int
            Index into ``snapshots``.

        Returns
        -------
        tuple[Tensor, Tensor or None]
            Edge index and edge weights.
        """
        snapshot = snapshots[step]
        return snapshot.edge_index, snapshot_edge_weight(snapshot)

    return topology_at


def autoregressive_latent_rollout(
    koopman: KoopmanPropagator,
    decoder: DecoderFn,
    z: Tensor,
    *,
    steps: int,
    topology_at: TopologyAtFn,
    control_at: ControlAtFn | None = None,
    parameters_at: ParametersAtFn | None = None,
    delta_t_at: DeltaTAtFn | None = None,
    presence_at: PresenceAtFn | None = None,
    initial_features: Tensor | None = None,
    default_delta_t: float | Tensor = 1.0,
    hyperedge_index: Tensor | None = None,
    hyperedge_weight: Tensor | None = None,
    tail_index: Tensor | None = None,
    head_index: Tensor | None = None,
) -> list[tuple[Tensor, Tensor, Tensor | None]]:
    """Roll an operator forward from one latent state and decode every step.

    Encode the first graph once, then call this with functions that give the graph,
    control, and step length of each step. Hyperedges stay fixed.

    Nodes that ``presence_at`` marks as absent keep their latent state and decoded
    features until they return. Without ``presence_at`` all nodes are present.

    Parameters
    ----------
    koopman : KoopmanOperatorContract
        Operator that takes the steps.
    decoder : callable
        Function ``decoder(z, edge_index, edge_weight)`` that returns node features.
    z : Tensor
        Latent states at the start, with shape ``(num_nodes, latent_dim)``.
    steps : int
        Number of steps, at least one.
    topology_at : callable
        Function ``topology_at(step)`` that returns edge index and edge weights, with
        ``step`` from ``0``. It may take the current latent states as second argument,
        for a graph that depends on them.
    control_at : callable or None, optional
        Function that returns the control of a step.
    parameters_at : callable or None, optional
        Function that returns the parameter of a step, for
        :class:`~koopman_graph.operators.ParametricKoopmanOperator`. Without it the
        operator uses its stored parameter.
    delta_t_at : callable or None, optional
        Function that returns the length of a step. ``default_delta_t`` replaces a
        missing value.
    presence_at : callable or None, optional
        Function that returns a boolean mask with shape ``(num_nodes,)``, ``True`` for
        nodes that are present, or ``None`` if all are.
    initial_features : Tensor or None, optional
        Node features at the start, with shape ``(num_nodes, num_features)``. They are
        reported for nodes that are absent from the first step on. Without them such
        nodes get zeros.
    default_delta_t : float or Tensor, optional
        Length of a step when ``delta_t_at`` gives none. Default is ``1.0``.
    hyperedge_index : Tensor or None, optional
        Pairs of node and hyperedge with shape ``(2, nnz)``.
    hyperedge_weight : Tensor or None, optional
        Weights with shape ``(num_hyperedges,)``.
    tail_index : Tensor or None, optional
        Pairs of tail node and hyperedge with shape ``(2, nnz)``.
    head_index : Tensor or None, optional
        Pairs of head node and hyperedge with shape ``(2, nnz)``.

    Returns
    -------
    list of tuple[Tensor, Tensor, Tensor or None]
        Decoded node features, edge index, and edge weights of every step.

    Raises
    ------
    ValueError
        If ``steps < 1``, or a mask has the wrong length.
    """
    if steps < 1:
        msg = f"steps must be >= 1, got {steps}"
        raise ValueError(msg)

    outputs: list[tuple[Tensor, Tensor, Tensor | None]] = []
    latent = z
    held_features = None if initial_features is None else initial_features.clone()
    history: list[Tensor] = []
    accepts_window = "latent_window" in inspect.signature(koopman.advance).parameters
    local_window = int(getattr(koopman, "local_window", 0) or 0)
    for step in range(steps):
        edge_index, edge_weight = call_topology_at(topology_at, step, latent)
        control = None if control_at is None else control_at(step)
        parameters = None if parameters_at is None else parameters_at(step)
        delta_t = None if delta_t_at is None else delta_t_at(step)
        latent_window = None
        if accepts_window and local_window > 0:
            from koopman_graph.operators.global_local import stack_latent_window

            latent_window = stack_latent_window(
                history,
                window=local_window,
                current=latent,
            )
        next_latent, prediction = advance_and_decode(
            koopman,
            decoder,
            latent,
            edge_index,
            edge_weight,
            control=control,
            delta_t=delta_t,
            default_delta_t=default_delta_t,
            hyperedge_index=hyperedge_index,
            hyperedge_weight=hyperedge_weight,
            tail_index=tail_index,
            head_index=head_index,
            latent_window=latent_window,
            parameters=parameters,
        )
        if presence_at is not None:
            presence = presence_at(step)
            if presence is not None:
                present = presence.to(device=next_latent.device, dtype=torch.bool)
                if present.numel() != next_latent.shape[0]:
                    msg = (
                        "presence_at mask length must match num_nodes, "
                        f"got {present.numel()} vs {next_latent.shape[0]}"
                    )
                    raise ValueError(msg)
                inactive = ~present
                if bool(inactive.any()):
                    next_latent = next_latent.clone()
                    prediction = prediction.clone()
                    next_latent[inactive] = latent[inactive]
                    if held_features is None:
                        prediction[inactive] = 0
                    else:
                        prediction[inactive] = held_features[inactive].to(
                            dtype=prediction.dtype,
                            device=prediction.device,
                        )
        if accepts_window and local_window > 1:
            history.append(latent)
            history = history[-(local_window - 1) :]
        latent = next_latent
        if presence_at is not None:
            held_features = prediction.clone()
        outputs.append((prediction, edge_index, edge_weight))
    return outputs


def pack_rollout_snapshots(
    rollout: Sequence[tuple[Tensor, Tensor, Tensor | None]],
) -> list[Data]:
    """Convert a rollout to a list of graphs.

    Parameters
    ----------
    rollout : sequence of tuple
        Entries ``(prediction, edge_index, edge_weight)``, as
        :func:`~koopman_graph.graph_utils.autoregressive_latent_rollout` returns them.

    Returns
    -------
    list of Data
        One graph per step, with the prediction as ``x``.
    """
    output_snapshots: list[Data] = []
    for prediction, step_edge_index, step_edge_weight in rollout:
        fields: dict[str, Tensor] = {
            "x": prediction,
            "edge_index": step_edge_index,
        }
        if step_edge_weight is not None:
            fields["edge_weight"] = step_edge_weight
        output_snapshots.append(Data(**fields))
    return output_snapshots


def hold_last_relation_topology_at(
    edge_indices: Sequence[Tensor],
    edge_weights: Sequence[Tensor | None] | None = None,
    future_topologies: Sequence[HeteroData] | None = None,
    *,
    num_relations: int,
    node_types: Sequence[str] | None = None,
    edge_types: Sequence[tuple[str, str, str]] | None = None,
) -> RelationTopologyAtFn:
    """Return a function that gives the last known relations at each rollout step.

    The version of :func:`~koopman_graph.graph_utils.hold_last_topology_at` for graphs
    with several relations.

    Parameters
    ----------
    edge_indices : sequence of Tensor
        One edge index per relation at the start.
    edge_weights : sequence of Tensor or None, optional
        One tensor of edge weights per relation at the start.
    future_topologies : sequence of HeteroData or None, optional
        Graphs of the first steps, if known. Their node features are not used.
    num_relations : int
        Number of relations.
    node_types : sequence of str or None, optional
        Order of the node types. With more than one type, nodes are numbered across all
        types in this order.
    edge_types : sequence of tuple of str or None, optional
        Order of the relations with several node types. With one node type they are
        sorted by name.

    Returns
    -------
    callable
        Function ``topology_at(step)`` that returns the edge indices and edge weights of
        all relations.
    """
    from koopman_graph.nn.heterogeneous import (
        resolve_multiplex_relation_inputs,
        resolve_typed_relation_inputs,
    )

    typed = node_types is not None and len(tuple(node_types)) > 1
    current_indices = list(edge_indices)
    current_weights = (
        [None] * num_relations if edge_weights is None else list(edge_weights)
    )

    def topology_at(step: int) -> tuple[list[Tensor], list[Tensor | None]]:
        """Return the relations of one rollout step.

        Parameters
        ----------
        step : int
            Step of the rollout, starting at ``0``.

        Returns
        -------
        tuple[list[Tensor], list[Tensor | None]]
            Edge index and edge weights of each relation.
        """
        nonlocal current_indices, current_weights
        if future_topologies is not None and step < len(future_topologies):
            if typed:
                assert node_types is not None
                _, current_indices, current_weights, _ = resolve_typed_relation_inputs(
                    future_topologies[step],
                    node_types=node_types,
                    edge_types=edge_types,
                    num_relations=num_relations,
                )
            else:
                _, current_indices, current_weights = resolve_multiplex_relation_inputs(
                    future_topologies[step],
                    num_relations=num_relations,
                )
        return current_indices, current_weights

    return topology_at


def autoregressive_hetero_latent_rollout(
    koopman: KoopmanPropagator,
    decoder: RelationDecoderFn,
    z: Tensor,
    *,
    steps: int,
    topology_at: RelationTopologyAtFn,
    control_at: ControlAtFn | None = None,
    delta_t_at: DeltaTAtFn | None = None,
    default_delta_t: float | Tensor = 1.0,
    num_nodes_dict: Mapping[str, int] | None = None,
) -> list[tuple[Tensor | dict[str, Tensor], list[Tensor], list[Tensor | None]]]:
    """Roll an operator with several relations forward and decode every step.

    Parameters
    ----------
    koopman : KoopmanOperatorContract
        Operator that takes the steps.
    decoder : callable
        Function ``decoder(z, edge_indices, edge_weights)`` that returns node features.
    z : Tensor
        Latent states at the start.
    steps : int
        Number of steps, at least one.
    topology_at : callable
        Function ``topology_at(step)`` that returns the edge indices and edge weights of
        all relations.
    control_at : callable or None, optional
        Function that returns the control of a step.
    delta_t_at : callable or None, optional
        Function that returns the length of a step.
    default_delta_t : float or Tensor, optional
        Length of a step when ``delta_t_at`` gives none. Default is ``1.0``.
    num_nodes_dict : mapping of str to int or None, optional
        Number of nodes of each type.

    Returns
    -------
    list of tuple
        Decoded features, edge indices, and edge weights of every step. The features are
        one tensor for a single node type and otherwise one tensor per type.

    Raises
    ------
    ValueError
        If ``steps < 1``.
    """
    if steps < 1:
        msg = f"steps must be >= 1, got {steps}"
        raise ValueError(msg)

    outputs: list[tuple[Tensor | dict[str, Tensor], list[Tensor], list[Tensor | None]]]
    outputs = []
    latent = z
    for step in range(steps):
        edge_indices, edge_weights = topology_at(step)
        control = None if control_at is None else control_at(step)
        delta_t = None if delta_t_at is None else delta_t_at(step)
        next_latent = propagate_latent(
            koopman,
            latent,
            control=control,
            delta_t=delta_t,
            default_delta_t=default_delta_t,
            edge_indices=edge_indices,
            edge_weights=edge_weights,
            num_nodes_dict=num_nodes_dict,
        )
        prediction = decoder(next_latent, edge_indices, edge_weights)
        latent = next_latent
        outputs.append((prediction, edge_indices, edge_weights))
    return outputs


def pack_hetero_rollout_snapshots(
    rollout: Sequence[
        tuple[Tensor | Mapping[str, Tensor], list[Tensor], list[Tensor | None]]
    ],
    *,
    template: HeteroData,
    node_types: Sequence[str] | None = None,
    edge_types: Sequence[tuple[str, str, str]] | None = None,
) -> list[HeteroData]:
    """Convert a rollout with several relations to a list of ``HeteroData``.

    Parameters
    ----------
    rollout : sequence of tuple
        Entries ``(prediction, edge_indices, edge_weights)``. The prediction is one
        tensor for a single node type and otherwise a mapping from type to tensor.
    template : HeteroData
        Graph with the node and edge types of the result.
    node_types : sequence of str or None, optional
        Order of the node types. Default is ``template.node_types``.
    edge_types : sequence of tuple of str or None, optional
        Order of the relations. Default is the edge types of ``template``, sorted by
        ``repr``.

    Returns
    -------
    list of HeteroData
        One graph per step, with the types of ``template``.

    Raises
    ------
    ValueError
        If the number of relations differs, or the prediction does not match the node
        types.
    """
    resolved_node_types = (
        tuple(template.node_types) if node_types is None else tuple(node_types)
    )
    if not resolved_node_types:
        msg = "pack_hetero_rollout_snapshots requires at least one node type"
        raise ValueError(msg)
    resolved_edge_types = (
        tuple(sorted(template.edge_types, key=repr))
        if edge_types is None
        else tuple(tuple(edge_type) for edge_type in edge_types)
    )
    packed: list[HeteroData] = []
    for prediction, step_edge_index, step_edge_weight in rollout:
        if len(step_edge_index) != len(resolved_edge_types):
            msg = (
                f"Expected {len(resolved_edge_types)} relation banks, "
                f"got {len(step_edge_index)}"
            )
            raise ValueError(msg)
        snap = HeteroData()
        if isinstance(prediction, Tensor):
            if len(resolved_node_types) != 1:
                msg = (
                    "Typed templates require per-type predictions keyed by node "
                    f"type; got a tensor for node types {resolved_node_types!r}"
                )
                raise ValueError(msg)
            snap[resolved_node_types[0]].x = prediction
        else:
            missing = [name for name in resolved_node_types if name not in prediction]
            if missing:
                msg = f"Prediction is missing node types {missing!r}"
                raise ValueError(msg)
            for name in resolved_node_types:
                snap[name].x = prediction[name]
        for edge_type, edges, weights in zip(
            resolved_edge_types, step_edge_index, step_edge_weight, strict=True
        ):
            snap[edge_type].edge_index = edges
            if weights is not None:
                snap[edge_type].edge_weight = weights
        packed.append(snap)
    return packed
