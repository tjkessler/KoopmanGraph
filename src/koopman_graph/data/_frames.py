"""Conversion between tables with named columns and snapshot sequences.

Tables and graphs usually list the nodes in different orders. With plain arrays nothing
can notice that, and the fit finds almost no coupling. Here both are matched by name.
"""

from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import torch
from torch import Tensor

from koopman_graph.data.missing import fill_silent_nodes, forward_fill
from koopman_graph.graph_utils._kinds import whole_numbers

if TYPE_CHECKING:
    import pandas as pd
    from torch_geometric.data import Data

    from koopman_graph.data.containers import GraphSnapshotSequence

EdgeMeaning = Literal["influences", "depends_on"]

_MAX_NAMES_SHOWN = 5
_GRAPH_NODES = "nodes of the graph"


def _pandas() -> Any:
    """Import pandas or explain how to install it.

    Returns
    -------
    module
        The ``pandas`` module.

    Raises
    ------
    ImportError
        If pandas is not installed.
    """
    try:
        import pandas
    except ImportError as exc:  # pragma: no cover - depends on the environment
        msg = "Tables need pandas. Install it with: pip install pandas"
        raise ImportError(msg) from exc
    return pandas


def _shown(names: Sequence[Hashable]) -> str:
    """List a few names for a message.

    Parameters
    ----------
    names : sequence
        Names.

    Returns
    -------
    str
        The first few, and how many there are.
    """
    text = ", ".join(repr(name) for name in names[:_MAX_NAMES_SHOWN])
    rest = len(names) - _MAX_NAMES_SHOWN
    return f"{text}, and {rest} more" if rest > 0 else text


def _same_names(
    names: Sequence[Hashable], others: Sequence[Hashable], what: str
) -> None:
    """Check that two lists hold the same names in any order.

    Parameters
    ----------
    names : sequence
        Column names of the table.
    others : sequence
        Names to compare with.
    what : str
        What the others are, for the message.

    Raises
    ------
    ValueError
        If a name occurs in only one of them.
    """
    first, second = set(names), set(others)
    if first == second:
        return
    parts = []
    if only := [name for name in names if name not in second]:
        parts.append(f"columns without a match: {_shown(only)}")
    if only := [name for name in others if name not in first]:
        parts.append(f"{what} without a column: {_shown(only)}")
    msg = f"the table and the {what} have different names; {'; '.join(parts)}"
    if {str(name) for name in first} == {str(name) for name in second}:
        msg += ". The names differ only in type, such as 1 and '1'"
    elif first < second and what == _GRAPH_NODES:
        msg += (
            ". If these nodes have no sensor, pass allow_unrecorded=True. Do not "
            "remove them from the graph, because a fit would then get the coupling "
            "wrong"
        )
    raise ValueError(msg)


def _read_channels(
    frame: Any, names: list[Hashable] | None, index: Any, what: str
) -> tuple[np.ndarray, list[Hashable], Any]:
    """Stack one table per channel into an array.

    Parameters
    ----------
    frame : DataFrame or mapping of str to DataFrame
        One table, or one per channel, with a row per time and a column per node.
    names : list or None
        Names of the nodes in the wanted order, or ``None`` to use the first table's.
    index : Index or None
        Rows that every table must have, or ``None`` to use the first table's.
    what : str
        What the tables hold, for messages.

    Returns
    -------
    tuple
        Values with shape ``(T, N, F)``, the names, and the rows.

    Raises
    ------
    TypeError
        If something other than a table is given.
    ValueError
        If names or rows do not match, or a name occurs twice.
    """
    pandas = _pandas()
    tables = dict(frame) if isinstance(frame, Mapping) else {"": frame}
    if not tables:
        msg = f"{what} must hold at least one table"
        raise ValueError(msg)
    values = []
    for name, table in tables.items():
        label = f"{what} {name!r}" if name != "" else what
        if not isinstance(table, pandas.DataFrame):
            msg = f"{label} must be a pandas DataFrame, got {type(table).__name__}"
            raise TypeError(msg)
        columns = list(table.columns)
        if not table.columns.is_unique:
            repeated = list(table.columns[table.columns.duplicated()].unique())
            msg = f"{label} has several columns named {_shown(repeated)}"
            raise ValueError(msg)
        if names is None:
            names = columns
        else:
            _same_names(columns, names, "nodes")
        if index is None:
            index = table.index
        elif not table.index.equals(index):
            msg = f"{label} has other rows than the first table"
            raise ValueError(msg)
        values.append(table[names].to_numpy(dtype=np.float64, na_value=np.nan))
    assert names is not None
    return np.stack(values, axis=-1), names, index


def _read_times(index: Any, time_unit: str, origin: Any = None) -> np.ndarray | None:
    """Turn the rows of a table into numbers.

    Parameters
    ----------
    index : Index
        Rows of the table.
    time_unit : str
        Unit of the result if the rows are dates.
    origin : date, str, or None, optional
        Date that has the time 0. ``None`` (default) takes the first row.

    Returns
    -------
    ndarray or None
        Times. ``None`` for the default row numbers.

    Raises
    ------
    ValueError
        If the rows are neither dates nor numbers, do not increase, or have no dates
        although ``origin`` is given.
    """
    pandas = _pandas()
    if origin is not None and not isinstance(
        index, (pandas.DatetimeIndex, pandas.PeriodIndex)
    ):
        msg = "origin needs rows with dates; numbers are taken as they are"
        raise ValueError(msg)
    if isinstance(index, pandas.RangeIndex) and index.step == 1:
        return None
    if isinstance(index, pandas.PeriodIndex):
        index = index.to_timestamp()
    if isinstance(index, (pandas.DatetimeIndex, pandas.TimedeltaIndex)):
        first = index[0] if origin is None else pandas.Timestamp(origin)
        zone = getattr(index, "tz", None)
        if origin is not None and first.tz is None and zone is not None:
            first = first.tz_localize(zone)
        elif origin is not None and first.tz is not None and zone is None:
            msg = "origin has a time zone, but the rows have none"
            raise ValueError(msg)
        times = (index - first) / pandas.Timedelta(1, unit=time_unit)
        times = np.asarray(times, dtype=np.float64)
    elif pandas.api.types.is_numeric_dtype(index):
        times = index.to_numpy(dtype=np.float64)
    else:
        msg = (
            "the rows of the table must be dates or numbers. Convert the index with "
            "pandas.to_datetime, or drop it with reset_index(drop=True)"
        )
        raise ValueError(msg)
    if not bool(np.all(np.diff(times) > 0)):
        msg = (
            "the rows must be in time order without repeats; use sort_index() and "
            "remove duplicates"
        )
        raise ValueError(msg)
    return times


def _read_graph(
    graph: Any,
    names: list[Hashable],
    weight: str | None,
    edge_meaning: EdgeMeaning | None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Turn a graph with named nodes into edges between column positions.

    Parameters
    ----------
    graph : networkx.Graph, networkx.DiGraph, or DataFrame
        The graph, or its adjacency matrix with names on both axes.
    names : list
        Names of the columns.
    weight : str or None
        Edge attribute that holds the weight.
    edge_meaning : {"influences", "depends_on"} or None
        What an edge from ``u`` to ``v`` means.

    Returns
    -------
    tuple
        Edges with shape ``(2, E)``, each from a node to one that it depends on, and
        weights or ``None``.

    Raises
    ------
    TypeError
        If the graph has another type.
    ValueError
        If names do not match, some weights are missing, or the meaning of one-way edges
        is not given.
    """
    pandas = _pandas()
    links: list[tuple[Hashable, Hashable, float | None]]
    if isinstance(graph, pandas.DataFrame):
        _same_names(list(graph.columns), list(graph.index), "rows of the matrix")
        _same_names(names, list(graph.columns), _GRAPH_NODES)
        matrix = graph.loc[names, names].to_numpy(dtype=np.float64)
        if not bool(np.isfinite(matrix).all()):
            msg = "the adjacency matrix has NaN or infinite entries; use 0 for no edge"
            raise ValueError(msg)
        directed = not np.allclose(matrix, matrix.T, rtol=1e-9, atol=0.0)
        rows, columns = np.nonzero(matrix)
        sources, targets = rows, columns
        weights: np.ndarray | None = matrix[rows, columns]
    elif hasattr(graph, "nodes") and hasattr(graph, "is_directed"):
        if graph.is_multigraph():
            msg = (
                "graphs with parallel edges are not supported; merge them, for example "
                "with networkx.Graph(graph)"
            )
            raise ValueError(msg)
        _same_names(names, list(graph.nodes), _GRAPH_NODES)
        directed = graph.is_directed() and not _is_symmetric(graph, weight)
        position = {name: index for index, name in enumerate(names)}
        links = [
            (u, v, None if weight is None else data.get(weight))
            for u, v, data in graph.edges(data=True)
        ]
        if not graph.is_directed():
            links += [(v, u, w) for u, v, w in links if u != v]
        sources = np.array([position[u] for u, _, _ in links], dtype=np.int64)
        targets = np.array([position[v] for _, v, _ in links], dtype=np.int64)
        given = [w is not None for _, _, w in links]
        if links and not any(given) and weight not in (None, "weight"):
            msg = f"no edge has the attribute {weight!r}"
            raise ValueError(msg)
        if any(given) and not all(given):
            msg = f"some edges have the attribute {weight!r} and others do not"
            raise ValueError(msg)
        weights = (
            np.array([w for _, _, w in links], dtype=np.float64) if any(given) else None
        )
    else:
        msg = (
            "graph must be a networkx Graph or DiGraph, or a DataFrame with the "
            f"adjacency matrix, got {type(graph).__name__}"
        )
        raise TypeError(msg)
    if directed and edge_meaning not in ("influences", "depends_on"):
        msg = (
            "the graph has one-way edges. Say what an edge from u to v means: "
            "edge_meaning='influences' if u influences v, or 'depends_on' if u depends "
            "on v"
        )
        raise ValueError(msg)
    if weights is not None and np.all(weights == 1.0):
        weights = None
    if directed and edge_meaning == "influences":
        # An edge has to start at the node that reads the other.
        sources, targets = targets, sources
    return np.stack([sources, targets]), weights


def _is_symmetric(graph: Any, weight: str | None) -> bool:
    """Return whether every edge of a directed graph also runs the other way.

    Parameters
    ----------
    graph : networkx.DiGraph
        The graph.
    weight : str or None
        Edge attribute that holds the weight. Both directions must have the same.

    Returns
    -------
    bool
        ``True`` if the graph is undirected in effect.
    """
    for u, v, data in graph.edges(data=True):
        if not graph.has_edge(v, u):
            return False
        there = None if weight is None else data.get(weight)
        back = None if weight is None else graph.edges[v, u].get(weight)
        if there is None or back is None:
            if there is not back:
                return False
        elif not np.isclose(there, back, rtol=1e-9, atol=0.0):
            return False
    return True


def sequence_from_frame(
    cls: type[GraphSnapshotSequence],
    frame: Any,
    graph: Any,
    *,
    inputs: Any,
    weight: str | None,
    edge_meaning: EdgeMeaning | None,
    node_scale: Any,
    node_type: Any,
    edge_type: str | None,
    time_unit: str,
    origin: Any,
    allow_unrecorded: bool,
    dtype: torch.dtype,
) -> GraphSnapshotSequence:
    """Build a sequence from tables and a graph with the same node names.

    Parameters
    ----------
    cls : type
        Class of the result.
    frame, graph, inputs, weight, edge_meaning, node_scale, node_type, edge_type, \
time_unit, origin, allow_unrecorded, dtype
        As in :meth:`~koopman_graph.data.GraphSnapshotSequence.from_frame`.

    Returns
    -------
    GraphSnapshotSequence
        The sequence.

    Raises
    ------
    ValueError
        If the parts do not fit together.
    """
    from koopman_graph.graph_utils.topology import scale_by_node

    values, names, index = _read_channels(frame, None, None, "frame")
    if allow_unrecorded:
        is_matrix = isinstance(graph, _pandas().DataFrame)
        listed = graph.columns if is_matrix else getattr(graph, "nodes", ())
        columns = set(names)
        without = [name for name in listed if name not in columns]
        names = [*names, *without]
        silent = np.full((len(values), len(without), values.shape[2]), np.nan)
        values = np.concatenate([values, silent], axis=1)
    edges, weights = _read_graph(graph, names, weight, edge_meaning)
    edge_kinds = None
    if edge_type is not None:
        edge_kinds = _read_edge_kinds(graph, names, edges, edge_type, edge_meaning)
    node_kinds = None
    if node_type is not None:
        node_kinds = _read_node_kinds(graph, names, node_type)
    edge_index = torch.from_numpy(edges)
    edge_weight = None if weights is None else torch.from_numpy(weights)
    if node_scale is not None:
        scale = dict(node_scale)
        _same_names(names, list(scale), "entries of node_scale")
        edge_weight = scale_by_node(
            edge_index,
            torch.tensor([float(scale[name]) for name in names], dtype=torch.float64),
            edge_weight,
        )
    controls = None
    if inputs is not None:
        controls, _, _ = _read_channels(inputs, names, index, "inputs")
        if np.isnan(controls).any():
            msg = "inputs must not have missing values"
            raise ValueError(msg)
    measured = ~np.isnan(values).any(axis=-1)
    if not measured.any():
        msg = "the table has no complete reading"
        raise ValueError(msg)
    filled = fill_silent_nodes(
        _fill(values, measured), torch.from_numpy(measured.any(axis=0)), edge_index
    )
    return cls.from_arrays(
        filled,
        edge_index,
        edge_weight=edge_weight,
        control_inputs=controls,
        timestamps=_read_times(index, time_unit, origin),
        observation_masks=None if measured.all() else torch.from_numpy(measured),
        entity_ids=[
            name.item() if isinstance(name, np.generic) else name for name in names
        ],
        node_type=node_kinds,
        edge_type=edge_kinds,
        dtype=dtype,
    )


def _read_node_kinds(graph: Any, names: Sequence[Hashable], given: Any) -> Tensor:
    """Read the kind of every node.

    Parameters
    ----------
    graph : object
        The graph.
    names : sequence
        Names of the nodes in the order of the table.
    given : str, mapping, or pandas.Series
        Node attribute of a networkx graph, or the kind of every name.

    Returns
    -------
    Tensor
        One whole number per node.

    Raises
    ------
    TypeError
        If the kinds do not come with names.
    ValueError
        If a node has no kind, or it is no whole number.
    """
    if isinstance(given, str):
        if not hasattr(graph, "nodes"):
            msg = "node_type as the name of an attribute needs a networkx graph"
            raise TypeError(msg)
        kinds = {
            name: data[given] for name, data in graph.nodes(data=True) if given in data
        }
        if not kinds:
            msg = f"no node has the attribute {given!r}"
            raise ValueError(msg)
    elif hasattr(given, "items"):
        kinds = dict(given.items())
    else:
        msg = (
            "node_type must give the kind of every node by name, as a dictionary, a "
            "Series, or the name of a node attribute of the graph, got "
            f"{type(given).__name__}"
        )
        raise TypeError(msg)
    _same_names(names, list(kinds), "entries of node_type")
    return whole_numbers([kinds[name] for name in names], "node_type", len(names))


def _read_edge_kinds(
    graph: Any,
    names: Sequence[Hashable],
    edges: np.ndarray,
    attribute: str,
    edge_meaning: EdgeMeaning | None,
) -> Tensor:
    """Read the kind of every edge from an attribute.

    Parameters
    ----------
    graph : networkx graph
        The graph.
    names : sequence
        Names of the nodes in the order of the table.
    edges : ndarray
        Edges found by :func:`_read_graph`, each from the reading node.
    attribute : str
        Edge attribute.
    edge_meaning : str or None
        Meaning of a one-way edge.

    Returns
    -------
    Tensor
        One whole number per edge.

    Raises
    ------
    TypeError
        If the graph is a matrix, which has no attributes.
    ValueError
        If an edge does not have the attribute, or it is no whole number.
    """
    if not hasattr(graph, "is_directed") or not isinstance(attribute, str):
        msg = (
            "edge_type must be the name of an edge attribute of a networkx graph, got "
            f"{type(attribute).__name__} with a graph of type {type(graph).__name__}"
        )
        raise TypeError(msg)
    kinds = []
    for reader, read in edges.T:
        first, last = names[reader], names[read]
        if graph.is_directed() and edge_meaning == "influences":
            first, last = last, first
        data = graph.get_edge_data(first, last)
        if data is None or attribute not in data:
            msg = f"the edge from {first!r} to {last!r} has no attribute {attribute!r}"
            raise ValueError(msg)
        kinds.append(data[attribute])
        if graph.is_directed() and edge_meaning is None:
            back = (graph.get_edge_data(last, first) or {}).get(attribute)
            if back != data[attribute]:
                msg = (
                    f"the edges between {first!r} and {last!r} differ in "
                    f"{attribute!r}. Say what an edge from u to v means: "
                    "edge_meaning='influences' or 'depends_on'"
                )
                raise ValueError(msg)
    return whole_numbers(kinds, "edge_type", len(kinds))


def _fill(values: np.ndarray, measured: np.ndarray) -> Tensor:
    """Replace missing values by numbers that use no later reading.

    Parameters
    ----------
    values : ndarray
        Values with shape ``(T, N, F)``.
    measured : ndarray
        Which nodes were measured, with shape ``(T, N)``.

    Returns
    -------
    Tensor
        Values without NaN: the last reading of the node, or before its first reading
        the mean of the nodes measured at that time.
    """
    series = torch.from_numpy(values)
    mask = torch.from_numpy(measured)
    counts = mask.sum(dim=1).clamp_min(1)[:, None]
    zeroed = torch.where(mask[..., None], series, 0.0)
    average = (zeroed.sum(dim=1) / counts)[:, None].expand_as(series)
    return forward_fill(torch.where(mask[..., None], series, average), mask)


def snapshots_to_frame(
    snapshots: GraphSnapshotSequence | Sequence[Data],
    names: Sequence[Hashable] | None = None,
    *,
    channel: int = 0,
    index: Any = None,
) -> pd.DataFrame:
    """Return one channel of snapshots, such as a forecast, as a table.

    Needs pandas.

    Parameters
    ----------
    snapshots : GraphSnapshotSequence or sequence of Data
        Snapshots, for example the result of ``predict``.
    names : sequence or None, optional
        Names of the nodes. Default is the ``entity_ids`` of a sequence, and otherwise
        their numbers.
    channel : int, optional
        Position of the channel. Default is ``0``.
    index : sequence or None, optional
        Labels of the rows, for example the times of the forecast. Default is ``0``,
        ``1``, and so on.

    Returns
    -------
    pandas.DataFrame
        One row per snapshot and one column per node.

    Raises
    ------
    ValueError
        If the number of names or of labels does not match.

    Examples
    --------
    >>> import torch
    >>> from koopman_graph.data import GraphSnapshotSequence, snapshots_to_frame
    >>> edges = torch.tensor([[0, 1], [1, 0]])
    >>> sequence = GraphSnapshotSequence.from_arrays(
    ...     [[[1.0], [2.0]], [[3.0], [4.0]]], edges, entity_ids=["north", "south"]
    ... )
    >>> snapshots_to_frame(sequence)
       north  south
    0    1.0    2.0
    1    3.0    4.0
    """
    pandas = _pandas()
    if names is None:
        names = getattr(snapshots, "entity_ids", None)
    values = torch.stack(
        [snapshot.x[:, channel].detach().cpu() for snapshot in snapshots]
    )
    if names is not None and len(names) != values.shape[1]:
        msg = f"got {len(names)} names for {values.shape[1]} nodes"
        raise ValueError(msg)
    return pandas.DataFrame(values.numpy(), index=index, columns=names)
