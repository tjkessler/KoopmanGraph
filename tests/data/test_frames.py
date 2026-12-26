"""Tables with named nodes: matching, direction, times, gaps, and errors."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from koopman_graph import GraphDMDBaseline, GraphSnapshotSequence
from koopman_graph.data import snapshots_to_frame

pd = pytest.importorskip("pandas")
nx = pytest.importorskip("networkx")


def _table(columns: str = "abcd", rows: int = 30) -> pd.DataFrame:
    values = np.random.default_rng(0).normal(size=(rows, len(columns))).cumsum(axis=0)
    return pd.DataFrame(values, columns=list(columns))


def _links(sequence: GraphSnapshotSequence) -> set[tuple[str, str]]:
    names = sequence.entity_ids
    return {(names[i], names[j]) for i, j in sequence.edge_index.T.tolist()}


def test_order_of_nodes_does_not_matter() -> None:
    """Shuffled columns and shuffled nodes give the same fitted coupling."""
    rng = np.random.default_rng(1)
    names = [f"n{index}" for index in range(12)]
    graph = nx.path_graph(12)
    adjacency = nx.to_numpy_array(graph)
    average = adjacency / adjacency.sum(axis=1, keepdims=True)
    state, rows = rng.normal(size=12), []
    for _ in range(60):
        rows.append(state)
        state = 0.7 * state + 0.25 * average @ state + 0.1 * rng.normal(size=12)
    table = pd.DataFrame(rows, columns=names)
    named = nx.relabel_nodes(graph, dict(enumerate(names)))
    shuffled = nx.Graph()
    shuffled.add_nodes_from(rng.permutation(names))
    shuffled.add_edges_from(named.edges)
    fits = []
    for frame, links in (
        (table, named),
        (table[rng.permutation(names)], shuffled),
    ):
        sequence = GraphSnapshotSequence.from_frame(frame, links, dtype=torch.float64)
        model = GraphDMDBaseline(adjacency="random_walk", dictionary="linear")
        fits.append(model.fit(sequence).coefficients()["x0"])
    assert fits[0]["W(x0)"] == pytest.approx(fits[1]["W(x0)"], rel=1e-9)
    assert fits[0]["W(x0)"] == pytest.approx(0.25, abs=0.1)


def test_names_must_match() -> None:
    graph = nx.Graph([("a", "b"), ("b", "c"), ("c", "e")])
    with pytest.raises(ValueError, match="without a match: 'd'.*without a column: 'e'"):
        GraphSnapshotSequence.from_frame(_table(), graph)
    numbers = _table().rename(columns=dict(zip("abcd", "0123", strict=True)))
    with pytest.raises(ValueError, match="differ only in type"):
        GraphSnapshotSequence.from_frame(numbers, nx.path_graph(4))
    twice = _table().rename(columns={"b": "a"})
    with pytest.raises(ValueError, match="several columns named 'a'"):
        GraphSnapshotSequence.from_frame(twice, graph)


def test_one_way_edges_need_a_meaning() -> None:
    graph = nx.DiGraph([("a", "b"), ("b", "c"), ("c", "d")])
    with pytest.raises(ValueError, match="edge_meaning='influences'"):
        GraphSnapshotSequence.from_frame(_table(), graph)
    read = {
        meaning: _links(
            GraphSnapshotSequence.from_frame(_table(), graph, edge_meaning=meaning)
        )
        for meaning in ("influences", "depends_on")
    }
    # An edge starts at the node that reads the other one.
    assert read["influences"] == {("b", "a"), ("c", "b"), ("d", "c")}
    assert read["depends_on"] == {("a", "b"), ("b", "c"), ("c", "d")}
    # The influence of an upstream node is found with "random_walk".
    rng = np.random.default_rng(0)
    state, rows = rng.normal(size=4), []
    for _ in range(80):
        rows.append(state)
        state = 0.5 * state + 0.4 * np.r_[0.0, state[:-1]] + 0.2 * rng.normal(size=4)
    table = pd.DataFrame(rows, columns=list("abcd"))
    sequence = GraphSnapshotSequence.from_frame(table, graph, edge_meaning="influences")
    model = GraphDMDBaseline(adjacency="random_walk", dictionary="linear").fit(sequence)
    assert model.coefficients()["x0"]["W(x0)"] == pytest.approx(0.4, abs=0.1)


def test_weights_come_from_edges_or_the_matrix() -> None:
    graph = nx.Graph()
    graph.add_weighted_edges_from([("a", "b", 2.0), ("b", "c", 3.0), ("c", "d", 4.0)])
    matrix = nx.to_pandas_adjacency(graph)
    matrix = matrix.loc[list("dcba"), list("bdac")]
    scale = pd.Series({"d": 1.0, "c": 1.0, "b": 0.5, "a": 1.0})
    for links in (graph, matrix):
        sequence = GraphSnapshotSequence.from_frame(_table(), links)
        weights = dict(
            zip(
                map(tuple, sequence.edge_index.T.tolist()),
                sequence.edge_weight.tolist(),
                strict=True,
            )
        )
        assert weights == {
            (0, 1): 2.0,
            (1, 0): 2.0,
            (1, 2): 3.0,
            (2, 1): 3.0,
            (2, 3): 4.0,
            (3, 2): 4.0,
        }
        scaled = GraphSnapshotSequence.from_frame(_table(), links, node_scale=scale)
        reads_b = scaled.edge_index[0] == 1
        assert torch.equal(
            scaled.edge_weight[reads_b], 0.5 * sequence.edge_weight[reads_b]
        )
        assert torch.equal(scaled.edge_weight[~reads_b], sequence.edge_weight[~reads_b])
    plain = GraphSnapshotSequence.from_frame(_table(), graph, weight=None)
    assert plain.edge_weight is None
    graph.add_edge("a", "d")
    with pytest.raises(ValueError, match="some edges have the attribute"):
        GraphSnapshotSequence.from_frame(_table(), graph)
    with pytest.raises(ValueError, match="parallel edges"):
        GraphSnapshotSequence.from_frame(_table(), nx.MultiGraph(graph))
    matrix.iloc[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN or infinite"):
        GraphSnapshotSequence.from_frame(_table(), matrix)
    with pytest.raises(TypeError, match="graph must be a networkx"):
        GraphSnapshotSequence.from_frame(_table(), np.eye(4))


def test_rows_become_times() -> None:
    graph = nx.path_graph(["a", "b", "c", "d"])
    table = _table(rows=4)
    assert GraphSnapshotSequence.from_frame(table, graph).timestamps is None
    hours = table.set_index(
        pd.to_datetime(
            [
                "2026-01-01 00:00",
                "2026-01-01 01:00",
                "2026-01-01 01:30",
                "2026-01-02 00:00",
            ]
        )
    )
    sequence = GraphSnapshotSequence.from_frame(hours, graph, time_unit="h")
    assert sequence.timestamps.tolist() == [0.0, 1.0, 1.5, 24.0]
    numbered = table.set_index(pd.Index([0.0, 0.1, 0.4, 0.5]))
    sequence = GraphSnapshotSequence.from_frame(numbered, graph)
    assert sequence.timestamps.tolist() == [0.0, 0.1, 0.4, 0.5]
    months = table.set_index(pd.period_range("2026-01", periods=4, freq="M"))
    assert GraphSnapshotSequence.from_frame(
        months, graph, time_unit="D"
    ).timestamps.tolist() == [0.0, 31.0, 59.0, 90.0]
    with pytest.raises(ValueError, match="in time order"):
        GraphSnapshotSequence.from_frame(hours.iloc[::-1], graph)
    with pytest.raises(ValueError, match="dates or numbers"):
        GraphSnapshotSequence.from_frame(table.set_index(pd.Index(list("wxyz"))), graph)


def test_tables_can_share_a_clock() -> None:
    """The same origin puts two parts of a table on one time axis."""
    index = pd.date_range("2026-03-01", periods=6, freq="h", tz="UTC")
    table = pd.DataFrame({"a": range(6), "b": range(6)}, index=index, dtype=float)
    graph = nx.path_graph(["a", "b"])
    for origin in (index[0], "2026-03-01T00:00+00:00", index[0].to_pydatetime()):
        later = GraphSnapshotSequence.from_frame(
            table.iloc[4:], graph, time_unit="min", origin=origin
        )
        assert later.timestamps.tolist() == [240.0, 300.0]
    local = table.tz_convert("Europe/Berlin").iloc[4:]
    later = GraphSnapshotSequence.from_frame(
        local, graph, time_unit="h", origin="2026-03-01"
    )
    assert later.timestamps.tolist() == [5.0, 6.0]
    with pytest.raises(ValueError, match="time zone"):
        GraphSnapshotSequence.from_frame(
            table.tz_localize(None), graph, origin="2026-03-01T00:00+00:00"
        )


def test_missing_values_are_masked_and_filled_from_the_past() -> None:
    graph = nx.path_graph(["a", "b", "c"])
    first = pd.DataFrame(
        {"a": [np.nan, 1.0, 2.0], "b": [4.0, np.nan, 6.0], "c": [8.0, 9.0, 7.0]}
    )
    second = first.fillna(0.0) + 10
    sequence = GraphSnapshotSequence.from_frame({"p": first, "q": second}, graph)
    assert sequence.observation_masks.tolist() == [
        [False, True, True],
        [True, False, True],
        [True, True, True],
    ]
    assert sequence.in_channels == 2
    # Before the first reading, the mean of the others at that time.
    assert sequence[0].x[0].tolist() == [6.0, 16.0]
    assert sequence[1].x[1].tolist() == [4.0, 14.0]
    with pytest.raises(ValueError, match="no complete reading"):
        GraphSnapshotSequence.from_frame(first * np.nan, graph)


def test_inputs_are_matched_and_complete() -> None:
    graph = nx.path_graph(["a", "b", "c", "d"])
    table, loads = _table(), _table("dcba")
    sequence = GraphSnapshotSequence.from_frame(
        table, graph, inputs={"load": loads, "wind": 2 * loads}
    )
    assert sequence.control_inputs.shape == (30, 4, 2)
    assert sequence.control_inputs[3, 0].tolist() == pytest.approx(
        [loads["a"][3], 2 * loads["a"][3]]
    )
    with pytest.raises(ValueError, match="other rows than the first"):
        GraphSnapshotSequence.from_frame(table, graph, inputs=loads.iloc[:-1])
    loads.iloc[2, 1] = np.nan
    with pytest.raises(ValueError, match="inputs must not have missing"):
        GraphSnapshotSequence.from_frame(table, graph, inputs=loads)
    with pytest.raises(TypeError, match="must be a pandas DataFrame"):
        GraphSnapshotSequence.from_frame(table.to_numpy(), graph)
    with pytest.raises(ValueError, match="at least one table"):
        GraphSnapshotSequence.from_frame({}, graph)


def test_forecasts_return_to_a_table() -> None:
    graph = nx.path_graph(["a", "b", "c", "d"])
    table = _table()
    sequence = GraphSnapshotSequence.from_frame(table, graph, dtype=torch.float64)
    pd.testing.assert_frame_equal(snapshots_to_frame(sequence), table)
    model = GraphDMDBaseline(adjacency="laplacian").fit(sequence)
    forecast = model.predict(sequence[-1], 3)
    result = snapshots_to_frame(forecast, sequence.entity_ids, index=[30, 31, 32])
    assert list(result.columns) == list("abcd")
    assert result.loc[32, "c"] == float(forecast[2].x[2, 0])
    assert list(snapshots_to_frame(forecast).columns) == [0, 1, 2, 3]
    with pytest.raises(ValueError, match="2 names for 4 nodes"):
        snapshots_to_frame(forecast, ["a", "b"])


def test_small_weights_can_go_one_way() -> None:
    """Whether a matrix is symmetric must not depend on its units."""
    matrix = pd.DataFrame(0.0, index=list("abcd"), columns=list("abcd"))
    matrix.loc["a", "b"] = matrix.loc["b", "c"] = matrix.loc["c", "d"] = 2e-9
    with pytest.raises(ValueError, match="one-way edges"):
        GraphSnapshotSequence.from_frame(_table(), matrix)
    sequence = GraphSnapshotSequence.from_frame(
        _table(), matrix, edge_meaning="influences"
    )
    assert _links(sequence) == {("b", "a"), ("c", "b"), ("d", "c")}


def test_directed_graphs_with_both_directions_are_undirected() -> None:
    graph = nx.path_graph(list("abcd")).to_directed()
    sequence = GraphSnapshotSequence.from_frame(_table(), graph)
    undirected = GraphSnapshotSequence.from_frame(_table(), nx.path_graph(list("abcd")))
    assert _links(sequence) == _links(undirected)
    assert sequence.edge_index.shape == undirected.edge_index.shape
    graph.edges["a", "b"]["weight"] = 2.0
    for u, v in set(graph.edges) - {("a", "b")}:
        graph.edges[u, v]["weight"] = 1.0
    with pytest.raises(ValueError, match="one-way edges"):
        GraphSnapshotSequence.from_frame(_table(), graph)


def test_a_misspelled_weight_is_an_error() -> None:
    graph = nx.path_graph(list("abcd"))
    nx.set_edge_attributes(graph, 2.0, "capacity")
    with pytest.raises(ValueError, match="no edge has the attribute 'capasity'"):
        GraphSnapshotSequence.from_frame(_table(), graph, weight="capasity")
    weighted = GraphSnapshotSequence.from_frame(_table(), graph, weight="capacity")
    assert weighted.edge_weight.tolist() == [2.0] * 6
    assert GraphSnapshotSequence.from_frame(_table(), graph).edge_weight is None
