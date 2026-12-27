"""Least squares with known kinds of nodes and edges, against exact answers."""

from __future__ import annotations

from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import pytest
import torch
from torch_geometric.data import Data

from koopman_graph import (
    GraphDMDBaseline,
    GraphSnapshotSequence,
    MultiTrajectory,
    select_graph_dmd,
)
from koopman_graph.adaptation import KoopmanObserver
from koopman_graph.analysis import koopman_spectral_clustering
from koopman_graph.analysis.residuals import spectral_residuals
from koopman_graph.analysis.spectrum import decode_mode_shapes
from koopman_graph.baselines import graph_dmd
from koopman_graph.export import export_inference_module
from koopman_graph.identification.graph_operator import _regressors
from koopman_graph.metrics import evaluate_forecast
from koopman_graph.operators._growth import linear_step_radius
from koopman_graph.operators._kinds import KindGraphOperator, graph_changes

# Own matrix, coupling along edges of kind 5, along edges of kind 9, and offset, for
# nodes of kind 2 and nodes of kind 7.
OWN = {
    2: torch.tensor([[0.9, 0.1], [-0.2, 0.8]], dtype=torch.float64),
    7: torch.tensor([[0.7, -0.1], [0.1, 0.95]], dtype=torch.float64),
}
NEAR = {
    2: torch.tensor([[-0.03, 0.0], [0.02, -0.01]], dtype=torch.float64),
    7: torch.tensor([[-0.06, 0.01], [0.0, -0.02]], dtype=torch.float64),
}
FAR = {
    2: torch.tensor([[0.02, 0.01], [0.0, 0.01]], dtype=torch.float64),
    7: torch.tensor([[-0.01, 0.0], [0.03, 0.0]], dtype=torch.float64),
}
OFFSET = {2: torch.tensor([0.1, 0.0]).double(), 7: torch.tensor([-0.2, 0.3]).double()}
DRIVE = {2: torch.tensor([0.5, 0.0]).double(), 7: torch.tensor([0.0, -0.4]).double()}


def network(
    nodes: int, seed: int, *, edges: bool, alike: bool = False
) -> tuple[Data, torch.Tensor]:
    """Return a random graph with kinds, and its true matrix without offsets."""
    generator = np.random.default_rng(seed)
    graph = nx.connected_watts_strogatz_graph(nodes, 4, 0.3, seed=seed)
    links = np.array([*graph.edges, *((v, u) for u, v in graph.edges)]).T
    node_type = torch.tensor(generator.choice([2, 7], nodes))
    node_type[:2] = torch.tensor([2, 7])
    if alike:
        node_type[:] = 2
    label = {frozenset(pair): generator.choice([5, 9]) for pair in graph.edges}
    edge_type = torch.tensor([label[frozenset(pair)] for pair in links.T.tolist()])
    data = Data(edge_index=torch.tensor(links), num_nodes=nodes, node_type=node_type)
    data.edge_type = edge_type
    matrix = torch.zeros(nodes, 2, nodes, 2, dtype=torch.float64)
    for node in range(nodes):
        kind = int(node_type[node])
        matrix[node, :, node] += OWN[kind]
        for (first, last), sort in zip(
            links.T.tolist(), edge_type.tolist(), strict=True
        ):
            if first == node:
                block = FAR[kind] if edges and sort == 9 else NEAR[kind]
                matrix[node, :, node] += block
                matrix[node, :, last] -= block
    return data, matrix.reshape(2 * nodes, 2 * nodes)


def record(
    nodes: int,
    seed: int,
    *,
    steps: int = 30,
    edges: bool = False,
    noise: float = 0.0,
    offset: bool = True,
    inputs: str | None = None,
    alike: bool = False,
) -> tuple[GraphSnapshotSequence, torch.Tensor]:
    """Return a recording of the true system, and its matrix."""
    graph, matrix = network(nodes, seed, edges=edges, alike=alike)
    generator = torch.Generator().manual_seed(seed)
    push = torch.stack([OFFSET[int(kind)] for kind in graph.node_type]) * offset
    state = torch.randn(nodes, 2, generator=generator, dtype=torch.float64)
    shape = {None: (steps, nodes, 1), "own": (steps, nodes, 1), "common": (steps, 1)}
    u = torch.randn(shape[inputs], generator=generator, dtype=torch.float64)
    react = torch.stack([DRIVE[int(kind)] for kind in graph.node_type])
    readings = [state]
    for step in range(steps - 1):
        state = (matrix @ state.reshape(-1)).reshape(nodes, 2) + push
        if inputs is not None:
            state = state + react * (u[step] if inputs == "own" else u[step][None])
        readings.append(state)
    x = torch.stack(readings)
    x = x + noise * torch.randn(x.shape, generator=generator, dtype=torch.float64)
    sequence = GraphSnapshotSequence.from_arrays(
        x,
        graph.edge_index,
        node_type=graph.node_type,
        edge_type=graph.edge_type,
        control_inputs=None if inputs is None else u,
        dtype=torch.float64,
    )
    return sequence, matrix


def train(count: int = 4, **options: object) -> MultiTrajectory:
    """Return recordings of small networks."""
    return MultiTrajectory([record(10, seed, **options)[0] for seed in range(count)])


def test_node_kinds_are_exact_on_an_unseen_network() -> None:
    """Two kinds with different equations are recovered, one shared rule fails."""
    data, target = train(), record(25, 99)[0]
    model = GraphDMDBaseline(adjacency="laplacian", node_kinds=True).fit(data)
    forecast = torch.stack([g.x for g in model.predict(target[0], 20)])
    truth = torch.stack([target[t].x for t in range(1, 21)])
    assert torch.allclose(forecast, truth, atol=1e-6)
    shared = GraphDMDBaseline(adjacency="laplacian").fit(data)
    wrong = torch.stack([g.x for g in shared.predict(target[0], 20)])
    assert float((wrong - truth).abs().max()) > 0.1
    found = model.coefficients(["a", "b"], None)
    assert found["a (node kind 7)"]["b"] == pytest.approx(-0.1, abs=1e-6)
    assert found["b (node kind 2)"]["L(a)"] == pytest.approx(0.02, abs=1e-6)
    assert found["b (node kind 7)"]["1"] == pytest.approx(0.3, abs=1e-6)


def test_edge_kinds_are_exact_on_an_unseen_network() -> None:
    """Edges of two kinds have matrices of their own for each kind of node."""
    data = train(6, edges=True)
    target, matrix = record(20, 99, edges=True)
    model = GraphDMDBaseline(
        adjacency="laplacian", node_kinds=True, edge_kinds=True
    ).fit(data)
    forecast = torch.stack([g.x for g in model.predict(target[0], 20)])
    truth = torch.stack([target[t].x for t in range(1, 21)])
    assert torch.allclose(forecast, truth, atol=1e-6)
    space = model.state_space(target[0])
    assert torch.allclose(space.A, matrix, atol=1e-6)
    found = model.coefficients()
    assert found["x0 (node kind 2)"]["L[9](x0)"] == pytest.approx(0.02, abs=1e-6)


def test_spectrum_growth_and_forecast_use_the_same_matrix() -> None:
    """Eigenvalues are those of the true network."""
    target, matrix = record(15, 5)
    model = GraphDMDBaseline(adjacency="laplacian", node_kinds=True).fit(train())
    truth = torch.linalg.eigvals(matrix)
    found = model.spectrum(target[0]).eigenvalues
    for value in truth:
        assert float((found - value).abs().min()) < 1e-6
    report = model.growth(target[0])
    # The constant observable has the eigenvalue 1.
    assert report.spectral_radius == pytest.approx(
        max(1.0, float(truth.abs().max())), abs=1e-6
    )


def test_radius_of_a_large_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """The estimate for large networks agrees with the exact radius."""
    target = record(40, 3)[0]
    model = GraphDMDBaseline(
        adjacency="laplacian", node_kinds=True, dictionary="linear"
    ).fit(train(offset=False))
    step = model.operator.bind(target[0])
    exact = linear_step_radius(step, target.edge_index, 40)
    monkeypatch.setattr("koopman_graph.operators._growth._MAX_DENSE_STATES", 1)
    assert linear_step_radius(step, target.edge_index, 40) == pytest.approx(
        exact, rel=0.01
    )


@pytest.mark.parametrize("inputs", ["own", "common"])
def test_inputs_act_by_kind(inputs: str) -> None:
    """Every node kind has its own reaction to the inputs."""
    data = train(inputs=inputs)
    target = record(18, 77, inputs=inputs)[0]
    model = GraphDMDBaseline(adjacency="laplacian", node_kinds=True).fit(data)
    controls = [target.control_inputs[t] for t in range(20)]
    forecast = torch.stack(
        [g.x for g in model.predict(target[0], 20, controls=controls)]
    )
    truth = torch.stack([target[t].x for t in range(1, 21)])
    assert torch.allclose(forecast, truth, atol=1e-5)
    space = model.state_space(target[0])
    state = target[0].x.reshape(-1)
    after = space.A @ state + space.B @ controls[0].reshape(-1) + space.offset
    assert torch.allclose(after, truth[0].reshape(-1), atol=1e-6)


@pytest.mark.parametrize("correct_noise", [False, True])
def test_one_kind_changes_nothing(correct_noise: bool) -> None:
    """If all nodes and edges are alike, the result is that without kinds."""
    data = []
    for sequence in train(6, noise=0.02, alike=True):
        snapshots = [snapshot.clone() for snapshot in sequence]
        for snapshot in snapshots:
            snapshot.edge_type = torch.ones(snapshot.num_edges, dtype=torch.long)
        data.append(GraphSnapshotSequence(snapshots))
    settings = {"adjacency": "laplacian", "correct_noise": correct_noise}
    plain = GraphDMDBaseline(**settings).fit(data)
    kinds = GraphDMDBaseline(**settings, node_kinds=True, edge_kinds=True).fit(data)
    left, right = plain._factors_by_kind(), kinds._factors_by_kind()
    assert torch.allclose(left, right, atol=1e-12)
    assert plain._training.residual == pytest.approx(kinds._training.residual)
    if correct_noise:
        first = plain.mode_intervals(data[0][0])
        second = kinds.mode_intervals(data[0][0])
        assert torch.allclose(first.growth_rates, second.growth_rates, atol=1e-8)
        assert torch.allclose(
            first.growth_rate_errors, second.growth_rate_errors, rtol=1e-6
        )


def test_intervals_contain_the_true_rates() -> None:
    """Noise-corrected decay rates of a network with two kinds are covered."""
    hits, total = 0, 0
    for repeat in range(6):
        data = [
            record(10, 100 * repeat + seed, noise=0.03, offset=False, steps=40)[0]
            for seed in range(12)
        ]
        target, matrix = record(10, 1000 + repeat, offset=False)
        model = GraphDMDBaseline(
            adjacency="laplacian",
            dictionary="linear",
            node_kinds=True,
            correct_noise=True,
        ).fit(data)
        modes = model.mode_intervals(target[0], level=0.95)
        truth = torch.linalg.eigvals(matrix)
        for value, ends in zip(
            modes.eigenvalues, modes.growth_rate_intervals, strict=True
        ):
            near = truth[(truth - value).abs().argmin()]
            rate = float(torch.log(near.abs()))
            hits += float(ends[0]) <= rate <= float(ends[1])
            total += 1
    assert hits / total > 0.85


def test_fit_in_pieces_with_kinds(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reading the data in pieces gives the same coefficients for each kind."""
    data = train(noise=0.05, edges=True)
    settings = {"adjacency": "laplacian", "node_kinds": True, "edge_kinds": True}
    whole = GraphDMDBaseline(**settings).fit(data)
    monkeypatch.setattr(graph_dmd, "_MAX_VALUES_AT_ONCE", 1)
    monkeypatch.setattr(graph_dmd, "_VALUES_PER_PIECE", 900)
    pieces = GraphDMDBaseline(**settings).fit(data)
    assert torch.allclose(
        whole._factors_by_kind(), pieces._factors_by_kind(), atol=1e-9
    )
    assert whole._training.residual == pytest.approx(pieces._training.residual)
    assert whole.summary() == pieces.summary()


def test_save_and_load(tmp_path: Path) -> None:
    """A stored model knows its kinds."""
    model = GraphDMDBaseline(
        adjacency="laplacian", node_kinds=True, edge_kinds=True, correct_noise=True
    ).fit(train(6, noise=0.02, edges=True))
    model.save(tmp_path / "model.safetensors")
    again = GraphDMDBaseline.load(tmp_path / "model.safetensors")
    target = record(12, 50, edges=True)[0]
    left = model.predict(target[0], 5)[-1].x
    assert torch.equal(left, again.predict(target[0], 5)[-1].x)
    assert again.summary() == model.summary()
    assert again.standard_errors() == model.standard_errors()


def test_table_has_the_kind_of_each_row() -> None:
    """Fitting the rows of one kind in another package gives the same equation."""
    data = train(noise=0.02)
    model = GraphDMDBaseline(adjacency="laplacian", node_kinds=True).fit(data)
    table = pd.DataFrame(model.regression_table(data))
    names = list(next(iter(model.coefficients().values())))
    rows = table[table.node_kind == 7]
    solution = np.linalg.lstsq(rows[names], rows["next x1"], rcond=None)[0]
    expected = list(model.coefficients()["x1 (node kind 7)"].values())
    assert solution == pytest.approx(expected, abs=1e-5)


def test_observer_uses_the_kinds() -> None:
    """The state of an unseen network is found although some nodes never report."""
    target = record(12, 31, steps=60)[0]
    masks = torch.ones(60, 12, dtype=torch.bool)
    masks[:, [3, 8]] = False
    x = torch.stack([snapshot.x for snapshot in target])
    seen = GraphSnapshotSequence.from_arrays(
        torch.where(masks[..., None], x, 99.0),
        target.edge_index,
        node_type=target[0].node_type,
        observation_masks=masks,
        dtype=torch.float64,
    )
    model = GraphDMDBaseline(adjacency="laplacian", node_kinds=True).fit(train())
    observer = KoopmanObserver(model, process_noise=1e-6, observation_noise=1e-6)
    states = observer.filter(seen).latents[:, :, :2]
    assert float((states[-1] - x[-1]).abs().max()) < 0.02


def test_scores_and_forecasts_keep_the_kinds() -> None:
    """Forecast snapshots can start the next forecast."""
    target = record(12, 31, steps=40)[0]
    model = GraphDMDBaseline(adjacency="laplacian", node_kinds=True).fit(train())
    result = evaluate_forecast(model, target, horizons=(1, 10))
    assert result.horizons[-1].rmse < 1e-5
    first = model.predict(target[0], 5)
    again = model.predict(first[-1], 5)
    assert torch.allclose(again[-1].x, target[10].x, atol=1e-6)
    bare = [Data(edge_index=target.edge_index) for _ in range(5)]
    known = model.predict(target[0], 5, future_topologies=bare)
    assert torch.allclose(known[-1].x, target[5].x, atol=1e-6)


def test_the_search_tries_kinds() -> None:
    """Kinds are used if they help on held-out networks, and not otherwise."""
    data = train(6, noise=0.01)
    choice = select_graph_dmd(data, horizon=8, delays=(1,), dictionary=("affine",))
    assert choice.model.node_kinds
    alike = []
    for sequence in data:
        snapshots = [snapshot.clone() for snapshot in sequence]
        generator = torch.Generator().manual_seed(len(alike))
        x = torch.randn(10, 1, generator=generator, dtype=torch.float64)
        for snapshot in snapshots:
            snapshot.x = x
            noise = torch.randn(10, 1, generator=generator, dtype=torch.float64)
            x = 0.9 * x + 0.1 * noise
        alike.append(GraphSnapshotSequence(snapshots))
    choice = select_graph_dmd(alike, horizon=4, delays=(1,), dictionary=("affine",))
    assert not choice.model.node_kinds
    assert not choice.model.edge_kinds


def test_unsuitable_kinds() -> None:
    """Missing, changing, and unknown kinds are refused with a reason."""
    data = train()
    model = GraphDMDBaseline(adjacency="laplacian", node_kinds=True).fit(data)
    target = record(12, 31)[0]
    without = Data(x=target[0].x, edge_index=target.edge_index)
    with pytest.raises(ValueError, match="no node_type"):
        model.predict(without, 3)
    strange = target[0].clone()
    strange.node_type = torch.full((12,), 4)
    with pytest.raises(ValueError, match=r"node kind\(s\) \[4\] did not occur"):
        model.predict(strange, 3)
    floats = target[0].clone()
    floats.node_type = torch.ones(12)
    with pytest.raises(ValueError, match="whole numbers"):
        model.predict(floats, 3)
    snapshots = [snapshot.clone() for snapshot in data[0]]
    snapshots[4].node_type = snapshots[4].node_type.flip(0) + 1
    before = model._factors_by_kind().clone()
    with pytest.raises(ValueError, match="same node_type"):
        model.fit(GraphSnapshotSequence(snapshots))
    assert torch.equal(model._factors_by_kind(), before)
    with pytest.raises(ValueError, match="filter_degree <= 1"):
        GraphDMDBaseline(filter_degree=2, edge_kinds=True)
    x = torch.zeros(3, 4, 1)
    edges = torch.tensor([[0, 1], [1, 0]])
    with pytest.raises(ValueError, match=r"node_type must have shape \(4,\)"):
        GraphSnapshotSequence.from_arrays(x, edges, node_type=[1, 2])
    with pytest.raises(ValueError, match="edge_type must contain whole numbers"):
        GraphSnapshotSequence.from_arrays(x, edges, edge_type=[1.5, 2.0])


def test_kinds_from_tables() -> None:
    """Kinds are matched to columns and edges by name."""
    table = pd.DataFrame({"b": [1.0, 2.0, 4.0], "a": [3.0, 2.0, 1.0], "c": [5.0, 6, 7]})
    graph = nx.DiGraph()
    graph.add_edge("a", "b", kind=1)
    graph.add_edge("b", "c", kind=2)
    sequence = GraphSnapshotSequence.from_frame(
        table,
        graph,
        edge_meaning="influences",
        node_type={"a": 0, "b": 1, "c": 1},
        edge_type="kind",
    )
    assert sequence[0].node_type.tolist() == [1, 0, 1]
    found = {
        (sequence.entity_ids[reader], sequence.entity_ids[read]): kind
        for reader, read, kind in zip(
            *sequence.edge_index.tolist(), sequence[0].edge_type.tolist(), strict=True
        )
    }
    assert found == {("b", "a"): 1, ("c", "b"): 2}
    with pytest.raises(ValueError, match="Number the kinds first"):
        GraphSnapshotSequence.from_frame(
            table,
            nx.Graph([("a", "b"), ("b", "c")]),
            node_type={"a": "load", "b": "load", "c": "generator"},
        )


@pytest.mark.parametrize(
    "adjacency", ["symmetric", "random_walk", "dual_random_walk", "laplacian"]
)
def test_kinds_of_edges_contain_the_model_without_kinds(adjacency: str) -> None:
    """The filters of all kinds add up, also if the edges of a kind go one way."""
    graph, _ = network(14, 3, edges=False)
    weight = torch.rand(graph.num_edges, dtype=torch.float64) + 0.5
    # Neighbors told apart by their kind: every kind has one-way edges.
    kind = (graph.node_type[graph.edge_index[1]] == 7).long()
    reader = KindGraphOperator(
        2, adjacency=adjacency, filter_degree=1, edge_kinds=(0, 1)
    )
    groups = [kind == 0, kind == 1]
    states = torch.randn(3, 14, 2, dtype=torch.float64)
    apart = _regressors(reader, states, graph.edge_index, weight, groups=groups)
    whole = _regressors(reader, states, graph.edge_index, weight)
    terms = 2 if adjacency == "dual_random_walk" else 1
    parts = apart[..., 2:].reshape(3, 14, 2, terms, 2).sum(dim=2)
    assert torch.allclose(parts, whole[..., 2:].reshape(3, 14, terms, 2), atol=1e-12)
    assert float(apart[..., 2:].abs().amin(dim=(0, 1)).max()) > 0


def test_neighbors_of_two_kinds_with_the_default_coupling() -> None:
    """The documented recipe finds the coupling between nodes of two kinds."""
    nodes, generator = 12, torch.Generator().manual_seed(0)
    first = torch.arange(nodes)
    after = (first + 1) % nodes
    edges = torch.stack([torch.cat([first, after]), torch.cat([after, first])])
    node_type = first % 2
    x = torch.randn(1, nodes, 1, generator=generator, dtype=torch.float64)
    push = torch.where(node_type == 0, -0.1, 0.15)[:, None].double()
    for _ in range(40):
        near = x[-1][(first - 1) % nodes] + x[-1][after]
        x = torch.cat([x, (0.7 * x[-1] + push * near)[None]])
    data = GraphSnapshotSequence.from_arrays(
        x,
        edges,
        node_type=node_type,
        edge_type=node_type[edges[1]],
        dtype=torch.float64,
    )
    model = GraphDMDBaseline(adjacency="symmetric", node_kinds=True, edge_kinds=True)
    forecast = model.fit(data.slice(0, 30)).predict(data[30], 10)
    assert torch.allclose(forecast[-1].x, data[40].x, atol=1e-8)


@pytest.mark.parametrize("pieces", [False, True])
@pytest.mark.parametrize("wiring", [False, True])
def test_edges_that_change_their_kind(
    monkeypatch: pytest.MonkeyPatch, pieces: bool, wiring: bool
) -> None:
    """A switched line gets the matrix of its kind at every step."""
    if pieces:
        monkeypatch.setattr(graph_dmd, "_MAX_VALUES_AT_ONCE", 1)
        monkeypatch.setattr(graph_dmd, "_VALUES_PER_PIECE", 400)
    graph, _ = network(10, 4, edges=False)
    generator = torch.Generator().manual_seed(1)
    x = torch.randn(10, 1, generator=generator, dtype=torch.float64)
    snapshots = [Data(x=x, edge_index=graph.edge_index)]
    snapshots[0].edge_type = torch.zeros(graph.num_edges, dtype=torch.long)
    for step in range(1, 50):
        edges = graph.edge_index[:, 2:] if wiring and step > 25 else graph.edge_index
        kind = torch.randint(0, 2, (edges.shape[1],), generator=generator)
        pull = torch.where(kind == 0, 0.05, -0.08).double()
        change = (x[edges[0]] - x[edges[1]]) * pull[:, None]
        x = 0.9 * x + torch.zeros_like(x).index_add(0, edges[0], change)
        snapshots.append(Data(x=x, edge_index=edges, edge_type=kind))
    data = GraphSnapshotSequence(snapshots, allow_dynamic_topology=wiring)
    model = GraphDMDBaseline(adjacency="laplacian", edge_kinds=True).fit(data)
    found = model.coefficients()["x0"]
    assert found["x0"] == pytest.approx(0.9, abs=1e-6)
    assert found["L[0](x0)"] == pytest.approx(0.05, abs=1e-6)
    assert found["L[1](x0)"] == pytest.approx(-0.08, abs=1e-6)
    if not pieces:
        assert evaluate_forecast(model, data, horizons=(5,)).horizons[0].rmse < 1e-6
        choice = select_graph_dmd(data, horizon=5, adjacency=("laplacian",))
        assert choice.model.edge_kinds


@pytest.mark.parametrize("recordings", [1, 2, 6])
def test_errors_of_a_rare_kind(recordings: int) -> None:
    """Its uncertainty comes from the recordings in which it occurs."""
    errors, scores = [], []
    for repeat in range(12):
        data = []
        for seed in range(12):
            generator = torch.Generator().manual_seed(1000 * repeat + seed)
            kind = torch.zeros(6, dtype=torch.long)
            if seed < recordings:
                kind[:2] = 1
            decay = torch.where(kind == 1, 0.6, 0.9).double()[:, None]
            x = torch.randn(80, 6, 1, generator=generator, dtype=torch.float64)
            for t in range(79):
                x[t + 1] = decay * x[t] + 0.3 * x[t + 1]
            data.append(
                GraphSnapshotSequence.from_arrays(
                    x, torch.zeros(2, 0), node_type=kind, dtype=torch.float64
                )
            )
        model = GraphDMDBaseline(
            adjacency="laplacian", filter_degree=0, node_kinds=True, correct_noise=True
        ).fit(data)
        error = model.standard_errors()["x0 (node kind 1)"]["x0"]
        value = model.coefficients()["x0 (node kind 1)"]["x0"]
        errors.append(error)
        scores.append((value - 0.6) / error)
    size = torch.tensor(scores).square().mean().sqrt()
    assert 0.5 < float(size) < 1.8


def test_the_search_survives_kinds_it_cannot_use() -> None:
    """Attributes that are no kinds, or unknown at the target, do no harm."""
    options = {"horizon": 5, "delays": (1,), "dictionary": ("affine",)}
    options["adjacency"] = ("laplacian",)
    data = train(4)
    plain = [record(10, seed)[0] for seed in range(4)]
    for value in (torch.rand(10), torch.eye(10), [f"n{k}" for k in range(10)]):
        for sequence in plain:
            for snapshot in sequence:
                snapshot.node_type = value
        with pytest.warns(UserWarning, match="node_type is not used"):
            choice = select_graph_dmd(plain, **options)
        assert not choice.model.node_kinds
    target = record(10, 50)[0][0]
    target.node_type = torch.full((10,), 3)
    with pytest.warns(UserWarning, match=r"node kind\(s\) \[3\] did not occur"):
        choice = select_graph_dmd(data, target=target, **options)
    assert not choice.model.node_kinds
    with pytest.raises(ValueError, match="did not occur"):
        select_graph_dmd(data, target=target, node_kinds=(True,), **options)


def test_clusters_with_kinds() -> None:
    """Clustering takes the kinds from the snapshot."""
    model = GraphDMDBaseline(adjacency="laplacian", node_kinds=True).fit(train())
    target = record(12, 31)[0][0]
    result = koopman_spectral_clustering(model, n_clusters=2, x_or_data=target)
    assert len(result.labels) == 12
    with pytest.raises(ValueError, match="as x_or_data"):
        koopman_spectral_clustering(
            model, n_clusters=2, edge_index=target.edge_index, num_nodes=12
        )


def test_kinds_from_attributes_and_wrong_input() -> None:
    """Node attributes work like edge attributes, and mistakes are explained."""
    table = pd.DataFrame({"b": [1.0, 2.0], "a": [3.0, 2.0]})
    graph = nx.Graph([("a", "b")])
    nx.set_node_attributes(graph, {"a": 4, "b": 6}, "sort")
    sequence = GraphSnapshotSequence.from_frame(table, graph, node_type="sort")
    assert sequence[0].node_type.tolist() == [6, 4]
    with pytest.raises(ValueError, match="no node has the attribute"):
        GraphSnapshotSequence.from_frame(table, graph, node_type="other")
    with pytest.raises(TypeError, match="by name"):
        GraphSnapshotSequence.from_frame(table, graph, node_type=[0, 1])
    with pytest.raises(ValueError, match="a missing value"):
        GraphSnapshotSequence.from_frame(
            table, graph, node_type={"a": 1, "b": float("nan")}
        )
    with pytest.raises(TypeError, match="name of an edge attribute"):
        GraphSnapshotSequence.from_frame(table, graph, edge_type=[0])
    with pytest.raises(ValueError, match="Number the kinds first"):
        GraphSnapshotSequence.from_arrays(
            torch.zeros(3, 2, 1), torch.tensor([[0], [1]]), node_type=["gen", "load"]
        )
    series = pd.Series([1, 2])
    made = GraphSnapshotSequence.from_arrays(
        torch.zeros(3, 2, 1), torch.tensor([[0], [1]]), node_type=series
    )
    assert made[0].node_type.tolist() == [1, 2]


@pytest.mark.parametrize("adjacency", ["random_walk", "symmetric", "dual_random_walk"])
@pytest.mark.parametrize("dictionary", ["affine", "quadratic"])
def test_uncertainty_with_kinds_of_edges(adjacency: str, dictionary: str) -> None:
    """Averages of the constant over all kinds add up to it, which does no harm."""
    first = torch.arange(12)
    edges = torch.stack([first, (first + 1) % 12])
    # Both directions are the same in a network of two-way edges.
    other = edges.flip(0)
    if adjacency == "dual_random_walk":
        other = torch.stack([first, (first + 3) % 12])
    edges = torch.cat([edges, other], dim=1)
    recordings = []
    for seed in range(10):
        generator = torch.Generator().manual_seed(seed)
        kinds = torch.randint(0, 2, (24,), generator=generator)
        kinds[:2] = torch.tensor([0, 1])
        pull = torch.zeros(12, 12, dtype=torch.float64)
        pull[edges[0], edges[1]] = torch.where(kinds == 0, 0.05, 0.15).double()
        noise = torch.randn(2, 90, 12, 1, generator=generator, dtype=torch.float64)
        x = [noise[0, 0]]
        for step in noise[0, 1:]:
            x.append(0.6 * x[-1] + pull @ x[-1] + 0.3 * step)
        recordings.append(
            GraphSnapshotSequence.from_arrays(
                torch.stack(x) + 0.05 * noise[1],
                edges,
                edge_type=kinds,
                dtype=torch.float64,
            )
        )
    data = MultiTrajectory(recordings)
    options = {"adjacency": adjacency, "dictionary": dictionary, "correct_noise": True}
    model = GraphDMDBaseline(edge_kinds=True, **options).fit(data)
    assert model._require_training().problem is None
    assert model.mode_intervals(data[0][0]).groups == 10
    found = model.coefficients()["x0"]
    errors = model.standard_errors()["x0"]
    name = {"symmetric": "A"}.get(adjacency, "W")
    for kind, value in enumerate((0.1, 0.3)):
        term = f"{name}[{kind}](x0)"
        assert abs(found[term] - value) < 4 * errors[term] < 0.2
    # What both kinds share is not determined, so it is split evenly.
    assert found[f"{name}[0](1)"] == pytest.approx(-found[f"{name}[1](1)"], abs=1e-9)
    assert all(np.isfinite(value) for value in errors.values())


def test_levels_of_many_recordings_with_kinds_in_a_list(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Kinds may be a list or an array, however many data there are."""
    data = train(4)
    levels = GraphDMDBaseline(adjacency="laplacian", node_kinds=True).fit(data)._noise
    for sequence in data:
        for snapshot in sequence:
            snapshot.node_type = snapshot.node_type.tolist()
    many = MultiTrajectory([item for item in data for _ in range(60)])
    monkeypatch.setattr("koopman_graph.baselines.noise._ROWS", 500)
    model = GraphDMDBaseline(adjacency="laplacian", node_kinds=True).fit(many)
    assert model.noise_levels().process.shape == levels.process.shape


def test_the_search_names_a_kind_without_data() -> None:
    """With kinds asked for, a kind that is never measured is the reason to fail."""
    recordings = []
    for seed in range(4):
        sequence = record(10, seed)[0]
        masks = torch.ones(len(sequence), 10, dtype=torch.bool)
        masks[:, sequence[0].node_type == 7] = False
        recordings.append(
            GraphSnapshotSequence(list(sequence), observation_masks=masks)
        )
    options = {"horizon": 5, "delays": (1,), "dictionary": ("affine",)}
    with pytest.raises(ValueError, match="some node kind has no usable reading"):
        select_graph_dmd(recordings, node_kinds=(True,), **options)


def test_modes_and_their_residuals_with_kinds() -> None:
    """Both read the kinds from the snapshot. The modes of the truth leave no error."""
    model = GraphDMDBaseline(adjacency="laplacian", node_kinds=True).fit(train())
    target, matrix = record(12, 31, steps=40)
    shapes = decode_mode_shapes(model, target[0])
    values = model.spectrum(target[0]).eigenvalues
    moving = (values - 1.0).abs() > 1e-9  # the constant has the eigenvalue 1
    assert shapes.shape == (len(values), 12, 2)
    for value, shape in zip(values[moving], shapes[moving], strict=True):
        flat = shape.reshape(-1).to(torch.complex128)
        assert torch.allclose(matrix.to(flat) @ flat, value * flat, atol=1e-5)
    residuals = spectral_residuals(model, target)
    assert float(residuals.residuals.max()) < 1e-5


@pytest.mark.parametrize("inputs", ["own", "common"])
def test_observer_with_kinds_and_inputs(inputs: str) -> None:
    """The filter follows known inputs, which act on each kind in its own way."""
    model = GraphDMDBaseline(adjacency="laplacian", node_kinds=True)
    model.fit(train(6, inputs=inputs))
    target = record(12, 31, steps=60, inputs=inputs)[0]
    x = torch.stack([snapshot.x for snapshot in target])
    masks = torch.ones(60, 12, dtype=torch.bool)
    masks[1:, [3, 8]] = False
    seen = GraphSnapshotSequence.from_arrays(
        torch.where(masks[..., None], x, 99.0),
        target.edge_index,
        node_type=target[0].node_type,
        control_inputs=target.control_inputs,
        observation_masks=masks,
        dtype=torch.float64,
    )
    observer = KoopmanObserver(model, process_noise=1e-8, observation_noise=1e-8)
    assert torch.allclose(observer.filter(seen).latents[..., :2], x, atol=1e-3)
    space = model.state_space(target[0])
    state = x[4].reshape(-1)
    push = target.control_at(4).reshape(-1)
    after = space.A @ state + space.B @ push + space.offset
    assert torch.allclose(after, x[5].reshape(-1), atol=1e-6)


def test_kinds_come_with_a_snapshot() -> None:
    """Edges alone do not tell the kinds, and other functions say so."""
    model = GraphDMDBaseline(adjacency="laplacian", node_kinds=True).fit(train())
    target = record(12, 31)[0][0]
    with pytest.raises(ValueError, match="Pass a snapshot with node_type"):
        model.spectrum(target.edge_index, num_nodes=12)
    with pytest.raises(ValueError, match="refuses node_kinds"):
        export_inference_module(model, target)
    with pytest.raises(ValueError, match="filter_degree"):
        KindGraphOperator(2, adjacency="laplacian", filter_degree=2, edge_kinds=(0, 1))


def test_kinds_of_edges_without_neighbors() -> None:
    """Models without hops, and graphs without edges, need no kinds of edges."""
    data = train(4, edges=True)
    alone = GraphDMDBaseline(filter_degree=0, edge_kinds=True, node_kinds=True)
    plain = GraphDMDBaseline(filter_degree=0, node_kinds=True)
    start = data[0][0]
    left, right = (model.fit(data).predict(start, 3) for model in (alone, plain))
    assert torch.allclose(left[-1].x, right[-1].x)
    model = GraphDMDBaseline(adjacency="laplacian", edge_kinds=True, node_kinds=True)
    model.fit(data)
    single = Data(
        x=start.x[:3],
        edge_index=torch.zeros(2, 0, dtype=torch.long),
        edge_type=torch.zeros(0, dtype=torch.long),
        node_type=torch.tensor([2, 2, 7]),
    )
    pairs = zip((2, 2, 7), single.x, strict=True)
    expected = [OWN[kind] @ x + OFFSET[kind] for kind, x in pairs]
    found = model.predict(single, 1)[0].x
    assert torch.allclose(found, torch.stack(expected), atol=1e-6)


def test_a_snapshot_without_kinds_counts_as_a_change() -> None:
    """One snapshot cannot stand for all if only some have kinds."""
    snapshots = [snapshot.clone() for snapshot in record(10, 1, edges=True)[0]]
    assert not graph_changes(GraphSnapshotSequence(snapshots), edge_kinds=True)
    del snapshots[5].edge_type
    assert graph_changes(GraphSnapshotSequence(snapshots), edge_kinds=True)


def test_problems_of_the_correction_name_the_kind() -> None:
    """Too few groups for one kind are reported with its number."""
    model = GraphDMDBaseline(adjacency="laplacian", node_kinds=True, correct_noise=True)
    model.fit(train(1, noise=0.01))
    problem = model._require_training().problem
    assert problem is not None and problem.startswith("for node kind ")
    with pytest.raises(ValueError, match="for node kind"):
        model.standard_errors()


def test_kinds_of_edges_in_tables_need_a_clear_meaning() -> None:
    """Mistakes in the attributes of edges are explained."""
    table = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 2.0]})
    both = nx.DiGraph()
    both.add_edge("a", "b", kind=1)
    both.add_edge("b", "a", kind=1)
    sequence = GraphSnapshotSequence.from_frame(table, both, edge_type="kind")
    assert sequence[0].edge_type.tolist() == [1, 1]
    both["b"]["a"]["kind"] = 2
    with pytest.raises(ValueError, match="Say what an edge from u to v means"):
        GraphSnapshotSequence.from_frame(table, both, edge_type="kind")
    del both["b"]["a"]["kind"]
    with pytest.raises(ValueError, match="has no attribute 'kind'"):
        GraphSnapshotSequence.from_frame(
            table, both, edge_type="kind", edge_meaning="depends_on"
        )
    with pytest.raises(TypeError, match="needs a networkx graph"):
        GraphSnapshotSequence.from_frame(
            table, pd.DataFrame([[0, 1], [1, 0]], list("ab"), list("ab")), node_type="k"
        )


def test_observer_takes_the_levels_of_each_kind() -> None:
    """A kind that is pushed harder is followed faster, without any settings."""
    kinds = torch.tensor([0, 1] * 5)
    first = torch.arange(10)
    ring = torch.stack([first, (first + 1) % 10])
    ring = torch.cat([ring, ring.flip(0)], dim=1)
    size = torch.tensor([0.05, 0.5], dtype=torch.float64)[kinds]

    def run(seed: int) -> tuple[GraphSnapshotSequence, torch.Tensor]:
        generator = torch.Generator().manual_seed(seed)
        draws = torch.randn(2, 400, 10, generator=generator, dtype=torch.float64)
        x = torch.zeros(400, 10, dtype=torch.float64)
        for t in range(399):
            x[t + 1] = 0.9 * x[t] + size * draws[0, t]
        readings = (x + 0.2 * draws[1])[..., None]
        sequence = GraphSnapshotSequence.from_arrays(
            readings, ring, node_type=kinds, dtype=torch.float64
        )
        return sequence, x

    options = {"adjacency": "random_walk", "node_kinds": True, "correct_noise": True}
    model = GraphDMDBaseline(**options).fit([run(seed)[0] for seed in range(4)])
    target, truth = run(9)
    found = KoopmanObserver(model).filter(target)
    wrong = (found.latents[50:, :, 0] - truth[50:]).square().mean(dim=0).sqrt()
    # The errors of a filter that knows the truth, from its steady state.
    for kind, best in ((0, 0.0807), (1, 0.187)):
        assert float(wrong[kinds == kind].mean()) == pytest.approx(best, rel=0.15)


def test_a_rare_kind_among_many_recordings_is_read() -> None:
    """The levels come from a part of the data, which includes every kind."""
    recordings = []
    for seed in range(210):
        sequence = record(10, seed, steps=12, noise=0.01, alike=seed != 1)[0]
        recordings.append(sequence)
    model = GraphDMDBaseline(adjacency="laplacian", node_kinds=True)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("koopman_graph.baselines.noise._ROWS", 5000)
        levels = model.fit(MultiTrajectory(recordings)).noise_levels()
    assert bool((levels.process_std > 0).all())
