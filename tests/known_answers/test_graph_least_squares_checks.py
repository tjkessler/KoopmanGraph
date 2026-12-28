"""Known answers of rarely used paths of the least-squares graph model.

They cover the growth check on special matrices, the settings search with one graph or
inputs common to all nodes, forecasts from plain tensors, and what wrong input reports.
"""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import Tensor
from torch_geometric.data import Data

from koopman_graph.baselines import GraphDMDBaseline, select_graph_dmd
from koopman_graph.baselines.graph_dmd import _is_same_graph
from koopman_graph.baselines.growth import grows_beyond_training
from koopman_graph.data import GraphSnapshotSequence, MultiTrajectory
from koopman_graph.graph_utils import graph_laplacian_matvec, scale_by_node
from koopman_graph.identification.graph_operator import (
    GraphRegression,
    graph_regression,
)
from koopman_graph.operators import _growth as growth
from koopman_graph.operators.graph import GraphKoopmanOperator

K_SELF = torch.tensor([[0.90, -0.30], [0.30, 0.85]], dtype=torch.float64)
K_NBR = torch.tensor([[-0.04, 0.00], [0.02, -0.05]], dtype=torch.float64)
EFFECT = torch.tensor([0.5, -0.2], dtype=torch.float64)


def _ring(num_nodes: int) -> Tensor:
    """Return an undirected ring."""
    node = torch.arange(num_nodes)
    edges = torch.stack([node, (node + 1) % num_nodes])
    return torch.cat([edges, edges.flip(0)], dim=1)


def _lollipop(num_nodes: int) -> Tensor:
    """Return an undirected ring in which node 0 also reads every other node."""
    dense = torch.zeros(num_nodes, num_nodes, dtype=torch.bool)
    dense[tuple(_ring(num_nodes))] = True
    dense[0, 1:] = dense[1:, 0] = True
    return dense.nonzero().T


def _record(
    edges: Tensor,
    seed: int,
    *,
    steps: int = 20,
    coupling: Tensor = K_NBR,
    edge_weight: Tensor | None = None,
    inputs: Tensor | None = None,
) -> GraphSnapshotSequence:
    """Advance a known law from a random state."""
    generator = torch.Generator().manual_seed(seed)
    shape = (int(edges.max()) + 1, 2)
    states = [torch.randn(shape, dtype=torch.float64, generator=generator)]
    for step in range(steps - 1):
        now = states[-1]
        after = now @ K_SELF.T
        after = after + (
            graph_laplacian_matvec(edges, now, edge_weight=edge_weight) @ coupling.T
        )
        if inputs is not None:
            after = after + inputs[step] * EFFECT
        states.append(after)
    return GraphSnapshotSequence.from_arrays(
        torch.stack(states),
        edges,
        edge_weight=edge_weight,
        control_inputs=inputs,
        dtype=torch.float64,
    )


def _fit(**settings: object) -> GraphDMDBaseline:
    options = {"adjacency": "laplacian", "dictionary": "linear", **settings}
    data = MultiTrajectory([_record(_lollipop(8 + seed), seed) for seed in range(3)])
    return GraphDMDBaseline(**options).fit(data)


# --- growth check


@pytest.mark.parametrize("against_the_edges", [False, True])
def test_influence_along_one_direction_only(against_the_edges: bool) -> None:
    """The shortcut for one direction agrees with the matrix of the whole network."""
    generator = torch.Generator().manual_seed(0)
    dense = torch.rand(9, 9, generator=generator) < 0.3
    dense[torch.arange(9), (torch.arange(9) + 1) % 9] = True
    edges = dense.fill_diagonal_(False).nonzero().T
    weight = 0.5 + torch.rand(edges.shape[1], dtype=torch.float64, generator=generator)
    operator = GraphKoopmanOperator(2, adjacency="dual_random_walk").double()
    along, against = operator._coupling_factors()
    used, unused = (against, along) if against_the_edges else (along, against)
    # Where all nodes move together the coupling damps, so the largest mode is another
    # one, which depends on the weights and the direction.
    coupling = -0.6 * K_SELF
    with torch.no_grad():
        operator._self.K.copy_(K_SELF)
        used.K.copy_(coupling)
        unused.K.zero_()
    share = torch.zeros(9, 9, dtype=torch.float64)
    share[tuple(edges.flip(0) if against_the_edges else edges)] = weight
    share = share / share.sum(dim=1, keepdim=True)
    network = torch.kron(torch.eye(9).double(), K_SELF) + torch.kron(share, coupling)
    expected = float(torch.linalg.eigvals(network).abs().max())
    radius = growth.network_spectral_radius(operator, edges, 9, weight)
    assert radius == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize("unit", [1.0, 1j])
def test_many_eigenvalues_keep_both_ends(unit: complex) -> None:
    """The radius of ``0.5 + μ`` and ``0.5 - μ`` peaks at the ends of ``μ``."""
    values = unit * torch.linspace(-1.0, 2.0, 5000, dtype=torch.float64)
    values = values[torch.randperm(5000, generator=torch.Generator().manual_seed(0))]
    assert len(growth._thin(values, 200)) == 200
    half = torch.tensor([[0.5]], dtype=torch.float64)
    for sign in (1.0, -1.0):
        slope = torch.full((1, 1), sign, dtype=torch.float64)
        expected = max(abs(0.5 + sign * unit * end) for end in (-1.0, 2.0))
        radius = growth.pencil_radius((half, slope), values)
        assert radius == pytest.approx(expected, rel=1e-3)


def test_large_one_way_ring_with_influence_in_one_direction() -> None:
    """Its modes are ``0.5 + 0.4 ω`` with ``ω`` on the unit circle, at most 0.9."""
    node = torch.arange(1100)
    edges = torch.stack([node, (node + 1) % 1100])
    operator = GraphKoopmanOperator(1, adjacency="dual_random_walk").double()
    along, against = operator._coupling_factors()
    with torch.no_grad():
        operator._self.K.fill_(0.5)
        along.K.fill_(0.4)
        against.K.zero_()
    assert growth.graph_eigenvalues("dual_random_walk", edges, 1100) is None
    radius = growth.network_spectral_radius(operator, edges, 1100)
    # An estimate, because so many nodes reach each other along one-way edges.
    assert radius == pytest.approx(0.9, rel=5e-3)


def test_values_that_overflow_count_as_growth() -> None:
    broken = torch.tensor([[math.inf]], dtype=torch.float64)
    points = torch.zeros(1, dtype=torch.float64)
    assert growth.pencil_radius((broken,), points) == math.inf
    assert growth._growth_rate(lambda state: 1e300 * state, 1e10 * torch.ones(2)) == (
        math.inf
    )
    assert grows_beyond_training(math.inf, 1.0, 1)


def test_largest_eigenvalue_of_a_matrix_with_two_different_ones() -> None:
    """The iteration ends after two steps, because nothing new is left."""
    generator = torch.Generator().manual_seed(1)
    direction = torch.randn(300, dtype=torch.float64, generator=generator)
    direction = direction / direction.norm()

    def apply(vector: Tensor) -> Tensor:
        return 2.0 * vector + 5.0 * direction * (direction @ vector)

    assert growth._largest_eigenvalue(apply, 300) == pytest.approx(7.0, rel=1e-12)


def test_maps_that_end_at_zero_do_not_grow() -> None:
    shift = torch.tensor([[0.0, 1.0], [0.0, 0.0]], dtype=torch.float64)
    start = torch.tensor([0.6, 0.8], dtype=torch.float64)
    assert growth._growth_rate(lambda state: shift @ state, start) == 0.0
    operator = GraphKoopmanOperator(2, adjacency="laplacian").double()
    zero = torch.zeros(2, 2, dtype=torch.float64)
    operator.set_dense_matrices(zero, zero)
    unit = torch.ones(2, dtype=torch.float64)
    edges = _ring(5)
    assert growth.amplification(operator, edges, 5, None, steps=3, scale=unit)[0] == 0
    # Coordinates that never vary cannot be disturbed.
    operator.set_dense_matrices(K_SELF, K_NBR)
    still = growth.amplification(operator, edges, 5, None, steps=3, scale=0 * unit)
    assert still == (0.0, 0)


def test_nodes_that_read_only_themselves_keep_their_units() -> None:
    loops = torch.arange(4).repeat(2, 1)
    units = growth._balancing_units(loops, torch.ones(4, dtype=torch.float64), 4)
    assert torch.equal(units, torch.zeros(4, dtype=torch.float64))


# --- settings search


def test_search_with_recordings_of_one_graph() -> None:
    """Without a second graph, single recordings are held out."""
    edges = _lollipop(9)
    result = select_graph_dmd([_record(edges, seed) for seed in range(3)], horizon=5)
    assert result.folds == 3
    assert result.settings["adjacency"] == "laplacian"
    assert result.settings["filter_degree"] == 1
    assert result.error < 1e-8
    assert "best without the graph" in str(result)


def test_search_with_inputs_common_to_all_nodes() -> None:
    generator = torch.Generator().manual_seed(0)
    recordings = [
        _record(
            _lollipop(8 + seed),
            seed,
            inputs=torch.randn(20, 1, dtype=torch.float64, generator=generator),
        )
        for seed in range(3)
    ]
    result = select_graph_dmd(recordings, horizon=5, filter_degree=(1,))
    assert result.error < 1e-8
    assert torch.allclose(result.model.operator._self.B[0, :2], EFFECT, atol=1e-6)
    assert result.error_without_graph is None
    assert "without the graph" not in str(result)


def test_search_can_ignore_the_graph() -> None:
    """Nodes that do not influence each other cannot grow on another graph."""
    recordings = [
        _record(_lollipop(8 + seed), seed, coupling=torch.zeros(2, 2).double())
        for seed in range(3)
    ]
    target = Data(edge_index=_lollipop(40), num_nodes=40)
    result = select_graph_dmd(recordings, horizon=5, target=target)
    assert result.settings["filter_degree"] == 0
    assert result.rejected == 0


def test_search_reports_settings_that_cannot_work() -> None:
    recordings = [_record(_lollipop(8), seed) for seed in range(3)]
    with pytest.raises(ValueError, match="horizon must be >= 1, got 0"):
        select_graph_dmd(recordings, horizon=0)
    with pytest.raises(ValueError, match="max_folds must be >= 1, got 0"):
        select_graph_dmd(recordings, max_folds=0)
    with pytest.raises(ValueError, match="use fewer delays or channels"):
        select_graph_dmd(recordings, delays=(40,), dictionary=("quadratic",))


# --- fitting and forecasting


@pytest.mark.parametrize("weighted", [False, True])
def test_forecast_from_plain_tensors(weighted: bool) -> None:
    edges = _lollipop(12)
    generator = torch.Generator().manual_seed(3)
    weight = None
    if weighted:
        dense = torch.rand(12, 12, dtype=torch.float64, generator=generator)
        weight = (dense + dense.T)[tuple(edges)]
    truth = _record(edges, 5, steps=6, edge_weight=weight)
    model = _fit()
    forecast = model.predict(truth[0].x, 5, edge_index=edges, edge_weight=weight)
    values = torch.stack([snapshot.x for snapshot in forecast])
    expected = torch.stack([truth[step].x for step in range(1, 6)])
    assert torch.allclose(values, expected, atol=1e-5)
    if weighted:
        ignored = model.predict(truth[0].x, 5, edge_index=edges)
        assert not torch.allclose(ignored[-1].x, expected[-1], atol=1e-2)


def test_movement_without_known_nodes_is_measured_from_the_mean() -> None:
    design = torch.tensor([[1.0, 5.0], [3.0, 5.0]], dtype=torch.float64)
    movement = GraphRegression(design=design, target=design).movement()
    assert movement.tolist() == [[-1.0, 0.0], [1.0, 0.0]]


def test_terms_of_a_callable_dictionary_are_numbered() -> None:
    model = _fit(dictionary=lambda x: torch.cat([x, x[..., :1] ** 3], dim=-1))
    terms = list(model.coefficients(["angle", "speed"])["angle"])
    assert terms[:3] == ["angle", "speed", "f0"]


def test_time_of_one_step() -> None:
    model = _fit(time_step=0.25)
    assert model.resolve_delta_t() == 0.25
    assert model.resolve_delta_t(0.5) == 0.5


def test_old_pickles_of_unfitted_models_can_be_fitted() -> None:
    model = GraphDMDBaseline(adjacency="laplacian", dictionary="linear")
    state = {k: v for k, v in model.__dict__.items() if k != "_training"}
    restored = GraphDMDBaseline.__new__(GraphDMDBaseline)
    restored.__setstate__(state)
    restored.fit([_record(_lollipop(8), 0)])
    assert torch.allclose(restored.operator.K_self, K_SELF, atol=1e-6)


def test_graphs_are_compared_by_their_edges() -> None:
    edges = _ring(5)
    graph = (edges, None, 5)
    assert _is_same_graph(graph, graph)
    assert _is_same_graph(graph, (edges.flip(1), None, 5))
    assert not _is_same_graph(graph, (edges.flip(1), None, 6))


def test_wrong_input_to_the_fit_is_named() -> None:
    edges = _ring(6)
    with pytest.raises(ValueError, match="unknown dictionary 'cubic'"):
        GraphDMDBaseline(dictionary="cubic")
    with pytest.raises(ValueError, match="filter_degree must be >= 0, got -1"):
        GraphDMDBaseline(filter_degree=-1)
    with pytest.raises(ValueError, match="delays=4 needs at least 5 snapshots, got 3"):
        GraphDMDBaseline(adjacency="laplacian", delays=4).fit(
            _record(edges, 0, steps=3)
        )
    with pytest.raises(ValueError, match="must return the state in its first channels"):
        _fit(dictionary=lambda x: x**2)
    shared = _record(edges, 0, inputs=torch.ones(20, 1, dtype=torch.float64))
    per_node = GraphSnapshotSequence.from_arrays(
        torch.stack([shared[step].x for step in range(20)]),
        edges,
        control_inputs=torch.ones(20, 6, 1, dtype=torch.float64),
        dtype=torch.float64,
    )
    with pytest.raises(ValueError, match="control_inputs must have one shape"):
        GraphDMDBaseline(adjacency="laplacian").fit([shared, per_node])


def test_wrong_input_to_a_fitted_model_is_named(tmp_path: Path) -> None:
    model, edges = _fit(), _ring(6)
    with pytest.raises(ValueError, match="expected 2 feature channels, got 3"):
        model.predict(torch.zeros(6, 3, dtype=torch.float64), 1, edge_index=edges)
    with pytest.raises(ValueError, match="steps must be >= 1, got 0"):
        model.growth(edges, 6, steps=0)
    with pytest.raises(ValueError, match="num_nodes is required"):
        model.growth(edges)
    driven = _record(edges, 0, inputs=torch.ones(20, 1, dtype=torch.float64))
    with pytest.raises(ValueError, match="trajectory 0 has 2 channels and 1 inputs"):
        model.regression_table(driven)
    path = tmp_path / "model.safetensors"
    model.save(path)
    with safe_open(str(path), framework="pt") as file:
        metadata = file.metadata()
    metadata.update(format_version="999", library_version="9.9.9")
    save_file(load_file(path), path, metadata=metadata)
    with pytest.raises(ValueError, match=r"koopman-graph 9\.9\.9, which this version"):
        GraphDMDBaseline.load(path)


def test_participation_needs_every_mode() -> None:
    spectrum = _fit().spectrum(Data(edge_index=_ring(6), num_nodes=6))
    partial = replace(
        spectrum,
        eigenvalues=spectrum.eigenvalues[:3],
        eigenvectors=spectrum.eigenvectors[:, :3],
    )
    with pytest.raises(ValueError, match="participation needs all"):
        partial.participation()


# --- graphs


def test_inputs_must_exist_if_they_are_asked_for() -> None:
    sequence = _record(_ring(6), 0)
    operator = GraphKoopmanOperator(2, adjacency="laplacian").double()
    states = torch.stack([sequence[step].x for step in range(20)])
    with pytest.raises(ValueError, match="needs a sequence with control_inputs"):
        graph_regression(operator, states, sequence, inputs=True)


def test_node_scales_must_fit_the_graph() -> None:
    edges = _ring(4)
    for scale in (torch.zeros(4), torch.ones(4, 1), torch.tensor([1.0, math.nan])):
        with pytest.raises(ValueError, match="one positive, finite number per node"):
            scale_by_node(edges, scale)
    with pytest.raises(ValueError, match="has 3 entries, too few"):
        scale_by_node(edges, torch.ones(3))


def test_names_missing_on_one_side_are_listed() -> None:
    table = pd.DataFrame(np.zeros((5, 3)), columns=["a", "b", "c"])
    with pytest.raises(ValueError, match="columns without a match: 'c'$"):
        GraphSnapshotSequence.from_frame(table, nx.path_graph(["a", "b"]))
    with pytest.raises(ValueError, match="without a column: 'd'. If these"):
        GraphSnapshotSequence.from_frame(table, nx.path_graph(["a", "b", "c", "d"]))


def test_weights_decide_whether_a_directed_graph_is_undirected() -> None:
    table = pd.DataFrame(
        np.random.default_rng(0).normal(size=(10, 2)), columns=["a", "b"]
    )
    pairs = {"equal": (2.0, 2.0), "different": (2.0, 3.0), "missing": (2.0, None)}
    for name, (there, back) in pairs.items():
        graph = nx.DiGraph()
        graph.add_edge("a", "b", weight=there)
        graph.add_edge("b", "a", **({} if back is None else {"weight": back}))
        if name == "equal":
            sequence = GraphSnapshotSequence.from_frame(table, graph)
            assert sequence.edge_weight.tolist() == [2.0, 2.0]
        else:
            with pytest.raises(ValueError, match="one-way edges|weight"):
                GraphSnapshotSequence.from_frame(table, graph)
    plain = nx.Graph()
    plain.add_edge("a", "b", weight=1.0)
    assert GraphSnapshotSequence.from_frame(table, plain).edge_weight is None
