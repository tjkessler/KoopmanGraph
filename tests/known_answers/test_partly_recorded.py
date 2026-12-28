"""Networks of which only some nodes were recorded."""

from __future__ import annotations

import math
import warnings
from pathlib import Path

import pytest
import torch
from torch import Tensor
from torch_geometric.data import Data

from koopman_graph.baselines import (
    GraphDMDBaseline,
    GraphRateBaseline,
    select_graph_dmd,
)
from koopman_graph.baselines.selection import _HeldOut, _Part
from koopman_graph.data import GraphSnapshotSequence

NODES, STEP, COUPLING = 40, 0.1, 0.5
RECORDED = list(range(5, 30))


def _edges(seed: int = 0) -> Tensor:
    """Return a chain with random shortcuts, both directions listed."""
    generator = torch.Generator().manual_seed(seed)
    links = torch.zeros(NODES, NODES, dtype=torch.bool)
    node = torch.arange(NODES - 1)
    links[node, node + 1] = True
    start = torch.randperm(NODES - 6, generator=generator)[:20]
    links[start, start + 2 + start % 4] = True
    return (links | links.T).nonzero().T


def _heat(level: float = 0.0, step: float = STEP, seed: int = 0) -> Tensor:
    """Let heat spread exactly over the network."""
    edges = _edges()
    links = torch.zeros(NODES, NODES, dtype=torch.float64)
    links[edges[0], edges[1]] = 1.0
    flow = COUPLING * (links - links.sum(dim=1).diag())
    advance = torch.matrix_exp(step * flow)
    generator = torch.Generator().manual_seed(seed)
    states = [torch.randn(NODES, dtype=torch.float64, generator=generator)]
    for _ in range(30):
        states.append(advance @ states[-1])
    return level + torch.stack(states)[..., None]


def _differences(values: Tensor, edges: Tensor) -> Tensor:
    """Return the sum of the differences of every node to its neighbors."""
    flow = values[edges[0]] - values[edges[1]]
    return torch.zeros_like(values).index_add_(0, edges[0], flow)


def _whole(values: Tensor, **options: object) -> GraphSnapshotSequence:
    return GraphSnapshotSequence.from_arrays(
        values, _edges(), dtype=torch.float64, **options
    )


def test_a_part_keeps_unrecorded_neighbors_without_their_readings() -> None:
    whole = _whole(_heat())
    part = whole.part(RECORDED)
    edges = _edges()
    inside = torch.isin(torch.arange(NODES), torch.tensor(RECORDED))
    around = edges[1, inside[edges[0]] & ~inside[edges[1]]].unique().tolist()
    assert part.entity_ids == (*RECORDED, *around)
    assert part.observation_masks[:, : len(RECORDED)].all()
    assert not part.observation_masks[:, len(RECORDED) :].any()
    # Every recorded node keeps its number of neighbors.
    before = torch.bincount(edges[0], minlength=NODES)[RECORDED]
    after = torch.bincount(part.edge_index[0], minlength=part.num_nodes)
    assert torch.equal(after[: len(RECORDED)], before)
    # The hidden readings are gone: a guess from the recorded ones takes their place.
    changed = _heat()
    changed[:, ~inside] = 1e6
    again = _whole(changed).part(RECORDED)
    for old, new in zip(part, again, strict=True):
        assert torch.equal(old.x, new.x)


def test_a_part_keeps_neighbors_in_both_directions_of_an_edge() -> None:
    part = _chain(0, 0.1, []).part([5])
    assert part.entity_ids == (5, 4, 6)
    assert {tuple(pair) for pair in part.edge_index.T.tolist()} == {(0, 1), (2, 0)}


def test_a_node_counts_if_it_is_free_of_silent_ones_at_some_steps() -> None:
    """Node 0 always reads the silent node 3, node 1 at every second step only."""
    always, sometimes = [[0, 1], [3, 2]], [[0, 1], [3, 3]]
    values = torch.randn(20, 4, 1, generator=torch.Generator().manual_seed(0))
    values[:, 3] = 1e3
    seen = torch.ones(20, 4, dtype=torch.bool)
    seen[:, 3] = False
    data = GraphSnapshotSequence.from_dynamic_arrays(
        values,
        [always if step % 2 else sometimes for step in range(20)],
        observation_masks=seen,
    )
    model = GraphDMDBaseline(adjacency="random_walk").fit(data)
    assert "1 of 3 measured nodes left out" in model.summary()
    assert set(model.regression_table(data)["node"].tolist()) == {1, 2}


def test_edges_are_only_read_if_a_node_is_silent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Joining the edges of many graphs is slow, and gaps alone do not need it."""

    def refuse(sequence: GraphSnapshotSequence) -> Tensor:
        raise AssertionError(sequence)

    monkeypatch.setattr("koopman_graph.baselines.graph_dmd.all_edges", refuse)
    seen = torch.rand(31, NODES, generator=torch.Generator().manual_seed(0)) > 0.1
    GraphDMDBaseline().fit(_whole(_heat(), observation_masks=seen))
    with pytest.raises(AssertionError):
        GraphDMDBaseline().fit(_whole(_heat()).part(RECORDED))


def test_the_guess_is_the_mean_of_the_recorded_neighbors() -> None:
    row = torch.tensor([[0, 1, 1, 2, 2, 3], [1, 0, 2, 1, 3, 2]])
    values = torch.tensor([[[1.0], [9.0], [3.0], [9.0]]] * 2)
    part = GraphSnapshotSequence.from_arrays(values, row).part([2, 0])
    assert part.entity_ids == (2, 0, 1, 3)
    assert part[0].x.flatten().tolist() == [3.0, 1.0, 2.0, 3.0]


def test_names_order_and_attributes_follow_the_nodes() -> None:
    row = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])
    whole = GraphSnapshotSequence.from_arrays(
        torch.randn(4, 3, 1),
        row,
        edge_weight=[1.0, 1.0, 2.0, 2.0],
        control_inputs=torch.arange(12.0).reshape(4, 3, 1),
        entity_ids=["a", "b", "c"],
        node_type=[7, 8, 9],
        edge_type=[1, 1, 2, 2],
    )
    part = whole.part(["c"])
    assert part.entity_ids == ("c", "b")
    assert part[0].node_type.tolist() == [9, 8]
    assert part[0].edge_index.tolist() == [[1, 0], [0, 1]]
    assert part[0].edge_weight.tolist() == [2.0, 2.0]
    assert part[0].edge_type.tolist() == [2, 2]
    assert part.control_inputs[1].flatten().tolist() == [5.0, 4.0]
    assert torch.equal(part[2].x[0], whole[2].x[2])


def test_everything_that_belongs_to_a_node_or_edge_is_cut() -> None:
    row = torch.tensor([[0, 1, 1, 2, 2, 3], [1, 0, 2, 1, 3, 2]])
    present = torch.ones(3, 4, dtype=torch.bool)
    present[1, 2] = False
    whole = GraphSnapshotSequence.from_arrays(
        torch.randn(3, 4, 1),
        row,
        control_inputs=torch.arange(3.0)[:, None],
        presence_masks=present,
        allow_node_churn=True,
    )
    for graph in whole:
        graph.label = ["a", "b", "c", "d"]
        graph.cable = ["ab", "ba", "bc", "cb", "cd", "dc"]
        graph.place = torch.tensor([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
        graph.region = "north"
        graph.scale = torch.tensor([1.0, 2.0, 3.0])
    part = whole.part([3])
    assert part.entity_ids == (3, 2)
    assert part[0].label == ["d", "c"]
    assert part[0].cable == ["cd", "dc"]
    assert part[0].place.tolist() == [[3.0, 3.0], [2.0, 2.0]]
    assert part.presence_masks[:, 1].tolist() == [True, False, True]
    # What belongs to the whole network stays as it is.
    assert part[0].region == "north"
    assert torch.equal(part[0].scale, whole[0].scale)
    assert torch.equal(part.control_inputs, whole.control_inputs)


def test_gaps_stay_marked_if_no_neighbor_has_to_be_added() -> None:
    seen = torch.rand(31, NODES, generator=torch.Generator().manual_seed(0)) > 0.1
    part = _whole(_heat(), observation_masks=seen).part(reversed(range(NODES)))
    assert part.num_nodes == NODES
    assert torch.equal(part.observation_masks, seen.flip(1))
    # A complete recording of all nodes needs no marks at all.
    assert _whole(_heat()).part().observation_masks is None


def test_wrong_nodes_are_refused() -> None:
    whole = _whole(_heat())
    nothing = torch.zeros(31, NODES, dtype=torch.bool)
    with pytest.raises(ValueError, match="no node has a reading"):
        _whole(_heat(), observation_masks=nothing).part()
    groups = torch.tensor([[0, 1, 2], [0, 0, 0]])
    with pytest.raises(ValueError, match="does not support hyperedges"):
        _whole(_heat(), hyperedge_index=groups).part([0])
    for nodes, message in (([99], "not found: 99"), ([1, 1], "repeat"), ([], "empty")):
        with pytest.raises(ValueError, match=message):
            whole.part(nodes)
    with pytest.raises(TypeError, match="not a mask"):
        whole.part(torch.ones(NODES, dtype=torch.bool))
    for single in (2, "a"):
        with pytest.raises(TypeError, match="must be a list of nodes"):
            whole.part(single)


@pytest.mark.parametrize("model", [GraphDMDBaseline, GraphRateBaseline])
def test_marking_neighbors_gives_the_true_coupling(model: type) -> None:
    """Cutting the neighbors off biases the coupling; marking them does not."""
    edges, wanted = _edges(), -COUPLING
    values = _heat()
    if model is GraphDMDBaseline:
        # Heat that moves by one hop per step, so that the model can be exact.
        wanted, states = -0.05, [values[0]]
        for _ in range(30):
            states.append(states[-1] + wanted * _differences(states[-1], edges))
        values = torch.stack(states)
    fit = model(adjacency="laplacian", dictionary="linear", time_step=STEP).fit
    marked = fit(_whole(values).part(RECORDED)).coefficients()["x0"]
    assert marked["L(x0)"] == pytest.approx(wanted, rel=2e-3)
    edges = edges - RECORDED[0]
    kept = ((edges >= 0) & (edges < len(RECORDED))).all(dim=0)
    alone = GraphSnapshotSequence.from_arrays(
        values[:, RECORDED], edges[:, kept], dtype=torch.float64
    )
    cut = fit(alone).coefficients()["x0"]
    missed = abs(marked["L(x0)"] / wanted - 1)
    assert abs(cut["L(x0)"] / wanted - 1) > max(0.005, 5 * missed)


@pytest.mark.parametrize("filler", [0.0, 1e3])
def test_rates_do_not_depend_on_what_fills_silent_nodes(filler: float) -> None:
    values = _heat(level=300.0, step=0.4)
    seen = torch.zeros(len(values), NODES, dtype=torch.bool)
    seen[:, RECORDED] = True
    filled = torch.where(seen[..., None], values, filler)
    model = GraphRateBaseline(time_step=0.4, adjacency="laplacian")
    rates = model.fit(_whole(filled, observation_masks=seen)).coefficients()["x0"]
    assert rates["L(x0)"] == pytest.approx(-COUPLING, rel=0.02)
    assert rates["x0"] == pytest.approx(0.0, abs=0.01)


def test_the_search_judges_nodes_whose_neighbors_are_known() -> None:
    parts = [_whole(_heat(seed=seed)).part(RECORDED) for seed in range(4)]
    result = select_graph_dmd(parts, delays=(1, 2), dictionary=("affine",))
    assert result.settings["adjacency"] == "laplacian"
    assert result.settings["filter_degree"] > 0
    assert 0 < result.compared_share < 1
    assert f"compared on {result.compared_share:.0%} of the measured" in str(result)
    # The error is that of a real forecast, which does not know what happens around it.
    assert result.table[0]["error"] < 0.001 < result.error < 0.2


def test_the_search_finds_that_a_step_reaches_two_hops() -> None:
    """Settings with two hops must not suffer from guesses two hops away."""
    edges, parts = _edges(), []
    for seed in range(4):
        generator = torch.Generator().manual_seed(seed)
        states = [torch.randn(NODES, dtype=torch.float64, generator=generator)]
        for _ in range(30):
            once = _differences(states[-1], edges)
            states.append(states[-1] - 0.2 * once + 0.02 * _differences(once, edges))
        parts.append(_whole(torch.stack(states)[..., None]).part(RECORDED))
    result = select_graph_dmd(parts, delays=(1,), dictionary=("affine",))
    assert result.settings["filter_degree"] == 2
    assert result.table[0]["error"] < 1e-6


def _star(leaves: int) -> Tensor:
    """Return a hub, node 0, linked to all others, both directions listed."""
    leaf = torch.arange(1, leaves + 1)
    star = torch.stack([torch.zeros_like(leaf), leaf])
    return torch.cat([star, star.flip(0)], dim=1)


def test_the_search_warns_if_it_cannot_judge_hubs() -> None:
    """Nodes with few links do not tell which coupling suits a hub."""
    edges, parts = torch.cat([_edges(), _star(30)], dim=1).unique(dim=1), []
    for seed in range(3):
        generator = torch.Generator().manual_seed(seed)
        states = [torch.randn(NODES, dtype=torch.float64, generator=generator)]
        for _ in range(30):
            states.append(states[-1] - 0.02 * _differences(states[-1], edges))
        whole = GraphSnapshotSequence.from_arrays(
            torch.stack(states)[..., None], edges, dtype=torch.float64
        )
        parts.append(whole.part([0, *RECORDED]))
    with pytest.warns(UserWarning, match="other measured nodes up to 30"):
        result = select_graph_dmd(parts, delays=(1,), dictionary=("affine",))
    assert result.compared_share == 1.0


def test_a_target_with_a_hub_does_not_change_the_comparison() -> None:
    parts = [_whole(_heat(seed=seed)).part(RECORDED) for seed in range(3)]
    options = {"delays": (1,), "dictionary": ("affine",), "allow_growth": True}
    hub = Data(edge_index=_star(30), num_nodes=31)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        plain = select_graph_dmd(parts, **options)
        aimed = select_graph_dmd(parts, target=hub, **options)
    assert aimed.compared_share == plain.compared_share < 1
    assert aimed.settings == plain.settings


def test_the_error_without_the_graph_is_that_of_a_setting_that_can_be_fitted() -> None:
    """Silent nodes of a kind of their own leave no data for a rule of that kind."""
    generator = torch.Generator().manual_seed(0)
    kinds = torch.arange(NODES) % 2
    decay = torch.where(kinds == 0, 0.95, 0.6)
    silent = torch.tensor([3, 20, 33])
    kinds[silent] = 2
    seen = torch.ones(31, NODES, dtype=torch.bool)
    seen[:, silent] = False
    start = torch.randn(4, 1, NODES, generator=generator)
    values = start * decay ** torch.arange(31)[:, None]
    parts = [
        _whole(part[..., None], observation_masks=seen, node_type=kinds)
        for part in values
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = select_graph_dmd(parts, filter_degree=(0, 1), delays=(1,))
    alone = [row for row in result.table if row["filter_degree"] == 0]
    assert any(row["error"] == math.inf for row in alone)
    assert result.settings["filter_degree"] == 0
    assert result.error_without_graph == pytest.approx(result.error, rel=0.1)


def test_a_result_that_forecasts_worse_than_without_the_graph_says_so() -> None:
    """Hot nodes without a sensor spoil the forecasts, but not the comparison."""
    edges, parts = _edges(), []
    hot = torch.tensor([3, 14, 33])
    seen = torch.ones(31, NODES, dtype=torch.bool)
    seen[:, hot] = False
    for seed in range(4):
        generator = torch.Generator().manual_seed(seed)
        states = [torch.randn(NODES, dtype=torch.float64, generator=generator)]
        for _ in range(30):
            states[-1][hot] = 20.0
            states.append(states[-1] - 0.05 * _differences(states[-1], edges))
        parts.append(_whole(torch.stack(states)[..., None], observation_masks=seen))
    with pytest.warns(UserWarning, match="Without the graph it is"):
        result = select_graph_dmd(parts, delays=(1,), dictionary=("affine",))
    assert result.settings["adjacency"] == "laplacian"
    assert result.error_without_graph < result.error
    assert "It is lower here, because" in str(result)


def test_the_search_warns_if_only_nodes_beside_a_silent_one_move() -> None:
    generator = torch.Generator().manual_seed(0)
    parts = []
    for seed in range(3):
        chain = _chain(seed, 0.0, [6])
        values = torch.zeros(61, 12, 1, dtype=torch.float64)
        for step in range(1, 61):
            push = torch.randn(1, generator=generator)
            values[step, 7] = 0.5 * values[step - 1, 7] + push
        parts.append(
            GraphSnapshotSequence.from_arrays(
                values,
                chain.edge_index,
                observation_masks=chain.observation_masks,
                dtype=torch.float64,
            )
        )
    with pytest.warns(UserWarning, match="No recording that can be held out has"):
        result = select_graph_dmd(parts, horizon=3, delays=(1,))
    assert result.compared_share == 1.0


def _chain(seed: int, noise: float, silent: list[int]) -> GraphSnapshotSequence:
    """Let every node follow the one ahead, and hide some."""
    generator = torch.Generator().manual_seed(seed)
    states = [torch.randn(12, dtype=torch.float64, generator=generator)]
    for _ in range(60):
        push = torch.randn(12, dtype=torch.float64, generator=generator)
        ahead = torch.cat([states[-1].new_zeros(1), states[-1][:-1]])
        states.append(0.5 * states[-1] + 0.45 * ahead + noise * push)
    seen = torch.ones(61, 12, dtype=torch.bool)
    seen[:, silent] = False
    node = torch.arange(1, 12)
    return GraphSnapshotSequence.from_arrays(
        torch.stack(states)[..., None],
        torch.stack([node, node - 1]),
        observation_masks=seen,
        dtype=torch.float64,
    )


@pytest.mark.parametrize(
    ("adjacency", "hops", "left"),
    [
        ("random_walk", (1,), 10),  # node 7 reads the silent node 6
        ("random_walk", (0, 1, 2), 9),  # and node 8 reads it over two hops
        ("dual_random_walk", (1,), 9),  # nodes 5 and 7
        ("dual_random_walk", (0, 1, 2), 7),  # and nodes 4 and 8
        ("random_walk", (0,), 11),  # without coupling every node can be judged
    ],
)
def test_the_search_leaves_out_nodes_that_read_a_silent_one(
    adjacency: str, hops: tuple[int, ...], left: int
) -> None:
    parts = [_chain(seed, 0.5, [6]) for seed in range(3)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = select_graph_dmd(
            parts, horizon=3, adjacency=(adjacency,), filter_degree=hops, delays=(1,)
        )
    assert result.compared_share == pytest.approx(left / 11)


def test_nodes_that_follow_their_readings_are_not_scored() -> None:
    part = _Part.of(_chain(0, 0.5, [6]))
    follows = torch.arange(12) == 7
    held_out = _HeldOut(part, torch.ones(1).double(), 3, 1, follows)
    scored = held_out.scored.flatten(0, 1).any(dim=0)
    assert torch.nonzero(~scored).flatten().tolist() == [6, 7]


def test_the_search_looks_less_far_if_too_few_nodes_would_be_left() -> None:
    """Two nodes read none of the silent ones directly, and none stays for two hops."""
    parts = [_chain(seed, 0.1, [0, 4, 8, 11]) for seed in range(3)]
    edges = parts[0].edge_index
    both = torch.cat([edges, edges.flip(0)], dim=1)
    parts = [
        GraphSnapshotSequence.from_arrays(
            torch.stack([graph.x for graph in part]),
            both,
            observation_masks=part.observation_masks,
        )
        for part in parts
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = select_graph_dmd(
            parts, horizon=3, adjacency=("random_walk",), delays=(1,)
        )
    assert result.compared_share == pytest.approx(2 / 8)


def test_the_warning_about_weak_forecasts_stays() -> None:
    """Nodes that follow their readings must not make forecasts look better."""
    parts = [_chain(seed, 1.0, [3, 7]) for seed in range(6)]
    options = {"horizon": 10, "delays": (1,), "dictionary": ("affine",)}
    with pytest.warns(UserWarning, match="The chosen settings leave .* nobody knows"):
        result = select_graph_dmd(parts, **options)
    assert result.compared_share < 1
    assert result.error > 1.1 * result.table[0]["error"]


def test_the_search_still_works_if_every_node_has_a_silent_neighbor() -> None:
    """Around a hub without a sensor, only settings without coupling can be fitted."""
    leaf = torch.arange(1, 8)
    star = torch.stack([leaf, torch.zeros_like(leaf)])
    star = torch.cat([star, star.flip(0)], dim=1)
    decay = 0.8 ** torch.arange(20.0)[:, None] * torch.randn(1, 8)
    whole = GraphSnapshotSequence.from_arrays(decay[..., None], star)
    with pytest.warns(UserWarning, match="Every measured node is close to"):
        result = select_graph_dmd([whole.part(leaf)] * 3, delays=(1,))
    assert result.settings["filter_degree"] == 0
    assert result.compared_share == 1.0


def test_the_summary_tells_which_nodes_were_used(tmp_path: Path) -> None:
    part = _whole(_heat()).part(RECORDED)
    model = GraphDMDBaseline(adjacency="laplacian").fit(part)
    used = len(set(model.regression_table(part)["node"].tolist()))
    assert 0 < used < len(RECORDED)
    lost = len(RECORDED) - used
    assert f"{lost} of {len(RECORDED)} measured nodes left out" in model.summary()
    model.save(tmp_path / "part.safetensors")
    loaded = GraphDMDBaseline.load(tmp_path / "part.safetensors")
    assert loaded.summary() == model.summary()


@pytest.mark.parametrize("model", [GraphDMDBaseline, GraphRateBaseline])
def test_the_message_tells_why_no_row_is_left(model: type) -> None:
    part = _whole(_heat()).part([12, 20])
    with pytest.raises(ValueError, match="each of the 2 .*Do not remove nodes"):
        model(adjacency="laplacian").fit(part)


def test_a_table_may_leave_out_nodes_of_the_graph() -> None:
    pandas = pytest.importorskip("pandas")
    networkx = pytest.importorskip("networkx")
    graph = networkx.Graph(_edges().T.tolist())
    table = pandas.DataFrame(_heat()[..., 0].numpy())[RECORDED]
    with pytest.raises(ValueError, match="allow_unrecorded=True"):
        GraphSnapshotSequence.from_frame(table, graph)
    read = GraphSnapshotSequence.from_frame(
        table, graph, allow_unrecorded=True, dtype=torch.float64
    )
    assert read.num_nodes == NODES
    assert read.entity_ids[: len(RECORDED)] == tuple(RECORDED)
    model = GraphDMDBaseline(adjacency="laplacian")
    ours = model.fit(read.part()).coefficients()["x0"]
    wanted = model.fit(_whole(_heat()).part(RECORDED)).coefficients()["x0"]
    assert ours == pytest.approx(wanted, rel=1e-6, abs=1e-9)
    # A matrix may have a node with the name of an attribute of a networkx graph.
    names = ["a", "nodes", "c"]
    matrix = pandas.DataFrame([[0, 1, 0], [1, 0, 1], [0, 1, 0]], names, names)
    short = pandas.DataFrame({"a": [1.0, 2.0], "nodes": [3.0, 4.0]})
    read = GraphSnapshotSequence.from_frame(short, matrix, allow_unrecorded=True)
    assert read.entity_ids == ("a", "nodes", "c")
    misspelled = table.rename(columns={5: 555})
    with pytest.raises(ValueError, match="without a match: 555"):
        GraphSnapshotSequence.from_frame(misspelled, graph, allow_unrecorded=True)
