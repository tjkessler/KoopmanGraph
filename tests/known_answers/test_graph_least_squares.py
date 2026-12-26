"""Known-answer tests of the least-squares graph model and the tools around it."""

from __future__ import annotations

import math
import pickle
import warnings
from pathlib import Path

import pytest
import torch
from torch import Tensor
from torch_geometric.data import Data

from koopman_graph.adaptation import KoopmanObserver
from koopman_graph.analysis import (
    decode_mode_shapes,
    koopman_spectral_clustering,
    spectral_residuals,
)
from koopman_graph.baselines import (
    GraphDMDBaseline,
    GraphGrowthWarning,
    select_graph_dmd,
)
from koopman_graph.data import (
    GraphSnapshotSequence,
    MultiTrajectory,
    interpolate_missing,
)
from koopman_graph.export import export_inference_module
from koopman_graph.graph_utils import graph_laplacian_matvec, scale_by_node
from koopman_graph.metrics import evaluate_forecast
from koopman_graph.operators._growth import (
    graph_eigenvalues,
    network_spectral_radius,
)
from koopman_graph.operators.graph import GraphKoopmanOperator
from koopman_graph.uq import ConformalKoopmanUQ

K_SELF = torch.tensor([[0.90, -0.30], [0.30, 0.85]], dtype=torch.float64)
K_NBR = torch.tensor([[-0.04, 0.00], [0.02, -0.05]], dtype=torch.float64)
B = torch.tensor([[0.5, 0.0], [0.1, -0.3], [0.0, 0.2]], dtype=torch.float64)


def _graph(num_nodes: int, seed: int, links: float = 2.0) -> Tensor:
    """Return a connected undirected random graph with unequal degrees."""
    generator = torch.Generator().manual_seed(seed)
    dense = torch.rand(num_nodes, num_nodes, generator=generator) < links / num_nodes
    ring = torch.arange(num_nodes)
    dense[ring, (ring + 1) % num_nodes] = True
    dense = (dense | dense.T).fill_diagonal_(False)
    return dense.nonzero().T


def _star(leaves: int) -> Tensor:
    """Return a star graph with node 0 in the middle."""
    spokes = torch.stack(
        [torch.zeros(leaves, dtype=torch.long), 1 + torch.arange(leaves)]
    )
    return torch.cat([spokes, spokes.flip(0)], dim=1)


def _simulate(
    edges: Tensor,
    steps: int,
    seed: int,
    *,
    controls: Tensor | None = None,
    offset: float = 0.0,
    masks: Tensor | None = None,
    filler: float | None = None,
    edge_weight: Tensor | None = None,
) -> GraphSnapshotSequence:
    """Advance the exact shared Laplacian model from a random state."""
    generator = torch.Generator().manual_seed(seed)
    num_nodes = int(edges.max()) + 1
    state = torch.randn(num_nodes, 2, dtype=torch.float64, generator=generator)
    states = [state]
    for step in range(steps - 1):
        coupling = graph_laplacian_matvec(edges, state, edge_weight=edge_weight)
        state = state @ K_SELF.T + coupling @ K_NBR.T + offset
        if controls is not None:
            state = state + controls[step] @ B
        states.append(state)
    values = torch.stack(states)
    if masks is not None and filler is not None:
        values = torch.where(masks[..., None], values, filler)
    return GraphSnapshotSequence.from_arrays(
        values,
        edges,
        edge_weight=edge_weight,
        control_inputs=controls,
        observation_masks=masks,
        dtype=torch.float64,
    )


def _exact_model(**settings: object) -> GraphDMDBaseline:
    """Fit the exact model on three small graphs."""
    data = MultiTrajectory([_simulate(_graph(12, s), 12, s) for s in range(3)])
    options = {"adjacency": "laplacian", "dictionary": "linear", **settings}
    return GraphDMDBaseline(**options).fit(data)


def _stack(snapshots: object) -> Tensor:
    return torch.stack([snapshot.x for snapshot in snapshots])


# --- inputs at nodes


@pytest.mark.parametrize("shared", [False, True])
def test_input_matrix_is_exact_and_transfers(shared: bool) -> None:
    """Inputs per node, or common to all nodes, are fitted and used in forecasts."""
    generator = torch.Generator().manual_seed(5)

    def record(num_nodes: int, seed: int) -> GraphSnapshotSequence:
        shape = (15, 3) if shared else (15, num_nodes, 3)
        controls = torch.randn(shape, dtype=torch.float64, generator=generator)
        return _simulate(_graph(num_nodes, seed), 15, seed, controls=controls)

    model = GraphDMDBaseline(adjacency="laplacian", dictionary="linear", ridge=0.0)
    model.fit(MultiTrajectory([record(10, 0), record(13, 1)]))
    assert model.control_dim == 3
    assert torch.allclose(model.operator._self.B, B, atol=1e-10)
    assert torch.allclose(model.operator.K_self, K_SELF, atol=1e-10)
    unseen = record(30, 7)
    forecast = model.predict(unseen[0], 14, controls=unseen.rollout_controls(0, 14))
    assert torch.allclose(_stack(forecast), _stack(unseen)[1:], atol=1e-8)
    assert evaluate_forecast(model, unseen, horizons=(5,)).horizons[0].rmse < 1e-8
    with pytest.raises(ValueError, match="controls are required"):
        model.predict(unseen[0], 2)
    with pytest.raises(ValueError, match="each control needs shape"):
        model.predict(unseen[0], 1, controls=[torch.zeros(4)])


def test_inputs_that_follow_from_the_state_are_reported() -> None:
    """Feedback hides the effect of an input; the fit must say so."""
    edges = _graph(10, 0)
    states = [torch.randn(10, 2, dtype=torch.float64)]
    controls = []
    for _ in range(14):
        controls.append(-0.2 * states[-1][:, :1] @ torch.ones(1, 3).double())
        states.append(
            states[-1] @ K_SELF.T
            + graph_laplacian_matvec(edges, states[-1]) @ K_NBR.T
            + controls[-1] @ B
        )
    controls.append(torch.zeros(10, 3, dtype=torch.float64))
    data = GraphSnapshotSequence.from_arrays(
        torch.stack(states),
        edges,
        control_inputs=torch.stack(controls),
        dtype=torch.float64,
    )
    with pytest.warns(UserWarning, match="follow from the state"):
        GraphDMDBaseline(adjacency="laplacian").fit(data)


def test_trajectories_must_agree_on_inputs() -> None:
    plain = _simulate(_graph(8, 0), 8, 0)
    driven = _simulate(
        _graph(8, 1), 8, 1, controls=torch.randn(8, 8, 3, dtype=torch.float64)
    )
    with pytest.raises(ValueError, match="same number of control inputs"):
        GraphDMDBaseline(adjacency="laplacian").fit(MultiTrajectory([plain, driven]))


def test_trajectories_must_agree_on_channels() -> None:
    edges = _graph(8, 0)
    parts = [
        GraphSnapshotSequence.from_arrays(torch.randn(9, 8, width), edges)
        for width in (1, 2)
    ]
    with pytest.raises(ValueError, match="same channels"):
        GraphDMDBaseline(adjacency="laplacian").fit(MultiTrajectory(parts))
    with pytest.raises(ValueError, match="same channels"):
        select_graph_dmd(MultiTrajectory(parts), horizon=2)


def test_known_node_constants_keep_the_matrices_shared() -> None:
    """Scaled weights reproduce nodes that react with known, unequal strength."""

    def record(num_nodes: int, seed: int) -> GraphSnapshotSequence:
        edges = _graph(num_nodes, seed)
        generator = torch.Generator().manual_seed(100 + seed)
        inertia = 0.5 + 2 * torch.rand(num_nodes, generator=generator).double()
        weight = scale_by_node(edges, 1 / inertia)
        return _simulate(edges, 12, seed, edge_weight=weight)

    model = GraphDMDBaseline(adjacency="laplacian", dictionary="linear", ridge=0.0)
    model.fit(MultiTrajectory([record(12, 0), record(12, 1)]))
    assert torch.allclose(model.operator.K_nbr, K_NBR, atol=1e-9)
    unseen = record(25, 3)
    forecast = _stack(model.predict(unseen[0], 11))
    assert torch.allclose(forecast, _stack(unseen)[1:], atol=1e-8)


# --- missing readings


@pytest.mark.parametrize("filler", [0.0, 5.0, 1e6])
@pytest.mark.parametrize("adjacency", ["laplacian", "random_walk", "symmetric"])
def test_fillers_of_missing_neighbors_do_not_change_the_fit(
    adjacency: str, filler: float
) -> None:
    """With exact data the matrices are exact, whatever stands in the gaps."""
    truth = GraphKoopmanOperator(2, adjacency=adjacency).double()
    truth.set_dense_matrices(K_SELF, K_NBR)
    edges = _graph(30, 0)
    generator = torch.Generator().manual_seed(1)
    state = torch.randn(30, 2, dtype=torch.float64, generator=generator)
    states = [state]
    with torch.no_grad():
        for _ in range(39):
            state = truth(state, edges)
            states.append(state)
    seen = torch.rand(40, 30, generator=generator) > 0.2
    values = torch.where(seen[..., None], torch.stack(states), filler)
    data = GraphSnapshotSequence.from_arrays(
        values, edges, observation_masks=seen, dtype=torch.float64
    )
    model = GraphDMDBaseline(adjacency=adjacency, dictionary="linear", ridge=0.0)
    model.fit(data)
    assert torch.allclose(model.operator.K_self, K_SELF, atol=1e-7)
    assert torch.allclose(model.operator.K_nbr, K_NBR, atol=1e-7)


def test_a_node_that_was_never_measured_does_not_enter_the_fit() -> None:
    edges = _graph(20, 2)
    seen = torch.ones(25, 20, dtype=torch.bool)
    seen[:, 4] = False
    data = _simulate(edges, 25, 0, masks=seen, filler=3.0)
    model = GraphDMDBaseline(adjacency="laplacian", dictionary="linear", ridge=0.0)
    model.fit(data)
    assert torch.allclose(model.operator.K_nbr, K_NBR, atol=1e-9)
    assert "rows left out for missing readings" in model.summary()
    star = _star(5)
    seen = torch.ones(12, 6, dtype=torch.bool)
    seen[:, 0] = False
    with pytest.raises(ValueError, match="leave no row to fit"):
        GraphDMDBaseline(adjacency="laplacian").fit(
            _simulate(star, 12, 0, masks=seen, filler=0.0)
        )


def test_noisy_data_keep_rows_with_missing_neighbors() -> None:
    """With noise, bridged rows carry information and lower the error."""
    edges = _graph(30, 0)
    bridged, dropped = [], []
    for seed in range(12):
        generator = torch.Generator().manual_seed(seed)
        state = torch.randn(30, 2, dtype=torch.float64, generator=generator)
        states = [state]
        for _ in range(39):
            noise = torch.randn(30, 2, dtype=torch.float64, generator=generator)
            coupling = graph_laplacian_matvec(edges, state)
            state = state @ K_SELF.T + coupling @ K_NBR.T + 0.3 * noise
            states.append(state)
        seen = torch.rand(40, 30, generator=generator) > 0.2
        data = GraphSnapshotSequence.from_arrays(
            torch.where(seen[..., None], torch.stack(states), 0.0),
            edges,
            observation_masks=seen,
            dtype=torch.float64,
        )
        model = GraphDMDBaseline(adjacency="laplacian", dictionary="linear").fit(data)
        bridged.append(float((model.operator.K_nbr - K_NBR).norm()))
        table = model.regression_table(data)
        keep = torch.from_numpy(~table["neighbor_missing"])
        rows = torch.stack(
            [torch.from_numpy(table[c]) for c in ("x0", "x1", "L(x0)", "L(x1)")], 1
        )
        goal = torch.stack(
            [torch.from_numpy(table[c]) for c in ("next x0", "next x1")], 1
        )
        solution = torch.linalg.lstsq(rows[keep], goal[keep]).solution
        dropped.append(float((solution[2:].T - K_NBR).norm()))
    assert sum(bridged) < 0.85 * sum(dropped)


def test_interpolation_bridges_gaps_and_keeps_ends() -> None:
    values = torch.tensor([[0.0, 9.0], [1.0, 9.0], [0.0, 9.0], [0.0, 9.0], [4.0, 9.0]])
    seen = torch.tensor([[0, 0], [1, 0], [0, 0], [0, 0], [1, 0]], dtype=torch.bool)
    filled = interpolate_missing(values[..., None], seen)[..., 0]
    assert filled[:, 0].tolist() == [1.0, 1.0, 2.0, 3.0, 4.0]
    assert filled[:, 1].tolist() == [9.0] * 5
    with pytest.raises(ValueError, match="expected values"):
        interpolate_missing(values, seen)


def test_interpolation_of_counts_and_of_uneven_large_times() -> None:
    """Counts get values in between, and seconds since 1970 keep their precision."""
    seen = torch.tensor([True, False, False, True])[:, None]
    counts = torch.tensor([0, -1, -1, 9])[:, None, None]
    assert interpolate_missing(counts, seen).flatten().tolist() == [0.0, 3.0, 6.0, 9.0]
    times = 1.7e9 + torch.tensor([0.0, 1.0, 4.0, 9.0], dtype=torch.float64)
    filled = interpolate_missing(counts.float(), seen, times)
    assert filled.flatten().tolist() == [0.0, 1.0, 4.0, 9.0]
    with pytest.raises(ValueError, match="times must have shape"):
        interpolate_missing(counts, seen, times[:3])


# --- growth on other graphs


@pytest.mark.parametrize(
    "adjacency", ["laplacian", "random_walk", "symmetric", "dual_random_walk"]
)
@pytest.mark.parametrize("hops", [1, 2])
@pytest.mark.parametrize("directed", [False, True])
def test_spectral_radius_equals_that_of_the_assembled_matrix(
    adjacency: str, hops: int, directed: bool
) -> None:
    torch.manual_seed(hops)
    operator = GraphKoopmanOperator(3, adjacency=adjacency, filter_degree=hops)
    operator = operator.double()
    with torch.no_grad():
        for parameter in operator.parameters():
            parameter.copy_(0.2 * torch.randn_like(parameter))
    edges = _graph(25, 0)
    if directed:
        edges = edges[:, ::3]
    network = operator.effective_matrix(edges, 25)
    exact = float(torch.linalg.eigvals(network).abs().max())
    assert network_spectral_radius(operator, edges, 25) == pytest.approx(exact)


def test_large_graphs_use_a_close_upper_estimate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Above the exact limit the range of the eigenvalues replaces them."""
    import koopman_graph.operators._growth as growth

    edges = _graph(300, 0)
    operator = _exact_model().operator
    exact = network_spectral_radius(operator, edges, 300)
    ranges = {
        kind: graph_eigenvalues(kind, edges, 300)
        for kind in ("laplacian", "random_walk")
    }
    monkeypatch.setattr(growth, "_MAX_EXACT_NODES", 100)
    for kind, values in ranges.items():
        estimate = graph_eigenvalues(kind, edges, 300)
        assert float(estimate.max()) == pytest.approx(float(values.max()), rel=1e-3)
        assert float(estimate.min()) == pytest.approx(
            float(values.min()), rel=1e-2, abs=1e-9
        )
    estimate = network_spectral_radius(operator, edges, 300)
    assert exact - 1e-9 <= estimate <= exact * 1.001
    # Too many nodes that reach each other along one-way edges.
    ring = torch.stack([torch.arange(300), (torch.arange(300) + 1) % 300])
    assert graph_eigenvalues("laplacian", ring, 300) is None
    # Without eigenvalues, repeated steps find a mode that stands out.
    links = torch.cat([ring, _star(299)], dim=1)
    dense = torch.linalg.eigvals(operator.effective_matrix(links, 300)).abs().max()
    radius = network_spectral_radius(operator, links, 300)
    assert radius == pytest.approx(float(dense), rel=1e-2)


def test_growth_at_hubs_is_reported_before_the_forecast_is_used() -> None:
    """The exact map of the training graphs explodes on a star with 60 leaves."""
    model = _exact_model()
    hub = Data(x=torch.randn(61, 2).double(), edge_index=_star(60))
    with pytest.warns(GraphGrowthWarning, match="more links than any training"):
        forecast = model.predict(hub, 20)
    assert float(forecast[-1].x.abs().max()) > 1e3
    with pytest.warns(GraphGrowthWarning):
        model.spectrum(hub)
    report = model.growth(hub, steps=20)
    assert report.grows
    assert report.spectral_radius > 1.5
    assert report.training_spectral_radius < 1.0
    assert report.amplification > 1e3
    assert "grow here" in str(report)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        similar = _simulate(_graph(40, 9), 5, 0)
        model.predict(similar[0], 100)
        model.spectrum(similar.edge_index, 40)
    assert not model.growth(similar[0]).grows


def test_growth_that_was_seen_in_training_is_not_reported() -> None:
    growing = GraphKoopmanOperator(1, adjacency="laplacian").double()
    growing.set_dense_matrices(torch.tensor([[1.2]]), torch.tensor([[-0.01]]))
    edges = _graph(10, 0)
    states = [torch.randn(10, 1, dtype=torch.float64)]
    with torch.no_grad():
        for _ in range(9):
            states.append(growing(states[-1], edges))
    data = GraphSnapshotSequence.from_arrays(
        torch.stack(states), edges, dtype=torch.float64
    )
    model = GraphDMDBaseline(adjacency="laplacian", dictionary="linear").fit(data)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model.predict(Data(x=torch.randn(30, 1), edge_index=_graph(30, 4)), 50)


def test_amplification_finds_growth_along_a_one_way_chain() -> None:
    """Every eigenvalue is 0.5, yet a disturbance grows along the chain."""
    operator = GraphKoopmanOperator(1, adjacency="random_walk").double()
    operator.set_dense_matrices(torch.tensor([[0.5]]), torch.tensor([[1.0]]))

    def chain(length: int) -> Tensor:
        return torch.stack([torch.arange(1, length), torch.arange(length - 1)])

    generator = torch.Generator().manual_seed(0)
    recordings = []
    for length in (3, 4):
        state = torch.randn(length, 1, dtype=torch.float64, generator=generator)
        states = [state]
        with torch.no_grad():
            for _ in range(6):
                states.append(operator(states[-1], chain(length)))
        recordings.append(
            GraphSnapshotSequence.from_arrays(
                torch.stack(states), chain(length), dtype=torch.float64
            )
        )
    model = GraphDMDBaseline(adjacency="random_walk", dictionary="linear", ridge=0.0)
    model.fit(MultiTrajectory(recordings))
    report = model.growth(chain(40), 40, steps=20)
    assert report.spectral_radius == pytest.approx(0.5, abs=0.05)
    assert not report.grows
    exact = torch.linalg.matrix_norm(
        torch.linalg.matrix_power(model.operator.effective_matrix(chain(40), 40), 20), 2
    )
    assert report.amplification == pytest.approx(float(exact), rel=0.05)
    assert report.amplification > 100


# --- settings chosen on held-out graphs


def _swing(
    num_nodes: int, seed: int, edges: Tensor | None = None
) -> GraphSnapshotSequence:
    """Integrate a power grid of equal machines with small noise."""
    generator = torch.Generator().manual_seed(seed)
    edges = _graph(num_nodes, seed) if edges is None else edges
    state = torch.randn(num_nodes, 2, dtype=torch.float64, generator=generator)
    state = state * torch.tensor([0.1, 0.3])

    def rate(x: Tensor) -> Tensor:
        pull = torch.zeros(num_nodes, dtype=torch.float64).index_add_(
            0, edges[0], torch.sin(x[edges[1], 0] - x[edges[0], 0])
        )
        return torch.stack([x[:, 1], pull - 0.15 * x[:, 1]], dim=1)

    states, h = [], 0.02
    for _ in range(35):
        states.append(state)
        for _ in range(10):
            a = rate(state)
            b = rate(state + h / 2 * a)
            c = rate(state + h / 2 * b)
            state = state + h / 6 * (a + 2 * b + 2 * c + rate(state + h * c))
    values = torch.stack(states)
    values = values + 0.002 * torch.randn(values.shape, generator=generator)
    return GraphSnapshotSequence.from_arrays(values, edges, dtype=torch.float64)


def _error(model: GraphDMDBaseline, sequence: GraphSnapshotSequence) -> float:
    start = model.delays - 1
    history = [sequence[index] for index in range(start)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", GraphGrowthWarning)
        forecast = _stack(model.predict(sequence[start], 20, history=history))
    truth = _stack(sequence)[start + 1 : start + 21]
    return float(((forecast - truth) ** 2).sum() / (truth**2).sum())


def test_chosen_settings_beat_the_default_and_survive_hubs() -> None:
    """A station with 30 lines, when the training grids have at most eight."""
    train = MultiTrajectory([_swing(18, seed) for seed in range(5)])
    edges = torch.cat([_star(30), _graph(61, 3, links=1.0)], dim=1)
    hub = _swing(61, 52, torch.unique(edges, dim=1))
    result = select_graph_dmd(train, target=hub[0])
    assert result.settings["adjacency"] == "laplacian"
    assert result.rejected > 0
    assert result.error < 1e-2
    assert result.error_without_graph > 10 * result.error
    assert "passed over" in str(result)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        default = GraphDMDBaseline().fit(train)
    assert _error(result.model, hub) < 0.3 * _error(default, hub)
    # Without the guard, the best settings on small graphs explode at the hub.
    unguarded = select_graph_dmd(train)
    assert _error(unguarded.model, hub) > 10
    assert select_graph_dmd(train, target=hub, allow_growth=True).rejected == 0


def test_search_errors_equal_those_of_separate_fits() -> None:
    """The compressed problems give the same fits as the model itself."""
    recordings = [_swing(12, seed) for seed in range(3)]
    result = select_graph_dmd(
        MultiTrajectory(recordings),
        horizon=6,
        adjacency=("laplacian", "dual_random_walk"),
        filter_degree=(1, 3),
        delays=(1, 2),
        dictionary=("quadratic",),
        ridge=(1e-6,),
    )
    assert result.folds == 3
    for row in result.table:
        settings = {key: row[key] for key in result.settings}
        logs = []
        for held_out in range(3):
            train = [r for k, r in enumerate(recordings) if k != held_out]
            model = GraphDMDBaseline(**settings).fit(MultiTrajectory(train))
            test = recordings[held_out]
            truth = _stack(test)
            moves = [_stack(r) - _stack(r).mean(dim=0) for r in recordings]
            scale = torch.cat(moves).flatten(0, 1).square().mean(dim=0)
            own = last = 0.0
            for start in torch.linspace(1, 28, 8).round().long().tolist():
                past = [test[k] for k in range(start - model.delays + 1, start)]
                forecast = _stack(model.predict(test[start], 6, history=past))
                future = truth[start + 1 : start + 7]
                own += float(((forecast - future) ** 2 / scale).sum())
                last += float(((truth[start] - future) ** 2 / scale).sum())
            logs.append(math.log(own / last))
        assert row["error"] == pytest.approx(math.exp(sum(logs) / 3), rel=1e-4)


def test_one_recording_is_split_in_time() -> None:
    result = select_graph_dmd(_simulate(_graph(15, 0), 60, 0), horizon=5)
    assert result.folds == 4
    assert result.error < 1e-6
    assert result.settings["adjacency"] == "laplacian"
    with pytest.raises(ValueError, match="too few to hold out"):
        select_graph_dmd(_simulate(_graph(15, 0), 12, 0), horizon=10)
    with pytest.raises(ValueError, match="too few to hold out"):
        select_graph_dmd(_simulate(_graph(15, 0), 6, 0))


def test_search_refuses_noise_and_warns_about_weak_forecasts() -> None:
    """No setting forecasts a random walk; by chance one can look 1% better."""
    edges = _graph(15, 0)
    refused = 0
    for seed in range(8):
        generator = torch.Generator().manual_seed(seed)
        steps = torch.randn(60, 15, 1, dtype=torch.float64, generator=generator)
        walk = GraphSnapshotSequence.from_arrays(
            steps.cumsum(0), edges, dtype=torch.float64
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                result = select_graph_dmd(
                    walk, horizon=5, filter_degree=(1,), delays=(4,)
                )
            except ValueError as error:
                assert "better than repeating the last value" in str(error)
                refused += 1
                continue
        assert result.error > 0.9
        assert any("of the squared error of" in str(item.message) for item in caught)
    assert refused >= 4
    white = torch.randn(60, 15, 1, dtype=torch.float64, generator=generator)
    noise = GraphSnapshotSequence.from_arrays(white, edges, dtype=torch.float64)
    with pytest.warns(UserWarning, match="of the squared error of repeating"):
        select_graph_dmd(noise, horizon=5)
    constant = GraphSnapshotSequence.from_arrays(torch.ones(60, 15, 1), edges)
    with pytest.raises(ValueError, match="no channel changes"):
        select_graph_dmd(constant)
    with pytest.raises(ValueError, match="non-empty list of values"):
        select_graph_dmd(noise, adjacency="laplacian")


def test_search_explains_when_every_setting_grows() -> None:
    train = MultiTrajectory([_simulate(_graph(12, s), 14, s) for s in range(3)])
    hub = Data(edge_index=_star(80), num_nodes=81)
    options = {"adjacency": ("laplacian",), "filter_degree": (1,), "horizon": 6}
    with pytest.raises(ValueError, match="allow_growth=True"):
        select_graph_dmd(train, target=hub, **options)
    assert select_graph_dmd(train, target=hub, allow_growth=True, **options).error < 0.1


def test_search_handles_inputs_masks_and_changing_graphs() -> None:
    generator = torch.Generator().manual_seed(0)
    recordings = []
    for seed in range(3):
        controls = torch.randn(20, 14, 3, dtype=torch.float64, generator=generator)
        seen = torch.rand(20, 14, generator=generator) > 0.05
        recordings.append(
            _simulate(
                _graph(14, seed), 20, seed, controls=controls, masks=seen, filler=0.0
            )
        )
    result = select_graph_dmd(MultiTrajectory(recordings), horizon=4)
    assert result.settings["adjacency"] == "laplacian"
    assert result.model.control_dim == 3
    graphs = [_graph(12, seed) for seed in range(40)]
    states = [torch.randn(12, 2, dtype=torch.float64, generator=generator)]
    for edges in graphs[1:]:
        coupling = graph_laplacian_matvec(edges, states[-1])
        states.append(states[-1] @ K_SELF.T + coupling @ K_NBR.T)
    changing = GraphSnapshotSequence.from_dynamic_arrays(
        torch.stack(states), graphs, dtype=torch.float64
    )
    result = select_graph_dmd(changing, horizon=4, delays=(1,))
    assert result.settings["adjacency"] == "laplacian"
    assert result.error < 1e-6


# --- a full member of the library


def test_default_adjacency_warns_only_where_it_matters() -> None:
    ring = torch.arange(8)
    ring = torch.stack([ring, (ring + 1) % 8])
    ring = torch.cat([ring, ring.flip(0)], dim=1)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        GraphDMDBaseline().fit(_simulate(ring, 8, 0))
        GraphDMDBaseline(filter_degree=0).fit(_simulate(_graph(8, 0), 8, 0))
        GraphDMDBaseline(adjacency="symmetric").fit(_simulate(_graph(8, 0), 8, 0))
    with pytest.warns(FutureWarning, match="without adjacency"):
        model = GraphDMDBaseline().fit(_simulate(_graph(8, 0), 8, 0))
    assert model.adjacency == "symmetric"


@pytest.mark.parametrize("delays", [1, 3])
def test_residuals_trust_the_true_modes_and_no_others(delays: int) -> None:
    """Twelve nodes with two channels have 24 modes, however many delays are used."""
    data = _simulate(_graph(12, 5), 30, 5)
    true = _exact_model(delays=delays, ridge=1e-10)
    report = spectral_residuals(true, data)
    assert len(report.residuals) == 24 * delays
    assert int((report.residuals < 1e-6).sum()) == 24
    assert int(report.trustworthy_mask().sum()) == 24
    wrong = _exact_model(adjacency="random_walk", delays=delays, ridge=1e-6)
    assert int((spectral_residuals(wrong, data).residuals < 1e-6).sum()) == 0


def test_mode_shapes_are_the_measured_part_of_the_eigenvectors() -> None:
    model = _exact_model(dictionary="affine")
    graph = _simulate(_graph(9, 1), 2, 0)[0]
    shapes = decode_mode_shapes(model, graph)
    spectrum = model.spectrum(graph)
    vectors = spectrum.eigenvectors.reshape(9, 3, -1)[:, :2]
    vectors = vectors / spectrum.eigenvectors.norm(dim=0)
    assert torch.allclose(shapes, vectors.permute(2, 0, 1), atol=1e-8)


def test_conformal_intervals_use_the_history_of_a_delay_model() -> None:
    model = _exact_model(delays=2, ridge=1e-10)
    held_out = [_simulate(_graph(12, 20 + s), 12, 20 + s) for s in range(10)]
    blind = ConformalKoopmanUQ(model).calibrate(held_out, steps=3)
    informed = ConformalKoopmanUQ(model).calibrate(held_out, steps=3, history_len=2)
    assert float(informed.quantiles.max()) < 1e-3 * float(blind.quantiles.max())
    test = _simulate(_graph(12, 50), 12, 50)
    interval = informed.predict_interval(test[1], 3, history=[test[0]])
    assert torch.allclose(interval.mean[-1].x, test[4].x, atol=1e-5)
    with pytest.raises(ValueError, match="history_len"):
        informed.calibrate(held_out, steps=3, history_len=0)
    with pytest.raises(ValueError, match="need >= 13"):
        informed.calibrate(held_out, steps=3, history_len=10)


@pytest.mark.parametrize("driven", [False, True])
def test_observer_recovers_a_silent_node(driven: bool) -> None:
    generator = torch.Generator().manual_seed(0)
    controls = torch.randn(25, 12, 3, dtype=torch.float64, generator=generator)
    options = {"controls": controls} if driven else {}
    train = MultiTrajectory(
        [_simulate(_graph(12, s), 25, s, **options) for s in (0, 1)]
    )
    model = GraphDMDBaseline(adjacency="laplacian").fit(train)
    seen = torch.ones(25, 12, dtype=torch.bool)
    seen[:, 3] = False
    truth = _simulate(_graph(12, 8), 25, 8, **options)
    hidden = _simulate(_graph(12, 8), 25, 8, masks=seen, filler=0.0, **options)
    observer = KoopmanObserver(model, process_noise=1e-8, observation_noise=1e-6)
    estimate = observer.filter(hidden).latents[:, 3, :2]
    exact = _stack(truth)[:, 3]
    assert float((estimate[12:] - exact[12:]).abs().max()) < 0.02
    assert float(exact[12:].abs().max()) > 0.1


def test_clustering_and_export_accept_the_model() -> None:
    model = _exact_model(dictionary="quadratic")
    graph = _simulate(_graph(10, 1), 3, 0)
    clusters = koopman_spectral_clustering(
        model, 2, edge_index=graph.edge_index, num_nodes=10
    )
    assert clusters.labels.shape == (10,)
    step = export_inference_module(model, graph[0])
    assert torch.allclose(step(graph[0].x), model.predict(graph[0], 1)[0].x)


@pytest.mark.parametrize(
    "settings",
    [
        {},
        {"adjacency": "dual_random_walk", "filter_degree": 3, "delays": 2},
        {"filter_degree": 0, "dictionary": "quadratic"},
    ],
)
def test_saved_models_forecast_the_same(settings: dict, tmp_path: Path) -> None:
    generator = torch.Generator().manual_seed(0)
    controls = torch.randn(12, 12, 3, dtype=torch.float64, generator=generator)
    data = _simulate(_graph(12, 0), 12, 0, controls=controls)
    options = {"adjacency": "laplacian", **settings}
    model = GraphDMDBaseline(time_step=0.2, **options).fit(data)
    model.save(tmp_path / "model.safetensors")
    loaded = GraphDMDBaseline.load(tmp_path / "model.safetensors")
    inputs = data.rollout_controls(0, 5)
    for left, right in zip(
        model.predict(data[0], 5, controls=inputs),
        loaded.predict(data[0], 5, controls=inputs),
        strict=True,
    ):
        assert torch.equal(left.x, right.x)
    assert loaded.summary() == model.summary()
    assert str(loaded.growth(data[0])) == str(model.growth(data[0]))
    assert repr(loaded) == repr(model)
    assert torch.equal(loaded.state_space(data[0]).B, model.state_space(data[0]).B)
    assert repr(pickle.loads(pickle.dumps(model))) == repr(model)


def test_custom_dictionaries_must_be_given_again(tmp_path: Path) -> None:
    def cubic(states: Tensor) -> Tensor:
        return torch.cat([states, states**3], dim=-1)

    path = tmp_path / "model.safetensors"
    model = _exact_model(dictionary=cubic)
    model.save(path)
    with pytest.raises(ValueError, match="pass it as dictionary"):
        GraphDMDBaseline.load(path)
    with pytest.raises(ValueError, match="returns 2 functions, the model has 4"):
        GraphDMDBaseline.load(path, dictionary=lambda states: states)
    graph = _simulate(_graph(7, 0), 2, 0)[0]
    loaded = GraphDMDBaseline.load(path, dictionary=cubic)
    assert torch.equal(loaded.predict(graph, 3)[-1].x, model.predict(graph, 3)[-1].x)
    _exact_model().save(path)
    with pytest.raises(ValueError, match="do not pass another"):
        GraphDMDBaseline.load(path, dictionary=cubic)
    from safetensors.torch import save_file

    save_file({"x": torch.ones(1)}, path)
    with pytest.raises(ValueError, match="does not contain"):
        GraphDMDBaseline.load(path)


def test_named_equations_and_rows_agree_with_the_fit() -> None:
    model = _exact_model(dictionary="affine", delays=2, ridge=1e-10)
    names = ["angle", "speed"]
    coefficients = model.coefficients(names)
    assert list(coefficients) == names
    assert {"angle", "speed[-1]", "1", "L(angle)", "L(speed[-1])"} <= set(
        coefficients["angle"]
    )
    data = _simulate(_graph(12, 3), 12, 3)
    table = model.regression_table(data, names)
    assert len({len(column) for column in table.values()}) == 1
    predicted = sum(
        value * table[term] for term, value in coefficients["speed"].items()
    )
    assert abs(predicted - table["next speed"]).max() < 1e-6
    row = 17
    time, node = int(table["time"][row]), int(table["node"][row])
    assert table["angle"][row] == float(data[time].x[node, 0])
    assert table["angle[-1]"][row] == float(data[time - 1].x[node, 0])
    assert table["next angle"][row] == float(data[time + 1].x[node, 0])
    text = _exact_model().summary(names)
    assert "angle = +0.9 angle -0.3 speed -0.04 L(angle)" in text
    with pytest.raises(ValueError, match="expected 2 feature_names"):
        model.summary(["angle"])
    with pytest.raises(ValueError, match="distinct"):
        model.summary(["angle", "angle"])


def test_forecasts_follow_known_future_graphs_and_absent_nodes() -> None:
    model = _exact_model()
    graphs = [_graph(12, seed) for seed in range(5)]
    state = torch.randn(12, 2, dtype=torch.float64)
    start = Data(x=state, edge_index=graphs[0])
    truth = []
    for edges in graphs[1:]:
        state = state @ K_SELF.T + graph_laplacian_matvec(edges, state) @ K_NBR.T
        truth.append(state)
    future = [Data(edge_index=edges, num_nodes=12) for edges in graphs[1:]]
    forecast = model.predict(start, 4, future_topologies=future)
    assert torch.allclose(_stack(forecast), torch.stack(truth), atol=1e-6)
    assert torch.equal(forecast[2].edge_index, graphs[3])
    present = torch.ones(3, 12, dtype=torch.bool)
    present[:2, 5] = False
    kept = model.predict(start, 3, future_presence=present)
    assert torch.equal(kept[1].x[5], start.x[5])
    assert not torch.equal(kept[2].x[5], start.x[5])


# --- matrices and modal quantities


@pytest.mark.parametrize("dictionary", ["linear", "affine", "quadratic"])
@pytest.mark.parametrize("shared", [False, True])
def test_state_space_reproduces_the_forecast(dictionary: str, shared: bool) -> None:
    generator = torch.Generator().manual_seed(0)
    shape = (15, 3) if shared else (15, 10, 3)
    controls = torch.randn(shape, dtype=torch.float64, generator=generator)
    data = _simulate(_graph(10, 0), 15, 0, controls=controls, offset=0.4)
    model = GraphDMDBaseline(
        adjacency="laplacian", dictionary=dictionary, time_step=0.5
    )
    system = model.fit(data).state_space(data[0], feature_names=["p", "q"])
    assert system.time_step == 0.5
    assert system.state_names[:2] == ("node 0: p", "node 0: q")
    assert len(system.state_names) == len(system.A)
    assert system.B.shape[1] == (3 if shared else 30)
    kept = model.latent_dim - (dictionary != "linear")
    state = model.encode(data[0])[:, :kept].reshape(-1)
    inputs = data.rollout_controls(0, 6)
    for step, snapshot in enumerate(model.predict(data[0], 6, controls=inputs)):
        state = system.A @ state + system.B @ inputs[step].reshape(-1) + system.offset
        assert torch.allclose((system.C @ state).reshape(10, 2), snapshot.x, atol=1e-7)
    a, b, c, d = system.to_numpy()
    assert (a.shape[0], d.shape) == (b.shape[0], (c.shape[0], b.shape[1]))


def test_damping_ratios_of_a_known_oscillator() -> None:
    """A mode exp((-0.1 ± 2i) t) has the ratio 0.1 / |s|."""
    from koopman_graph.analysis import compute_spectrum

    dt = 0.05
    block = torch.tensor([[-0.1, 2.0], [-2.0, -0.1]], dtype=torch.float64)
    matrix = torch.block_diag(
        torch.linalg.matrix_exp(dt * block),
        torch.tensor([[1.0]]),
        torch.tensor([[0.5]]),
        torch.tensor([[1.1]]),
        torch.tensor([[0.0]]),
    ).double()
    spectrum = compute_spectrum(matrix, dt)
    ratios = {
        round(abs(value), 6): ratio
        for value, ratio in zip(
            spectrum.eigenvalues.tolist(), spectrum.damping_ratios.tolist(), strict=True
        )
    }
    assert ratios[round(math.exp(-0.1 * dt), 6)] == pytest.approx(
        0.1 / math.hypot(0.1, 2)
    )
    assert ratios[1.0] == 0.0
    assert ratios[0.5] == pytest.approx(1.0)
    assert ratios[1.1] == pytest.approx(-1.0)
    assert ratios[0.0] == 1.0


def test_participation_names_the_nodes_of_a_mode() -> None:
    """Two separate pairs of nodes: each mode belongs to one of them."""
    from koopman_graph.analysis import compute_spectrum
    from koopman_graph.spectrum_types import DefectiveSpectrumError

    blocks = [
        torch.tensor([[0.9, 0.2], [0.1, 0.7]]),
        torch.tensor([[0.5, 100.0], [0.0001, 0.3]]),
    ]
    spectrum = compute_spectrum(torch.block_diag(*blocks).double(), 1.0)
    shares = spectrum.participation(2)
    assert torch.allclose(shares.sum(dim=0), torch.ones(4, dtype=torch.float64))
    owner = shares.argmax(dim=0)
    assert torch.allclose(shares.max(dim=0).values, torch.ones(4, dtype=torch.float64))
    assert sorted(owner.tolist()) == [0, 0, 1, 1]
    # Units do not matter: rescaling a state leaves the shares unchanged.
    units = torch.diag(torch.tensor([1.0, 1e3, 10.0, 0.1], dtype=torch.float64))
    scaled = units @ torch.block_diag(*blocks).double() @ torch.linalg.inv(units)
    other = compute_spectrum(scaled, 1.0)
    assert torch.allclose(other.eigenvalues, spectrum.eigenvalues, atol=1e-9)
    assert torch.allclose(other.participation(), spectrum.participation(), atol=1e-8)
    with pytest.raises(ValueError, match="cannot be divided"):
        spectrum.participation(3)
    jordan = compute_spectrum(torch.tensor([[0.5, 1.0], [0.0, 0.5]]).double(), 1.0)
    with pytest.raises(DefectiveSpectrumError):
        jordan.participation()
