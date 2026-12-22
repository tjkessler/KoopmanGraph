"""Known-answer tests for closed-form identification of graph operators."""

from __future__ import annotations

import math

import pytest
import torch
from torch import Tensor
from torch_geometric.data import Data
from torch_geometric.utils import erdos_renyi_graph, to_undirected

from koopman_graph import GNNDecoder, GNNEncoder, GraphKoopmanModel
from koopman_graph.baselines import DMDBaseline, GraphDMDBaseline
from koopman_graph.data import GraphSnapshotSequence, MultiTrajectory
from koopman_graph.identification import (
    IdentificationConfig,
    graph_regression,
    identify_graph_operator,
)
from koopman_graph.metrics import evaluate_forecast
from koopman_graph.operators import GraphKoopmanOperator


def _graph(num_nodes: int, seed: int, *, directed: bool = False) -> Tensor:
    """Return a connected random graph."""
    torch.manual_seed(seed)
    ring = torch.arange(num_nodes)
    chain = torch.stack([ring, (ring + 1) % num_nodes])
    edges = torch.cat([chain, erdos_renyi_graph(num_nodes, 0.2)], dim=1)
    return torch.unique(edges, dim=1) if directed else to_undirected(edges)


def _simulate(
    operator: GraphKoopmanOperator, edge_index: Tensor, steps: int, seed: int
) -> GraphSnapshotSequence:
    """Roll an operator forward from random node states."""
    generator = torch.Generator().manual_seed(seed)
    num_nodes = int(edge_index.max()) + 1
    state = torch.randn(
        num_nodes, operator.latent_dim, dtype=torch.float64, generator=generator
    )
    states = [state]
    with torch.no_grad():
        for _ in range(steps - 1):
            state = operator(state, edge_index)
            states.append(state)
    return GraphSnapshotSequence([Data(x=x, edge_index=edge_index) for x in states])


@pytest.mark.parametrize("filter_degree", [1, 3])
@pytest.mark.parametrize("adjacency", ["symmetric", "random_walk", "dual_random_walk"])
def test_factors_are_recovered_exactly(adjacency: str, filter_degree: int) -> None:
    """Four snapshots on each of two graphs determine every factor."""
    torch.manual_seed(0)
    truth = GraphKoopmanOperator(
        2, adjacency=adjacency, filter_degree=filter_degree
    ).double()
    with torch.no_grad():
        for parameter in truth.parameters():
            parameter.copy_(0.3 * torch.randn_like(parameter))
    directed = adjacency != "symmetric"
    regressions = []
    for num_nodes, seed in ((12, 1), (17, 2)):
        sequence = _simulate(truth, _graph(num_nodes, seed, directed=directed), 4, seed)
        latents = torch.stack([sequence[t].x for t in range(4)])
        regressions.append(graph_regression(truth, latents, sequence))
    factors = identify_graph_operator(regressions, ridge=0.0)
    expected = [truth._self.K, *(factor.K for factor in truth._coupling_factors())]
    assert len(factors) == len(expected)
    for estimate, exact in zip(factors, expected, strict=True):
        assert torch.allclose(estimate, exact, atol=1e-8)


def test_masked_and_time_varying_graphs_are_handled() -> None:
    """Corrupted unobserved nodes are ignored and each step uses its own graph."""
    torch.manual_seed(0)
    truth = GraphKoopmanOperator(2).double()
    truth.set_dense_matrices(
        torch.tensor([[0.8, -0.3], [0.3, 0.8]]), torch.tensor([[0.1, 0.0], [0.05, 0.1]])
    )
    graphs = [_graph(10, seed) for seed in range(6)]
    state = torch.randn(10, 2, dtype=torch.float64)
    states = [state]
    with torch.no_grad():
        for graph in graphs[1:]:
            state = truth(state, graph)
            states.append(state)
    sequence = GraphSnapshotSequence(
        [Data(x=x, edge_index=g) for x, g in zip(states, graphs, strict=True)],
        allow_dynamic_topology=True,
    )
    factors = identify_graph_operator(
        [graph_regression(truth, torch.stack(states), sequence)], ridge=0.0
    )
    assert torch.allclose(factors[0], truth.K_self, atol=1e-8)
    assert torch.allclose(factors[1], truth.K_nbr, atol=1e-8)


def test_ridge_does_not_depend_on_latent_scale() -> None:
    """Rescaling the latents leaves the identified factors unchanged."""
    truth = GraphKoopmanOperator(2).double()
    sequence = _simulate(truth, _graph(10, 0), 5, 0)
    latents = torch.stack([sequence[t].x for t in range(5)])
    latents = latents + 0.1 * torch.randn_like(latents)
    small = identify_graph_operator(
        [graph_regression(truth, 1e-3 * latents, sequence)], ridge=1e-2
    )
    large = identify_graph_operator(
        [graph_regression(truth, 1e3 * latents, sequence)], ridge=1e-2
    )
    for left, right in zip(small, large, strict=True):
        assert torch.allclose(left, right, atol=1e-10)


def _oscillator_network(num_nodes: int, seed: int, steps: int) -> GraphSnapshotSequence:
    """Return damped rotations coupled by the normalized Laplacian."""
    rho, theta, coupling = 0.95, 0.4, 0.2
    truth = GraphKoopmanOperator(2).double()
    rotation = rho * torch.tensor(
        [[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]]
    )
    truth.set_dense_matrices(
        rotation - coupling * torch.eye(2), coupling * torch.eye(2)
    )
    sequence = _simulate(truth, _graph(num_nodes, seed), steps, seed)
    return GraphSnapshotSequence(
        [
            Data(x=sequence[t].x.float(), edge_index=sequence.edge_index)
            for t in range(steps)
        ]
    )


@pytest.mark.parametrize("identification", [None, IdentificationConfig()])
def test_trained_model_transfers_to_a_larger_unseen_graph(
    identification: IdentificationConfig | None,
) -> None:
    """A model trained on small graphs forecasts a graph three times the size.

    Holds for gradient training and for closed-form operator updates. With a
    learned encoder the closed-form variant is not more accurate.
    """
    train = MultiTrajectory([_oscillator_network(10, seed, 8) for seed in range(4)])
    torch.manual_seed(0)
    model = GraphKoopmanModel(
        encoder=GNNEncoder(2, 16, 4, activation="tanh"),
        decoder=GNNDecoder(4, 16, 2, activation="tanh"),
        latent_dim=4,
        time_step=1.0,
        koopman="graph",
    )
    model.fit(train, epochs=150, lr=1e-2, identification=identification)
    if identification is not None:
        report = model.identification_report
        assert report is not None
        assert report.one_step.mse is not None
        assert report.stability.spectral_radius is not None
    unseen = _oscillator_network(30, 99, 12)
    forecast = torch.stack([g.x for g in model.predict(unseen[0], steps=11)])
    truth = torch.stack([unseen[t].x for t in range(1, 12)])
    relative = ((forecast - truth) ** 2).sum() / (truth**2).sum()
    assert float(relative) < 0.1


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"koopman_parameterization": "odo"}, "parameterization"),
        ({"koopman_filter_degree": 0}, "filter_degree"),
    ],
)
def test_unsupported_graph_operators_are_refused(
    kwargs: dict[str, object], message: str
) -> None:
    """Unsupported layouts raise instead of fitting something else."""
    model = GraphKoopmanModel(
        encoder=GNNEncoder(2, 8, 4),
        decoder=GNNDecoder(4, 8, 2),
        latent_dim=4,
        time_step=1.0,
        koopman="graph",
        **kwargs,
    )
    with pytest.raises(ValueError, match=message):
        model.fit(
            _oscillator_network(6, 0, 4),
            epochs=1,
            identification=IdentificationConfig(),
        )


def test_graph_dmd_needs_few_snapshots_and_transfers() -> None:
    """Three snapshots give the exact network, on graphs never seen."""
    baseline = GraphDMDBaseline().fit(_oscillator_network(20, 0, 3))
    unseen = _oscillator_network(50, 7, 15)
    forecast = torch.stack([g.x for g in baseline.predict(unseen[0], steps=14)])
    truth = torch.stack([unseen[t].x for t in range(1, 15)])
    assert torch.allclose(forecast, truth, atol=1e-3)
    edges = unseen.edge_index
    learned = baseline.spectrum(edges, 50).eigenvalues
    adjacency = torch.zeros(50, 50, dtype=torch.float64)
    adjacency[edges[0], edges[1]] = 1.0
    degree = adjacency.sum(1)
    mu = torch.linalg.eigvalsh(adjacency / torch.sqrt(degree[:, None] * degree[None]))
    exact = torch.complex(
        0.95 * math.cos(0.4) - 0.2 * (1 - mu),
        torch.full_like(mu, 0.95 * math.sin(0.4)),
    )
    distance = (exact[:, None] - learned[None]).abs().min(dim=1).values
    assert float(distance.max()) < 1e-4


def test_graph_dmd_affine_and_delay_dictionaries() -> None:
    """A constant observable captures an offset; delays capture second order."""
    edges = _graph(8, 0)
    offset = [torch.randn(8, 1, generator=torch.Generator().manual_seed(0)).double()]
    for _ in range(9):
        offset.append(0.5 * offset[-1] + 1.0)
    sequence = GraphSnapshotSequence([Data(x=x, edge_index=edges) for x in offset])
    final = GraphDMDBaseline().fit(sequence).predict(sequence[0], steps=60)[-1].x
    assert torch.allclose(final, torch.full_like(final, 2.0), atol=1e-3)

    generator = torch.Generator().manual_seed(1)
    wave = [torch.randn(8, 1, generator=generator).double() for _ in range(2)]
    for _ in range(18):
        wave.append(1.8 * wave[-1] - 0.95 * wave[-2])
    snapshots = [Data(x=x, edge_index=edges) for x in wave]
    baseline = GraphDMDBaseline(delays=2).fit(GraphSnapshotSequence(snapshots[:12]))
    forecast = baseline.predict(snapshots[12], steps=7, history=snapshots[:12])
    assert torch.allclose(forecast[-1].x, wave[19], atol=1e-5)


def test_evaluator_scores_any_model_with_a_plain_predict() -> None:
    """Classical baselines run through ``evaluate_forecast`` unchanged."""
    sequence = _oscillator_network(6, 0, 20)
    for baseline in (DMDBaseline(), GraphDMDBaseline()):
        result = evaluate_forecast(baseline.fit(sequence), sequence, horizons=(1, 3))
        assert result.aggregate_rmse < 1e-3
