"""Operators with Laplacian coupling agree with dense algebra and known physics."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from koopman_graph import GNNDecoder, GNNEncoder, GraphKoopmanModel
from koopman_graph.analysis.dispersion import graph_dispersion
from koopman_graph.baselines import GraphDMDBaseline
from koopman_graph.data import GraphSnapshotSequence, MultiTrajectory
from koopman_graph.graph_utils import graph_laplacian_matvec
from koopman_graph.operators import GraphKoopmanOperator


def random_graph(nodes: int, seed: int, weighted: bool = False):
    """Return an undirected graph with unequal degrees, and its dense Laplacian."""
    generator = np.random.default_rng(seed)
    links = np.triu(generator.random((nodes, nodes)) < 0.3, 1)
    links[0, 1:] = True  # a hub, so that degree normalization would matter
    weights = links * (generator.uniform(0.5, 2.0, links.shape) if weighted else 1.0)
    weights = weights + weights.T
    edges = np.argwhere(weights > 0).T
    laplacian = np.diag(weights.sum(1)) - weights
    return (
        torch.tensor(edges),
        torch.tensor(weights[edges[0], edges[1]]),
        torch.tensor(laplacian),
    )


@pytest.mark.parametrize("degree", [1, 2, 3])
def test_step_matrix_and_spectrum_match_dense_algebra(degree: int) -> None:
    edges, weights, laplacian = random_graph(9, seed=0, weighted=True)
    operator = GraphKoopmanOperator(3, adjacency="laplacian", filter_degree=degree)
    operator = operator.double()
    hops = [k.detach() for k in operator._kronecker_hop_matrices()]
    expected = sum(
        torch.kron(torch.linalg.matrix_power(laplacian, power), hop)
        for power, hop in enumerate(hops)
    )
    matrix = operator.effective_matrix(edges, 9, edge_weight=weights).detach()
    torch.testing.assert_close(matrix, expected)
    z = torch.randn(9, 3, dtype=torch.float64)
    step = operator.advance(z, edge_index=edges, edge_weight=weights).detach()
    torch.testing.assert_close(step.reshape(-1), expected @ z.reshape(-1))
    spectrum = operator.spectrum(edges, 9, edge_weight=weights).eigenvalues
    truth = torch.linalg.eigvals(expected)
    distance = (spectrum.detach()[:, None] - truth[None]).abs()
    assert distance.min(0).values.max() < 1e-8
    assert distance.min(1).values.max() < 1e-8


def test_laplacian_product_ignores_constants() -> None:
    edges, weights, laplacian = random_graph(7, seed=1, weighted=True)
    x = torch.randn(7, 2, dtype=torch.float64)
    product = graph_laplacian_matvec(edges, x, edge_weight=weights)
    torch.testing.assert_close(product, laplacian @ x)
    shifted = graph_laplacian_matvec(edges, x + 5.0, edge_weight=weights)
    torch.testing.assert_close(shifted, product)


def diffusion(nodes: int, seed: int, rate: float = 0.02) -> GraphSnapshotSequence:
    """Heat flow ``x' = x - rate L x`` on a graph with a hub."""
    edges, _, laplacian = random_graph(nodes, seed)
    states = [torch.randn(nodes, 1, dtype=torch.float64)]
    for _ in range(15):
        states.append(states[-1] - rate * laplacian @ states[-1])
    return GraphSnapshotSequence.from_arrays(torch.stack(states), edges)


def test_diffusion_is_recovered_and_transfers_exactly() -> None:
    train = MultiTrajectory([diffusion(8, seed) for seed in range(3)])
    test = diffusion(30, seed=9)
    truth = torch.stack([snapshot.x for snapshot in test][1:])

    def error(adjacency: str) -> float:
        model = GraphDMDBaseline(adjacency=adjacency, dictionary="linear").fit(train)
        forecast = torch.stack([g.x for g in model.predict(test[0], 15)])
        return float((forecast - truth).norm() / truth.norm())

    model = GraphDMDBaseline(adjacency="laplacian", dictionary="linear").fit(train)
    assert float(model.operator.K_self) == pytest.approx(1.0, abs=1e-6)
    assert float(model.operator.K_nbr) == pytest.approx(-0.02, abs=1e-6)
    assert error("laplacian") < 1e-6
    assert error("random_walk") > 0.05
    assert error("symmetric") > 0.05


def test_dispersion_follows_the_laplacian_eigenvalues() -> None:
    edges, _, laplacian = random_graph(10, seed=3)
    model = GraphDMDBaseline(adjacency="laplacian", dictionary="linear")
    model.fit(MultiTrajectory([diffusion(8, seed) for seed in range(3)]))
    relation = graph_dispersion(model.operator, edges, 10)
    values = torch.linalg.eigvalsh(laplacian)
    torch.testing.assert_close(relation.wavenumbers, values, atol=1e-8, rtol=0)
    expected = torch.log((1 - 0.02 * values).abs())
    torch.testing.assert_close(relation.growth_rates, expected, atol=1e-5, rtol=0)


def test_no_stability_guarantee_is_claimed() -> None:
    with pytest.raises(ValueError, match="normalized adjacency"):
        GraphKoopmanOperator(2, adjacency="laplacian", parameterization="stable")
    with pytest.raises(ValueError, match="adjacency"):
        GraphKoopmanModel(
            GNNEncoder(2, 8, 4),
            GNNDecoder(4, 8, 2),
            latent_dim=4,
            time_step=1.0,
            koopman="graph",
            koopman_adjacency="laplacian",
        )


def test_degree_zero_is_a_shared_autoregression_without_the_graph() -> None:
    sequence = diffusion(8, seed=0)
    states = torch.stack([snapshot.x for snapshot in sequence])[..., 0]
    model = GraphDMDBaseline(filter_degree=0, delays=2, dictionary="linear", ridge=0.0)
    model.fit(sequence)
    design = torch.stack([states[1:-1].reshape(-1), states[:-2].reshape(-1)], 1)
    target = states[2:].reshape(-1, 1).double()
    expected = torch.linalg.lstsq(design.double(), target).solution
    torch.testing.assert_close(model.operator.K_self.detach()[:1].T, expected)
    other = GraphSnapshotSequence.from_arrays(states[..., None], sequence[0].edge_index)
    changed = other[-1].clone()
    changed.edge_index = changed.edge_index[:, :2]
    history = [other[t] for t in range(other.num_timesteps - 1)]
    forecasts = [
        model.predict(start, 3, history=history)[-1].x for start in (other[-1], changed)
    ]
    torch.testing.assert_close(*forecasts)
