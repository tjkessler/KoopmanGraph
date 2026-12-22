"""The "stable" bound holds for the matrices as stored, in single precision too."""

from __future__ import annotations

import pytest
import torch

from koopman_graph.graph_utils.topology import dense_symmetric_normalized_adjacency
from koopman_graph.operators import (
    ContinuousGraphKoopmanOperator,
    ContinuousKoopmanOperator,
    GraphKoopmanOperator,
    KoopmanOperator,
)
from koopman_graph.operators.stable import metric_factor

RING = torch.tensor(
    [[0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 0], [1, 0, 2, 1, 3, 2, 4, 3, 5, 4, 0, 5]]
)
STAR = torch.tensor([[0, 0, 0, 0, 0, 1, 2, 3, 4, 5], [1, 2, 3, 4, 5, 0, 0, 0, 0, 0]])


def randomize(operator: torch.nn.Module, scale: float, seed: int) -> None:
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in operator.parameters():
            parameter.copy_(scale * torch.randn(parameter.shape, generator=generator))


def radius(matrix: torch.Tensor) -> float:
    return float(torch.linalg.eigvals(matrix.detach().double()).abs().max())


@pytest.mark.parametrize("scale", [1.0, 3.0])
@pytest.mark.parametrize("limit", [1.0, 0.8])
def test_discrete_bound_survives_rounding(scale: float, limit: float) -> None:
    for seed in range(15):
        node = KoopmanOperator(12, parameterization="stable", max_spectral_radius=limit)
        randomize(node, scale, seed)
        assert radius(node.K) <= limit
        assert radius(node.K) <= float(node.bound_metric()) * (1 + 1e-6)
        for options in (
            {},
            {"adjacency": "random_walk"},
            {"adjacency": "dual_random_walk", "filter_degree": 2},
        ):
            graph = GraphKoopmanOperator(
                12, parameterization="stable", max_spectral_radius=limit, **options
            )
            randomize(graph, scale, seed)
            for edges in (RING, STAR):
                assert radius(graph.effective_matrix(edges, 6)) <= limit
            assert float(graph.bound_metric()) <= limit * (1 + 1e-6)


@pytest.mark.parametrize("scale", [1.0, 3.0])
def test_continuous_bound_survives_rounding(scale: float) -> None:
    adjacency = dense_symmetric_normalized_adjacency(RING, 6, dtype=torch.float32)
    for seed in range(15):
        node = ContinuousKoopmanOperator(12, parameterization="stable")
        randomize(node, scale, seed)
        growth = torch.linalg.eigvals(node.L.detach().double()).real.max()
        assert growth < 0
        assert growth <= float(node.bound_metric()) <= 0
        graph = ContinuousGraphKoopmanOperator(12, parameterization="stable")
        randomize(graph, scale, seed)
        network = torch.kron(torch.eye(6), graph.L_self.contiguous()) + torch.kron(
            adjacency, graph.L_nbr.contiguous()
        )
        growth = torch.linalg.eigvals(network.detach().double()).real.max()
        assert growth < 0
        assert growth <= float(graph.bound_metric()) <= 0


def test_ordinary_matrices_are_not_touched() -> None:
    """Far from the rounding limit the assembly is ``r T^{-1} C T``, bit for bit."""
    from koopman_graph.operators.stable import _to_metric, contraction_from_skew

    operator = KoopmanOperator(8, parameterization="stable")
    randomize(operator, 0.3, seed=0)
    factor = metric_factor(operator.stable_metric_raw)
    plain = (1.0 - 1e-4) * _to_metric(
        contraction_from_skew(operator.stable_skew), factor
    )
    assert torch.equal(operator.K, plain)


def test_gradients_reach_every_parameter_when_the_bound_binds() -> None:
    operator = GraphKoopmanOperator(8, parameterization="stable")
    randomize(operator, 2.0, seed=0)
    z = torch.randn(6, 8)
    operator(z, RING).square().sum().backward()
    for parameter in operator.parameters():
        assert parameter.grad is not None
        assert bool(parameter.grad.isfinite().all())
        assert float(parameter.grad.abs().sum()) > 0
