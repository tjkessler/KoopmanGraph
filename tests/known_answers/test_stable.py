"""Known-answer tests for the ``"stable"`` parameterization.

The claims checked here are the ones a user relies on: every stable matrix is
representable, complex eigenvalues included; the bound holds for arbitrary
parameters; and the network certificate holds on graphs never seen before.
"""

from __future__ import annotations

import copy
import math

import pytest
import torch
from torch import Tensor
from torch_geometric.utils import erdos_renyi_graph

from koopman_graph import GNNDecoder, GNNEncoder, GraphKoopmanModel
from koopman_graph.datasets import SyntheticDynamicGraphBenchmark
from koopman_graph.operators import (
    ContinuousGraphKoopmanOperator,
    ContinuousKoopmanOperator,
    GraphKoopmanOperator,
    HypergraphKoopmanOperator,
    KoopmanOperator,
)
from koopman_graph.operators.stable import (
    assemble_stable_matrix,
    is_undirected_topology,
    stable_parameters_from_matrix,
)


def _randomize(module: torch.nn.Module, scale: float, seed: int) -> None:
    """Overwrite every parameter with Gaussian values."""
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in module.parameters():
            parameter.copy_(
                scale
                * torch.randn(
                    parameter.shape, dtype=parameter.dtype, generator=generator
                )
            )


def _graph(num_nodes: int, seed: int) -> Tensor:
    """Return an undirected random graph."""
    torch.manual_seed(seed)
    return erdos_renyi_graph(num_nodes, 0.3)


@pytest.mark.parametrize("seed", range(8))
def test_every_schur_stable_matrix_is_representable(seed: int) -> None:
    """Random stable matrices, usually with complex pairs, round-trip exactly."""
    generator = torch.Generator().manual_seed(seed)
    matrix = torch.randn(5, 5, dtype=torch.float64, generator=generator)
    matrix *= 0.98 / torch.linalg.eigvals(matrix).abs().max()
    skew, metric = stable_parameters_from_matrix(matrix)
    assert torch.allclose(assemble_stable_matrix(skew, metric, 1.0), matrix, atol=1e-8)


def test_unstable_matrix_has_no_stable_parameters() -> None:
    """A matrix outside the bound is refused, not silently projected."""
    with pytest.raises(ValueError, match="not strictly stable"):
        stable_parameters_from_matrix(1.01 * torch.eye(3))


@pytest.mark.parametrize("scale", [0.1, 1.0, 10.0])
def test_any_parameters_give_a_certified_matrix(scale: float) -> None:
    """Radius, bound, Lyapunov matrix, and transient bound all hold."""
    for seed in range(5):
        operator = KoopmanOperator(
            4, parameterization="stable", max_spectral_radius=0.9
        ).double()
        # Keep the metric moderate; its exponentiated diagonal grows fast.
        _randomize(operator, scale, seed)
        with torch.no_grad():
            operator.stable_metric_raw.mul_(min(1.0, 1.0 / scale))
        matrix = operator.K.detach()
        bound = float(operator.bound_metric())
        assert float(torch.linalg.eigvals(matrix).abs().max()) <= bound + 1e-9
        assert bound < 0.9
        certificate = operator.stability_certificate()
        assert certificate is not None
        lyapunov = certificate.lyapunov_matrix.detach()
        assert float(torch.linalg.eigvalsh(lyapunov).min()) > 0
        decrease = matrix.T @ lyapunov @ matrix - lyapunov
        assert float(torch.linalg.eigvalsh(decrease).max()) < 0
        transient = float(torch.linalg.cond(lyapunov)) ** 0.5
        for power in (1, 3, 10):
            growth = torch.linalg.matrix_norm(
                torch.linalg.matrix_power(matrix, power), ord=2
            )
            assert float(growth) <= transient * bound**power * (1 + 1e-6)


def test_stable_mode_fits_a_damped_rotation() -> None:
    """The mode the older certified parameterizations cannot represent."""
    rho, theta = 0.98, 0.5
    rotation = rho * torch.tensor(
        [[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]]
    )
    generator = torch.Generator().manual_seed(0)
    z = torch.randn(256, 2, generator=generator)
    target = z @ rotation.T
    errors = {}
    for mode in ("stable", "schur"):
        torch.manual_seed(0)
        operator = KoopmanOperator(2, parameterization=mode)
        optimizer = torch.optim.Adam(operator.parameters(), lr=2e-2)
        for _ in range(500):
            loss = ((operator(z) - target) ** 2).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            errors[mode] = float((operator(z) - target).norm() / target.norm())
    assert errors["stable"] < 0.01
    assert errors["schur"] > 0.2


@pytest.mark.parametrize("seed", range(4))
def test_continuous_stable_generator_is_hurwitz(seed: int) -> None:
    """Any parameters give a Hurwitz generator below the reported bound."""
    operator = ContinuousKoopmanOperator(4, parameterization="stable").double()
    _randomize(operator, 1.0, seed)
    generator = operator.matrix.detach()
    bound = float(operator.bound_metric())
    assert bound < 0
    assert float(torch.linalg.eigvals(generator).real.max()) <= bound + 1e-9
    lyapunov = operator.stability_certificate().lyapunov_matrix.detach()
    decrease = generator.T @ lyapunov + lyapunov @ generator
    assert float(torch.linalg.eigvalsh(decrease).max()) < 0


@pytest.mark.parametrize(
    ("adjacency", "filter_degree"),
    [
        ("symmetric", 1),
        ("symmetric", 3),
        ("random_walk", 1),
        ("dual_random_walk", 1),
        ("dual_random_walk", 2),
    ],
)
def test_network_certificate_holds_on_any_graph(
    adjacency: str, filter_degree: int
) -> None:
    """One operator stays certified across graphs of different size and shape."""
    for seed in range(3):
        operator = GraphKoopmanOperator(
            3,
            parameterization="stable",
            max_spectral_radius=0.95,
            adjacency=adjacency,
            filter_degree=filter_degree,
        ).double()
        _randomize(operator, 1.0, seed)
        bound = float(operator.bound_metric())
        assert bound < 0.95
        for num_nodes in (4, 9, 15):
            edges = _graph(num_nodes, seed + num_nodes)
            if adjacency != "symmetric":
                edges = edges[:, : max(1, edges.shape[1] // 2)]
            effective = operator.effective_matrix(edges, num_nodes).detach()
            radius = float(torch.linalg.eigvals(effective).abs().max())
            assert radius <= bound + 1e-9
            certificate = operator.stability_certificate(edges, num_nodes)
            assert float(certificate.margin) == pytest.approx(1 - bound)


def test_network_stays_stable_under_switching_topology() -> None:
    """Products over changing graphs decay, which per-graph radii do not imply."""
    operator = GraphKoopmanOperator(
        3, parameterization="stable", max_spectral_radius=0.9
    ).double()
    _randomize(operator, 1.0, 0)
    bound = float(operator.bound_metric())
    transient = float(operator._stable.transient_factor())
    product = torch.eye(8 * 3, dtype=torch.float64)
    for step in range(12):
        product = operator.effective_matrix(_graph(8, step), 8).detach() @ product
        limit = transient * bound ** (step + 1)
        assert float(torch.linalg.matrix_norm(product, ord=2)) <= limit * (1 + 1e-9)


def test_continuous_network_certificate_holds_on_any_graph() -> None:
    """The continuous networked generator is Hurwitz on unseen graphs."""
    operator = ContinuousGraphKoopmanOperator(3, parameterization="stable").double()
    _randomize(operator, 1.0, 1)
    bound = float(operator.bound_metric())
    assert bound < 0
    for num_nodes in (4, 9, 14):
        effective = operator.effective_generator(
            _graph(num_nodes, num_nodes), num_nodes
        ).detach()
        assert float(torch.linalg.eigvals(effective).real.max()) <= bound + 1e-9


@pytest.mark.parametrize("dynamics_mode", ["discrete", "continuous"])
@pytest.mark.parametrize("koopman", ["pernode", "graph"])
def test_stable_models_train_copy_and_reload(
    koopman: str, dynamics_mode: str, tmp_path
) -> None:
    """Joint factors receive gradients and survive deepcopy and checkpoints."""
    sequence = SyntheticDynamicGraphBenchmark.generate(
        num_nodes=6, num_timesteps=6, in_channels=2, seed=0
    )
    torch.manual_seed(0)
    model = GraphKoopmanModel(
        encoder=GNNEncoder(2, 8, 4),
        decoder=GNNDecoder(4, 8, 2),
        latent_dim=4,
        time_step=0.1,
        koopman=koopman,
        dynamics_mode=dynamics_mode,
        koopman_parameterization="stable",
    )
    before = [parameter.detach().clone() for parameter in model.koopman.parameters()]
    history = model.fit(
        sequence, epochs=6, lr=1e-2, validation_sequence=sequence, max_grad_norm=1.0
    )
    assert history.loss[-1] < history.loss[0]
    for old, new in zip(before, model.koopman.parameters(), strict=True):
        assert not torch.equal(old, new)
    forecast = model.predict(sequence[0], steps=3)[-1].x
    path = tmp_path / "stable.pt"
    model.save(path)
    for other in (copy.deepcopy(model), GraphKoopmanModel.load(path)):
        assert torch.allclose(other.predict(sequence[0], steps=3)[-1].x, forecast)


def test_unsupported_combinations_are_refused() -> None:
    """No operator silently accepts the mode without a joint certificate."""
    with pytest.raises(ValueError, match="stable"):
        HypergraphKoopmanOperator(3, parameterization="stable")
    with pytest.raises(ValueError, match="stable"):
        ContinuousGraphKoopmanOperator(
            3, parameterization="stable", adjacency="random_walk"
        )
    with pytest.raises(ValueError, match="stable"):
        GraphKoopmanOperator(3, parameterization="stable", auto_orbits=True)


def test_undirected_topology_check() -> None:
    """Edge order and duplicates do not matter; direction and weights do."""
    both = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])
    assert is_undirected_topology(both, 3)
    assert not is_undirected_topology(both[:, :3], 3)
    weights = torch.tensor([1.0, 1.0, 2.0, 0.5])
    assert not is_undirected_topology(both, 3, weights)
    assert is_undirected_topology(torch.zeros(2, 0, dtype=torch.long), 3)
