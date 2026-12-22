"""Steps, inverse steps, and leading modes against independent calculations."""

from __future__ import annotations

import pytest
import torch
from torch import Tensor

from koopman_graph.graph_utils import (
    dense_relation_normalized_adjacency,
    dense_symmetric_normalized_adjacency,
)
from koopman_graph.graph_utils.representation import (
    _pack_decomposition,
    _pair_orbitals,
    _projectors_from_orbital_algebra,
)
from koopman_graph.losses.regularization import (
    EigenvalueRegularizationLoss,
    _distributed_eigreg_eigenvalues,
)
from koopman_graph.operators import (
    ContinuousGraphKoopmanOperator,
    ContinuousHeteroGraphKoopmanOperator,
    EquivariantKoopmanOperator,
    GraphKoopmanOperator,
    HeteroGraphKoopmanOperator,
    KoopmanOperator,
    MatrixFreeGraphLinearOperator,
    MixtureKoopmanOperator,
    ParametricKoopmanOperator,
    PolynomialGraphLinearOperator,
)

_N = 6
_RING = torch.stack([torch.arange(_N), (torch.arange(_N) + 1) % _N])
_EDGES = torch.cat([_RING, _RING.flip(0)], dim=1)
_RELATIONS = [_RING, torch.tensor([[0, 0, 4], [2, 5, 1]])]


def _randomize(module: torch.nn.Module, scale: float) -> None:
    torch.manual_seed(0)
    with torch.no_grad():
        for parameter in module.parameters():
            parameter.copy_(scale * torch.randn_like(parameter))


def _rk4(rate, state: Tensor, duration: float, steps: int = 400) -> Tensor:
    h = duration / steps
    for _ in range(steps):
        k1 = rate(state)
        k2 = rate(state + 0.5 * h * k1)
        k3 = rate(state + 0.5 * h * k2)
        k4 = rate(state + h * k3)
        state = state + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return state


def test_low_rank_bilinear_control_is_learned() -> None:
    torch.manual_seed(0)
    left, right = torch.tensor([0.6, 0.0, 0.8]), torch.tensor([0.0, 1.0, 0.0])
    coupling = 0.5 * torch.outer(left, right)
    states, controls = torch.randn(300, 3), torch.randn(300, 1)
    target = 0.8 * states + controls * (states @ coupling.T)
    operator = KoopmanOperator(
        3, control_dim=1, control_mode="bilinear", bilinear_rank=1
    )
    assert operator.bilinear_matrices().abs().max() == 0
    optimizer = torch.optim.Adam(operator.parameters(), lr=1e-2)
    for _ in range(800):
        optimizer.zero_grad()
        (operator(states, control=controls) - target).square().mean().backward()
        optimizer.step()
    assert torch.allclose(operator.bilinear_matrices()[0], coupling, atol=1e-3)


@pytest.mark.parametrize("control_mode", ["additive", "bilinear"])
@pytest.mark.parametrize("shared", [True, False], ids=["shared", "per_node"])
@pytest.mark.parametrize("hetero", [False, True], ids=["graph", "hetero"])
def test_continuous_network_control_solves_the_equation(
    control_mode: str, shared: bool, hetero: bool
) -> None:
    options = {"control_dim": 2, "control_mode": control_mode}
    if hetero:
        operator = ContinuousHeteroGraphKoopmanOperator(3, 2, **options).double()
        graph = {"edge_indices": _RELATIONS}
    else:
        operator = ContinuousGraphKoopmanOperator(3, **options).double()
        graph = {"edge_index": _EDGES}
    _randomize(operator, 0.3)
    if hetero:
        filters = [
            dense_relation_normalized_adjacency(
                edges, _N, dtype=torch.float64, normalization=operator.normalization
            )
            for edges in _RELATIONS
        ]
        factors = operator.L_relations
    else:
        filters = [
            dense_symmetric_normalized_adjacency(_EDGES, _N, dtype=torch.float64)
        ]
        factors = [operator.L_nbr]
    control = torch.randn(2 if shared else (_N, 2), dtype=torch.float64)
    per_node = control.expand(_N, 2)

    def rate(z: Tensor) -> Tensor:
        out = z @ operator.L_self.T + per_node @ operator.B
        for adjacency, factor in zip(filters, factors, strict=True):
            out = out + adjacency @ z @ factor.T
        if control_mode == "bilinear":
            for index, coupling in enumerate(operator._self.bilinear_matrices()):
                out = out + per_node[:, index : index + 1] * (z @ coupling.T)
        return out

    start = torch.randn(_N, 3, dtype=torch.float64)
    with torch.no_grad():
        expected = _rk4(rate, start, 0.7)
        ahead = operator.advance(start, 0.7, control=control, **graph)
        back = operator.inverse_advance(ahead, 0.7, control=control, **graph)
    assert torch.allclose(ahead, expected, atol=1e-8)
    assert torch.allclose(back, start, atol=1e-10)


@pytest.mark.parametrize("typed", [False, True])
def test_self_only_hetero_spectrum_belongs_to_the_step(typed: bool) -> None:
    options = {}
    call = {}
    if typed:
        options = {
            "node_types": ("a", "b"),
            "edge_types": (("a", "to", "b"), ("b", "back", "a")),
        }
        call = {"num_nodes_dict": {"a": 2, "b": 4}}
    operator = ContinuousHeteroGraphKoopmanOperator(
        2, 2, sparsity="block_diagonal", **options
    ).double()
    _randomize(operator, 0.5)
    step = torch.func.jacrev(
        lambda flat: operator.advance(
            flat.view(_N, 2), 1.0, edge_indices=_RELATIONS, **call
        ).flatten()
    )(torch.zeros(2 * _N, dtype=torch.float64))
    expected = torch.linalg.eigvals(step).abs().sort().values
    spectrum = operator.spectrum(_RELATIONS, _N, **call)
    actual = spectrum.eigenvalues.real.exp().sort().values
    assert torch.allclose(actual, expected, atol=1e-10)
    penalty = EigenvalueRegularizationLoss()(
        operator,
        dynamics_mode="continuous",
        edge_indices=_RELATIONS,
        num_nodes=_N,
        **call,
    )
    growth = spectrum.growth_rates.clamp_min(0).square().mean()
    assert torch.allclose(penalty, growth)


def _assert_leading_modes(spectrum, step: Tensor, eigenvalues: Tensor) -> None:
    vectors = spectrum.eigenvectors
    assert vectors.shape == (step.shape[0], spectrum.eigenvalues.numel())
    residual = step.to(vectors.dtype) @ vectors - vectors * eigenvalues
    assert residual.abs().max() < 1e-5
    assert torch.allclose(vectors.norm(dim=0), torch.ones(()).double(), atol=1e-6)


@pytest.mark.parametrize("orbits", [None, [[0, 1, 2], [3, 4, 5]]])
def test_leading_modes_of_a_graph_operator(orbits: list[list[int]] | None) -> None:
    operator = GraphKoopmanOperator(
        2, sparsity="distributed", orbit_partition=orbits
    ).double()
    _randomize(operator, 0.3)
    step = torch.func.jacrev(lambda flat: operator(flat.view(_N, 2), _EDGES).flatten())(
        torch.zeros(2 * _N, dtype=torch.float64)
    )
    spectrum = operator.spectrum(_EDGES, _N, num_modes=3)
    _assert_leading_modes(spectrum, step, spectrum.eigenvalues)
    distinct = torch.linalg.eigvals(step).abs().sort(descending=True).values
    assert torch.allclose(spectrum.magnitudes[0], distinct[0], atol=1e-6)


def test_leading_modes_of_a_multiplex_network() -> None:
    operator = HeteroGraphKoopmanOperator(2, 2, sparsity="distributed").double()
    _randomize(operator, 0.3)
    spectrum = operator.spectrum(_RELATIONS, _N, num_modes=4)
    matrix = operator.effective_matrix(_RELATIONS, _N)
    _assert_leading_modes(spectrum, matrix, spectrum.eigenvalues)
    leading = torch.linalg.eigvals(matrix).abs().sort(descending=True).values[:4]
    assert torch.allclose(spectrum.magnitudes, leading, atol=1e-6)
    with pytest.raises(ValueError, match="holds 4"):
        spectrum.mode_amplitudes(torch.zeros(2 * _N))


def test_leading_modes_of_a_continuous_network() -> None:
    operator = ContinuousGraphKoopmanOperator(2, sparsity="distributed").double()
    _randomize(operator, 0.3)
    spectrum = operator.spectrum(_EDGES, _N)
    generator = operator.effective_generator(_EDGES, _N)
    _assert_leading_modes(spectrum, generator, spectrum.eigenvalues)
    assert bool((spectrum.growth_rates.diff() <= 1e-12).all())
    assert spectrum.residuals is None


def test_penalty_of_a_distributed_operator_sees_every_orbit() -> None:
    operator = GraphKoopmanOperator(
        2, sparsity="distributed", orbit_partition=[[0, 1, 2], [3, 4, 5]]
    ).double()
    _randomize(operator, 0.4)
    step = torch.func.jacrev(lambda flat: operator(flat.view(_N, 2), _EDGES).flatten())(
        torch.zeros(2 * _N, dtype=torch.float64)
    )
    actual = _distributed_eigreg_eigenvalues(
        operator,
        edge_index=_EDGES,
        num_nodes=_N,
        edge_weight=None,
        edge_indices=None,
        edge_weights=None,
    )
    expected = torch.linalg.eigvals(step).abs().sort(descending=True).values
    assert torch.allclose(actual.abs(), expected[: actual.numel()], atol=1e-3)


@pytest.mark.parametrize("shared", [True, False], ids=["shared", "per_node"])
def test_parametric_inverse_includes_bilinear_control(shared: bool) -> None:
    operator = ParametricKoopmanOperator(
        3, num_modes=2, parameter_dim=1, control_dim=2, control_mode="bilinear"
    ).double()
    _randomize(operator, 1.0)
    state = torch.randn(_N, 3, dtype=torch.float64)
    call = {
        "control": torch.randn(2 if shared else (_N, 2), dtype=torch.float64),
        "parameters": torch.tensor([0.3], dtype=torch.float64),
    }
    back = operator.inverse_advance(operator.advance(state, **call), **call)
    assert torch.allclose(back, state, atol=1e-10)


@pytest.mark.parametrize("parameterization", ["dense", "row_stochastic"])
def test_parametric_inverse_uses_the_interpolated_matrix(parameterization: str) -> None:
    operator = ParametricKoopmanOperator(
        3, num_modes=2, parameter_dim=1, parameterization=parameterization
    ).double()
    _randomize(operator, 1.0)
    state = torch.randn(_N, 3, dtype=torch.float64)
    mu = torch.tensor([0.3], dtype=torch.float64)
    ahead = operator.advance(state, parameters=mu)
    inverse = torch.linalg.inv(operator.effective_matrix(mu))
    for options in ({"parameters": mu}, {"inverse_matrix": inverse}):
        back = operator.inverse_advance(ahead, **options)
        assert torch.allclose(back, state, atol=1e-10)


def test_equivariant_inverse_accepts_a_precomputed_inverse() -> None:
    operator = EquivariantKoopmanOperator(2, 1).double()
    _randomize(operator, 1.0)
    state = torch.randn(_N, operator.latent_dim, dtype=torch.float64)
    inverse = torch.linalg.inv(operator.matrix)
    back = operator.inverse_advance(operator.advance(state), inverse_matrix=inverse)
    assert torch.allclose(back, state, atol=1e-10)


def test_mixture_inverse_exists_for_one_matrix_only() -> None:
    state = torch.randn(_N, 3, dtype=torch.float64)
    single = MixtureKoopmanOperator(3, num_modes=1).double()
    _randomize(single, 1.0)
    back = single.inverse_advance(single.advance(state))
    assert torch.allclose(back, state, atol=1e-10)
    with pytest.raises(ValueError, match="no inverse step"):
        MixtureKoopmanOperator(3, num_modes=2).double().inverse_advance(state)


@pytest.mark.parametrize("edges", [_EDGES, _RING, torch.tensor([[1, 2, 3], [0, 0, 0]])])
@pytest.mark.parametrize("hops", [2, 3])
def test_matrix_free_operator_matches_its_dense_matrix(
    edges: Tensor, hops: int
) -> None:
    torch.manual_seed(0)
    factors = [torch.randn(2, 2, dtype=torch.float64) for _ in range(hops)]
    graph = {"edge_index": edges, "num_nodes": _N, "edge_weight": None}
    graph["edge_weight"] = torch.rand(edges.shape[1], dtype=torch.float64)
    if hops == 2:
        operator = MatrixFreeGraphLinearOperator(*factors, **graph)
    else:
        operator = PolynomialGraphLinearOperator(factors, **graph)
    matrix = operator.dense_matrix()
    vector = torch.randn(2 * _N, dtype=torch.float64)
    assert torch.allclose(operator.matvec(vector), matrix @ vector)
    assert torch.allclose(operator.rmatvec(vector), matrix.T @ vector)
    for time in (-3.0, 0.1, 5.0):
        expected = torch.linalg.matrix_exp(time * matrix) @ vector
        actual = operator.expm_action(time, vector)
        assert torch.allclose(actual, expected, rtol=1e-8, atol=1e-10)


def test_exponential_of_a_fast_decay_in_single_precision() -> None:
    decay = -20.0 * torch.eye(2)
    operator = MatrixFreeGraphLinearOperator(
        decay, torch.zeros(2, 2), edge_index=_EDGES, num_nodes=_N
    )
    result = operator.expm_action(1.0, torch.ones(2 * _N))
    assert result.dtype == torch.float32
    expected = torch.exp(torch.tensor(-20.0)).expand(2 * _N)
    assert torch.allclose(result, expected, rtol=1e-4, atol=0.0)


@pytest.mark.parametrize(
    ("group", "num_nodes", "dimensions", "multiplicities"),
    [
        # Path 0-1-2: even signals (two copies of the trivial one) and odd ones.
        ([(0, 1, 2), (2, 1, 0)], 3, (2, 1), (2, 1)),
        # Two pairs exchanged together.
        ([(0, 1, 2, 3), (1, 0, 3, 2)], 4, (2, 2), (2, 2)),
        # No symmetry: every signal belongs to the trivial representation.
        ([(0, 1, 2, 3)], 4, (4,), (4,)),
    ],
)
def test_isotypic_parts_contain_all_copies(
    group: list[tuple[int, ...]],
    num_nodes: int,
    dimensions: tuple[int, ...],
    multiplicities: tuple[int, ...],
) -> None:
    report = _pack_decomposition(
        *_projectors_from_orbital_algebra(group, num_nodes),
        num_nodes=num_nodes,
        group_order=len(group),
    )
    assert report.dimensions == dimensions
    assert report.multiplicities == multiplicities
    # The squared multiplicities add up to the dimension of the commutant.
    assert sum(m**2 for m in multiplicities) == len(_pair_orbitals(group, num_nodes))
    torch.manual_seed(0)
    matrix = torch.randn(num_nodes, num_nodes, dtype=torch.float64)
    average = sum(matrix[list(g)][:, list(g)] for g in group)
    for projector in report.projectors:
        assert torch.allclose(average @ projector, projector @ average)
