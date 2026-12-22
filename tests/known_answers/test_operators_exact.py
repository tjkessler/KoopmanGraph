"""Assembled matrices, spectra, and caches agree with the forward step."""

from __future__ import annotations

import copy

import pytest
import torch
from torch import Tensor
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from koopman_graph.graph_utils.topology import dense_hyperedge_normalized_adjacency
from koopman_graph.operators import (
    ContinuousGraphKoopmanOperator,
    ContinuousKoopmanOperator,
    GraphKoopmanOperator,
    HypergraphKoopmanOperator,
    KoopmanOperator,
)

_CYCLE = torch.tensor([[0, 1, 2, 3, 4], [1, 2, 3, 4, 0]])
_CHAIN = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]])
_TREE = torch.tensor([[0, 0, 1, 1, 1, 2, 3, 4], [1, 2, 0, 3, 4, 0, 1, 1]])


def _randomize(module: torch.nn.Module) -> None:
    torch.manual_seed(0)
    with torch.no_grad():
        for parameter in module.parameters():
            parameter.copy_(0.5 * torch.randn_like(parameter))


def _sorted(values: Tensor) -> list[complex]:
    items = [complex(round(v.real, 6), round(v.imag, 6)) for v in values.tolist()]
    return sorted(items, key=lambda v: (v.real, v.imag))


@pytest.mark.parametrize("adjacency", ["symmetric", "random_walk"])
@pytest.mark.parametrize(
    "edges", [_CYCLE, _CHAIN, _TREE], ids=["cycle", "chain", "tree"]
)
def test_graph_spectrum_equals_the_jacobian_spectrum(
    edges: Tensor, adjacency: str
) -> None:
    operator = GraphKoopmanOperator(2, adjacency=adjacency).double()
    _randomize(operator)
    step = torch.func.jacrev(lambda flat: operator(flat.view(5, 2), edges).flatten())(
        torch.zeros(10).double()
    )
    spectrum = operator.spectrum(edges, 5)
    expected = torch.linalg.eigvals(step)
    assert float(spectrum.magnitudes[0]) == pytest.approx(float(expected.abs().max()))
    # A chain is defective, so only its characteristic polynomial is stable.
    if edges is not _CHAIN:
        assert _sorted(spectrum.eigenvalues) == pytest.approx(_sorted(expected))


def test_directed_cycle_filter_has_roots_of_unity() -> None:
    operator = GraphKoopmanOperator(1).double()
    operator.set_dense_matrices(torch.zeros(1, 1), torch.ones(1, 1))
    values = operator.spectrum(torch.tensor([[0, 1, 2], [1, 2, 0]]), 3).eigenvalues
    assert torch.allclose(values**3, torch.ones(3, dtype=values.dtype))


def test_orbit_tied_graph_matrix_matches_the_forward_step() -> None:
    partition = ((0,), (1, 2), (3, 4))
    operator = GraphKoopmanOperator(2, orbit_partition=partition).double()
    _randomize(operator)
    state = torch.randn(5, 2).double()
    ahead = operator(state, _TREE)
    matrix = operator.effective_matrix(_TREE, 5)
    assert torch.allclose(matrix @ state.flatten(), ahead.flatten(), atol=1e-12)
    back = operator.inverse_advance(ahead, edge_index=_TREE)
    assert torch.allclose(back, state, atol=1e-8)
    expected = torch.linalg.eigvals(matrix).abs().max()
    assert float(operator.spectrum(_TREE, 5).magnitudes[0]) == pytest.approx(
        float(expected)
    )


def test_orbit_tied_hypergraph_matrix_matches_the_forward_step() -> None:
    incidence = torch.tensor([[0, 1, 2, 2, 3, 4], [0, 0, 0, 1, 1, 1]])
    operator = HypergraphKoopmanOperator(2, orbit_partition=((2,), (0, 1), (3, 4)))
    operator = operator.double()
    _randomize(operator)
    state = torch.randn(5, 2).double()
    ahead = operator(state, hyperedge_index=incidence)
    matrix = operator.effective_matrix(incidence, 5)
    assert torch.allclose(matrix @ state.flatten(), ahead.flatten(), atol=1e-12)


def test_automatic_orbits_are_not_reused_on_another_graph() -> None:
    pytest.importorskip("pynauty", reason="needs the symmetry extra")
    operator = GraphKoopmanOperator(2, auto_orbits=True)
    star = torch.tensor([[0, 0, 0, 1, 2, 3], [1, 2, 3, 0, 0, 0]])
    path = torch.tensor([[0, 1, 2, 1, 2, 3], [1, 2, 3, 0, 1, 2]])
    operator(torch.randn(4, 2), star)
    operator(torch.randn(4, 2), star.clone())
    with pytest.raises(ValueError, match="another graph"):
        operator(torch.randn(4, 2), path)


def test_hypergraph_filter_is_never_taken_from_another_graph() -> None:
    generator = torch.Generator().manual_seed(0)
    for _ in range(200):  # freed tensors reuse addresses within a few rounds
        nodes = torch.randint(0, 6, (8,), generator=generator)
        incidence = torch.stack([nodes, torch.tensor([0, 0, 0, 1, 1, 1, 2, 2])])
        dense = torch.zeros(6, 3).double()
        dense[incidence[0], incidence[1]] = 1.0
        scale = dense.sum(1).clamp_min(1).rsqrt()[:, None] * dense
        expected = (scale / dense.sum(0)) @ scale.T
        actual = dense_hyperedge_normalized_adjacency(
            incidence, num_nodes=6, dtype=torch.float64
        )
        assert torch.allclose(actual, expected)


def test_hypergraph_filter_notices_edits_in_place() -> None:
    incidence = torch.tensor([[0, 1, 2], [0, 0, 1]])
    options = {"num_nodes": 3, "dtype": torch.float64}
    before = dense_hyperedge_normalized_adjacency(incidence, **options).clone()
    incidence[1, 2] = 0
    assert not torch.allclose(
        dense_hyperedge_normalized_adjacency(incidence, **options), before
    )


def _operators() -> list:
    graph = {"edge_index": _TREE}
    return [
        pytest.param(KoopmanOperator(3, parameterization=mode), {}, id=mode)
        for mode in ("odo", "schur", "lyapunov", "dissipative", "stable")
    ] + [
        pytest.param(
            GraphKoopmanOperator(3, parameterization="stable"), graph, id="graph"
        ),
        pytest.param(
            ContinuousKoopmanOperator(3, parameterization="stable"),
            {"delta_t": 0.3},
            id="continuous",
        ),
        pytest.param(
            ContinuousGraphKoopmanOperator(3),
            {"delta_t": 0.3, **graph},
            id="continuous graph",
        ),
        pytest.param(
            ContinuousGraphKoopmanOperator(3, parameterization="stable"),
            {"delta_t": 0.3, **graph},
            id="continuous graph stable",
        ),
    ]


@pytest.mark.parametrize(("operator", "inputs"), _operators())
@pytest.mark.parametrize("write", ["data", "vector", "functional", "dtype"])
def test_no_way_of_changing_weights_leaves_a_stale_matrix(
    operator: torch.nn.Module, inputs: dict, write: str
) -> None:
    operator = copy.deepcopy(operator)
    torch.manual_seed(1)
    state = torch.randn(5, 3)
    before = operator.advance(state, **inputs).detach().clone()
    changed = {
        name: value.detach() + 0.1 * torch.randn_like(value)
        for name, value in operator.named_parameters()
    }
    fresh = copy.deepcopy(operator)
    fresh.load_state_dict({**fresh.state_dict(), **changed})
    expected = fresh.advance(state, **inputs)
    if write == "functional":

        class Step(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.inner = operator

            def forward(self, z: Tensor) -> Tensor:
                return self.inner.advance(z, **inputs)

        named = {f"inner.{name}": value for name, value in changed.items()}
        actual = torch.func.functional_call(Step(), named, (state,))
        assert torch.allclose(operator.advance(state, **inputs), before)
    elif write == "data":
        for name, parameter in operator.named_parameters():
            parameter.data.copy_(changed[name])
        actual = operator.advance(state, **inputs)
    elif write == "vector":
        vector_to_parameters(
            parameters_to_vector([changed[n] for n, _ in operator.named_parameters()]),
            operator.parameters(),
        )
        actual = operator.advance(state, **inputs)
    else:
        actual = operator.double().advance(state.double(), **inputs)
        expected = before.double()
    tolerance = 1e-3 if write == "dtype" else 1e-5  # float32 against float64
    assert torch.allclose(actual, expected.to(actual.dtype), atol=tolerance)
    assert write == "dtype" or not torch.allclose(actual, before, atol=1e-4)


def test_models_can_be_copied_after_a_forward_with_gradients() -> None:
    operator = GraphKoopmanOperator(3, parameterization="stable")
    state = torch.randn(5, 3)
    ahead = operator(state, _TREE)
    assert ahead.requires_grad
    assert torch.equal(copy.deepcopy(operator)(state, _TREE), ahead)


def test_continuous_transitions_do_not_accumulate_without_limit() -> None:
    operator = ContinuousGraphKoopmanOperator(2)
    state = torch.randn(5, 2)
    with torch.no_grad():
        for step in range(100):
            operator.advance(state, 0.01 * (step + 1), edge_index=_TREE)
    assert len(operator._phi_cache) <= 32


def test_continuous_self_only_mode_reports_its_own_spectrum() -> None:
    operator = ContinuousGraphKoopmanOperator(2, sparsity="block_diagonal").double()
    _randomize(operator)
    expected = torch.linalg.eigvals(operator.L_self).repeat(5)
    assert _sorted(operator.spectrum(_TREE, 5).eigenvalues) == pytest.approx(
        _sorted(expected)
    )


def test_matrix_free_spectrum_converges_with_default_settings() -> None:
    generator = torch.Generator().manual_seed(3)
    edges = torch.randint(0, 30, (2, 60), generator=generator)
    edges = torch.cat([edges, edges.flip(0)], dim=1)
    exact, free = (
        GraphKoopmanOperator(8, sparsity=mode).double()
        for mode in ("dense", "distributed")
    )
    _randomize(exact)
    free.load_state_dict(exact.state_dict())
    expected = exact.spectrum(edges, 30).magnitudes[:6]
    actual = free.spectrum(edges, 30, num_modes=6).magnitudes
    assert torch.allclose(actual, expected, atol=1e-5)
