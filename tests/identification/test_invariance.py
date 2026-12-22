"""Empirical invariance proximity :math:`\\eta=\\sin\\theta_{\\max}`."""

from __future__ import annotations

import pytest
import torch
from tests.identification.test_fit_identification import _identity_model, _IdentityCodec
from torch_geometric.data import Data, HeteroData

from koopman_graph.data import GraphSnapshotSequence, HeteroGraphSnapshotSequence
from koopman_graph.identification import (
    SubspaceInvarianceReport,
    subspace_invariance_report,
)
from koopman_graph.model import GraphKoopmanModel
from koopman_graph.nn import RelGraphDecoder, RelGraphEncoder
from koopman_graph.operators import GraphKoopmanOperator


def _path_edges(num_nodes: int) -> torch.Tensor:
    """Undirected path ``edge_index``.

    Parameters
    ----------
    num_nodes : int
        Node count.

    Returns
    -------
    Tensor
        COO edge index.
    """
    src = list(range(num_nodes - 1)) + list(range(1, num_nodes))
    dst = list(range(1, num_nodes)) + list(range(num_nodes - 1))
    return torch.tensor([src, dst], dtype=torch.long)


def _line_encodings(*, n_times: int = 8, n_nodes: int = 4) -> torch.Tensor:
    """Decaying encodings on :math:`\\mathrm{span}\\{e_1\\}\\subset\\mathbb{R}^{2}`.

    The first coordinate of node ``n`` is ``(n + 1) * 0.9**t``, so that
    observable spans a Koopman-invariant subspace with eigenvalue 0.9.

    Parameters
    ----------
    n_times, n_nodes : int
        Layout.

    Returns
    -------
    Tensor
        ``(T, N, 2)`` float64 encodings.
    """
    encodings = torch.zeros(n_times, n_nodes, 2, dtype=torch.float64)
    steps = torch.arange(n_times, dtype=torch.float64).unsqueeze(1)
    amplitudes = torch.arange(1, n_nodes + 1, dtype=torch.float64)
    encodings[:, :, 0] = 0.9**steps * amplitudes
    return encodings


def _line_sequence(*, n_times: int = 8, n_nodes: int = 4) -> GraphSnapshotSequence:
    """Identity-codec snapshots on the first coordinate axis.

    Parameters
    ----------
    n_times, n_nodes : int
        Sequence length and graph size.

    Returns
    -------
    GraphSnapshotSequence
        Homogeneous snapshots.
    """
    encodings = _line_encodings(n_times=n_times, n_nodes=n_nodes)
    edge_index = _path_edges(n_nodes)
    snapshots = [
        Data(x=encodings[index].clone(), edge_index=edge_index)
        for index in range(n_times)
    ]
    return GraphSnapshotSequence(snapshots)


def test_leakage_vanishes_on_invariant_line() -> None:
    """``x_{t+1} = 0.9 x_t`` keeps the observable span invariant, so ``η→0``.

    Noiseless float64 construction; ``atol=1e-8``. Four held-out snapshots
    give three transitions for each of four nodes.
    """
    matrix = torch.diag(torch.tensor([0.9, 0.5], dtype=torch.float64))
    report = subspace_invariance_report(_line_encodings(), matrix, held_out=True)
    assert isinstance(report, SubspaceInvarianceReport)
    assert report.leakage == pytest.approx(0.0, abs=1e-8)
    assert report.operator_error == pytest.approx(0.0, abs=1e-8)
    assert report.rank == 1
    assert report.held_out is True
    assert report.n_samples == 3 * 4


@pytest.mark.parametrize("angle", [0.3, 1.0])
def test_leakage_equals_sine_of_rotation_angle(angle: float) -> None:
    """One coordinate of a rotation has ``η = sin(angle)``.

    Nodes carry evenly spaced phases, so the sample inner products of
    ``cos(φ)`` and ``cos(φ + angle)`` equal their orbit averages exactly.
    """
    n_nodes = 5
    phases = 2.0 * torch.pi * torch.arange(n_nodes, dtype=torch.float64) / n_nodes
    times = torch.arange(8, dtype=torch.float64).unsqueeze(1)
    encodings = torch.cos(angle * times + phases).unsqueeze(-1)
    best = torch.tensor([[torch.cos(torch.tensor(angle))]], dtype=torch.float64)
    report = subspace_invariance_report(encodings, best)
    expected = float(torch.sin(torch.tensor(angle, dtype=torch.float64)))
    assert report.leakage == pytest.approx(expected, abs=1e-7)
    # cos(angle) is the least-squares map, so it attains the bound.
    assert report.operator_error == pytest.approx(expected, abs=1e-7)


def test_operator_error_flags_a_wrong_map_on_an_invariant_span() -> None:
    """Leakage is a property of the data; the supplied ``K`` is scored apart."""
    encodings = _line_encodings()
    rotation = torch.tensor([[0.0, 1.0], [-1.0, 0.0]], dtype=torch.float64)
    report = subspace_invariance_report(encodings, rotation, held_out=True)
    assert report.leakage == pytest.approx(0.0, abs=1e-8)
    assert report.operator_error == pytest.approx(1.0, abs=1e-8)
    zero = subspace_invariance_report(encodings, torch.zeros(2, 2).double())
    assert zero.operator_error == pytest.approx(1.0, abs=1e-8)


def test_held_out_uses_last_half_only() -> None:
    """Irregular early snapshots do not affect the held-out proximity."""
    encodings = _line_encodings()
    torch.manual_seed(0)
    encodings[:4, :, 0] = torch.randn(4, 4, dtype=torch.float64)
    matrix = torch.diag(torch.tensor([0.9, 0.5], dtype=torch.float64))
    held = subspace_invariance_report(encodings, matrix, held_out=True)
    full = subspace_invariance_report(encodings, matrix, held_out=False)
    assert held.leakage == pytest.approx(0.0, abs=1e-8)
    assert full.leakage > 0.1
    assert full.n_samples == 7 * 4


def test_held_out_requires_four_snapshots() -> None:
    """``held_out=True`` refuses short trajectories."""
    encodings = torch.zeros(3, 2, 2, dtype=torch.float64)
    encodings[:, :, 0] = 1.0
    matrix = torch.eye(2, dtype=torch.float64)
    with pytest.raises(ValueError, match="at least 4 snapshots"):
        subspace_invariance_report(encodings, matrix, held_out=True)


def test_vanishing_targets_raise() -> None:
    """No direction of ``span(Psi_1)`` exists when every target is zero."""
    encodings = _line_encodings(n_times=2)
    encodings[1] = 0.0
    with pytest.raises(ValueError, match="encoding basis is degenerate"):
        subspace_invariance_report(encodings, torch.eye(2).double(), held_out=False)


def test_too_few_transitions_raise() -> None:
    """With as many rows as observables every target is fit exactly."""
    torch.manual_seed(0)
    encodings = torch.randn(4, 3, dtype=torch.float64)
    with pytest.raises(ValueError, match="more node×transition rows"):
        subspace_invariance_report(encodings, torch.eye(3).double(), held_out=False)


def test_evaluate_default_leaves_invariance_unset() -> None:
    """Default ``evaluate`` metrics match an explicit ``include_invariance=False``."""
    sequence = _line_sequence()
    model = _identity_model(2, dtype=torch.float64)
    with torch.no_grad():
        model.koopman.set_dense_matrix(
            torch.diag(torch.tensor([0.9, 0.5], dtype=torch.float64))
        )
    default = model.evaluate(sequence, horizons=(1,))
    explicit = model.evaluate(sequence, horizons=(1,), include_invariance=False)
    assert default.invariance is None
    assert explicit.invariance is None
    assert default.aggregate_rmse == pytest.approx(explicit.aggregate_rmse)


def test_evaluate_include_invariance_preserves_rmse() -> None:
    """Opt-in leakage attaches without changing aggregate RMSE."""
    sequence = _line_sequence()
    model = _identity_model(2, dtype=torch.float64)
    with torch.no_grad():
        model.koopman.set_dense_matrix(
            torch.diag(torch.tensor([0.9, 0.5], dtype=torch.float64))
        )
    baseline = model.evaluate(sequence, horizons=(1,))
    result = model.evaluate(sequence, horizons=(1,), include_invariance=True)
    assert isinstance(result.invariance, SubspaceInvarianceReport)
    assert result.invariance.leakage == pytest.approx(0.0, abs=1e-8)
    assert result.aggregate_rmse == pytest.approx(baseline.aggregate_rmse)
    assert result.aggregate_mae == pytest.approx(baseline.aggregate_mae)


def test_model_subspace_invariance_report_matches_tensor_path() -> None:
    """The model helper encodes then matches the tensor API."""
    sequence = _line_sequence()
    model = _identity_model(2, dtype=torch.float64)
    matrix = torch.diag(torch.tensor([0.9, 0.5], dtype=torch.float64))
    with torch.no_grad():
        model.koopman.set_dense_matrix(matrix)
    report = model.subspace_invariance_report(sequence, held_out=True)
    direct = subspace_invariance_report(_line_encodings(), matrix, held_out=True)
    assert report.leakage == pytest.approx(direct.leakage, abs=1e-8)
    assert report.rank == direct.rank


def test_graph_operator_refuses_invariance() -> None:
    """Networked operators are out of scope for this increment."""
    sequence = _line_sequence()
    model = GraphKoopmanModel(
        encoder=_IdentityCodec(2),
        decoder=_IdentityCodec(2),
        latent_dim=2,
        time_step=1.0,
        koopman=GraphKoopmanOperator(latent_dim=2),
    )
    with pytest.raises(ValueError, match="per-node"):
        model.subspace_invariance_report(sequence)
    with pytest.raises(ValueError, match="per-node"):
        model.evaluate(sequence, horizons=(1,), include_invariance=True)


def test_hetero_evaluate_refuses_include_invariance() -> None:
    """Hetero evaluate raises before silently dropping the flag."""
    data = HeteroData()
    data["node"].x = torch.randn(4, 3)
    data["node", "r1", "node"].edge_index = torch.tensor(
        [[0, 1, 2], [1, 2, 0]], dtype=torch.long
    )
    data["node", "r2", "node"].edge_index = torch.tensor(
        [[0, 2], [2, 3]], dtype=torch.long
    )
    sequence = HeteroGraphSnapshotSequence([data.clone() for _ in range(5)])
    model = GraphKoopmanModel(
        encoder=RelGraphEncoder(3, 8, 4, 2, num_layers=1),
        decoder=RelGraphDecoder(4, 8, 3, 2, num_layers=1),
        latent_dim=4,
        time_step=1.0,
        koopman="hetero_graph",
    )
    with pytest.raises(ValueError, match="hetero"):
        model.evaluate(sequence, horizons=(1,), include_invariance=True)
    with pytest.raises(ValueError, match="Hetero"):
        model.subspace_invariance_report(sequence)
