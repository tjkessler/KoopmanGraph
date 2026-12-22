"""Coverage and error-path tests for :mod:`koopman_graph.analysis`."""

from __future__ import annotations

import pytest
import torch
from torch import Tensor

from koopman_graph import GNNDecoder, GNNEncoder, GraphKoopmanModel
from koopman_graph.analysis import (
    discrete_lyapunov_lmi,
    granger_latent_influence,
    graph_dispersion,
)
from koopman_graph.operators import (
    GraphKoopmanOperator,
)


def _path_edges(num_nodes: int = 4) -> Tensor:
    """Undirected path ``edge_index``."""
    src = list(range(num_nodes - 1)) + list(range(1, num_nodes))
    dst = list(range(1, num_nodes)) + list(range(num_nodes - 1))
    return torch.tensor([src, dst], dtype=torch.long)


def _path_edges_v014_remaining(num_nodes: int = 4) -> torch.Tensor:
    """Undirected path ``edge_index``."""
    src = list(range(num_nodes - 1)) + list(range(1, num_nodes))
    dst = list(range(1, num_nodes)) + list(range(num_nodes - 1))
    return torch.tensor([src, dst], dtype=torch.long)


def _tiny_model(*, koopman: str = "pernode", parameterization: str = "dense", **kwargs):
    """Build a tiny homogeneous GCN model."""
    return GraphKoopmanModel(
        encoder=GNNEncoder(2, 4, 4, num_layers=1),
        decoder=GNNDecoder(4, 4, 2, num_layers=1),
        latent_dim=4,
        time_step=0.1,
        koopman=koopman,
        koopman_parameterization=parameterization,
        **kwargs,
    )


def test_dispersion_rejects_ineligible_operators() -> None:
    """Dual-walk and distributed operators have no single-shift pencil."""
    dual = GraphKoopmanOperator(2, init_mode="identity", adjacency="dual_random_walk")
    with pytest.raises(ValueError, match="not eligible"):
        graph_dispersion(dual, _path_edges(4), 4)
    distributed = GraphKoopmanOperator(2, init_mode="identity", sparsity="distributed")
    with pytest.raises(ValueError, match="not eligible"):
        graph_dispersion(distributed, _path_edges(4), 4)
    with pytest.raises(ValueError, match="time_step must be positive"):
        graph_dispersion(
            GraphKoopmanOperator(2, init_mode="identity"),
            _path_edges(4),
            4,
            time_step=0.0,
        )


def test_dispersion_granger_lmi() -> None:
    """Kronecker dispersion, Granger scores, and Lyapunov LMI smoke."""
    model = _tiny_model(koopman="graph")
    relation = graph_dispersion(model.koopman, _path_edges_v014_remaining(4), 4)
    assert relation.wavenumbers.shape == (4,)
    assert relation.growth_rates.shape == (4,)
    assert relation.branch_growth_rates.shape == (4, 4)
    assert relation.branch_frequencies.shape == (4, 4)
    latents = torch.randn(8, 3, 2)
    report = granger_latent_influence(latents)
    assert report.scores.shape == (3, 3)
    lmi = discrete_lyapunov_lmi(0.5 * torch.eye(3))
    assert lmi.lyapunov_matrix.shape == (3, 3)
