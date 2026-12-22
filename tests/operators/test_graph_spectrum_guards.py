"""Coverage and error-path tests for :mod:`koopman_graph.operators`."""

from __future__ import annotations

import pytest
import torch

from koopman_graph.operators import (
    GraphKoopmanOperator,
)


def test_graph_spectrum_certificate_and_distributed_inverse_guards() -> None:
    """Graph helpers validate time, assemble certificates, and reject tied inverse."""
    edge_index = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)
    with pytest.raises(ValueError, match="time_step must be positive"):
        GraphKoopmanOperator(2, sparsity="distributed").spectrum(
            edge_index, 2, time_step=0.0, num_modes=1
        )

    graph = GraphKoopmanOperator(2, init_mode="identity")
    certificate = graph.stability_certificate(edge_index, 2, kind="schur")
    assert torch.isfinite(certificate.bound)

    distributed = GraphKoopmanOperator(
        2,
        init_mode="identity",
        sparsity="distributed",
        orbit_partition=((0, 1),),
    )
    z = torch.zeros(2, 2)
    with pytest.raises(ValueError, match="requires a shared K_self"):
        distributed.inverse_advance(z, edge_index=edge_index)
    with pytest.raises(ValueError, match="sparsity='dense'"):
        GraphKoopmanOperator(2, sparsity="distributed").inverse_advance(
            z,
            edge_index=edge_index,
            inverse_matrix=torch.eye(4),
        )
