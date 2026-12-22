"""Coverage and error-path tests for :mod:`koopman_graph.losses`."""

from __future__ import annotations

import pytest
import torch

from koopman_graph.losses import PersistenceRegularizer


def test_persistence_regularizer_weight_and_empty_pairs() -> None:
    """Persistence regularizer rejects negative weights and empty diagrams."""
    with pytest.raises(ValueError, match="non-negative"):
        PersistenceRegularizer(weight=-1.0)
    loss = PersistenceRegularizer()(torch.zeros(1, 2))
    assert float(loss) == 0.0


def test_persistence_regularizer_pulls_merging_points_together() -> None:
    """On a line the clusters merge at the gaps, so the loss is half the extent."""
    points = torch.tensor([[0.0], [1.0], [3.0]], requires_grad=True)
    loss = PersistenceRegularizer(weight=2.0)(points)
    loss.backward()
    assert float(loss.detach()) == pytest.approx(3.0)
    assert torch.allclose(points.grad, torch.tensor([[-1.0], [0.0], [1.0]]))
