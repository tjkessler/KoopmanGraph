"""Coverage and error-path tests for :mod:`koopman_graph.interop`."""

from __future__ import annotations

import torch

from koopman_graph.interop.topologicx import incidence_tensors_from_arrays


def test_topologicx_bridge_from_arrays() -> None:
    """Matrices are named, and ``B2`` is left out when absent."""
    b1 = torch.eye(3)
    payload = incidence_tensors_from_arrays(b1, boundary_1_2=torch.ones(2, 1))
    assert payload["B1"].shape == (3, 3)
    assert "B2" in payload
    assert "B2" not in incidence_tensors_from_arrays(b1)
