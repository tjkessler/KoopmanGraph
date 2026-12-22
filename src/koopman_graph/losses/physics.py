"""Loss for a known differential equation."""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import Tensor, nn
from torch_geometric.data import Data


class PDEResidualLoss(nn.Module):
    """Mean squared residual of an equation on the predicted node features.

    You supply the function that computes the residual. It gets the decoded features and
    the snapshot with the graph, and returns zero for an exact solution.
    :mod:`koopman_graph.graph_utils` has graph Laplacians for discretizing the equation.
    """

    def forward(
        self,
        decoded: Tensor,
        snapshot: Data,
        *,
        pde_fn: Callable[[Tensor, Data], Tensor],
        mask: Tensor | None = None,
    ) -> Tensor:
        """Return the mean squared residual.

        Parameters
        ----------
        decoded : Tensor
            Decoded node features, usually ``(num_nodes, features)``.
        snapshot : Data
            Snapshot passed on to ``pde_fn``.
        pde_fn : callable
            Function ``pde_fn(decoded, snapshot) -> residual``.
        mask : Tensor or None, optional
            Observed nodes. Only they count. The first dimension of the residual must
            then be the nodes.

        Returns
        -------
        Tensor
            The loss.

        Raises
        ------
        TypeError
            If ``pde_fn`` does not return a tensor.
        ValueError
            If ``pde_fn`` returns an empty tensor, or if ``mask`` is given and the
            residual does not have one row per node.
        """
        residual = pde_fn(decoded, snapshot)
        if not isinstance(residual, Tensor):
            msg = "pde_fn must return a Tensor"
            raise TypeError(msg)
        if residual.numel() == 0:
            msg = "pde_fn must return a non-empty residual tensor"
            raise ValueError(msg)
        if mask is None:
            return residual.square().mean()
        if residual.ndim == 0 or residual.shape[0] != mask.numel():
            msg = (
                "masked PDE residual must have num_nodes as its first dimension, "
                f"got residual shape {tuple(residual.shape)} and "
                f"mask length {mask.numel()}"
            )
            raise ValueError(msg)
        selected = residual[mask.to(device=residual.device, dtype=torch.bool)]
        if selected.numel() == 0:
            return torch.zeros((), device=residual.device, dtype=residual.dtype)
        return selected.square().mean()
