"""Fill in missing node features from graph neighbors."""

from __future__ import annotations

import torch
from torch import Tensor


def graph_diffuse_impute(
    x: Tensor,
    mask: Tensor,
    edge_index: Tensor,
    *,
    iterations: int = 8,
) -> Tensor:
    """Fill missing node features with averages over graph neighbors.

    A simple starting value for nodes that did not report. It has no error estimate. For
    one that also uses the dynamics, see
    :meth:`~koopman_graph.adaptation.KoopmanObserver.impute`. Observed rows are not
    changed, and values stored in unobserved rows are never read, so they may be
    ``NaN``.

    Parameters
    ----------
    x : Tensor
        Node features with shape ``(num_nodes, feature_dim)``.
    mask : Tensor
        ``True`` for observed nodes, shape ``(num_nodes,)``.
    edge_index : Tensor
        Edges with shape ``(2, E)``.
    iterations : int, optional
        Number of averaging sweeps. Values travel one hop per sweep. Default is ``8``.

    Returns
    -------
    Tensor
        Features with the shape of ``x``. Rows more than ``iterations`` hops from any
        observed node are zero.

    Raises
    ------
    ValueError
        If ``iterations`` is below 1.
    """
    if iterations < 1:
        msg = f"iterations must be positive, got {iterations}"
        raise ValueError(msg)
    observed = mask.to(device=x.device, dtype=torch.bool)
    if bool(observed.all()):
        return x.clone()
    num_nodes = x.size(0)
    src, dst = edge_index[0], edge_index[1]
    out = torch.where(observed.unsqueeze(1), x, torch.zeros_like(x))
    filled = observed.clone()
    for _ in range(iterations):
        # Average only over neighbors that already have a value.
        weight = filled.to(dtype=out.dtype)
        count = torch.zeros(num_nodes, dtype=out.dtype, device=out.device)
        count.index_add_(0, dst, weight[src])
        total = torch.zeros_like(out)
        total.index_add_(0, dst, out[src] * weight[src].unsqueeze(1))
        reached = count > 0
        average = total / count.clamp_min(1.0).unsqueeze(1)
        update = reached & ~observed
        out = torch.where(update.unsqueeze(1), average, out)
        filled = filled | reached
    return out
