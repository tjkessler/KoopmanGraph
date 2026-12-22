"""Prediction errors: mean over observed nodes, and maximum over nodes."""

from __future__ import annotations

import torch
from torch import Tensor, nn


def masked_mse_loss(
    prediction: Tensor,
    target: Tensor,
    mask: Tensor,
) -> Tensor:
    """Return the mean squared error over the nodes marked in a mask.

    For the set ``O`` of marked nodes this is::

        sum_{n in O, f} (pred_{n,f} - target_{n,f})^2 / (|O| * feature_dim)

    Unmarked nodes affect neither the sum nor the number of entries. For sequences with
    missing nodes or readings, use the mask from
    :meth:`~koopman_graph.data.GraphSnapshotSequence.loss_mask_at`.

    Parameters
    ----------
    prediction : Tensor
        Predicted node features with shape ``(num_nodes, feature_dim)``.
    target : Tensor
        Observed node features with the same shape.
    mask : Tensor
        Boolean mask with shape ``(num_nodes,)``. ``True`` marks nodes that count.

    Returns
    -------
    Tensor
        The error. Zero if no node is observed.
    """
    node_mask = mask.to(device=prediction.device, dtype=prediction.dtype)
    expanded = node_mask.unsqueeze(-1)
    diff_sq = (prediction - target) ** 2
    denom = expanded.sum() * prediction.shape[-1]
    if denom <= 0:
        return torch.zeros((), device=prediction.device, dtype=prediction.dtype)
    return (diff_sq * expanded).sum() / denom


class WorstCaseReconstructionLoss(nn.Module):
    """Largest mean squared error of any node.

    The mean loss can hide a few nodes with large errors. Added with a small weight,
    this term makes training work on them.

    It controls the error on the training data, not on new data. Judge generalization on
    held-out data.
    """

    def forward(
        self,
        prediction: Tensor,
        target: Tensor,
        mask: Tensor | None = None,
    ) -> Tensor:
        """Return the largest error over the nodes.

        Parameters
        ----------
        prediction : Tensor
            Predicted node features with shape ``(num_nodes, feature_dim)``.
        target : Tensor
            Observed node features with the same shape.
        mask : Tensor or None, optional
            Observed nodes, with shape ``(num_nodes,)``. Only they count.

        Returns
        -------
        Tensor
            Largest mean squared error of a node. Zero if ``mask`` marks no node.

        Raises
        ------
        ValueError
            If ``mask`` has the wrong length.
        """
        node_mse = (prediction - target).square().mean(dim=-1)
        if mask is None:
            return node_mse.max()
        node_mask = mask.to(device=prediction.device, dtype=torch.bool)
        if node_mask.numel() != node_mse.numel():
            msg = (
                "mask length must match num_nodes, "
                f"got mask length {node_mask.numel()} and "
                f"num_nodes {node_mse.numel()}"
            )
            raise ValueError(msg)
        if not bool(node_mask.any()):
            return torch.zeros((), device=prediction.device, dtype=prediction.dtype)
        return node_mse[node_mask].max()
