"""Pairwise Granger influence scores for node latent time series.

A source node Granger-influences a target node when the source's past improves the
prediction of the target beyond what the target's own past already explains. Without
that condition, any source that merely echoes the target would score.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor

from koopman_graph import _linalg


@dataclass(frozen=True)
class CausalInfluenceReport:
    """Granger influence scores for every ordered pair of nodes.

    Attributes
    ----------
    scores : Tensor
        Shape ``(N, N)``. Entry ``(i, j)`` is the relative drop in residual mean squared
        error for node ``j`` when the past of node ``i`` is added to a model that
        already contains an intercept and the conditioning set. The diagonal is zero.
    """

    scores: Tensor


def granger_latent_influence(
    latents: Tensor,
    *,
    conditioning: Literal["target", "all"] = "target",
) -> CausalInfluenceReport:
    """Score how much each node's past helps to predict every other node.

    For each ordered pair the restricted model predicts the target's next
    latent from an intercept and the conditioning set, and the full model
    adds the source's current latent. The score is the relative reduction of
    in-sample residual mean squared error,
    ``(restricted - full) / restricted``, in ``[0, 1]``. With one lag and no
    true influence its expectation is about ``d / T``, not zero.

    Granger influence is predictive and non-interventional: a hidden common driver can
    produce a high score, and no do-operator is applied. To study what a real
    intervention would reveal, see
    :func:`~koopman_graph.analysis.recover_synthetic_interventional_edges`, which works
    on a system with known edges.

    Parameters
    ----------
    latents : Tensor
        Node latents over time with shape ``(T, N, d)`` and ``T >= 3``.
    conditioning : {"target", "all"}, optional
        ``"target"`` (default) conditions on the target's own past.
        ``"all"`` conditions on the past of every node except the source,
        which also removes influence that is relayed through a third node.

    Returns
    -------
    CausalInfluenceReport
        Pairwise scores. The diagonal is 0: a node has no incremental
        influence on itself once its own past is in the restricted model.

    Raises
    ------
    ValueError
        If the shape, length, or ``conditioning`` is invalid, or there are
        not more transitions than regressors in the full model (the residual
        would vanish for any data).
    """
    if latents.ndim != 3:
        raise ValueError(
            f"latents must have shape (T, N, d), got {tuple(latents.shape)}"
        )
    if conditioning not in ("target", "all"):
        msg = f"conditioning must be 'target' or 'all', got {conditioning!r}"
        raise ValueError(msg)
    time, num_nodes, dim = latents.shape
    if time < 3:
        raise ValueError("latents require T >= 3")
    conditioned_nodes = min(num_nodes, 2) if conditioning == "target" else num_nodes
    num_regressors = 1 + conditioned_nodes * dim
    if num_nodes > 1 and time - 1 <= num_regressors:
        msg = (
            f"granger_latent_influence needs more than {num_regressors} "
            f"transitions for conditioning={conditioning!r} with "
            f"N={num_nodes}, d={dim}; got {time - 1}"
        )
        raise ValueError(msg)
    past = latents[:-1]
    future = latents[1:]
    ones = torch.ones(time - 1, 1, dtype=latents.dtype, device=latents.device)
    scores = torch.zeros(num_nodes, num_nodes, dtype=latents.dtype)
    for target in range(num_nodes):
        response = future[:, target, :]
        for source in range(num_nodes):
            if source == target:
                continue
            context = (
                [target]
                if conditioning == "target"
                else [node for node in range(num_nodes) if node != source]
            )
            conditioning_past = past[:, context, :].reshape(time - 1, -1)
            restricted = torch.cat([ones, conditioning_past], dim=-1)
            full = torch.cat([restricted, past[:, source, :]], dim=-1)
            base = _residual_energy(restricted, response)
            gain = base - _residual_energy(full, response)
            floor = torch.finfo(latents.dtype).eps * response.square().sum()
            if bool(base > floor):
                scores[source, target] = gain / base
    return CausalInfluenceReport(scores=scores.clamp(min=0.0))


def _residual_energy(design: Tensor, response: Tensor) -> Tensor:
    """Least-squares residual sum of squares.

    Parameters
    ----------
    design : Tensor
        Regressors with shape ``(num_samples, num_regressors)``.
    response : Tensor
        Targets with shape ``(num_samples, d)``.

    Returns
    -------
    Tensor
        Scalar residual energy.
    """
    fitted = design @ _linalg.lstsq(design, response)
    return (response - fitted).square().sum()
