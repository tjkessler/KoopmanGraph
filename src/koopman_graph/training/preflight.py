"""Warnings about unsuitable training data, given at the start of ``fit``."""

from __future__ import annotations

import warnings
from collections.abc import Sequence

import torch

from koopman_graph.data import GraphSnapshotSequence, SnapshotSequence
from koopman_graph.operators.stable import is_undirected_topology

__all__ = [
    "AsymmetricTopologyWarning",
    "FeatureScaleWarning",
    "warn_about_feature_scale",
    "warn_about_learned_edges",
    "warn_about_one_way_edges",
]

_MIN_STD, _MAX_STD, _MAX_ABS_MEAN = 0.05, 20.0, 20.0


class AsymmetricTopologyWarning(UserWarning):
    """An operator for undirected graphs was given one-way edges.

    ``adjacency="symmetric"`` assumes an undirected graph. With one-way edges, the
    bounds on its eigenvalues do not hold, and neither does the stability bound of
    ``"stable"``. Make the graph undirected, or use ``"dual_random_walk"``.
    """


class FeatureScaleWarning(UserWarning):
    """A feature is far from zero mean and unit variance.

    The loss is in feature units and the learning rate is not, so badly scaled features
    train slowly or not at all. Scale them with
    :class:`~koopman_graph.data.StandardScaler`.
    """


def warn_about_one_way_edges(
    koopman: object, sequences: Sequence[SnapshotSequence], *, stacklevel: int = 3
) -> None:
    """Warn if an operator for undirected graphs gets one-way edges.

    Parameters
    ----------
    koopman : object
        Operator of the model.
    sequences : sequence of SnapshotSequence
        Training trajectories. The first snapshot of each is checked.
    stacklevel : int, optional
        Stack level for the warning. Default is ``3``.
    """
    if getattr(koopman, "adjacency", None) != "symmetric":
        return
    for sequence in sequences:
        if not isinstance(sequence, GraphSnapshotSequence):
            continue
        snapshot = sequence[0]
        if is_undirected_topology(
            snapshot.edge_index,
            sequence.num_nodes,
            getattr(snapshot, "edge_weight", None),
        ):
            continue
        warnings.warn(
            "adjacency='symmetric' expects an undirected graph, but edge_index "
            "has one-way or unequally weighted edges. Use "
            "torch_geometric.utils.to_undirected, or "
            "koopman_adjacency='dual_random_walk' for directed coupling. "
            "('random_walk' alone sends information from an edge's target to its "
            "source.)",
            AsymmetricTopologyWarning,
            stacklevel=stacklevel,
        )
        return


def warn_about_learned_edges(model: object, *, stacklevel: int = 3) -> None:
    """Warn if an operator for undirected graphs gets edges that the model learns.

    Learned edge weights differ between the two directions of an edge.

    Parameters
    ----------
    model : object
        Model with ``koopman``, ``adaptive_topology``, and ``predicted_topology``.
    stacklevel : int, optional
        Stack level for the warning. Default is ``3``.
    """
    dynamics = getattr(model, "graph_dynamics", None)
    learns = getattr(model, "adaptive_topology", None) is not None or bool(
        getattr(dynamics, "recursive_training", False)
    )
    koopman = getattr(model, "koopman", None)
    if learns and getattr(koopman, "adjacency", None) == "symmetric":
        warnings.warn(
            "Learned edge weights are one-way, and adjacency='symmetric' expects an "
            "undirected graph: the operator can become unbounded. Use "
            "koopman_adjacency='random_walk'.",
            AsymmetricTopologyWarning,
            stacklevel=stacklevel,
        )


def warn_about_feature_scale(
    sequences: Sequence[SnapshotSequence], *, stacklevel: int = 3
) -> None:
    """Warn if a feature is badly scaled.

    This is so if its standard deviation is below 0.05 or above 20, or if its mean is
    above 20 in magnitude. Features that never change are not checked.

    Parameters
    ----------
    sequences : sequence of SnapshotSequence
        Training trajectories. Heterogeneous sequences and sequences with masks are not
        checked.
    stacklevel : int, optional
        Stack level for the warning. Default is ``3``.
    """
    blocks = [
        torch.stack([sequence[t].x for t in range(sequence.num_timesteps)])
        for sequence in sequences
        if isinstance(sequence, GraphSnapshotSequence)
        and not sequence.has_observation_masks
        and not sequence.has_presence_masks
    ]
    if not blocks:
        return
    values = torch.cat([block.reshape(-1, block.shape[-1]) for block in blocks])
    std, mean = values.std(dim=0, unbiased=False), values.mean(dim=0)
    varies = std > 0
    bad = varies & ((std < _MIN_STD) | (std > _MAX_STD) | (mean.abs() > _MAX_ABS_MEAN))
    if not bool(bad.any()):
        return
    channel = int(torch.nonzero(bad)[0])
    warnings.warn(
        f"Feature channel {channel} has mean {float(mean[channel]):.3g} and standard "
        f"deviation {float(std[channel]):.3g}. Standardize features with statistics "
        "from the training split before fitting (see "
        "koopman_graph.data.StandardScaler), and invert the scaling on forecasts.",
        FeatureScaleWarning,
        stacklevel=stacklevel,
    )
