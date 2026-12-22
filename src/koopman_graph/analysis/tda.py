"""Persistence of connected components in a point cloud (0-dimensional).

Connects points in order of increasing distance and records the distance at which
components merge. Useful to describe how node latents or spectra cluster.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class PersistenceDiagram:
    """Birth and death distances of connected components.

    Attributes
    ----------
    pairs : Tensor
        Shape ``(k, 2)`` with columns ``(birth, death)``, where ``k = n - 1`` for ``n``
        points. The last remaining component never dies and is not listed.
    betti_0 : int
        Number of components at distance 0, which is the number of points.
    """

    pairs: Tensor
    betti_0: int


def pairwise_distance_filtration(points: Tensor) -> Tensor:
    """Compute the distances between all pairs of points.

    Parameters
    ----------
    points : Tensor
        Points with shape ``(n, dim)``.

    Returns
    -------
    Tensor
        Distances with shape ``(n, n)``.

    Raises
    ------
    ValueError
        If ``points`` is not two-dimensional.
    """
    if points.ndim != 2:
        raise ValueError(f"points must have shape (n, dim), got {tuple(points.shape)}")
    return torch.cdist(points, points)


def _union_find_parent(parent: list[int], index: int) -> int:
    """Find the root of a node and shorten the path to it.

    Parameters
    ----------
    parent : list of int
        Parent of each node, changed in place.
    index : int
        Node to look up.

    Returns
    -------
    int
        Root of ``index``.
    """
    while parent[index] != index:
        parent[index] = parent[parent[index]]
        index = parent[index]
    return index


def persistence_diagram_0d(points: Tensor) -> PersistenceDiagram:
    """Record the distances at which connected components of a point cloud merge.

    Parameters
    ----------
    points : Tensor
        Point cloud ``(n, dim)``.

    Returns
    -------
    PersistenceDiagram
        One pair per merge, ordered by distance. Every birth is 0. If ``points``
        requires gradients, the deaths do too.

    Raises
    ------
    ValueError
        If ``points`` is not two-dimensional.
    """
    distances = pairwise_distance_filtration(points)
    num_points = int(points.shape[0])
    parent = list(range(num_points))
    merges: list[int] = []
    triu = torch.triu_indices(num_points, num_points, offset=1)
    candidates = distances[triu[0], triu[1]]
    order = candidates.argsort()
    for loc in order.tolist():
        i = int(triu[0, loc])
        j = int(triu[1, loc])
        pi, pj = _union_find_parent(parent, i), _union_find_parent(parent, j)
        if pi == pj:
            continue
        parent[pi] = pj
        merges.append(loc)
        if len(merges) == num_points - 1:
            break
    deaths = candidates[merges]
    pairs = torch.stack([torch.zeros_like(deaths), deaths], dim=1)
    return PersistenceDiagram(pairs=pairs, betti_0=num_points)


def betti_curve(diagram: PersistenceDiagram, thresholds: Tensor) -> Tensor:
    """Count the connected components at each distance threshold.

    Parameters
    ----------
    diagram : PersistenceDiagram
        Diagram from :func:`persistence_diagram_0d`.
    thresholds : Tensor
        One-dimensional tensor of distances.

    Returns
    -------
    Tensor
        Number of components at each threshold, with the shape of ``thresholds``.
    """
    if diagram.pairs.numel() == 0:
        return torch.full_like(thresholds, float(diagram.betti_0))
    deaths = diagram.pairs[:, 1]
    alive = (deaths.unsqueeze(0) > thresholds.unsqueeze(1)).sum(dim=1)
    return alive.to(dtype=thresholds.dtype) + 1.0
