"""The interval type and helpers shared by the uncertainty methods."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache

import torch
from torch import Tensor
from torch_geometric.data import Data, HeteroData

from koopman_graph import _linalg
from koopman_graph.data.hetero_layout import (
    snapshot_num_nodes_dict,
    unstack_typed_features,
)

SnapshotLike = Data | HeteroData


@dataclass(frozen=True)
class PredictionInterval:
    """Forecast with a lower and an upper bound for each step.

    The fields are tuples of snapshots, one per forecast step. The snapshots are not
    copied, so clone them before changing them in place.

    Attributes
    ----------
    mean : tuple of Data or HeteroData
        Mean forecast, one snapshot per step.
    lower : tuple of Data or HeteroData
        Lower bounds, with the graph of ``mean``.
    upper : tuple of Data or HeteroData
        Upper bounds, with the graph of ``mean``.
    level : float
        Requested coverage, such as ``0.9`` for a 90 percent interval. What it covers,
        and under which assumptions, depends on the method.
    n_members : int
        Number of ensemble members or Monte Carlo samples behind the interval.
    """

    mean: tuple[SnapshotLike, ...]
    lower: tuple[SnapshotLike, ...]
    upper: tuple[SnapshotLike, ...]
    level: float
    n_members: int

    def __post_init__(self) -> None:
        """Convert the collection fields to tuples."""
        object.__setattr__(self, "mean", tuple(self.mean))
        object.__setattr__(self, "lower", tuple(self.lower))
        object.__setattr__(self, "upper", tuple(self.upper))


def quantile_levels(level: float) -> tuple[float, float]:
    """Convert a coverage level to lower and upper quantile probabilities.

    Parameters
    ----------
    level : float
        Coverage in ``(0, 1)``, for example ``0.9``.

    Returns
    -------
    tuple of float
        Lower and upper probabilities, ``0.05`` and ``0.95`` for a level of ``0.9``.

    Raises
    ------
    ValueError
        If ``level`` is not in ``(0, 1)``.
    """
    if not 0.0 < level < 1.0:
        msg = f"level must lie in (0, 1); got {level}"
        raise ValueError(msg)
    alpha = 1.0 - level
    lower_q = alpha / 2.0
    upper_q = 1.0 - lower_q
    return lower_q, upper_q


def _standard_t_cdf(value: Tensor, dof: Tensor) -> Tensor:
    """Evaluate the Student-t distribution function by numerical integration.

    With ``t = sqrt(ν) tan θ`` the density integral becomes
    ``∫ cos^{ν-1} θ dθ``, which is smooth on a finite interval.

    Parameters
    ----------
    value : Tensor
        Non-negative arguments.
    dof : Tensor
        Degrees of freedom, broadcastable to ``value``.

    Returns
    -------
    Tensor
        Probabilities in ``[0.5, 1)``.
    """
    angle = torch.atan(value / torch.sqrt(dof))
    integral = torch.zeros_like(angle)
    for node, weight in zip(*_legendre_rule(), strict=True):
        theta = 0.5 * angle * (node + 1.0)
        integral = integral + weight * torch.exp(
            (dof - 1.0) * torch.log(torch.cos(theta))
        )
    log_norm = (
        torch.lgamma(0.5 * (dof + 1.0))
        - torch.lgamma(0.5 * dof)
        - 0.5 * math.log(math.pi)
    )
    return 0.5 + torch.exp(log_norm) * 0.5 * angle * integral


@lru_cache(maxsize=1)
def _legendre_rule(order: int = 64) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Compute Gauss-Legendre nodes and weights.

    Parameters
    ----------
    order : int, optional
        Number of nodes. Default is ``64``.

    Returns
    -------
    tuple of tuple of float
        Nodes on ``[-1, 1]`` and their weights.
    """
    index = torch.arange(1, order, dtype=torch.float64)
    off = index / torch.sqrt(4.0 * index.square() - 1.0)
    jacobi = torch.diag(off, 1) + torch.diag(off, -1)
    nodes, vectors = _linalg.eigh(jacobi)
    weights = 2.0 * vectors[0].square()
    return tuple(nodes.tolist()), tuple(weights.tolist())


_T_TABLE_SIZE = 2049


@lru_cache(maxsize=32)
def _log_t_quantiles(probability: float) -> Tensor:
    """Tabulate log quantiles of the Student-t distribution over ``1 / ν``.

    Parameters
    ----------
    probability : float
        Probability in ``(0.5, 1)``.

    Returns
    -------
    Tensor
        Table in ``float64`` on a uniform grid of ``1 / ν`` in ``[0, 1]``. The first
        entry is the normal quantile.
    """
    normal = math.sqrt(2.0) * float(
        torch.erfinv(torch.tensor(2.0 * probability - 1.0, dtype=torch.float64))
    )
    grid = torch.linspace(0.0, 1.0, _T_TABLE_SIZE, dtype=torch.float64)
    dof = 1.0 / grid[1:]
    low = torch.full_like(dof, normal)
    # The Cauchy quantile (one degree of freedom) is the largest.
    high = torch.full_like(dof, math.tan(math.pi * (probability - 0.5)) + 1e-9)
    for _ in range(60):
        middle = 0.5 * (low + high)
        below = _standard_t_cdf(middle, dof) < probability
        low = torch.where(below, middle, low)
        high = torch.where(below, high, middle)
    head = torch.tensor([normal], dtype=torch.float64)
    return torch.log(torch.cat([head, 0.5 * (low + high)]))


def student_t_quantile(probability: float, dof: Tensor) -> Tensor:
    """Return an upper quantile of the Student-t distribution.

    Interpolates a cached table in ``1 / ν``; the relative error is below
    ``1e-5`` for probabilities up to 0.999.

    Parameters
    ----------
    probability : float
        Probability in ``(0.5, 1)``.
    dof : Tensor
        Degrees of freedom, at least one. Infinity gives the normal quantile.

    Returns
    -------
    Tensor
        Quantiles with the shape of ``dof`` in ``float64``, on CPU.

    Raises
    ------
    ValueError
        If ``probability`` or ``dof`` is out of range.
    """
    if not 0.5 < probability < 1.0:
        msg = f"probability must lie in (0.5, 1), got {probability}"
        raise ValueError(msg)
    degrees = dof.detach().cpu().to(dtype=torch.float64)
    if bool(torch.any(degrees < 1.0)):
        msg = "Student-t degrees of freedom must be at least 1"
        raise ValueError(msg)
    table = _log_t_quantiles(float(probability))
    position = (_T_TABLE_SIZE - 1) / degrees
    index = position.floor().clamp(max=_T_TABLE_SIZE - 2).to(dtype=torch.long)
    fraction = position - index
    return torch.exp(table[index] * (1.0 - fraction) + table[index + 1] * fraction)


def snapshot_with_features(template: Data, features: Tensor) -> Data:
    """Copy a snapshot's graph and give it new node features.

    Parameters
    ----------
    template : Data
        Snapshot that supplies the edges and edge weights.
    features : Tensor
        New node features with shape ``(N, F)``.

    Returns
    -------
    Data
        Snapshot with ``features`` and the graph of ``template``.
    """
    fields: dict[str, Tensor] = {
        "x": features,
        "edge_index": template.edge_index,
    }
    edge_weight = getattr(template, "edge_weight", None)
    if edge_weight is not None:
        fields["edge_weight"] = edge_weight
    return Data(**fields)


def hetero_snapshot_with_features(
    template: HeteroData,
    features: Tensor,
    node_type_names: Sequence[str],
) -> HeteroData:
    """Copy a heterogeneous snapshot and give it new node features.

    Parameters
    ----------
    template : HeteroData
        Snapshot that supplies node types and relations.
    features : Tensor
        New features with shape ``(Σ_τ N_τ, F)``, stacked in the order of
        ``node_type_names``.
    node_type_names : sequence of str
        Node types in stacking order.

    Returns
    -------
    HeteroData
        Copy of ``template`` with new ``x`` for each node type.

    Raises
    ------
    ValueError
        If the number of rows does not match the node counts of ``template``.
    """
    counts = snapshot_num_nodes_dict(template, node_type_names)
    unstacked = unstack_typed_features(features, node_type_names, counts)
    out = template.clone()
    for name, block in unstacked.items():
        out[name].x = block
    return out
