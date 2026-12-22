"""Least-squares fit of a graph Koopman operator.

One step of a graph operator is linear in its matrices. With filter degree ``P`` and
``adjacency="symmetric"`` or ``"random_walk"``,

.. math::

    Z_{t+1} \\approx Z_t K_{self}^\\top + \\sum_{k=1}^{P} \\hat A^k Z_t K_k^\\top ,

and ``"dual_random_walk"`` adds filters along reversed edges. Every node at every time
is one sample for the same ``d × (P + 1) d`` unknowns, so there are ``N (T - 1)``
samples and the number of unknowns does not grow with ``N``. A few snapshots are
therefore enough, the result applies to other graphs, and trajectories on different
graphs can be fitted together.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial

import torch
from torch import Tensor

from koopman_graph import _linalg
from koopman_graph.data import GraphSnapshotSequence
from koopman_graph.graph_utils.topology import (
    graph_laplacian_matvec,
    random_walk_normalized_adjacency_matvec,
    symmetric_normalized_adjacency_matvec,
)
from koopman_graph.identification.report import (
    IdentificationReport,
    MetricBlock,
    StabilityBlock,
)
from koopman_graph.operators.graph import GraphKoopmanOperator
from koopman_graph.operators.hodge import HodgeKoopmanOperator

__all__ = [
    "GraphRegression",
    "build_graph_identification_report",
    "graph_regression",
    "identify_graph_operator",
    "require_identifiable_graph_operator",
]


@dataclass(frozen=True)
class GraphRegression:
    """Least-squares problem of one trajectory.

    Attributes
    ----------
    design : Tensor
        Regressors with shape ``(M, q d)`` for ``q`` operator matrices.
    target : Tensor
        Next latent states with shape ``(M, d)``.
    """

    design: Tensor
    target: Tensor


def require_identifiable_graph_operator(koopman: object) -> GraphKoopmanOperator:
    """Check that a graph operator can be fitted by least squares.

    Parameters
    ----------
    koopman : object
        Candidate operator.

    Returns
    -------
    GraphKoopmanOperator
        The same object.

    Raises
    ------
    ValueError
        If the operator is not a dense graph operator without control inputs, or uses
        orbit ties, isotypic symmetry, or ``filter_degree=0``.
    """
    problem = None
    if not isinstance(koopman, GraphKoopmanOperator) or isinstance(
        koopman, HodgeKoopmanOperator
    ):
        problem = f"got {type(koopman).__name__}"
    elif koopman.parameterization != "dense":
        problem = f"got parameterization={koopman.parameterization!r}"
    elif koopman.control_dim != 0:
        problem = f"got control_dim={koopman.control_dim}"
    elif koopman.uses_orbit_selves or koopman.auto_orbits or koopman.isotypic_symmetry:
        problem = "got orbit or isotypic ties"
    elif koopman.filter_degree < 1:
        problem = "got filter_degree=0; use koopman='pernode'"
    if problem is not None:
        msg = (
            "closed-form graph identification needs a dense, uncontrolled "
            f"GraphKoopmanOperator without orbit ties, {problem}"
        )
        raise ValueError(msg)
    assert isinstance(koopman, GraphKoopmanOperator)
    return koopman


def _filters(
    koopman: GraphKoopmanOperator,
    edge_index: Tensor,
    edge_weight: Tensor | None,
    num_nodes: int,
) -> list[Callable[[Tensor], Tensor]]:
    """Return the graph filters of an operator, along edges first.

    Parameters
    ----------
    koopman : GraphKoopmanOperator
        Operator that sets the adjacency normalization.
    edge_index : Tensor
        Edges with shape ``(2, E)``.
    edge_weight : Tensor or None
        Edge weights with shape ``(E,)``.
    num_nodes : int
        Number of nodes.

    Returns
    -------
    list of callable
        Maps from ``(N, C)`` values to filtered values.
    """
    if koopman.adjacency in ("symmetric", "laplacian"):
        return [
            partial(
                symmetric_normalized_adjacency_matvec
                if koopman.adjacency == "symmetric"
                else graph_laplacian_matvec,
                edge_index,
                edge_weight=edge_weight,
                num_nodes=num_nodes,
            )
        ]
    directions = ["forward"]
    if koopman.adjacency == "dual_random_walk":
        directions.append("backward")
    return [
        partial(
            random_walk_normalized_adjacency_matvec,
            edge_index,
            edge_weight=edge_weight,
            num_nodes=num_nodes,
            direction=direction,
        )
        for direction in directions
    ]


def _regressors(
    koopman: GraphKoopmanOperator,
    latents: Tensor,
    edge_index: Tensor,
    edge_weight: Tensor | None,
) -> Tensor:
    """Stack the latent states and their filtered versions.

    Parameters
    ----------
    koopman : GraphKoopmanOperator
        Operator that sets the filters and their degree.
    latents : Tensor
        Latent states with shape ``(K, N, d)`` on one graph.
    edge_index : Tensor
        Edges with shape ``(2, E)``.
    edge_weight : Tensor or None
        Edge weights with shape ``(E,)``.

    Returns
    -------
    Tensor
        Regressors with shape ``(K, N, q d)``.
    """
    copies, num_nodes, width = latents.shape
    # Treat time as extra channels, so one filter call covers all snapshots.
    flat = latents.transpose(0, 1).reshape(num_nodes, copies * width)
    powers = []
    for apply_filter in _filters(koopman, edge_index, edge_weight, num_nodes):
        hops, current = [], flat
        for _ in range(koopman.filter_degree):
            current = apply_filter(current)
            hops.append(current)
        powers.append(hops)
    # Order of the matrices: self, first hop of each direction, then higher hops.
    ordered = [flat, *(hops[0] for hops in powers if hops)]
    for hops in powers:
        ordered.extend(hops[1:])
    return torch.cat(
        [term.reshape(num_nodes, copies, width).transpose(0, 1) for term in ordered],
        dim=-1,
    )


def graph_regression(
    koopman: GraphKoopmanOperator,
    latents: Tensor,
    sequence: GraphSnapshotSequence,
    *,
    valid: Tensor | None = None,
) -> GraphRegression:
    """Build the least-squares problem for one encoded trajectory.

    Each step uses the graph of its target snapshot, as training and forecasting do.
    Nodes that are masked at either end of a step are left out.

    Parameters
    ----------
    koopman : GraphKoopmanOperator
        Operator whose matrices are to be fitted.
    latents : Tensor
        Encoded trajectory with shape ``(T, N, d)``.
    sequence : GraphSnapshotSequence
        Snapshots that supply graphs and masks.
    valid : Tensor or None, optional
        Boolean mask with shape ``(T, N)`` of usable latent states, combined with the
        masks of the sequence. Use it with delay embeddings to leave out rows that
        contain a masked delay.

    Returns
    -------
    GraphRegression
        Regressors and targets.
    """
    if sequence.is_dynamic_topology:
        blocks = [
            _regressors(
                koopman,
                latents[step : step + 1],
                sequence[step + 1].edge_index,
                getattr(sequence[step + 1], "edge_weight", None),
            )
            for step in range(latents.shape[0] - 1)
        ]
        design = torch.cat(blocks)
    else:
        design = _regressors(
            koopman, latents[:-1], sequence.edge_index, sequence.edge_weight
        )
    target = latents[1:]
    if sequence.has_presence_masks or sequence.has_observation_masks:
        keep = torch.stack(
            [sequence.pair_loss_mask(step).bool() for step in range(target.shape[0])]
        )
        if valid is not None:
            keep = keep & valid[:-1] & valid[1:]
        return GraphRegression(design=design[keep], target=target[keep])
    if valid is not None:
        keep = valid[:-1] & valid[1:]
        return GraphRegression(design=design[keep], target=target[keep])
    return GraphRegression(design=design.flatten(0, 1), target=target.flatten(0, 1))


def identify_graph_operator(
    regressions: Sequence[GraphRegression], *, ridge: float = 1e-4
) -> list[Tensor]:
    """Fit the matrices of a graph operator to one or more trajectories.

    Parameters
    ----------
    regressions : sequence of GraphRegression
        Problems from :func:`~koopman_graph.identification.graph_regression`, one per
        trajectory. The trajectories may have different graphs.
    ridge : float, optional
        Ridge weight, applied after every regressor is scaled to unit mean square, so it
        does not depend on units or on the number of samples. Default is ``1e-4``.

    Returns
    -------
    list of Tensor
        Matrices with shape ``(d, d)``: the self matrix first, then the neighbor
        matrices in the order of the operator.

    Raises
    ------
    ValueError
        If there are no samples, or ``ridge`` is negative or not finite.
    """
    if not math.isfinite(ridge) or ridge < 0:
        msg = f"ridge must be finite and non-negative, got {ridge!r}"
        raise ValueError(msg)
    like = regressions[0].design
    design = torch.cat([block.design for block in regressions])
    target = torch.cat([block.target for block in regressions])
    design = _linalg.on_solver_device(design).double()
    target = _linalg.on_solver_device(target).double()
    if design.shape[0] == 0:
        msg = "graph identification requires at least one latent pair"
        raise ValueError(msg)
    unknowns, width = design.shape[1], target.shape[1]
    scale = design.square().mean(dim=0).sqrt()
    scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    design = design / scale
    strength = math.sqrt(ridge * design.shape[0])
    identity = torch.eye(unknowns, dtype=design.dtype, device=design.device)
    # Solving the augmented system by QR avoids squaring the condition number.
    augmented = torch.cat([design, strength * identity])
    padded = torch.cat([target, target.new_zeros(unknowns, width)])
    solution = (torch.linalg.lstsq(augmented, padded).solution / scale[:, None]).T
    return [
        solution[:, start : start + width].to(like)
        for start in range(0, unknowns, width)
    ]


def build_graph_identification_report(
    koopman: GraphKoopmanOperator,
    trajectories: Sequence[tuple[Tensor, GraphSnapshotSequence]],
    *,
    rollout_horizon: int,
) -> IdentificationReport:
    """Measure the errors of a fitted graph operator on latent trajectories.

    Parameters
    ----------
    koopman : GraphKoopmanOperator
        Fitted operator.
    trajectories : sequence of tuple
        Encoded trajectories with shape ``(T, N, d)`` and their snapshots.
    rollout_horizon : int
        Number of steps forecast from the first snapshot.

    Returns
    -------
    IdentificationReport
        One-step and rollout errors in latent space, and the largest spectral radius
        over the graphs. The radius is ``None`` when every sequence has a changing
        graph. The errors are in-sample when the trajectories were used for fitting.
    """
    one_step, rollout, radii = [], [], []
    for latents, sequence in trajectories:
        regression = graph_regression(koopman, latents, sequence)
        stacked = torch.cat(
            [koopman.K_self, *(factor.K for factor in koopman._coupling_factors())],
            dim=1,
        )
        residual = regression.design @ stacked.T - regression.target
        one_step.append(residual.square().flatten())
        state = latents[0]
        for step in range(1, min(rollout_horizon, latents.shape[0] - 1) + 1):
            graph = sequence[step]
            state = koopman(
                state, graph.edge_index, getattr(graph, "edge_weight", None)
            )
            error = (state - latents[step]).square()
            if sequence.has_presence_masks or sequence.has_observation_masks:
                error = error[sequence.loss_mask_at(0) & sequence.loss_mask_at(step)]
            rollout.append(error.flatten())
        if not sequence.is_dynamic_topology:
            spectrum = koopman.spectrum(
                sequence.edge_index,
                sequence.num_nodes,
                edge_weight=sequence.edge_weight,
            )
            radii.append(float(spectrum.magnitudes.max()))
    return IdentificationReport(
        one_step=_mean_square(one_step),
        rollout=_mean_square(rollout),
        stability=StabilityBlock(spectral_radius=max(radii) if radii else None),
    )


def _mean_square(parts: Sequence[Tensor]) -> MetricBlock:
    """Average squared errors over several tensors.

    Parameters
    ----------
    parts : sequence of Tensor
        One-dimensional tensors of squared errors.

    Returns
    -------
    MetricBlock
        Mean and number of values, empty without values.
    """
    if not parts:
        return MetricBlock()
    values = torch.cat(list(parts))
    if values.numel() == 0:
        return MetricBlock()
    return MetricBlock(mse=float(values.mean()), n_samples=int(values.numel()))
