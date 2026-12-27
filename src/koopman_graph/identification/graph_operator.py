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
from dataclasses import dataclass, replace
from functools import partial
from typing import Any

import torch
from torch import Tensor
from torch_geometric.data import Data

from koopman_graph import _linalg
from koopman_graph.data import GraphSnapshotSequence
from koopman_graph.graph_utils.topology import (
    graph_laplacian_matvec,
    random_walk_normalized_adjacency_edge_weights,
    random_walk_normalized_adjacency_matvec,
    symmetric_normalized_adjacency_edge_weights,
    symmetric_normalized_adjacency_matvec,
)
from koopman_graph.identification.report import (
    IdentificationReport,
    MetricBlock,
    StabilityBlock,
)
from koopman_graph.operators._kinds import graph_changes
from koopman_graph.operators.graph import GraphKoopmanOperator
from koopman_graph.operators.hodge import HodgeKoopmanOperator

__all__ = [
    "GraphRegression",
    "build_graph_identification_report",
    "graph_regression",
    "identify_graph_operator",
    "require_identifiable_graph_operator",
]


# With fewer exact rows than this many times the unknowns, all rows count alike.
_MIN_EXACT_ROWS_PER_UNKNOWN = 3
# A regressor that varies less than this, relative to its mean, is constant.
_CONSTANT = 1e-12
# Squared residuals below this share of the variance of a target are rounding.
_ROUNDING = 1e-24


@dataclass(frozen=True)
class GraphRegression:
    """Least-squares problem of one trajectory.

    Attributes
    ----------
    design : Tensor
        Regressors with shape ``(M, q d)`` for ``q`` operator matrices. With control
        inputs, one more column per input.
    target : Tensor
        Next latent states with shape ``(M, d)``.
    rows : Tensor or None
        Step and node of each row, with shape ``(M, 2)``. Step ``t`` leads from snapshot
        ``t`` to ``t + 1`` of the trajectory. ``None`` if unknown.
    bridged : Tensor or None
        Which rows contain a neighbor that was not measured, so that its value is a
        guess, with shape ``(M,)``. ``None`` if there are none.
    instruments : Tensor or None
        Regressors and inputs of earlier steps, with one row per row of ``design``.
        Their noise is independent of that in ``design`` and ``target``. ``None`` if
        not requested.
    """

    design: Tensor
    target: Tensor
    rows: Tensor | None = None
    bridged: Tensor | None = None
    instruments: Tensor | None = None

    def take(self, rows: Tensor) -> GraphRegression:
        """Keep some of the rows.

        Parameters
        ----------
        rows : Tensor
            Boolean mask with shape ``(M,)``.

        Returns
        -------
        GraphRegression
            The problem of these rows.
        """
        kept = {
            name: None if value is None else value[rows]
            for name, value in vars(self).items()
        }
        return GraphRegression(**kept)

    def movement(self) -> Tensor:
        """Return the regressors without the mean of each node over time.

        Nodes can sit at very different levels and still move by the same small amount.
        What the fit learns from is the movement.

        Returns
        -------
        Tensor
            Deviations with the shape of :attr:`design`.
        """
        if self.rows is None:
            return self.design - self.design.mean(dim=0)
        node = self.rows[:, 1].to(self.design.device)
        count = int(node.max()) + 1 if len(node) else 0
        rows = self.design.new_zeros(count).index_add_(
            0, node, self.design.new_ones(len(node))
        )
        rows = rows.clamp_min(1.0)[:, None]
        total = self.design.new_zeros(count, self.design.shape[1])
        mean = total.index_add_(0, node, self.design) / rows
        return self.design - mean[node]


def typical_size(squares: Tensor, movement: Tensor, center: Tensor) -> Tensor:
    """Return how much each regressor typically varies.

    That is its movement over time within a node. Regressors that never move, such as
    known constants of the nodes, are measured by their variation between nodes.

    Parameters
    ----------
    squares : Tensor
        Variance of each regressor over all rows.
    movement : Tensor
        Mean squared deviation from the mean over time of the same node.
    center : Tensor
        Mean of each regressor.

    Returns
    -------
    Tensor
        Root mean squares, ``0`` for a regressor that is the same everywhere.
    """
    spread, moved = squares.clamp_min(0.0).sqrt(), movement.clamp_min(0.0).sqrt()
    rounding = _CONSTANT * (center.abs() + spread)
    moved = torch.where(moved > rounding, moved, spread)
    return torch.where(spread > _CONSTANT * center.abs(), moved, 0.0)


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


def _filters_by_kind(
    koopman: GraphKoopmanOperator,
    edge_index: Tensor,
    edge_weight: Tensor | None,
    num_nodes: int,
    groups: Sequence[Tensor],
) -> list[Callable[[Tensor], Tensor]]:
    """Return the graph filters of each kind of edge.

    Weights are normalized with the degrees over all edges. The filters of all kinds
    then add up to that of a model without kinds, which is a special case.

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
    groups : sequence of Tensor
        Boolean masks of the edges of each kind.

    Returns
    -------
    list of callable
        For each kind the filters in the order of :func:`_filters`.
    """
    if koopman.adjacency == "laplacian":
        return [
            partial(
                graph_laplacian_matvec,
                edge_index[:, mask],
                edge_weight=None if edge_weight is None else edge_weight[mask],
                num_nodes=num_nodes,
            )
            for mask in groups
        ]
    options = {"num_nodes": num_nodes, "edge_weight": edge_weight}
    options |= {"dtype": torch.float64, "device": edge_index.device}
    reader, read = edge_index
    if koopman.adjacency == "symmetric":
        weights = symmetric_normalized_adjacency_edge_weights(edge_index, **options)
        directions = [(reader, read, weights)]
    else:
        weights = random_walk_normalized_adjacency_edge_weights(
            edge_index, direction="forward", **options
        )
        directions = [(reader, read, weights)]
        if koopman.adjacency == "dual_random_walk":
            weights = random_walk_normalized_adjacency_edge_weights(
                edge_index, direction="backward", **options
            )
            directions.append((read, reader, weights))
    return [
        partial(_collect, to[mask], source[mask], value[mask])
        for mask in groups
        for to, source, value in directions
    ]


def _collect(to: Tensor, source: Tensor, weight: Tensor, values: Tensor) -> Tensor:
    """Sum weighted values along edges.

    Parameters
    ----------
    to, source : Tensor
        Node that reads and node that is read, for every edge.
    weight : Tensor
        Weight of every edge.
    values : Tensor
        Values with shape ``(N, C)``.

    Returns
    -------
    Tensor
        Sums with the shape of ``values``.
    """
    terms = values[source] * weight.to(values)[:, None]
    return torch.zeros_like(values).index_add(0, to, terms)


def _regressors(
    koopman: GraphKoopmanOperator,
    latents: Tensor,
    edge_index: Tensor,
    edge_weight: Tensor | None,
    *,
    groups: Sequence[Tensor] | None = None,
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
    groups : sequence of Tensor or None, optional
        Boolean masks of the edges of each kind. Every kind gets filters of its own.
        By default all edges are alike.

    Returns
    -------
    Tensor
        Regressors with shape ``(K, N, q d)``.
    """
    copies, num_nodes, width = latents.shape
    # Treat time as extra channels, so one filter call covers all snapshots.
    flat = latents.transpose(0, 1).reshape(num_nodes, copies * width)
    if groups is None:
        filters = _filters(koopman, edge_index, edge_weight, num_nodes)
    else:
        filters = _filters_by_kind(koopman, edge_index, edge_weight, num_nodes, groups)
    powers = []
    for apply_filter in filters:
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


def _tells_edges_apart(koopman: Any) -> bool:
    """Return whether an operator has matrices for each kind of edge.

    Parameters
    ----------
    koopman : object
        Operator.

    Returns
    -------
    bool
        ``True`` with edge kinds.
    """
    return getattr(koopman, "edge_kinds", None) is not None


def _edge_groups(koopman: Any, graph: Data) -> list[Tensor] | None:
    """Return the edges of each kind if the operator distinguishes kinds.

    Parameters
    ----------
    koopman : object
        Operator.
    graph : Data
        Graph.

    Returns
    -------
    list of Tensor or None
        Boolean masks, ``None`` if all edges are alike.
    """
    find = getattr(koopman, "edge_groups", None)
    return None if find is None else find(graph)


def graph_regression(
    koopman: GraphKoopmanOperator,
    latents: Tensor,
    sequence: GraphSnapshotSequence,
    *,
    valid: Tensor | None = None,
    bridged: Tensor | None = None,
    unknown: Tensor | None = None,
    inputs: bool = False,
    instrument_lags: Sequence[int] = (),
) -> GraphRegression:
    """Build the least-squares problem for one encoded trajectory.

    Each step uses the graph of its target snapshot, as training and forecasting do.
    Nodes that are masked at either end of a step are left out. Their values still enter
    the sums of their neighbors, so fill them with a good guess and mark it with
    ``bridged``.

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
    bridged : Tensor or None, optional
        Boolean mask with shape ``(T, N)`` of latent states that are guesses. Rows that
        use one through a neighbor are marked in the result, and
        :func:`~koopman_graph.identification.identify_graph_operator` trusts them less.
    unknown : Tensor or None, optional
        Boolean mask with shape ``(T, N)`` of latent states without even a guess. Rows
        that use one through a neighbor are left out.
    inputs : bool, optional
        Whether to add the control inputs of the sequence as regressors. Default is
        ``False``.
    instrument_lags : sequence of int, optional
        Numbers of steps by which to look back for instruments. Rows without a measured
        state so far back are left out, and so are those that use a guess. Default is
        none.

    Returns
    -------
    GraphRegression
        Regressors and targets.

    Raises
    ------
    ValueError
        If ``inputs`` is ``True`` and the sequence has no control inputs.
    """
    if graph_changes(sequence, edge_kinds=_tells_edges_apart(koopman)):
        blocks = [
            _regressors(
                koopman,
                latents[step : step + 1],
                sequence[step + 1].edge_index,
                getattr(sequence[step + 1], "edge_weight", None),
                groups=_edge_groups(koopman, sequence[step + 1]),
            )
            for step in range(latents.shape[0] - 1)
        ]
        design = torch.cat(blocks)
    else:
        design = _regressors(
            koopman,
            latents[:-1],
            sequence.edge_index,
            sequence.edge_weight,
            groups=_edge_groups(koopman, sequence[0]),
        )
    target = latents[1:]
    steps, num_nodes = target.shape[:2]
    states = design
    if inputs:
        controls = sequence.control_inputs
        if controls is None:
            msg = "inputs=True needs a sequence with control_inputs"
            raise ValueError(msg)
        controls = controls[:steps].to(design)
        if controls.ndim == 2:
            controls = controls[:, None].expand(-1, num_nodes, -1)
        design = torch.cat([design, controls], dim=-1)
    keep = torch.ones(steps, num_nodes, dtype=torch.bool, device=target.device)
    if sequence.has_presence_masks or sequence.has_observation_masks:
        keep = torch.stack(
            [sequence.pair_loss_mask(step).bool() for step in range(steps)]
        ).to(target.device)
    if valid is not None:
        keep = keep & valid[:-1] & valid[1:]
    if unknown is not None and bool(unknown.any()):
        keep = keep & ~_sees_marked_node(koopman, sequence, unknown[:-1])
    guessed = None
    if bridged is not None and bool(bridged.any()):
        guessed = _sees_marked_node(koopman, sequence, bridged[:-1])
    instruments = None
    if instrument_lags:
        # A guess is made from the readings around it, whose noise it would bring back.
        measured = torch.ones_like(keep) if valid is None else valid[:-1].clone()
        for marked in (guessed, None if bridged is None else bridged[:-1]):
            if marked is not None:
                measured &= ~marked
        keep = keep & measured
        earlier = []
        for lag in instrument_lags:
            before = torch.zeros_like(states)
            before[lag:] = states[: max(steps - lag, 0)]
            earlier.append(before)
            known = torch.zeros_like(keep)
            known[lag:] = measured[: max(steps - lag, 0)]
            keep = keep & known
        if inputs:
            # Earlier inputs moved the present state and are known exactly.
            for lag in instrument_lags:
                before = torch.zeros_like(controls)
                before[lag:] = controls[: max(steps - lag, 0)]
                earlier.append(before)
        instruments = torch.cat([before[keep] for before in earlier], dim=-1)
        guessed = None
    return GraphRegression(
        design=design[keep],
        target=target[keep],
        rows=torch.nonzero(keep),
        bridged=None if guessed is None else guessed[keep],
        instruments=instruments,
    )


def _sees_marked_node(
    koopman: GraphKoopmanOperator, sequence: GraphSnapshotSequence, marked: Tensor
) -> Tensor:
    """Return which nodes read the value of a marked node in one step.

    Parameters
    ----------
    koopman : GraphKoopmanOperator
        Operator that sets the direction and the number of hops.
    sequence : GraphSnapshotSequence
        Snapshots that supply the graphs.
    marked : Tensor
        Boolean mask with shape ``(T - 1, N)``, one row per step.

    Returns
    -------
    Tensor
        Boolean mask with the shape of ``marked``.
    """
    directions = [(0, 1)]
    if koopman.adjacency == "dual_random_walk":
        directions.append((1, 0))
    static = not sequence.is_dynamic_topology
    blocks = [marked] if static else list(marked.split(1))
    result = []
    for step, block in enumerate(blocks):
        edges = sequence.edge_index if static else sequence[step + 1].edge_index
        seen = torch.zeros_like(block)
        for reader, read in directions:
            current = block
            for _ in range(koopman.filter_degree):
                counts = torch.zeros(block.shape, device=block.device)
                counts.index_add_(
                    1, edges[reader], current[:, edges[read]].to(counts.dtype)
                )
                # A second hop reads what the first one has read.
                current = current | (counts > 0)
                seen = seen | (counts > 0)
        result.append(seen)
    return torch.cat(result)


def identify_graph_operator(
    regressions: Sequence[GraphRegression],
    *,
    ridge: float = 1e-4,
    num_inputs: int = 0,
    constant: int | None = None,
    channels: int | None = None,
) -> list[Tensor]:
    """Fit the matrices of a graph operator to one or more trajectories.

    Rows that use a guessed value of a neighbor (``bridged``) are kept, because dropping
    them can leave too little data. They count less if they fit worse than the other
    rows, down to nothing if the other rows fit exactly.

    Parameters
    ----------
    regressions : sequence of GraphRegression
        Problems from :func:`~koopman_graph.identification.graph_regression`, one per
        trajectory. The trajectories may have different graphs.
    ridge : float, optional
        Ridge weight, applied after every regressor is scaled to unit size, so it does
        not depend on units or on the number of samples. The size is the root mean
        square, or with ``constant`` the typical movement over time within a node.
        Default is ``1e-4``.
    num_inputs : int, optional
        Number of control inputs among the regressors, in the last columns. Default is
        ``0``.
    constant : int or None, optional
        Position of a latent coordinate that is always 1. Regressors are then centered,
        and the constant is not penalized, so the fit does not depend on offsets of the
        data, and different levels of the nodes do not disturb it. Default is ``None``.
    channels : int or None, optional
        Number of leading latent coordinates that are measured values. Their equations
        decide how much the bridged rows count. Default is all.

    Returns
    -------
    list of Tensor
        Matrices with shape ``(d, d)``: the self matrix first, then the neighbor
        matrices in the order of the operator. With ``num_inputs``, the last entry is
        the input matrix with shape ``(d, num_inputs)``.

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
    moved = torch.cat([block.movement() for block in regressions])
    moved = _linalg.on_solver_device(moved).double().square()
    design = _linalg.on_solver_device(design).double()
    target = _linalg.on_solver_device(target).double()
    if design.shape[0] == 0:
        msg = "graph identification requires at least one latent pair"
        raise ValueError(msg)
    guessed = torch.cat(
        [
            torch.zeros(len(block.design), dtype=torch.bool)
            if block.bridged is None
            else block.bridged.cpu()
            for block in regressions
        ]
    ).to(design.device)
    solution, _ = solve_rows(
        *(
            RowBlock(
                design[rows],
                target[rows],
                moved[rows].sum(dim=0),
                int(rows.sum()),
                constant,
            )
            for rows in (~guessed, guessed)
        ),
        ridge=ridge,
        channels=channels,
    )
    width = target.shape[1]
    end = design.shape[1] - num_inputs
    factors = [solution[:, start : start + width] for start in range(0, end, width)]
    if num_inputs:
        factors.append(solution[:, end:])
    return [factor.to(like) for factor in factors]


@dataclass(frozen=True)
class RowBlock:
    """Rows of a regression, or fewer rows with the same products.

    Every result below depends only on inner products of the columns, so
    :meth:`compress` can replace any number of rows by at most one per column.

    Attributes
    ----------
    design : Tensor
        Regressors with shape ``(M, p)``.
    target : Tensor
        Targets with shape ``(M, d)``.
    movement : Tensor
        Sum of the squared movements of each regressor, with shape ``(p,)``.
    count : int
        Number of rows that the block stands for.
    constant : int or None
        Position of a regressor that is always 1.
    """

    design: Tensor
    target: Tensor
    movement: Tensor
    count: int
    constant: int | None = None

    @property
    def unknowns(self) -> int:
        """Return the number of regressors.

        Returns
        -------
        int
            The number.
        """
        return self.design.shape[1]

    def compress(self) -> RowBlock:
        """Return an equivalent block with at most as many rows as columns.

        Returns
        -------
        RowBlock
            A matrix with the same inner products of all columns. Combinations of
            columns that almost cancel are kept to nearly full precision, which the
            products alone would lose.
        """
        joint = torch.cat([self.design, self.target], dim=1)
        width = joint.shape[1]
        if len(joint) <= width:
            return self
        size = joint.norm(dim=0)
        basis = joint / torch.where(size > 0, size, 1.0)
        # The eigenvectors of the products make the columns orthogonal up to rounding.
        # The products of those hold the digits that the first ones have lost.
        #
        # A QR decomposition would do the same, but that of macOS 26 is faulty for large
        # matrices (see ``_linalg``).
        values, vectors = torch.linalg.eigh(basis.T @ basis)
        floor = width * torch.finfo(joint.dtype).eps * values[-1]
        root = values.clamp_min(floor).sqrt()
        factor = root[:, None] * vectors.T * size
        basis = basis @ (vectors / root)
        values, vectors = torch.linalg.eigh(basis.T @ basis)
        factor = values.clamp_min(0.0).sqrt()[:, None] * (vectors.T @ factor)
        unknowns = self.unknowns
        return replace(self, design=factor[:, :unknowns], target=factor[:, unknowns:])

    def select(self, columns: Sequence[int]) -> RowBlock:
        """Keep some of the regressors.

        Parameters
        ----------
        columns : sequence of int
            Positions of the regressors. They must include the constant one.

        Returns
        -------
        RowBlock
            Block with these regressors and all targets.
        """
        kept = list(columns)
        return replace(
            self,
            design=self.design[:, kept],
            movement=self.movement[kept],
            constant=None if self.constant is None else kept.index(self.constant),
        )

    def __add__(self, other: RowBlock) -> RowBlock:
        """Join the rows of two blocks.

        Parameters
        ----------
        other : RowBlock
            Block with the same columns.

        Returns
        -------
        RowBlock
            All rows.
        """
        return replace(
            self,
            design=torch.cat([self.design, other.design]),
            target=torch.cat([self.target, other.target]),
            movement=self.movement + other.movement,
            count=self.count + other.count,
        )

    def _means(self, values: Tensor, count: float) -> Tensor:
        """Return the means of columns over the original rows.

        Parameters
        ----------
        values : Tensor
            Columns of this block, with shape ``(M, c)``.
        count : float
            Number of original rows.

        Returns
        -------
        Tensor
            Means with shape ``(c,)``, ``0`` without a constant regressor.
        """
        if self.constant is None or not count:
            return values.new_zeros(values.shape[1])
        # The product with a column of ones is the sum.
        ones = self.design[:, self.constant]
        return ones @ values / count

    def target_power(self) -> Tensor:
        """Return the sum of squares of each target, without its mean if possible.

        Returns
        -------
        Tensor
            Sums with shape ``(d,)``.
        """
        target = self.target
        if self.constant is not None:
            ones = self.design[:, self.constant, None]
            target = target - ones * self._means(target, self.count)
        return target.square().sum(dim=0)

    def squared_residuals(self, solution: Tensor) -> Tensor:
        """Return the residual sum of squares of each target.

        Parameters
        ----------
        solution : Tensor
            Coefficients with shape ``(d, p)``.

        Returns
        -------
        Tensor
            Sums with shape ``(d,)``.
        """
        return (self.target - self.design @ solution.T).square().sum(dim=0)

    def solve_with(self, other: RowBlock, weight: float, ridge: float) -> Tensor:
        """Solve a ridge regression on these rows and weighted other ones.

        Parameters
        ----------
        other : RowBlock
            Further rows.
        weight : float
            Weight of the further rows.
        ridge : float
            Ridge weight relative to scaled regressors.

        Returns
        -------
        Tensor
            Coefficients with shape ``(d, p)``.
        """
        joined = self
        if other.count and weight > 0:
            root = math.sqrt(weight)
            joined = self + replace(
                other, design=root * other.design, target=root * other.target
            )
        design, target = joined.design, joined.target
        count = self.count + weight * other.count
        center, middle = joined._means(design, count), joined._means(target, count)
        if self.constant is not None:
            ones = design[:, self.constant, None]
            design, target = design - ones * center, target - ones * middle
        unknowns, width = design.shape[1], target.shape[1]
        squares = design.square().sum(dim=0) / count
        scale = squares.sqrt()
        if self.constant is not None:
            moved = (self.movement + weight * other.movement) / count
            scale = typical_size(squares, moved, center)
        scale = torch.where(scale > 0, scale, torch.inf)
        strength = math.sqrt(ridge * count)
        identity = torch.eye(unknowns, dtype=design.dtype, device=design.device)
        # Solving the augmented system by QR avoids squaring the condition number.
        augmented = torch.cat([design / scale, strength * identity])
        padded = torch.cat([target, target.new_zeros(unknowns, width)])
        solution = (_linalg.lstsq(augmented, padded) / scale[:, None]).T
        if self.constant is not None:
            solution[:, self.constant] = 0.0
            solution[:, self.constant] = middle - solution @ center
        return solution


def solve_rows(
    exact: RowBlock, guessed: RowBlock, *, ridge: float, channels: int | None = None
) -> tuple[Tensor, float]:
    """Solve a ridge regression whose rows are of two qualities.

    Parameters
    ----------
    exact : RowBlock
        Rows made of measured values only.
    guessed : RowBlock
        Rows with a guessed value of a neighbor. May be empty.
    ridge : float
        Ridge weight relative to scaled regressors.
    channels : int or None, optional
        Number of leading targets that decide about the weight. Default is all. Others,
        such as stored delays, are exact by construction.

    Returns
    -------
    tuple
        Coefficients with shape ``(d, p)``, and the weight between 0 and 1 given to the
        guessed rows.
    """
    enough = _MIN_EXACT_ROWS_PER_UNKNOWN * exact.unknowns
    if guessed.count == 0 or exact.count < enough:
        return exact.solve_with(guessed, 1.0, ridge), 1.0
    weight = 0.0
    solution = exact.solve_with(guessed, weight, ridge)
    freedom = exact.count - exact.unknowns
    for _ in range(2):
        good = exact.squared_residuals(solution) / freedom
        poor = guessed.squared_residuals(solution) / guessed.count
        size = exact.target_power() / exact.count
        # Both residuals can be zero, for example of a channel that never changes.
        settled = poor <= _ROUNDING * size
        good = torch.where(good <= _ROUNDING * size, 0.0, good)
        ratio = torch.where(settled, 1.0, good / poor.clamp_min(1e-300))
        weight = float(ratio[:channels].min().clamp(max=1.0))
        solution = exact.solve_with(guessed, weight, ridge)
        freedom = exact.count
    return solution, weight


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
