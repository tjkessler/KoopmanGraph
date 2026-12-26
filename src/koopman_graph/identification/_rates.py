"""Least-squares fit of the rates of a graph operator.

In continuous time the lifted states of a network follow

.. math::

    \\frac{dZ}{dt} = Z L_{self}^\\top + \\hat A Z L_{nbr}^\\top + U B =: G(Z) .

Over an interval of length :math:`h`, the change of the state is :math:`h` times the
rate at the *average* state of the interval, whatever :math:`h` is:

.. math::

    Z_{k+1} - Z_k = h_k\\, G(\\bar Z_k), \\qquad
    \\bar Z_k = \\frac{1}{h_k} \\int_{t_k}^{t_{k+1}} Z(t)\\, dt .

This is linear in the unknown matrices, so it is a regression like that for steps. The
average itself follows from the matrices. The fit starts with the mean of the two
readings and repeats: compute the averages with the current matrices, then fit again. It
stops where both agree. The rates of a linear system satisfy that for any intervals, but
others can as well if an oscillation turns far within one of them. The caller therefore
starts with the shorter intervals.

Real readings miss the solution of the equations by some error. How much of it to count
into the average matters. Half of it cancels the bias from measurement noise, but makes
decay look far too slow if random forces cause the error. None of it is right for random
forces, but measurement noise then makes decay look too fast. With instruments (see
:mod:`koopman_graph.identification._instruments`) both are right, because earlier
readings are related to neither kind of error.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

import torch
from torch import Tensor

from koopman_graph import _linalg
from koopman_graph.identification.graph_operator import (
    GraphRegression,
    _filters,
    _regressors,
)
from koopman_graph.operators.graph import GraphKoopmanOperator

__all__ = [
    "NetworkFlow",
    "RateRecording",
    "RateSolution",
    "fit_rates",
    "settled_changes",
]

_MAX_SWEEPS = 80
_TOLERANCE = 1e-9
# A fit that changes less than this from one sweep to the next is usable.
_SETTLED = 1e-5
_MEMORY = 6
# Largest size of the generator times the length of a substep. The series then loses
# about one digit to cancellation.
_SUBSTEP = 3.0
_MAX_TERMS = 60
_TINY = 1e-15
# Largest matrix of a network that is stored, and numbers of substeps from which that is
# faster, and from which nothing else is left.
_MAX_DENSE = 2048
_MANY_STEPS = 2_000
_MOST_STEPS = 100_000
# Size of the generator times the length of an interval after which the state counts as
# settled: while the rates are fitted, and when they are judged.
_SETTLED_SOON = 100.0
_SETTLED_LATE = 1_000.0
_PROBE = 1e-4
# Largest number of repetitions with which the averages follow a change of the rates,
# and the relative change at which they stop.
_REPEATS = 40
_FOLLOWED = 1e-3
# The reaction is computed for every coefficient up to this many per group of data.
_DIRECT = 5


class NetworkFlow:
    """Solution of the linear equations of one network over given intervals.

    Uses a Taylor series with products of the sparse graph matrix, so nothing of the
    size of the squared network is stored.

    Parameters
    ----------
    reader : GraphKoopmanOperator
        Operator that sets how nodes read their neighbors, over at most one hop.
    factors : Tensor
        Rates side by side, with shape ``(d, q d + m)``: self, neighbors, and inputs.
    edge_index : Tensor
        Edges with shape ``(2, E)``.
    edge_weight : Tensor or None
        Edge weights with shape ``(E,)``.
    num_nodes : int
        Number of nodes.
    """

    def __init__(
        self,
        reader: GraphKoopmanOperator,
        factors: Tensor,
        edge_index: Tensor,
        edge_weight: Tensor | None,
        num_nodes: int,
        *,
        size: float | None = None,
    ) -> None:
        """Prepare the graph matrices and bound the size of the generator.

        Parameters
        ----------
        reader, factors, edge_index, edge_weight, num_nodes
            See the class docstring.
        size : float or None, optional
            The bound if it is known.
        """
        width = factors.shape[0]
        filters = []
        if reader.filter_degree > 0:
            filters = _filters(reader, edge_index, edge_weight, num_nodes)
        used = (1 + len(filters)) * width
        self._own, *self._others = factors[:, :used].split(width, dim=1)
        self._inputs = factors[:, used:]
        self._filters = filters
        self.size = (
            _generator_size(reader, factors, edge_index, edge_weight, num_nodes)
            if size is None
            else size
        )
        self._nodes = num_nodes

    def rate(self, states: Tensor) -> Tensor:
        """Return the rate of change of states without inputs.

        Parameters
        ----------
        states : Tensor
            Lifted states with shape ``(K, N, d)``.

        Returns
        -------
        Tensor
            Rates with the same shape.
        """
        count, nodes, width = states.shape
        rate = states @ self._own.T
        flat = states.transpose(0, 1).reshape(nodes, count * width)
        for read, matrix in zip(self._filters, self._others, strict=True):
            seen = read(flat).reshape(nodes, count, width).transpose(0, 1)
            rate = rate + seen @ matrix.T
        return rate

    def advance(
        self, states: Tensor, intervals: Tensor, inputs: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        """Solve the equations from several starts, each over its own interval.

        Parameters
        ----------
        states : Tensor
            Starts with shape ``(K, N, d)``.
        intervals : Tensor
            Lengths with shape ``(K,)``, or ``(K, N)`` if they differ between parts of
            the network that are not connected.
        inputs : Tensor or None, optional
            Inputs that stay constant over each interval, with shape ``(K, N, m)``.

        Returns
        -------
        tuple of Tensor
            State at the end, and average state over the interval. They are not finite
            if the equations grow beyond the range of numbers.
        """
        longest = float(intervals.max())
        if not math.isfinite(longest * self.size):
            lost = torch.full_like(states, torch.nan)
            return lost, lost
        steps = max(1, math.ceil(longest * self.size / _SUBSTEP))
        small = self._nodes * states.shape[2] <= _MAX_DENSE
        if steps > (_MANY_STEPS if small else _MOST_STEPS) and intervals.ndim == 1:
            return self._advance_dense(states, intervals, inputs)
        length = (intervals / steps).reshape(len(intervals), -1, 1).to(states)
        push = None if inputs is None else inputs.to(states) @ self._inputs.T
        total = torch.zeros_like(states)
        for _ in range(steps):
            term = states
            end, mean = states, states
            for order in range(1, _MAX_TERMS):
                rate = self.rate(term)
                if order == 1 and push is not None:
                    rate = rate + push
                term = length * rate / order
                end = end + term
                mean = mean + term / (order + 1)
                # Every coordinate has its own unit.
                unit = end.abs().amax(dim=(0, 1))
                unit = torch.where(unit > 0, unit, unit.max())
                if not bool((term.abs().amax(dim=(0, 1)) > _TINY * unit).any()):
                    break
            states = end
            total = total + mean / steps
        return states, total

    def _advance_dense(
        self, states: Tensor, intervals: Tensor, inputs: Tensor | None
    ) -> tuple[Tensor, Tensor]:
        """Solve the equations over long intervals with the matrix exponential.

        Parameters
        ----------
        states, intervals, inputs
            As in :meth:`advance`.

        Returns
        -------
        tuple of Tensor
            State at the end, and average state over the interval.

        Raises
        ------
        ValueError
            If the network is too large to store its matrix.
        """
        count, nodes, width = states.shape
        size = nodes * width
        if size > _MAX_DENSE:
            msg = (
                f"an interval of {float(intervals.max()):.3g} is very long compared "
                f"with the fastest rate of this network ({self.size:.3g}), and the "
                "network is too large to solve it otherwise. Use shorter intervals"
            )
            raise ValueError(msg)
        eye = torch.eye(size, dtype=states.dtype)
        network = self.rate(eye.reshape(size, nodes, width)).reshape(size, size).T
        ends, means = [], []
        for index in range(count):
            joint = states.new_zeros(2 * size + 1, 2 * size + 1)
            joint[:size, :size] = network
            joint[size:-1, :size] = eye
            if inputs is not None:
                push = inputs[index].to(states) @ self._inputs.T
                joint[:size, -1] = push.reshape(-1)
            length = float(intervals[index])
            moved = torch.linalg.matrix_exp(length * joint)
            start = states[index].reshape(-1)
            result = moved[:, :size] @ start + moved[:, -1]
            ends.append(result[:size].reshape(nodes, width))
            means.append(result[size:-1].reshape(nodes, width) / length)
        return torch.stack(ends), torch.stack(means)


def _generator_size(
    reader: GraphKoopmanOperator,
    factors: Tensor,
    edge_index: Tensor,
    edge_weight: Tensor | None,
    num_nodes: int,
) -> float:
    """Return a bound on how fast the state of a network can change.

    Parameters
    ----------
    reader, factors, edge_index, edge_weight, num_nodes
        As for :class:`NetworkFlow`.

    Returns
    -------
    float
        The bound, per unit of time.
    """
    width = factors.shape[0]
    own = factors[:, :width].abs()
    if reader.filter_degree == 0:
        return _balanced_size(own)
    reach = 1.0
    if reader.adjacency == "laplacian":
        weight = torch.ones(edge_index.shape[1], dtype=torch.float64)
        if edge_weight is not None:
            weight = edge_weight.abs().double()
        degrees = torch.zeros(num_nodes, dtype=torch.float64)
        degrees.index_add_(0, edge_index[0], weight)
        reach = 2.0 * float(degrees.max())
    used = 3 if reader.adjacency == "dual_random_walk" else 2
    others = factors[:, width : used * width].split(width, dim=1)
    return _balanced_size(own + reach * sum(matrix.abs() for matrix in others))


def _balanced_size(matrix: Tensor) -> float:
    """Return a bound on the size of a matrix in the best units of its coordinates.

    The constant term of data at a high level has large coefficients that say nothing
    about how fast the solution changes. Suitable units remove them.

    Parameters
    ----------
    matrix : Tensor
        Absolute values with shape ``(d, d)``.

    Returns
    -------
    float
        The largest row or column sum, whichever is smaller.
    """
    if not bool(torch.isfinite(matrix).all()):
        return math.inf
    matrix = matrix.clone()
    diagonal = matrix.diagonal().clone()
    matrix.fill_diagonal_(0.0)
    for _ in range(20):
        for index in range(len(matrix)):
            into, out = float(matrix[index].sum()), float(matrix[:, index].sum())
            if into == 0.0 or out == 0.0:
                # One of the two can be made as small as we like.
                matrix[index] = 0.0
                matrix[:, index] = 0.0
                continue
            factor = math.sqrt(into / out)
            matrix[index] /= factor
            matrix[:, index] *= factor
    matrix += torch.diag(diagonal)
    return min(float(matrix.sum(dim=dim).max()) for dim in (0, 1))


@dataclass(frozen=True)
class RateRecording:
    """One recording, prepared for the fit of rates.

    Attributes
    ----------
    first, last : Tensor
        Lifted states at the start and the end of each interval, with shape
        ``(K, N, d)``.
    steps : Tensor
        Number of each interval in the recording, increasing, with shape ``(K,)``.
    intervals : Tensor
        Lengths with shape ``(K,)``.
    edges : Tensor
        Edges with shape ``(2, E)``.
    weight : Tensor or None
        Edge weights with shape ``(E,)``.
    owner : Tensor or None
        If the graph changes, the position of the interval to which each edge belongs.
    inputs : Tensor or None
        Inputs over each interval, with shape ``(K, N, m)``.
    regression : GraphRegression
        Regression of the *steps*, which tells the rows to use.
    """

    first: Tensor
    last: Tensor
    steps: Tensor
    intervals: Tensor
    edges: Tensor
    weight: Tensor | None
    owner: Tensor | None
    inputs: Tensor | None
    regression: GraphRegression

    def positions(self) -> Tensor:
        """Return the position of the interval of every row.

        Returns
        -------
        Tensor
            Positions with shape ``(M,)``.
        """
        assert self.regression.rows is not None
        return torch.searchsorted(self.steps, self.regression.rows[:, 0].contiguous())

    def up_to(self, longest: float) -> RateRecording:
        """Leave out intervals that are longer than a limit.

        Parameters
        ----------
        longest : float
            The limit.

        Returns
        -------
        RateRecording
            The same recording with fewer intervals.
        """
        keep = self.intervals <= longest
        return self if bool(keep.all()) else self._select(keep)

    def _select(self, keep: Tensor) -> RateRecording:
        """Return some of the intervals.

        Parameters
        ----------
        keep : Tensor
            Which intervals to keep, with shape ``(K,)``.

        Returns
        -------
        RateRecording
            The same recording with fewer intervals.
        """
        rows = keep[self.positions()]
        fields = ("design", "target", "rows", "bridged", "instruments")
        kept = {
            name: value[rows]
            for name in fields
            if (value := getattr(self.regression, name)) is not None
        }
        edges, weight, owner = self.edges, self.weight, self.owner
        if owner is not None:
            here = keep[owner]
            place = keep.cumsum(0) - 1
            edges, owner = edges[:, here], place[owner[here]]
            weight = None if weight is None else weight[here]
        return RateRecording(
            first=self.first[keep],
            last=self.last[keep],
            steps=self.steps[keep],
            intervals=self.intervals[keep],
            edges=edges,
            weight=weight,
            owner=owner,
            inputs=None if self.inputs is None else self.inputs[keep],
            regression=replace(self.regression, **kept),
        )

    def _side_by_side(self) -> tuple[Tensor, int]:
        """Return the edges of one network that holds the graphs of all intervals.

        Returns
        -------
        tuple
            Edges, and number of nodes.
        """
        count, nodes = self.first.shape[:2]
        assert self.owner is not None
        return self.edges + nodes * self.owner, count * nodes

    def size(self, reader: GraphKoopmanOperator, factors: Tensor) -> float:
        """Return a bound on how fast the state changes.

        Parameters
        ----------
        reader : GraphKoopmanOperator
            Operator that sets how nodes read their neighbors.
        factors : Tensor
            Rates.

        Returns
        -------
        float
            The bound, per unit of time.
        """
        edges, total = self.edges, self.first.shape[1]
        if self.owner is not None:
            edges, total = self._side_by_side()
        return _generator_size(reader, factors, edges, self.weight, total)

    def solve(
        self,
        reader: GraphKoopmanOperator,
        factors: Tensor,
        *,
        patience: float = _SETTLED_LATE,
    ) -> tuple[Tensor, Tensor]:
        """Advance every state over its interval.

        Parameters
        ----------
        reader : GraphKoopmanOperator
            Operator that sets how nodes read their neighbors.
        factors : Tensor
            Rates.
        patience : float, optional
            Largest length of an interval that is solved, relative to the time in which
            the fastest mode changes. The state does not change any more after that.
            Default is ``1000``.

        Returns
        -------
        tuple of Tensor
            Ends and averages, both with shape ``(K, N, d)``.
        """
        if len(self.first) == 0:
            return self.first, self.first
        size = self.size(reader, factors)
        ends = torch.empty_like(self.first)
        means = torch.empty_like(self.first)
        if not math.isfinite(size * float(self.intervals.sum())):
            return ends.fill_(torch.nan), means.fill_(torch.nan)
        lengths = self.intervals.clamp(max=patience / max(size, 1e-300))
        # Intervals of similar length take similarly many substeps.
        kind = (lengths * size / _SUBSTEP).clamp_min(1.0).log2().ceil()
        for level in kind.unique():
            here = kind == level
            part = self if bool(here.all()) else self._select(here)
            ends[here], means[here] = part._advance(
                reader, factors, lengths[here], size
            )
        # The rest of a longer interval is spent in the last state.
        share = (lengths / self.intervals)[:, None, None].to(means)
        return ends, share * means + (1.0 - share) * ends

    def _advance(
        self,
        reader: GraphKoopmanOperator,
        factors: Tensor,
        lengths: Tensor,
        size: float,
    ) -> tuple[Tensor, Tensor]:
        """Advance every state over a given time.

        Parameters
        ----------
        reader, factors
            As in :meth:`solve`.
        lengths : Tensor
            Times with shape ``(K,)``.
        size : float
            Bound on how fast the state changes.

        Returns
        -------
        tuple of Tensor
            Ends and averages.
        """
        nodes = self.first.shape[1]
        first, inputs = self.first, self.inputs
        edges, total = self.edges, nodes
        if self.owner is not None:
            edges, total = self._side_by_side()
            first = first.reshape(1, total, -1)
            lengths = lengths.repeat_interleave(nodes)[None]
            inputs = None if inputs is None else inputs.reshape(1, total, -1)
        flow = NetworkFlow(reader, factors, edges, self.weight, total, size=size)
        end, mean = flow.advance(first, lengths, inputs)
        return end.reshape(self.first.shape), mean.reshape(self.first.shape)

    def at_average(
        self,
        reader: GraphKoopmanOperator,
        factors: Tensor | None,
        share: float,
        *,
        patience: float = _SETTLED_LATE,
    ) -> GraphRegression:
        """Return the regression of the rates at the average states.

        Parameters
        ----------
        reader : GraphKoopmanOperator
            Operator that sets how nodes read their neighbors.
        factors : Tensor or None
            Rates with which to compute the averages. ``None`` takes the mean of the two
            readings.
        share : float
            Share of the error at the end of an interval that counts into its average.
        patience : float, optional
            As in :meth:`solve`.

        Returns
        -------
        GraphRegression
            Regressors at the averages, and rates of change as targets.
        """
        first, last = self.first, self.last
        if factors is None:
            average = 0.5 * (first + last)
        else:
            end, average = self.solve(reader, factors, patience=patience)
            average = average + share * (last - end)
        if self.owner is None:
            design = _regressors(reader, average, self.edges, self.weight)
        else:
            edges, total = self._side_by_side()
            joined = average.reshape(1, total, average.shape[2])
            design = _regressors(reader, joined, edges, self.weight)
            design = design.reshape(*average.shape[:2], design.shape[-1])
        if self.inputs is not None:
            design = torch.cat([design, self.inputs.to(design)], dim=-1)
        change = (last - first) / self.intervals[:, None, None].to(first)
        assert self.regression.rows is not None
        place, node = self.positions(), self.regression.rows[:, 1]
        return replace(
            self.regression, design=design[place, node], target=change[place, node]
        )

    def weights(self) -> Tensor:
        """Return the length of the interval of every row.

        A change over a longer interval says more about a rate: noise of the readings
        divides by the length.

        Returns
        -------
        Tensor
            Lengths with shape ``(M,)``.
        """
        return self.intervals[self.positions()]


@dataclass(frozen=True)
class RateSolution:
    """Result of :func:`fit_rates`.

    Attributes
    ----------
    factors : Tensor
        Rates with shape ``(d, p)``.
    units : Tensor
        Size of each entry that changes a rate by its typical size, with the same shape.
        ``inf`` for terms that are always zero.
    settled : bool
        Whether the averages agree with the rates.
    sweeps : int
        Number of regressions.
    """

    factors: Tensor
    units: Tensor
    settled: bool
    sweeps: int


Solver = Callable[[Sequence[GraphRegression], Tensor], Tensor]


def fit_rates(
    recordings: Sequence[RateRecording],
    reader: GraphKoopmanOperator,
    solve: Solver,
    share: float,
    start: Tensor | None = None,
) -> RateSolution:
    """Fit rates whose averages agree with them.

    Parameters
    ----------
    recordings : sequence of RateRecording
        Training data.
    reader : GraphKoopmanOperator
        Operator that sets how nodes read their neighbors.
    solve : callable
        Function that solves the regression for given averages, from the problems and
        the weight of each row.
    share : float
        As in :meth:`RateRecording.at_average`.
    start : Tensor or None, optional
        First guess of the rates. By default the mean of the two readings stands in for
        the average state in the first sweep.

    Returns
    -------
    RateSolution
        The rates.
    """
    weight = torch.cat([recording.weights() for recording in recordings])
    # The mean square is 1, so that the number of rows keeps its meaning.
    weight = weight / weight.square().mean().sqrt()
    blocks = [recording.at_average(reader, None, share) for recording in recordings]
    units = _units(blocks)
    factors = solve(blocks, weight) if start is None else start
    best, smallest, sweeps = _settle(
        recordings, reader, solve, share, factors, units, weight, _SETTLED_SOON
    )
    if smallest <= _SETTLED:
        # Slow modes of a stiff network still move when the fast ones have settled.
        longest = max(
            float(recording.intervals.max()) * recording.size(reader, best)
            for recording in recordings
            if len(recording.intervals)
        )
        if longest > _SETTLED_SOON:
            better, change, more = _settle(
                recordings, reader, solve, share, best, units, weight, _SETTLED_LATE
            )
            sweeps += more
            if change <= _SETTLED:
                best, smallest = better, change
    return RateSolution(best, units, smallest <= _SETTLED, sweeps)


def _settle(
    recordings: Sequence[RateRecording],
    reader: GraphKoopmanOperator,
    solve: Solver,
    share: float,
    factors: Tensor,
    units: Tensor,
    weight: Tensor,
    patience: float,
) -> tuple[Tensor, float, int]:
    """Repeat the regression until the averages agree with the rates.

    Parameters
    ----------
    recordings, reader, solve, share
        As in :func:`fit_rates`.
    factors : Tensor
        Rates to start from.
    units : Tensor
        Size of each entry, ``inf`` for terms that are always zero.
    weight : Tensor
        Weight of each row.
    patience : float
        As in :meth:`RateRecording.solve`.

    Returns
    -------
    tuple
        The rates, their relative change in the last sweep, and the number of sweeps.
    """
    known = torch.isfinite(units)
    # Anderson acceleration: combine the last sweeps so that their changes cancel. Plain
    # repetition is slow for fast decay and diverges for fast oscillation.
    points: list[Tensor] = []
    changes: list[Tensor] = []
    best, smallest = factors, math.inf
    sweeps = 0
    while sweeps < _MAX_SWEEPS:
        sweeps += 1
        blocks = [
            recording.at_average(reader, factors, share, patience=patience)
            for recording in recordings
        ]
        if not all(bool(torch.isfinite(block.design).all()) for block in blocks):
            break
        change = ((solve(blocks, weight) - factors) / units)[known]
        size = float(change.norm())
        if not math.isfinite(size):
            break
        relative = size / max(float((factors / units)[known].norm()), 1e-300)
        if relative < smallest:
            best, smallest = factors, relative
        points.append((factors / units)[known])
        changes.append(change)
        points, changes = points[-_MEMORY:], changes[-_MEMORY:]
        moved = points[-1] + changes[-1]
        if relative <= _TOLERANCE:
            best = _filled(moved, known, units)
            break
        if len(points) > 1:
            steps = torch.stack(points).diff(dim=0).T
            turns = torch.stack(changes).diff(dim=0).T
            mixture = _linalg.lstsq(turns, changes[-1][:, None])[:, 0]
            moved = moved - (steps + turns) @ mixture
        factors = _filled(moved, known, units)
    return best, smallest, sweeps


def _filled(values: Tensor, known: Tensor, units: Tensor) -> Tensor:
    """Write scaled entries back into a matrix of rates.

    Parameters
    ----------
    values : Tensor
        Scaled entries.
    known : Tensor
        Where they belong.
    units : Tensor
        Unit of each entry.

    Returns
    -------
    Tensor
        Rates, 0 elsewhere.
    """
    factors = torch.zeros_like(units)
    factors[known] = values * units[known]
    return factors


def _units(blocks: Sequence[GraphRegression]) -> Tensor:
    """Return the typical size of a rate divided by that of each regressor.

    Parameters
    ----------
    blocks : sequence of GraphRegression
        Problems of the first sweep.

    Returns
    -------
    Tensor
        Units with shape ``(d, p)``, ``inf`` where a regressor is always zero.
    """
    design = torch.cat([block.design for block in blocks])
    target = torch.cat([block.target for block in blocks])
    size = design.square().mean(dim=0).sqrt()
    rate = target.square().mean(dim=0).sqrt()
    typical = rate[rate > 0].mean() if bool((rate > 0).any()) else rate.new_ones(())
    rate = torch.where(rate > 0, rate, typical)
    return rate[:, None] / size[None]


def settled_changes(
    recordings: Sequence[RateRecording],
    reader: GraphKoopmanOperator,
    solve: Solver,
    share: float,
    solution: RateSolution,
    moving: Tensor,
    changes: Tensor,
) -> Tensor:
    """Return the changes of the rates once the averages agree with them again.

    If leaving out data changes one regression by ``δ``, the averages change as well,
    and with them the next regression. With the reaction ``J`` of a sweep to the rates
    that it starts from, the rates that agree with their averages change by ``(1 -
    J)^{-1} δ``.

    Parameters
    ----------
    recordings, reader, solve, share
        As in :func:`fit_rates`.
    solution : RateSolution
        Its result.
    moving : Tensor
        Which entries of the rates are uncertain, with shape ``(d, p)``.
    changes : Tensor
        Changes of one regression, with shape ``(G, m)`` for ``m`` uncertain entries, in
        units of ``solution.units``.

    Returns
    -------
    Tensor
        Changes of the settled rates with the same shape.
    """
    weight = torch.cat([recording.weights() for recording in recordings])
    weight = weight / weight.square().mean().sqrt()

    def sweep(factors: Tensor) -> Tensor:
        """Fit the rates once, with averages from given rates.

        Parameters
        ----------
        factors : Tensor
            Rates for the averages.

        Returns
        -------
        Tensor
            Scaled uncertain entries of the result.
        """
        blocks = [
            recording.at_average(reader, factors, share) for recording in recordings
        ]
        return (solve(blocks, weight) / solution.units)[moving]

    middle = sweep(solution.factors)

    def reaction(direction: Tensor) -> Tensor:
        """Return how a sweep reacts to a change of the rates.

        Parameters
        ----------
        direction : Tensor
            Scaled change with shape ``(m,)``.

        Returns
        -------
        Tensor
            Scaled change of the result.
        """
        size = float(direction.norm())
        if size == 0.0 or not math.isfinite(size):
            return torch.zeros_like(direction)
        shifted = solution.factors.clone()
        step = _PROBE / size
        shifted[moving] += step * direction * solution.units[moving]
        return (sweep(shifted) - middle) / step

    count = changes.shape[1]
    if count <= _DIRECT * len(changes):
        eye = torch.eye(count, dtype=changes.dtype)
        matrix = torch.stack([reaction(row) for row in eye], dim=1)
        return torch.linalg.solve(eye - matrix, changes.T).T
    # With many coefficients it is faster to repeat the sweep for each change.
    settled = changes
    for _ in range(_REPEATS):
        before = settled
        settled = changes + torch.stack([reaction(row) for row in before])
        if float((settled - before).norm()) <= _FOLLOWED * float(settled.norm()):
            break
    return settled
