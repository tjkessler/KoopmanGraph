"""Propagation of densities and functions through time.

The rate matrix ``Q`` has the rate of moving from state ``i`` to state ``j`` in entry
``(i, j)``, and rows that sum to zero. It has two parts.

**Transport** is drift that diffusion does not balance within a cell. If it moved
individuals from cell to cell at random times, the randomness of the number of moves
would blur a density as much as a diffusivity of ``|v| h / 2``. Instead, it acts in time
steps. In a step an individual crosses as many whole cells as its speed says, and one
more with the probability that is left over. This is done in stages of at most one cell.
In stage ``k`` the share ``min(max(s - k, 0), 1)`` of a state moves on, with rounded
corners, where ``s`` is the number of cells it crosses. Every second step runs through
the stages in reverse order, which makes the whole symmetric in time.

A step lasts as long as the fastest individuals need for one cell, or longer where that
is safe: if velocities and rates hardly change along the way and in the meantime,
anywhere on the grid. Then less blur remains.

**Everything else**, diffusion with the slower part of the drift and changes of
category, is applied exactly. With a rate ``top`` that no state exceeds, ``P = I + Q /
top`` is a stochastic matrix, and

``exp(Q t) = sum_n Poisson(n; top t) P^n``

(uniformization, Jensen 1953). The blur that is left is deducted from the diffusion.

The two alternate, with half a step of the second part at both ends (Strang splitting).
 In both, every summand is nonnegative, so densities stay nonnegative and
keep their total to rounding. Derivatives with respect to the coefficients are
propagated along. Without transport, the result is the exact exponential of ``Q``.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from functools import cached_property
from typing import NamedTuple

import torch
from torch import Tensor

from koopman_graph.density.terms import (
    Moves,
    RateTable,
    Step,
    longest_step,
    share_of_stage,
)

#: Probability mass that the truncated sum may miss.
_TAIL = 1e-13
#: The same between time steps, whose own error is far larger.
_STEP_TAIL = 1e-10
#: No time step: all moves happen at random times.
_AT_RANDOM = Step(0.0)
#: Largest number of cells that anybody crosses in one step.
_CELLS = 64
#: Largest change of the random moves per time step that a window may average over.
_JUMP = 0.1
#: Number of sparse products above which a forecast warns.
SLOW_PRODUCTS = 200_000


class Window(NamedTuple):
    """A time window: one step of the transport, or two with opposite orders.

    Attributes
    ----------
    length : float
        Its length; infinite without transport.
    rounding : float
        See :class:`~koopman_graph.density.terms.Step`.
    """

    length: float
    rounding: float = 0.0


def _sparse_matrix(rows: Tensor, columns: Tensor, values: Tensor, shape) -> Tensor:
    """Create a compressed sparse matrix without the notice that PyTorch prints once.

    Parameters
    ----------
    rows : Tensor
        Compressed row pointers.
    columns : Tensor
        Column of every entry.
    values : Tensor
        Entries.
    shape : tuple of int
        Shape of the matrix.

    Returns
    -------
    Tensor
        The matrix.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*Sparse CSR.*")
        return torch.sparse_csr_tensor(
            rows, columns, values, size=shape, check_invariants=False
        )


class _Pattern:
    """Positions of the nonzero entries of ``P`` or its transpose.

    Parameters
    ----------
    rows, columns : Tensor
        Row and column of every move.
    size : int
        Number of states.
    """

    def __init__(self, rows: Tensor, columns: Tensor, size: int) -> None:
        """Sort the entries and merge moves between the same states.

        Parameters
        ----------
        rows, columns : Tensor
            Row and column of every move.
        size : int
            Number of states.
        """
        self.size = size
        diagonal = torch.arange(size)
        code = torch.cat([rows, diagonal]) * size + torch.cat([columns, diagonal])
        unique, self.entry = torch.unique(code, return_inverse=True)
        self.columns = unique % size
        per_row = torch.bincount(unique // size, minlength=size)
        self.pointers = torch.cat([torch.zeros(1).long(), per_row.cumsum(0)])

    def matrix(self, values: Tensor) -> Tensor:
        """Build a matrix, or several stacked on top of each other.

        Parameters
        ----------
        values : Tensor
            One value per move, followed by the diagonal: ``(moves + size,)`` or
            ``(k, moves + size)``.

        Returns
        -------
        Tensor
            Sparse matrix ``(size, size)`` or ``(k * size, size)``.
        """
        values = values.reshape(-1, len(self.entry))
        copies, entries = len(values), len(self.columns)
        merged = values.new_zeros((copies, entries)).index_add_(1, self.entry, values)
        columns, pointers = self.columns.repeat(copies), self.pointers[1:]
        pointers = (pointers + torch.arange(copies).reshape(-1, 1) * entries).reshape(
            -1
        )
        merged = merged.reshape(-1)
        if copies > 1:
            # Most coefficients affect only some of the moves.
            keep = merged != 0
            before = torch.cat([pointers.new_zeros(1), keep.cumsum(0)])
            merged, columns, pointers = merged[keep], columns[keep], before[pointers]
        return _sparse_matrix(
            torch.cat([pointers.new_zeros(1), pointers]),
            columns,
            merged,
            (copies * self.size, self.size),
        )


def _poisson_weights(mean: float, missing: float = _TAIL) -> list[float]:
    """Return Poisson probabilities up to a negligible tail.

    Parameters
    ----------
    mean : float
        Mean number of jumps.
    missing : float, optional
        Probability that may be left out. Default is ``_TAIL``.

    Returns
    -------
    list of float
        Probabilities of 0, 1, 2, ... jumps, which sum to 1.
    """
    if mean == 0:
        return [1.0]
    order = torch.arange(int(mean + 9 * math.sqrt(mean) + 25), dtype=torch.float64)
    weight = (order * math.log(mean) - mean - torch.lgamma(order + 1)).exp()
    tail = weight.flip(0).cumsum(0).flip(0)
    weight = weight[tail > missing]
    return (weight / weight.sum()).tolist()


class Mesh:
    """Moves with the sparse patterns that they fill.

    Parameters
    ----------
    moves : Moves
        The moves.
    like : Mesh or None, optional
        Mesh for moves between the same states, whose patterns are used. Default is
        ``None``.
    """

    def __init__(self, moves: Moves, like: Mesh | None = None) -> None:
        """Prepare the pattern for densities.

        Parameters
        ----------
        moves : Moves
            The moves.
        like : Mesh or None, optional
            Mesh for moves between the same states.
        """
        self.moves = moves
        self._patterns: dict[str, _Pattern] = {} if like is None else like._patterns

    def pattern(self, kind: str) -> _Pattern:
        """Return the pattern for one direction of time.

        Parameters
        ----------
        kind : {"forward", "backward"}
            For densities or for functions of the state.

        Returns
        -------
        _Pattern
            The pattern.
        """
        if kind not in self._patterns:
            ends = (self.moves.target, self.moves.source)
            rows, columns = ends if kind == "forward" else ends[::-1]
            self._patterns[kind] = _Pattern(rows, columns, self.moves.size)
        return self._patterns[kind]


class Structure:
    """All moves on one grid, ready to be filled with rates.

    Parameters
    ----------
    table : RateTable
        The moves.
    like : Structure or None, optional
        Structure for the same terms and axes, whose sparse patterns are used. Default
        is ``None``.
    """

    def __init__(self, table: RateTable, like: Structure | None = None) -> None:
        """Divide the motion into transport and the rest.

        Parameters
        ----------
        table : RateTable
            The moves.
        like : Structure or None, optional
            Structure for the same terms and axes.
        """
        self.table = table
        moves = [table.spreading(), *table.transport()]
        meshes: list[Mesh | None] = [None] * len(moves)
        if like is not None:
            meshes = [like.rest, *like.transport]
        self.rest, *self.transport = (
            Mesh(one, other) for one, other in zip(moves, meshes, strict=True)
        )

    @staticmethod
    def over_time(parts: Sequence[tuple[Structure, float]]) -> Structure:
        """Combine the moves of successive parts of a time window.

        Parameters
        ----------
        parts : sequence of (Structure, float)
            Structures for the same terms and axes, and how long each is valid.

        Returns
        -------
        Structure
            Structure with average drift, diffusivity, and rates.
        """
        lengths: dict[int, float] = {}
        for structure, duration in parts:
            lengths[id(structure)] = lengths.get(id(structure), 0.0) + duration
        distinct = list({id(one): one for one, _ in parts}.values())
        if len(distinct) == 1:
            return distinct[0]
        total = sum(lengths.values())
        table = RateTable.average(
            [one.table for one in distinct],
            [lengths[id(one)] / total for one in distinct],
        )
        return Structure(table, distinct[0])


class Rates:
    """Rates of some moves, and the matrices made of them.

    Parameters
    ----------
    mesh : Mesh
        The moves.
    parameters : Tensor
        Drift coefficients, and logarithms of the others.
    step : Step, optional
        Time step of the transport. Default is none: all moves happen at random times.
    slopes : bool, optional
        Whether derivatives are needed. Default is ``False``.
    absorbing : Tensor or None, optional
        States that nobody leaves. Default is ``None``.
    """

    def __init__(
        self,
        mesh: Mesh,
        parameters: Tensor,
        *,
        step: Step = _AT_RANDOM,
        slopes: bool = False,
        absorbing: Tensor | None = None,
    ) -> None:
        """Compute the rates.

        Parameters
        ----------
        mesh : Mesh
            The moves.
        parameters : Tensor
            Drift coefficients, and logarithms of the others.
        step : Step, optional
            Time step of the transport.
        slopes : bool, optional
            Whether derivatives are needed.
        absorbing : Tensor or None, optional
            States that nobody leaves.
        """
        self.mesh = mesh
        self.moves = mesh.moves
        self.size = self.moves.size
        rate, *derivative = self.moves.rates(parameters, step, slopes)
        if absorbing is not None:
            rate = torch.where(absorbing[self.moves.source], 0.0, rate)
        self.rate = rate
        self.leave = self._per_source(rate)
        self.top = float(self.leave.max()) if len(rate) else 0.0
        self.derivative = derivative[0] if slopes else None
        self.rounding = step.rounding
        self._made: dict[tuple[str, float], Tensor] = {}

    def _per_source(self, values: Tensor) -> Tensor:
        """Sum values over the moves that leave each state.

        Parameters
        ----------
        values : Tensor
            One value per move ``(..., moves)``.

        Returns
        -------
        Tensor
            One value per state ``(..., size)``.
        """
        result = values.new_zeros((*values.shape[:-1], self.size))
        return result.index_add_(-1, self.moves.source, values)

    def matrix(self, kind: str, step: float) -> Tensor:
        """Return ``I + step * Q`` for one direction of time, or its derivatives.

        Parameters
        ----------
        kind : {"forward", "backward", "slopes"}
            Matrix for densities, for functions, or derivatives of the first.
        step : float
            Time step, at most ``1 / top``.

        Returns
        -------
        Tensor
            Sparse matrix.
        """
        key = (kind, step)
        if key not in self._made:
            if kind == "slopes":
                assert self.derivative is not None, "derivatives were not requested"
                values = torch.cat(
                    [self.derivative, -self._per_source(self.derivative)], dim=1
                )
                self._made[key] = self.mesh.pattern("forward").matrix(step * values)
            else:
                stay = (1.0 - step * self.leave).clamp(min=0.0)
                values = torch.cat([step * self.rate, stay])
                self._made[key] = self.mesh.pattern(kind).matrix(values)
        return self._made[key]

    def exponential(
        self, values: Tensor, duration: float, kind: str, missing: float = _TAIL
    ) -> Tensor:
        """Apply the exponential of the rate matrix.

        Parameters
        ----------
        values : Tensor
            Density or function ``(size,)``.
        duration : float
            Time span.
        kind : {"forward", "backward"}
            Whether it is a density or a function.
        missing : float, optional
            Probability that the truncated sum may miss. Default is ``_TAIL``.

        Returns
        -------
        Tensor
            The result.
        """
        if self.top == 0 or duration == 0:
            return values
        matrix = self.matrix(kind, 1.0 / self.top)
        weights = _poisson_weights(self.top * duration, missing)
        term, total = values, weights[0] * values
        # One vector at a time: PyTorch multiplies a sparse matrix by a vector about ten
        # times faster than by a matrix with one column.
        for weight in weights[1:]:
            term = matrix @ term
            total.add_(term, alpha=weight)
        return total

    def exponential_with_slopes(
        self,
        density: Tensor,
        slopes: Tensor,
        duration: float,
        missing: float = _TAIL,
    ) -> tuple[Tensor, Tensor]:
        """Apply the exponential to a density and its derivatives.

        Parameters
        ----------
        density : Tensor
            Density ``(size,)``.
        slopes : Tensor
            Derivatives ``(k, size)``.
        duration : float
            Time span.
        missing : float, optional
            Probability that the truncated sum may miss. Default is ``_TAIL``.

        Returns
        -------
        tuple of Tensor
            Density and derivatives after that time.
        """
        if self.top == 0 or duration == 0:
            return density, slopes
        matrix = self.matrix("forward", 1.0 / self.top)
        change = self.matrix("slopes", 1.0 / self.top)
        weights = _poisson_weights(self.top * duration, missing)
        term, total = density, weights[0] * density
        slope_terms, slope_total = list(slopes), weights[0] * slopes
        for weight in weights[1:]:
            added = (change @ term).reshape(slopes.shape)
            term = matrix @ term
            total.add_(term, alpha=weight)
            for row in range(len(slope_terms)):
                slope_terms[row] = (matrix @ slope_terms[row]).add_(added[row])
                slope_total[row].add_(slope_terms[row], alpha=weight)
        return total, slope_total

    def stages(self, duration: float) -> int:
        """Return the number of stages in which everybody can cross its cells.

        Parameters
        ----------
        duration : float
            Time span.

        Returns
        -------
        int
            The number; 0 if nobody moves.
        """
        if not len(self.rate) or float(self.rate.max()) == 0:
            return 0
        crossed = duration * float(self.rate.max())
        return max(1, math.ceil((crossed + self.rounding) * (1 - 1e-12)))

    def _transport(self, duration: float, stage: int, kind: str) -> Tensor:
        """Return the matrix of one step of the transport, or its derivatives.

        Parameters
        ----------
        duration : float
            Length of the step.
        stage : int
            Number of the stage, from 0.
        kind : {"forward", "backward", "slopes"}
            Matrix for densities, for functions, or derivatives of the first.

        Returns
        -------
        Tensor
            Sparse matrix.
        """
        key = (f"{kind} {stage}", duration)
        if key in self._made:
            return self._made[key]
        crossed = self.rate * duration
        share, by_crossed = share_of_stage(crossed, stage, self.rounding)
        leave = self._per_source(share)
        # A step chosen for other coefficients may be a little too long.
        excess = leave.clamp(min=1.0)
        if kind == "slopes":
            assert self.derivative is not None, "derivatives were not requested"
            slope = self.derivative * duration * by_crossed
            source = self.moves.source
            if bool((leave > 1).any()):
                change = self._per_source(slope) * (leave > 1)
                slope = (slope - share * (change / excess)[:, source]) / excess[source]
            values = torch.cat([slope, -self._per_source(slope)], dim=1)
            self._made[key] = self.mesh.pattern("forward").matrix(values)
        else:
            stay = (1.0 - leave / excess).clamp(min=0.0)
            values = torch.cat([share / excess[self.moves.source], stay])
            self._made[key] = self.mesh.pattern(kind).matrix(values)
        return self._made[key]

    def move(self, values: Tensor, duration: float, stage: int, kind: str) -> Tensor:
        """Apply one stage of a step of the transport.

        Parameters
        ----------
        values : Tensor
            Density or function ``(size,)``.
        duration : float
            Length of the step.
        stage : int
            Number of the stage, from 0.
        kind : {"forward", "backward"}
            Whether it is a density or a function.

        Returns
        -------
        Tensor
            The result.
        """
        return self._transport(duration, stage, kind) @ values

    def move_with_slopes(
        self, density: Tensor, slopes: Tensor, duration: float, stage: int
    ) -> tuple[Tensor, Tensor]:
        """Apply one stage of the transport to a density and its derivatives.

        Parameters
        ----------
        density : Tensor
            Density ``(size,)``.
        slopes : Tensor
            Derivatives ``(k, size)``.
        duration : float
            Length of the step.
        stage : int
            Number of the stage, from 0.

        Returns
        -------
        tuple of Tensor
            Density and derivatives after the step.
        """
        matrix = self._transport(duration, stage, "forward")
        change = self._transport(duration, stage, "slopes") @ density
        moved = change.reshape(slopes.shape)
        for row in range(len(slopes)):
            moved[row].add_(matrix @ slopes[row])
        return matrix @ density, moved


class Propagator:
    """Densities and functions of the state, moved through time by fixed rates.

    Parameters
    ----------
    structure : Structure
        Moves on the grid.
    parameters : Tensor
        Drift coefficients, and logarithms of the others.
    window : Window or None, optional
        Time window of the drift. Default is ``None``, for the longest that is suitable.
    slopes : bool, optional
        Whether derivatives are needed. Default is ``False``.
    absorbing : Tensor or None, optional
        States that nobody leaves, as a boolean tensor ``(size,)``. Default is ``None``.
    """

    def __init__(
        self,
        structure: Structure,
        parameters: Tensor,
        *,
        window: Window | None = None,
        slopes: bool = False,
        absorbing: Tensor | None = None,
    ) -> None:
        """Store the moves and the parameters.

        Parameters
        ----------
        structure : Structure
            Moves on the grid.
        parameters : Tensor
            Drift coefficients, and logarithms of the others.
        window : Window or None, optional
            Time window of the drift.
        slopes : bool, optional
            Whether derivatives are needed.
        absorbing : Tensor or None, optional
            States that nobody leaves.
        """
        self.structure = structure
        self.parameters = parameters
        self.slopes = slopes
        self.absorbing = absorbing
        self.size = structure.table.size
        self.cycle = structure.table.cycle
        self._window = window
        self._made: dict[float, tuple[Rates, list[Rates]]] = {}

    @cached_property
    def window(self) -> Window:
        """Time window of the drift.

        Returns
        -------
        Window
            The window.
        """
        if self._window is not None:
            return self._window
        # Whether somebody has arrived is only looked at after every cell or step.
        cells = _CELLS if self.absorbing is None else 1
        return longest_window([self.structure], self.parameters, cells)

    @property
    def longest(self) -> float:
        """Length of a full time window; infinite without transport.

        Returns
        -------
        float
            The length.
        """
        return self.window.length

    @property
    def moving(self) -> bool:
        """Whether anything is transported.

        Returns
        -------
        bool
            Whether time steps are needed.
        """
        return math.isfinite(self.longest)

    def parts(self, window: float) -> tuple[Rates, list[Rates]]:
        """Return the rates for one time window.

        Parameters
        ----------
        window : float
            Length of the window.

        Returns
        -------
        tuple
            Rates of the random moves, and of the drift along each axis.
        """
        if window not in self._made:
            rest, *transport = (
                Rates(
                    mesh,
                    self.parameters,
                    step=Step(window / self.cycle, self.window.rounding),
                    slopes=self.slopes,
                    absorbing=self.absorbing,
                )
                for mesh in (self.structure.rest, *self.structure.transport)
            )
            self._made[window] = rest, [one for one in transport if one.top > 0]
        return self._made[window]

    @staticmethod
    def _stages(transport: list[Rates], step: float) -> list[tuple[Rates, int]]:
        """Return the stages of one step in order.

        Parameters
        ----------
        transport : list of Rates
            Rates of the drift along each axis.
        step : float
            Length of the step.

        Returns
        -------
        list of (Rates, int)
            Axis and number of the stage.
        """
        counts = [part.stages(step) for part in transport]
        if not counts:
            return []
        return [
            (part, stage)
            for stage in range(max(counts))
            for part, count in zip(transport, counts, strict=True)
            if stage < count
        ]

    def products(self, duration: float) -> float:
        """Return the approximate number of sparse products, which sets the cost.

        Parameters
        ----------
        duration : float
            Time span.

        Returns
        -------
        float
            The number.
        """
        if not self.moving:
            return self.parts(0.0)[0].top * duration
        window = min(self.longest, duration)
        rest, transport = self.parts(window)
        steps = self.cycle * duration / window if window > 0 else 0.0
        inner = rest.top * duration + 6 * (steps + 1) * (rest.top > 0)
        step = window / self.cycle
        return inner + steps * sum(part.stages(step) for part in transport)

    def run(self, values: Tensor, window: float, count: int, kind: str) -> Tensor:
        """Apply several time windows of the same length.

        Parameters
        ----------
        values : Tensor
            Density or function ``(size,)``.
        window : float
            Length of one window.
        count : int
            Number of windows.
        kind : {"forward", "backward"}
            Whether it is a density or a function of the state. The second is the exact
            transpose of the first.

        Returns
        -------
        Tensor
            The result.
        """
        if count == 0 or window == 0:
            return values
        rest, transport = self.parts(window)
        if not transport:
            return rest.exponential(values, window * count, kind)
        steps, step = self.cycle * count, window / self.cycle
        order = self._stages(transport, step)
        if kind == "backward" and self.cycle == 1:
            order = order[::-1]
        values = rest.exponential(values, step / 2, kind, _STEP_TAIL)
        for index in range(steps):
            for part, stage in order:
                values = part.move(values, step, stage, kind)
            if self.cycle == 2:
                order = order[::-1]
            pause = step if index + 1 < steps else step / 2
            values = rest.exponential(values, pause, kind, _STEP_TAIL)
        return values

    def run_with_slopes(
        self, density: Tensor, slopes: Tensor, window: float, count: int
    ) -> tuple[Tensor, Tensor]:
        """Apply several time windows to a density and its derivatives.

        Parameters
        ----------
        density : Tensor
            Density ``(size,)``.
        slopes : Tensor
            Derivatives with respect to the parameters ``(k, size)``.
        window : float
            Length of one window.
        count : int
            Number of windows.

        Returns
        -------
        tuple of Tensor
            Density and derivatives afterwards.
        """
        if count == 0 or window == 0:
            return density, slopes
        rest, transport = self.parts(window)
        mix = rest.exponential_with_slopes
        if not transport:
            return mix(density, slopes, window * count)
        steps, step = self.cycle * count, window / self.cycle
        order = self._stages(transport, step)
        density, slopes = mix(density, slopes, step / 2, _STEP_TAIL)
        for index in range(steps):
            for part, stage in order:
                density, slopes = part.move_with_slopes(density, slopes, step, stage)
            if self.cycle == 2:
                order = order[::-1]
            pause = step if index + 1 < steps else step / 2
            density, slopes = mix(density, slopes, pause, _STEP_TAIL)
        return density, slopes

    def first_step(self, values: Tensor) -> Tensor:
        """Return the expected value of a function after the first step of a window.

        Parameters
        ----------
        values : Tensor
            Function ``(size,)``.

        Returns
        -------
        Tensor
            Expected values, by the state at the beginning.
        """
        rest, transport = self.parts(self.longest)
        step = self.longest / self.cycle
        values = rest.exponential(values, step / 2, "backward", _STEP_TAIL)
        for part, stage in self._stages(transport, step)[::-1]:
            values = part.move(values, step, stage, "backward")
        return rest.exponential(values, step / 2, "backward", _STEP_TAIL)

    def links(self) -> tuple[Tensor, Tensor]:
        """Return all pairs of states between which somebody can move directly.

        Returns
        -------
        tuple of Tensor
            States before and after.
        """
        rest, transport = self.parts(self.longest if self.moving else 0.0)
        source = [part.moves.source[part.rate > 0] for part in (rest, *transport)]
        target = [part.moves.target[part.rate > 0] for part in (rest, *transport)]
        return torch.cat(source), torch.cat(target)

    def functions(self, values: Tensor, duration: float) -> Tensor:
        """Return the expected value of a function after some time, for every start.

        This is the exact transpose of what :class:`Course` does to a density.

        Parameters
        ----------
        values : Tensor
            Function ``(size,)``.
        duration : float
            Time span.

        Returns
        -------
        Tensor
            Expected values, by the state at the beginning.
        """
        count, rest = split(duration, self.longest)
        values = self.run(values, rest, 1, "backward")
        return self.run(values, self.longest, count, "backward") if count else values


def longest_window(
    structures: Sequence[Structure], parameters: Tensor, cells: float = _CELLS
) -> Window:
    """Return the longest time window that suits several surroundings.

    Parameters
    ----------
    structures : sequence of Structure
        Moves in each of the surroundings.
    parameters : Tensor
        Drift coefficients, and logarithms of the others.
    cells : float, optional
        Largest number of cells that anybody may cross in a step. Default is ``_CELLS``.

    Returns
    -------
    Window
        The window.
    """
    step = longest_step([one.table for one in structures], parameters, cells)
    return Window(structures[0].table.cycle * step.time, step.rounding)


def split(duration: float, window: float) -> tuple[int, float]:
    """Divide a time span into full time windows and a rest.

    Parameters
    ----------
    duration : float
        Time span.
    window : float
        Length of a full window, which may be infinite.

    Returns
    -------
    tuple
        Number of full windows, and the time that is left.
    """
    if not math.isfinite(window):
        return 0, duration
    count = math.floor(duration / window * (1 + 1e-9))
    rest = duration - count * window
    return count, rest if rest > 1e-9 * duration else 0.0


class Course:
    """A density on its way through a series of times.

    Time windows start at the beginning and not at every time, because many short
    windows would blur more than few long ones. Every density is computed from the last
    full window before it, so it does not depend on the other times in the series.

    If the surroundings change a little within a window, their average is used. If the
    rates of the random moves change a lot, as for a door that opens, a new window
    begins.

    Parameters
    ----------
    parameters : Tensor
        Drift coefficients, and logarithms of the others.
    window : Window
        Full time window.
    density : Tensor
        Density at the beginning ``(size,)``.
    slopes : bool, optional
        Whether derivatives are wanted. Default is ``False``.
    """

    def __init__(
        self,
        parameters: Tensor,
        window: Window,
        density: Tensor,
        *,
        slopes: bool = False,
    ) -> None:
        """Store the beginning.

        Parameters
        ----------
        parameters : Tensor
            Drift coefficients, and logarithms of the others.
        window : Window
            Full time window.
        density : Tensor
            Density at the beginning ``(size,)``.
        slopes : bool, optional
            Whether derivatives are wanted.
        """
        self.parameters, self.window, self.slopes = parameters, window, slopes
        count = len(parameters) if slopes else 0
        zeros = torch.zeros((count, len(density)), dtype=torch.float64)
        self._base = (density, zeros)
        self._since: list[tuple[Structure, float]] = []
        self._propagators: dict[int, Propagator] = {}
        self._rates: dict[int, Tensor] = {}

    def advance(self, structure: Structure, duration: float) -> tuple[Tensor, Tensor]:
        """Go on to the next time.

        Parameters
        ----------
        structure : Structure
            Moves until then.
        duration : float
            Time since the last one.

        Returns
        -------
        tuple of Tensor
            Density ``(size,)`` and derivatives ``(k, size)``, without rows if they are
            not wanted.
        """
        if not math.isfinite(self.window.length):
            self._base = self._run([(structure, duration)], duration, 1)
            return self._base
        if self._since and self._changed(self._since[-1][0], structure):
            rest = sum(length for _, length in self._since)
            self._base = self._run(self._since, rest, 1)
            self._since = []
        self._since.append((structure, duration))
        if all(one is structure for one, _ in self._since):
            total = sum(length for _, length in self._since)
            count, rest = split(total, self.window.length)
            if count:
                self._base = self._run([(structure, 1.0)], self.window.length, count)
            self._since = [(structure, rest)] if rest else []
        else:
            length = self.window.length
            while True:
                total = sum(length for _, length in self._since)
                if split(total, self.window.length)[0] == 0:
                    break
                self._base = self._run(self._take(length), length, 1)
        rest = sum(length for _, length in self._since)
        return self._run(self._since, rest, 1) if rest else self._base

    def _changed(self, before: Structure, after: Structure) -> bool:
        """Return whether the random moves change too much to be averaged.

        Parameters
        ----------
        before, after : Structure
            Moves in successive surroundings.

        Returns
        -------
        bool
            Whether a new window has to begin.
        """
        if before is after:
            return False
        for one in (before, after):
            if id(one) not in self._rates:
                self._rates[id(one)] = one.table.pace(self.parameters).rates
        change = self._rates[id(after)] - self._rates[id(before)]
        step = self.window.length / before.table.cycle
        return bool(change.abs().sum(0).max() * step > _JUMP) if len(change) else False

    def _take(self, duration: float) -> list[tuple[Structure, float]]:
        """Remove the first part of the time since the last full window.

        Parameters
        ----------
        duration : float
            Length of the part.

        Returns
        -------
        list of (Structure, float)
            Moves in that part.
        """
        taken, left = [], duration
        while self._since and left > 1e-9 * duration:
            structure, length = self._since.pop(0)
            used = min(length, left)
            taken.append((structure, used))
            left -= used
            if length - used > 1e-9 * duration:
                self._since.insert(0, (structure, length - used))
        return taken

    def _run(
        self, parts: list[tuple[Structure, float]], window: float, count: int
    ) -> tuple[Tensor, Tensor]:
        """Apply time windows to the density at the last full window.

        Parameters
        ----------
        parts : list of (Structure, float)
            Moves in the window, and how long each is valid.
        window : float
            Length of one window.
        count : int
            Number of windows.

        Returns
        -------
        tuple of Tensor
            Density and derivatives afterwards.
        """
        structure = Structure.over_time(parts)
        propagator = self._propagators.get(id(structure))
        if propagator is None:
            propagator = Propagator(
                structure, self.parameters, window=self.window, slopes=self.slopes
            )
            if len({id(one) for one, _ in parts}) == 1:
                self._propagators[id(structure)] = propagator
        density, slopes = self._base
        if self.slopes:
            return propagator.run_with_slopes(density, slopes, window, count)
        return propagator.run(density, window, count, "forward"), slopes
