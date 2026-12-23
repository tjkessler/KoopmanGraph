"""Counts of individuals over time, and the grid they belong to."""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

import torch
from torch import Tensor
from torch_geometric.data import Data

from koopman_graph.data import GraphSnapshotSequence
from koopman_graph.density.grid import (
    CellGroups,
    DensityGrid,
    FieldLike,
    HalvedGrid,
    as_double,
    neighbors,
)

__all__ = ["DensityRecording"]


@dataclass(frozen=True)
class View:
    """What one snapshot shows.

    Attributes
    ----------
    cells : CellGroups
        Which states are counted together. The last group holds all states that nobody
        watched.
    watched : Tensor
        Which counts are known, as a boolean tensor ``(groups,)``. The last one is
        known if everybody in the other cells was counted.
    counts : Tensor
        Number of individuals ``(groups,)``.
    """

    cells: CellGroups
    watched: Tensor
    counts: Tensor


class DensityRecording:
    """Head counts per cell at several times.

    The counts need not show everything the grid describes. Axes may be missing, cells
    may be merged, and some cells may not be watched at some times. The first snapshot
    fixes where the individuals start; the later ones are what a model explains. A
    single snapshot is enough to start a forecast.

    Parameters
    ----------
    counts : Tensor
        Number of individuals ``(snapshots, *observed cells)``. NaN marks a cell that
        nobody watched at that time.
    times : sequence of float or Tensor
        Time of every snapshot, increasing.
    grid : DensityGrid or sequence of DensityGrid
        The grid. If the surroundings change, give one grid per interval between
        snapshots. They must have the same axes.
    axes : sequence of str or None, optional
        Axes of the counts, in order. Default is ``None``, which means all axes of the
        grid.
    groups : mapping of str or tuple of str to sequence of int or None, optional
        For an axis whose cells are merged in the counts, the position in the counts of
        every cell of the grid. ``{"kind": [0, 0, 1]}`` counts the first two kinds
        together. Several axes can be merged into one dimension of the counts:
        ``{("x", "y"): room}`` is for one counter per room, where ``room`` has the
        number of the room for every cell of the map. Default is ``None``.
    start : Tensor or None, optional
        Density at the first snapshot, with the shape of the grid. Any total will do.
        Default is ``None``: it is taken from the first counts.
    start_weights : field or None, optional
        How the individuals counted together in the first snapshot are spread over the
        states that the counts cannot tell apart. Default is ``None``, which means
        evenly. ``lambda s: s.where(kind="new")`` puts all of them into one category.
        Cells where the weights are zero need not be watched in the first snapshot.
    population : float or None, optional
        Number of individuals, if some are overlooked. It matters for standard errors
        and the goodness of fit, because overlooked individuals also hide where the
        crowd started. It is a number of individuals, like the counts, and not a
        concentration. Default is ``None``: everybody was counted if the totals are
        constant, and otherwise it is estimated from how much they vary.
    complete : bool, optional
        Whether everybody in a watched cell is counted. Then whoever is missing from a
        count is known to be somewhere else, and a fit also learns from how the totals
        change, for example how fast individuals leave. If some were not in a watched
        cell in the first snapshot, give a ``start`` and the ``population``. Default is
        ``False``: only the shares between the watched cells count.

    Attributes
    ----------
    times : Tensor
        Double-precision times.
    grids : tuple of DensityGrid
        One grid per interval.
    durations : list of float
        Length of every interval.
    axes : tuple of str
        Axes of the counts.
    start : Tensor
        Density at the first snapshot, with the shape of the grid and total 1.
    population : float or None
        Number of individuals, if it is known.
    complete : bool
        Whether everybody in a watched cell is counted.

    Examples
    --------
    Ten individuals in three cells, counted twice:

    >>> import torch
    >>> from koopman_graph.density import DensityAxis, DensityGrid, DensityRecording
    >>> grid = DensityGrid([DensityAxis("x", 3), DensityAxis.angle("heading", 4)])
    >>> counts = torch.tensor([[10.0, 0.0, 0.0], [4.0, 6.0, 0.0]])
    >>> recording = DensityRecording(counts, [0.0, 1.0], grid, axes=["x"])
    >>> recording.start[0]
    tensor([0.2500, 0.2500, 0.2500, 0.2500], dtype=torch.float64)
    """

    def __init__(
        self,
        counts: Tensor,
        times: Sequence[float] | Tensor,
        grid: DensityGrid | Sequence[DensityGrid],
        *,
        axes: Sequence[str] | None = None,
        groups: Mapping[str | tuple[str, ...], Sequence[int] | Tensor] | None = None,
        start: Tensor | None = None,
        start_weights: FieldLike | None = None,
        population: float | None = None,
        complete: bool = False,
    ) -> None:
        """Check the counts and find the density at the start.

        Parameters
        ----------
        counts : Tensor
            Number of individuals ``(snapshots, *observed cells)``.
        times : sequence of float or Tensor
            Time of every snapshot.
        grid : DensityGrid or sequence of DensityGrid
            The grid, or one per interval.
        axes : sequence of str or None, optional
            Axes of the counts.
        groups : mapping of str to sequence of int or None, optional
            Merged cells along observed axes.
        start : Tensor or None, optional
            Density at the first snapshot.
        start_weights : field or None, optional
            Spread over states that the counts cannot tell apart.
        population : float or None, optional
            Number of individuals, if some are overlooked.
        complete : bool, optional
            Whether everybody in a watched cell is counted.

        Raises
        ------
        ValueError
            If shapes, times, or counts are invalid, or the start cannot be determined.
        """
        self.times = check_times(times, minimum=1)
        self.durations = intervals(self.times)
        self.grids = expand_grids(grid, len(self.durations))
        first = self.grids[0]
        self.axes = (
            tuple(axis.name for axis in first.axes)
            if axes is None
            else ((axes,) if isinstance(axes, str) else tuple(axes))
        )
        self._cells: CellGroups = first._groups(self.axes, groups)
        counts = as_double(counts)
        expected = (len(self.times), *self._cells.shape)
        if tuple(counts.shape) != expected:
            msg = (
                f"counts must have shape {expected}, one snapshot per time and one "
                f"dimension per axis in {self.axes}, got {tuple(counts.shape)}"
            )
            raise ValueError(msg)
        self._counts = counts
        flat = counts.reshape(len(counts), -1)
        self._watched = ~torch.isnan(flat)
        self._flat_counts = torch.where(self._watched, flat, 0.0)
        if bool((self._flat_counts < 0).any()) or bool(
            torch.isinf(self._flat_counts).any()
        ):
            raise ValueError("counts must be finite and not negative")
        self._reachable = torch.stack(
            [
                self._cells.total(one.free.reshape(-1).to(torch.float64)) > 0
                for one in self.grids
            ]
        )
        after = self._reachable[[0, *range(len(self.times) - 1)]]
        misplaced = float(self._flat_counts[~after].sum())
        if misplaced > 0:
            msg = (
                f"{misplaced:g} individuals were counted in blocked cells; correct the "
                "grid, or count them in the nearest free cell with "
                "grid.count(..., nearest=True)"
            )
            raise ValueError(msg)
        most = float(self.totals.max()) * (1 - 1e-9)  # sums have rounding errors
        if population is not None and not most <= population < float("inf"):
            msg = (
                "population must be finite and at least the largest total, got "
                f"{population}"
            )
            raise ValueError(msg)
        self.population = None if population is None else float(population)
        self.complete = bool(complete)
        self._views: dict[int, View] = {}
        self._counted_start = start is None
        if start is None:
            self.start = self._start_from_counts(start_weights)
        elif start_weights is not None:
            raise ValueError("give either start or start_weights, not both")
        else:
            self.start = check_density(start, first, "start")
        if self.complete:
            self._check_complete()

    def _check_complete(self) -> None:
        """Find the number of individuals and check that nobody was overlooked.

        Raises
        ------
        ValueError
            If the first snapshot, the start, and the population do not agree, or if
            individuals are missing or added later on.
        """
        cells = self._cells.total(self.start.reshape(-1))
        share = float(cells[self._watched[0]].sum())
        first = float(self.totals[0])
        if self.population is None:
            if share < 1 - 1e-9:
                msg = (
                    "some individuals started in cells that nobody watched, so the "
                    "first snapshot does not tell how many there are; pass the "
                    "population"
                )
                raise ValueError(msg)
            self.population = first
        expected = self.population * share
        # A given start says where individuals are likely to be, not where they are.
        chance = 0.0 if self._counted_start else (expected * (1 - share)) ** 0.5
        if abs(first - expected) > 5 * chance + 1e-6 * self.population:
            msg = (
                f"the first snapshot shows {first:g} individuals, but {expected:g} are "
                f"expected there out of a population of {self.population:g}. If some "
                "were overlooked, the counts are not complete; if some were somewhere "
                "else, give the density at that time as start"
            )
            raise ValueError(msg)
        if float(self.totals.max()) > self.population * (1 + 1e-9):
            msg = (
                "a later snapshot shows more individuals than there were at first; if "
                "some were overlooked then, the counts are not complete"
            )
            raise ValueError(msg)
        for snapshot in range(1, len(self.times)):
            self.view(snapshot)

    def __repr__(self) -> str:
        """Describe the recording.

        Returns
        -------
        str
            Number of snapshots, time span, and axes.
        """
        return (
            f"DensityRecording({len(self.times)} snapshots from {self.times[0]:g} to "
            f"{self.times[-1]:g}, counts over {', '.join(self.axes)})"
        )

    @property
    def counts(self) -> Tensor:
        """Counts in double precision ``(snapshots, *observed cells)``.

        Returns
        -------
        Tensor
            A copy.
        """
        return self._counts.clone()

    @property
    def totals(self) -> Tensor:
        """Number of individuals counted in every snapshot.

        Returns
        -------
        Tensor
            Counts ``(snapshots,)``.
        """
        return self._flat_counts.sum(dim=1)

    def shares(self) -> Tensor:
        """Return the counts divided by the total of their snapshot.

        Returns
        -------
        Tensor
            Shares with the shape of the counts; NaN in cells that were not watched and
            in snapshots without individuals.
        """
        totals = self.totals.reshape(-1, *([1] * len(self._cells.shape)))
        return self._counts / totals

    def to_sequence(self) -> GraphSnapshotSequence:
        """Return the shares as snapshots of a graph, for the other models.

        Every observed cell is a node with one feature, its share of the individuals.
        Neighboring cells are joined by an edge in both directions. Blocked cells stay
        in the graph without edges. Use it to fit, for example,
        :class:`~koopman_graph.baselines.GraphDMDBaseline` to the same data.

        Returns
        -------
        GraphSnapshotSequence
            One snapshot per time.

        Raises
        ------
        ValueError
            If a cell was not watched, a snapshot is empty, or the grid changes.
        """
        if not bool(self._watched.all()) or not bool((self.totals > 0).all()):
            raise ValueError("every cell must be watched in every snapshot")
        grid = self.grids[0]
        if any(other is not grid for other in self.grids):
            raise ValueError("the grid must stay the same over the recording")
        state = torch.arange(grid.size).reshape(grid.shape)
        free = grid.free.reshape(-1)
        pairs = []
        for name in self.axes:
            position = grid._position(name)
            here, there = neighbors(state, position, grid.axes[position])
            both = free[here] & free[there]
            ends = torch.stack([here[both], there[both]])
            pairs.append(self._cells.index[ends])
        edges = torch.cat(pairs, dim=1)
        edges = torch.cat([edges, edges.flip(0)], dim=1)
        edges = torch.unique(edges[:, edges[0] != edges[1]], dim=1)
        shares = self.shares().reshape(len(self.times), -1, 1)
        return GraphSnapshotSequence(
            [Data(x=share, edge_index=edges) for share in shares],
            timestamps=self.times,
        )

    def view(self, snapshot: int) -> View:
        """Return what a snapshot shows.

        Parameters
        ----------
        snapshot : int
            Position of the snapshot. The first one shares the grid of the interval that
            it begins.

        Returns
        -------
        View
            Counts and the states behind them. There is one more count than observed
            cells, for those who are somewhere else.
        """
        if snapshot not in self._views:
            interval = max(snapshot - 1, 0)
            size = self._cells.size
            watched = self._watched[snapshot]
            index = self._cells.index
            if not bool(watched.all()):
                index = torch.where(watched[index], index, size)
            free = self.grids[interval].free.reshape(-1)
            elsewhere = self.complete and bool((free & (index == size)).any())
            missing = 0.0
            if self.complete and self.population is not None:
                missing = self.population - float(self._flat_counts[snapshot].sum())
            if missing > 1e-6 * max(self.population or 0.0, 1.0) and not elsewhere:
                msg = (
                    f"{missing:g} individuals are missing in snapshot {snapshot}, but "
                    "every cell was watched; if some were overlooked, the counts are "
                    "not complete"
                )
                raise ValueError(msg)
            missing = max(missing, 0.0) if elsewhere else 0.0  # not a rounding error
            known = watched & self._reachable[interval]
            self._views[snapshot] = View(
                CellGroups((("everywhere",),), (size + 1,), index),
                torch.cat([known, torch.tensor([elsewhere])]),
                torch.cat(
                    [
                        self._flat_counts[snapshot],
                        torch.tensor([missing], dtype=torch.float64),
                    ]
                ),
            )
        return self._views[snapshot]

    @property
    def informative(self) -> float:
        """Number of individuals that the snapshots after the first tell about.

        Returns
        -------
        float
            The sum over these snapshots.
        """
        later = range(1, len(self.times))
        return sum(float(self.view(one).counts.sum()) for one in later)

    def halved(self) -> DensityRecording:
        """Return the recording on a grid whose cells are half as wide.

        Returns
        -------
        DensityRecording
            The same counts, start, and surroundings. Half as wide cells are counted
            together.
        """
        made = {id(grid): HalvedGrid(grid) for grid in self.grids}
        result = copy.copy(self)
        result.grids = tuple(made[id(grid)] for grid in self.grids)
        first = made[id(self.grids[0])]
        start = first.spread(self.start)
        result.start = start / start.sum()
        index = first.spread(self._cells.index.reshape(self.grids[0].shape))
        result._cells = replace(self._cells, index=index.reshape(-1))
        result._views = {}
        return result

    def _start_from_counts(self, weights: FieldLike | None) -> Tensor:
        """Spread the first counts over the states they stand for.

        Parameters
        ----------
        weights : field or None
            Relative weight of the states in one group.

        Returns
        -------
        Tensor
            Density with the shape of the grid.

        Raises
        ------
        ValueError
            If the first snapshot is incomplete or empty, or the weights leave no state
            for some individuals.
        """
        grid = self.grids[0]
        weight = (
            grid.free.to(torch.float64)
            if weights is None
            else grid.evaluate(weights, "start_weights")
        )
        weight = torch.where(grid.free, weight, 0.0).reshape(-1)
        if bool((weight < 0).any()):
            raise ValueError("start_weights must not be negative")
        total = self._cells.total(weight)
        if bool((~self._watched[0] & (total > 0)).any()):
            msg = (
                "some cells were not watched in the first snapshot; give the density "
                "at that time as start, or start_weights that are zero in these cells"
            )
            raise ValueError(msg)
        first = self._flat_counts[0]
        if not float(first.sum()) > 0:
            raise ValueError("the first snapshot must contain individuals")
        if bool(((total == 0) & (first > 0)).any()):
            raise ValueError("start_weights leave no state for some individuals")
        per_state = first / torch.where(total > 0, total, 1.0)
        density = weight * per_state[self._cells.index]
        return (density / density.sum()).reshape(grid.shape)


def check_times(times: Sequence[float] | Tensor, *, minimum: int) -> Tensor:
    """Return times in double precision after a check.

    Parameters
    ----------
    times : sequence of float or Tensor
        Times.
    minimum : int
        Smallest number of times.

    Returns
    -------
    Tensor
        Times ``(n,)``.

    Raises
    ------
    ValueError
        If there are too few, or they do not increase.
    """
    result = as_double(times)
    if result.ndim != 1 or len(result) < minimum:
        msg = f"times must be a list of at least {minimum}, got {tuple(result.shape)}"
        raise ValueError(msg)
    if not bool(torch.isfinite(result).all()) or bool((result.diff() <= 0).any()):
        raise ValueError("times must be finite and increase")
    return result


def intervals(times: Tensor) -> list[float]:
    """Return the time between successive times, with equal ones exactly equal.

    Times often come in single precision, where equal steps differ in the last digits.
    Making them equal lets the matrices of one step serve for all.

    Parameters
    ----------
    times : Tensor
        Increasing times ``(n,)``.

    Returns
    -------
    list of float
        Differences ``(n - 1,)``.
    """
    result: list[float] = []
    for duration in times.diff().tolist():
        same = [one for one in result[-8:] if abs(one - duration) <= 1e-6 * duration]
        result.append(same[0] if same else duration)
    return result


def expand_grids(
    grid: DensityGrid | Sequence[DensityGrid], intervals: int
) -> tuple[DensityGrid, ...]:
    """Return one grid for every interval between times.

    Parameters
    ----------
    grid : DensityGrid or sequence of DensityGrid
        One grid for all intervals, or one for each.
    intervals : int
        Number of intervals.

    Returns
    -------
    tuple of DensityGrid
        One grid per interval, and at least one.

    Raises
    ------
    ValueError
        If their number is wrong or their axes differ.
    """
    if isinstance(grid, DensityGrid):
        return (grid,) * max(intervals, 1)
    grids = tuple(grid)
    if len(grids) != intervals:
        msg = f"give one grid per interval: {intervals}, got {len(grids)}"
        raise ValueError(msg)
    if any(other.axes != grids[0].axes for other in grids):
        raise ValueError("all grids must have the same axes")
    return grids


def check_density(density: Tensor, grid: DensityGrid, name: str) -> Tensor:
    """Return a density with total 1 after a check.

    Parameters
    ----------
    density : Tensor
        Nonnegative values with the shape of the grid.
    grid : DensityGrid
        The grid.
    name : str
        Name used in error messages.

    Returns
    -------
    Tensor
        Double-precision density with the shape of the grid.

    Raises
    ------
    ValueError
        If the shape is wrong, a value is negative or not finite, everything is zero, or
        a blocked cell is occupied.
    """
    flat = grid._flat(density, name)
    if flat.ndim != 1:
        raise ValueError(f"{name} must be one density with shape {grid.shape}")
    if not bool(torch.isfinite(flat).all()) or bool((flat < 0).any()):
        raise ValueError(f"{name} must be finite and not negative")
    if not float(flat.sum()) > 0:
        raise ValueError(f"{name} must not be zero everywhere")
    if bool((flat[~grid.free.reshape(-1)] > 0).any()):
        raise ValueError(f"{name} must be zero in blocked cells")
    return (flat / flat.sum()).reshape(grid.shape)
