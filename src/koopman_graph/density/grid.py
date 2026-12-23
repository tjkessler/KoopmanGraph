"""Axes and cells of a density, with what is known about each place.

A :class:`DensityGrid` divides everything that describes one individual, such as its
position, heading, or type, into cells. A density gives the share of individuals in
every cell. Fields attach known properties to the cells, for example the height of the
terrain, and blocked cells are places nobody can enter.
"""

from __future__ import annotations

import math
import operator
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace

import numpy as np
import torch
from torch import Tensor

__all__ = ["DensityAxis", "DensityGrid", "FieldLike", "GridStates"]


@dataclass(frozen=True)
class DensityAxis:
    """One axis of a density grid, divided into cells of equal width.

    Use :meth:`angle` for a direction and :meth:`categories` for a property without
    distances, such as a type or a status.

    Parameters
    ----------
    name : str
        Name of the axis, a valid Python identifier.
    cells : int
        Number of cells.
    lower, upper : float, optional
        Ends of the axis. Default is ``0.0`` and ``1.0``.
    periodic : bool, optional
        Whether the last cell is next to the first. Otherwise both ends are walls.
        Default is ``False``.
    labels : tuple of str or None, optional
        Names of the cells, for an axis without distances. Default is ``None``.
    """

    name: str
    cells: int
    lower: float = 0.0
    upper: float = 1.0
    periodic: bool = False
    labels: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        """Check the settings.

        Raises
        ------
        ValueError
            If a setting is invalid.
        """
        if not isinstance(self.name, str) or not self.name.isidentifier():
            msg = f"an axis name must be a valid identifier, got {self.name!r}"
            raise ValueError(msg)
        try:
            object.__setattr__(self, "cells", operator.index(self.cells))
        except TypeError:
            msg = f"cells of axis {self.name!r} must be an int, got {self.cells!r}"
            raise ValueError(msg) from None
        if self.cells < 1:
            msg = f"axis {self.name!r} needs at least one cell, got {self.cells}"
            raise ValueError(msg)
        if not (math.isfinite(self.lower) and math.isfinite(self.upper)):
            msg = f"the ends of axis {self.name!r} must be finite"
            raise ValueError(msg)
        if self.upper <= self.lower:
            msg = (
                f"axis {self.name!r} must end above its start, "
                f"got {self.lower} to {self.upper}"
            )
            raise ValueError(msg)
        if self.labels is not None and (
            len(self.labels) != self.cells or len(set(self.labels)) != self.cells
        ):
            msg = f"axis {self.name!r} needs one distinct label per cell"
            raise ValueError(msg)

    @classmethod
    def angle(cls, name: str, cells: int) -> DensityAxis:
        """Create a periodic axis for a direction in radians.

        The first cell is centered on 0, the next on ``2 * pi / cells``, and so on.

        Parameters
        ----------
        name : str
            Name of the axis.
        cells : int
            Number of directions.

        Returns
        -------
        DensityAxis
            The axis.
        """
        half = math.pi / max(cells, 1)
        return cls(name, cells, -half, 2 * math.pi - half, periodic=True)

    @classmethod
    def categories(cls, name: str, labels: Sequence[str]) -> DensityAxis:
        """Create an axis for a property without distances, such as a type.

        Individuals change category only through a
        :class:`~koopman_graph.density.Switch`.

        Parameters
        ----------
        name : str
            Name of the axis.
        labels : sequence of str
            Names of the categories.

        Returns
        -------
        DensityAxis
            The axis.
        """
        labels = (labels,) if isinstance(labels, str) else tuple(labels)
        return cls(name, len(labels), 0.0, float(max(len(labels), 1)), labels=labels)

    @property
    def width(self) -> float:
        """Width of one cell.

        Returns
        -------
        float
            The width.
        """
        return (self.upper - self.lower) / self.cells

    @property
    def centers(self) -> Tensor:
        """Centers of the cells; indices for an axis with labels.

        Returns
        -------
        Tensor
            Double-precision values ``(cells,)``.
        """
        index = torch.arange(self.cells, dtype=torch.float64)
        return index if self.labels else self.lower + (index + 0.5) * self.width

    def index(self, label: str) -> int:
        """Return the position of a label.

        Parameters
        ----------
        label : str
            Name of a category.

        Returns
        -------
        int
            Index of the cell.

        Raises
        ------
        ValueError
            If the axis has no such label.
        """
        if self.labels is None or label not in self.labels:
            known = "no labels" if self.labels is None else ", ".join(self.labels)
            msg = f"axis {self.name!r} has no label {label!r}; it has: {known}"
            raise ValueError(msg)
        return self.labels.index(label)

    def numbers(self, values: Tensor | Sequence) -> Tensor:
        """Return coordinates as numbers, with the positions of labels.

        Parameters
        ----------
        values : Tensor or sequence
            Coordinates, or labels.

        Returns
        -------
        Tensor
            Double-precision numbers.
        """
        if self.labels and not isinstance(values, Tensor):
            array = np.asarray(values)
            if array.dtype.kind in "OSTU":
                array = np.asarray(values, dtype=object)  # keeps gaps between labels
                missing = np.array([is_missing(one) for one in array.flat], dtype=bool)
                present = array.reshape(-1)[~missing]
                if all(isinstance(one, str) for one in present):
                    names, place = np.unique(present.astype(str), return_inverse=True)
                    index = [float(self.index(str(name))) for name in names]
                    present = np.array(index, dtype=np.float64)[place]
                numbers = np.full(array.size, np.nan)
                numbers[~missing] = present.astype(np.float64)
                return as_double(numbers.reshape(array.shape))
        return as_double(values)

    def locate(self, values: Tensor) -> Tensor:
        """Return the cell that contains each value.

        Parameters
        ----------
        values : Tensor
            Positions along the axis, or indices for an axis with labels. NaN marks an
            individual that was not seen.

        Returns
        -------
        Tensor
            Cell indices of the same shape, ``-1`` where the value is NaN.

        Raises
        ------
        ValueError
            If a value lies outside the axis.
        """
        values = as_double(values)
        missing = torch.isnan(values)
        if self.labels:
            cell = torch.where(missing, 0.0, values)
            valid = (cell == cell.floor()) & (cell >= 0) & (cell < self.cells)
        else:
            length = self.upper - self.lower
            offset = torch.where(missing, 0.0, values - self.lower)
            if self.periodic:
                offset = torch.remainder(offset, length)
                valid = torch.isfinite(offset)
            else:
                valid = (offset >= 0) & (offset <= length)
            cell = (offset / self.width).floor().clamp(0, self.cells - 1)
        if not bool(valid.all()):
            wrong = int((~valid).sum())
            limits = "a category index" if self.labels else f"{self.lower:g} to "
            limits += "" if self.labels else f"{self.upper:g}"
            msg = (
                f"{wrong} values are outside axis {self.name!r} ({limits}). The ends "
                "of an axis are walls, so it must be long enough for everybody. NaN "
                "marks an individual that was overlooked by chance"
            )
            raise ValueError(msg)
        return torch.where(missing, -1, cell.nan_to_num().to(torch.long))


class GridStates(Mapping[str, Tensor]):
    """Coordinates and fields of all cells, passed to the functions that you supply.

    ``states["x"]`` holds the centers of the cells along axis ``x``, and
    ``states["height"]`` a field of that name. All of them broadcast against each other,
    so ``states["height"] * torch.cos(states["heading"])`` works as written.

    Parameters
    ----------
    axes : sequence of DensityAxis
        Axes of the grid.
    """

    def __init__(self, axes: Sequence[DensityAxis]) -> None:
        """Compute the coordinates.

        Parameters
        ----------
        axes : sequence of DensityAxis
            Axes of the grid.
        """
        self._axes = {axis.name: axis for axis in axes}
        self._values: dict[str, Tensor] = {}
        for position, axis in enumerate(axes):
            shape = [1] * len(axes)
            shape[position] = axis.cells
            self._values[axis.name] = axis.centers.reshape(shape)

    def __getitem__(self, name: str) -> Tensor:
        """Return a coordinate or field.

        Parameters
        ----------
        name : str
            Name of an axis or field.

        Returns
        -------
        Tensor
            Values that broadcast to the shape of the grid.

        Raises
        ------
        KeyError
            If the name is unknown.
        """
        try:
            # A copy, so that a function cannot change the grid.
            return self._values[name].clone()
        except KeyError:
            msg = f"no axis or field {name!r}; the grid has: {', '.join(self._values)}"
            raise KeyError(msg) from None

    def __iter__(self) -> Iterator[str]:
        """Iterate over the names.

        Returns
        -------
        iterator of str
            Names of axes and fields.
        """
        return iter(self._values)

    def __len__(self) -> int:
        """Return the number of axes and fields.

        Returns
        -------
        int
            The number.
        """
        return len(self._values)

    def where(self, **labels: str | Sequence[str]) -> Tensor:
        """Return 1 in the cells with the given categories and 0 elsewhere.

        Parameters
        ----------
        **labels : str or sequence of str
            Accepted labels for each named axis, for example ``status="ashore"``.

        Returns
        -------
        Tensor
            Zeros and ones that broadcast to the shape of the grid.

        Raises
        ------
        ValueError
            If an axis or label does not exist, or no axis is given.
        """
        if not labels:
            raise ValueError("where needs at least one axis, such as status='ashore'")
        result = torch.ones((), dtype=torch.float64)
        for name, accepted in labels.items():
            if name not in self._axes:
                raise ValueError(f"the grid has no axis {name!r}")
            accepted = (accepted,) if isinstance(accepted, str) else accepted
            chosen = torch.zeros(self._axes[name].cells, dtype=torch.float64)
            for label in accepted:
                chosen[self._axes[name].index(label)] = 1.0
            result = result * chosen.reshape(self._values[name].shape)
        return result


def as_double(values: Tensor | Sequence[float] | float) -> Tensor:
    """Return values as a double-precision tensor on the CPU.

    Lists are converted without passing through single precision.

    Parameters
    ----------
    values : Tensor, sequence of float, or float
        Numbers.

    Returns
    -------
    Tensor
        A copy of the numbers, without a gradient.
    """
    if isinstance(values, Tensor):
        return values.detach().cpu().to(torch.float64, copy=True)
    return torch.tensor(np.asarray(values, dtype=np.float64))


def is_missing(value: object) -> bool:
    """Tell whether a table has no entry here: ``None``, NaN, or a gap of pandas.

    Parameters
    ----------
    value : object
        Entry of the table.

    Returns
    -------
    bool
        Whether the entry is missing.
    """
    if value is None:
        return True
    try:
        return bool(value != value)
    except TypeError:  # ``pandas.NA`` is neither equal nor unequal
        return True


def neighbors(state: Tensor, position: int, axis: DensityAxis) -> tuple[Tensor, Tensor]:
    """Return all pairs of neighboring states along an axis.

    Parameters
    ----------
    state : Tensor
        Index of every state, with the shape of the grid.
    position : int
        Position of the axis.
    axis : DensityAxis
        The axis. If it is periodic, its ends are neighbors.

    Returns
    -------
    tuple of Tensor
        Each state and the next one.
    """
    cells = state.shape[position]
    here = state.narrow(position, 0, cells - 1).reshape(-1)
    there = state.narrow(position, 1, cells - 1).reshape(-1)
    if axis.periodic and cells > 1:
        here = torch.cat([here, state.select(position, cells - 1).reshape(-1)])
        there = torch.cat([there, state.select(position, 0).reshape(-1)])
    return here, there


#: How to give one number per cell: a constant, the name of an axis or field, a function
#: of :class:`GridStates`, or a pair of axis names and a tensor over those axes.
FieldLike = (
    float | str | Callable[[GridStates], Tensor] | tuple[str | Sequence[str], Tensor]
)


@dataclass(frozen=True)
class CellGroups:
    """Which cells of a grid an observation cannot tell apart.

    Attributes
    ----------
    names : tuple of tuple of str
        Axes of every dimension of the counts; several if they are merged together.
    shape : tuple of int
        Shape of one snapshot of counts.
    index : Tensor
        Group of every state ``(size,)``, an index into the flattened counts.
    """

    names: tuple[tuple[str, ...], ...]
    shape: tuple[int, ...]
    index: Tensor

    @property
    def size(self) -> int:
        """Number of groups.

        Returns
        -------
        int
            The number.
        """
        return math.prod(self.shape)

    def total(self, values: Tensor) -> Tensor:
        """Sum over the states of every group.

        Parameters
        ----------
        values : Tensor
            One row per state, ``(size,)`` or ``(size, k)``.

        Returns
        -------
        Tensor
            One row per group.
        """
        result = values.new_zeros((self.size, *values.shape[1:]))
        return result.index_add_(0, self.index, values)


class DensityGrid:
    """A grid for densities over position and other properties.

    Parameters
    ----------
    axes : sequence of DensityAxis
        Axes of the grid. A density is a tensor with one dimension per axis.
    fields : mapping of str to field or None, optional
        Known properties of the cells, by name. Each is a constant, a function of
        :class:`GridStates`, or a pair such as ``(("x", "y"), tensor)``. Later fields
        may use earlier ones. Default is ``None``.
    blocked : field or None, optional
        Cells that nobody can enter, given like a field; nonzero means blocked. Default
        is ``None``.

    Attributes
    ----------
    axes : tuple of DensityAxis
        The axes.
    shape : tuple of int
        Number of cells along each axis.
    size : int
        Total number of cells.
    states : GridStates
        Coordinates and fields.
    free : Tensor
        Boolean tensor of the shape of the grid, ``False`` in blocked cells.

    Examples
    --------
    A square map with a wall that has a gap, and four headings:

    >>> import torch
    >>> from koopman_graph.density import DensityAxis, DensityGrid
    >>> grid = DensityGrid(
    ...     [DensityAxis("x", 4), DensityAxis("y", 4), DensityAxis.angle("heading", 4)],
    ...     blocked=lambda s: (s["x"] > 0.5) & (s["x"] < 0.75) & (s["y"] > 0.25),
    ... )
    >>> grid.shape, int(grid.free.sum())
    ((4, 4, 4), 52)
    >>> seen = grid.count({"x": torch.tensor([0.1, 0.1, 0.9]), "y": torch.zeros(3)})
    >>> seen[:, 0]
    tensor([2., 0., 0., 1.], dtype=torch.float64)
    """

    def __init__(
        self,
        axes: Sequence[DensityAxis],
        *,
        fields: Mapping[str, FieldLike] | None = None,
        blocked: FieldLike | None = None,
    ) -> None:
        """Create the grid and evaluate its fields.

        Parameters
        ----------
        axes : sequence of DensityAxis
            Axes of the grid.
        fields : mapping of str to field or None, optional
            Known properties of the cells.
        blocked : field or None, optional
            Cells that nobody can enter.

        Raises
        ------
        ValueError
            If names repeat, a field has the wrong shape or is not finite, or all cells
            are blocked.
        """
        self.axes = tuple(axes)
        names = [axis.name for axis in self.axes]
        if not names:
            raise ValueError("a grid needs at least one axis")
        if len(set(names)) != len(names):
            raise ValueError(f"axis names must be distinct, got {names}")
        self.shape = tuple(axis.cells for axis in self.axes)
        self.size = math.prod(self.shape)
        self.states = GridStates(self.axes)
        self.free = torch.ones(self.shape, dtype=torch.bool)
        self._fields = dict(fields or {})
        for name, field in self._fields.items():
            if name in self.states:
                raise ValueError(f"the name {name!r} is already in use")
            self.states._values[name] = self._broadcastable(field, name)
        if blocked is not None:
            self.free = self.evaluate(blocked, "blocked") == 0
            if not bool(self.free.any()):
                raise ValueError("all cells are blocked")
        for name in self._fields:
            self.evaluate(name, name)

    def __repr__(self) -> str:
        """Describe the grid.

        Returns
        -------
        str
            Axes and number of blocked cells.
        """
        axes = ", ".join(f"{axis.name}: {axis.cells}" for axis in self.axes)
        blocked = self.size - int(self.free.sum())
        return f"DensityGrid({axes}; {blocked} of {self.size} cells blocked)"

    def axis(self, name: str) -> DensityAxis:
        """Return an axis by name.

        Parameters
        ----------
        name : str
            Name of the axis.

        Returns
        -------
        DensityAxis
            The axis.

        Raises
        ------
        ValueError
            If there is no such axis.
        """
        return self.axes[self._position(name)]

    def evaluate(self, field: FieldLike, name: str = "field") -> Tensor:
        """Return one number for every cell.

        Parameters
        ----------
        field : field
            A constant, a name, a function of :class:`GridStates`, or a pair of axis
            names and a tensor.
        name : str, optional
            Name used in error messages. Default is ``"field"``.

        Returns
        -------
        Tensor
            Double-precision values with the shape of the grid.

        Raises
        ------
        ValueError
            If the shape does not fit, or a value in a free cell is not finite.
        """
        values = self._broadcastable(field, name).expand(self.shape)
        if not bool(torch.isfinite(values[self.free]).all()):
            raise ValueError(f"{name} must be finite in every free cell")
        return values

    def count(
        self, positions: Mapping[str, Tensor], *, nearest: bool = False
    ) -> Tensor:
        """Count individuals per cell.

        Parameters
        ----------
        positions : mapping of str to Tensor
            Positions along the observed axes, one tensor per axis, with shape
            ``(individuals,)`` or ``(snapshots, individuals)``. For an axis with labels,
            give the labels or their positions. NaN marks an individual that was not
            seen. Axes that you leave out count as not observed.
        nearest : bool, optional
            Whether individuals in a blocked cell are counted in the nearest free one.
            Useful if walls do not follow the edges of cells. Otherwise they are counted
            where they are, and :class:`~koopman_graph.density.DensityRecording` refuses
            the counts. Default is ``False``.

        Returns
        -------
        Tensor
            Counts with one dimension per given axis, in the order given, after the
            dimension of the snapshots if there is one.

        Raises
        ------
        ValueError
            If shapes differ, no axis is given, or a position is outside the grid.
        """
        if not positions:
            raise ValueError("count needs positions along at least one axis")
        axes = [self.axis(name) for name in positions]
        values = [
            axis.numbers(value)
            for axis, value in zip(axes, positions.values(), strict=True)
        ]
        shape = values[0].shape
        if len(shape) not in (1, 2) or any(value.shape != shape for value in values):
            shapes = [tuple(value.shape) for value in values]
            msg = (
                "positions must share the shape (individuals,) or "
                f"(snapshots, individuals), got {shapes}"
            )
            raise ValueError(msg)
        cell = torch.zeros(shape, dtype=torch.long)
        seen = torch.ones(shape, dtype=torch.bool)
        for axis, value in zip(axes, values, strict=True):
            index = axis.locate(value)
            seen &= index >= 0
            cell = cell * axis.cells + index.clamp(min=0)
        cells = tuple(axis.cells for axis in axes)
        size = math.prod(cells)
        if nearest:
            cell = self._nearest_free(tuple(positions), cells)[cell]
        rows = 1 if len(shape) == 1 else shape[0]
        offset = torch.arange(rows).reshape(-1, 1) * size
        flat = (cell.reshape(rows, -1) + offset)[seen.reshape(rows, -1)]
        counts = torch.bincount(flat, minlength=rows * size).to(torch.float64)
        return counts.reshape(cells if len(shape) == 1 else (rows, *cells))

    def observe(
        self,
        density: Tensor,
        axes: Sequence[str],
        *,
        groups: Mapping[str | tuple[str, ...], Sequence[int] | Tensor] | None = None,
    ) -> Tensor:
        """Sum a density over everything that is not observed.

        Parameters
        ----------
        density : Tensor
            One or more densities ``(..., *shape)``.
        axes : sequence of str
            Observed axes, in the order of the result.
        groups : mapping of str to sequence of int or None, optional
            For an observed axis, or several, the group of every cell, if the
            observation merges cells. See
            :class:`~koopman_graph.density.DensityRecording`. Default is ``None``.

        Returns
        -------
        Tensor
            Shares per observed cell, ``(..., *observed shape)``.

        Raises
        ------
        ValueError
            If the density does not have the shape of the grid.
        """
        cells = self._groups(axes, groups)
        flat = self._flat(density, "density")
        leading = flat.shape[:-1]
        total = cells.total(flat.reshape(-1, self.size).T).T
        return total.reshape(*leading, *cells.shape)

    def _nearest_free(self, names: tuple[str, ...], cells: tuple[int, ...]) -> Tensor:
        """Return the closest cell with a free state for every observed cell.

        Parameters
        ----------
        names : tuple of str
            Observed axes.
        cells : tuple of int
            Number of cells along each.

        Returns
        -------
        Tensor
            Index of a cell for every cell, over the flattened observed axes. Distances
            are counted in cells along the axes that have distances.
        """
        free = self._groups(names, None).total(self.free.reshape(-1).double()) > 0
        nearest = torch.where(free, torch.arange(len(free)), -1).reshape(cells)
        while bool((nearest < 0).any()):
            grown = nearest
            for position, name in enumerate(names):
                axis = self.axis(name)
                if axis.labels:
                    continue
                for shift in (1, -1):
                    moved = nearest.roll(shift, position)
                    if not axis.periodic:
                        end = 0 if shift == 1 else axis.cells - 1
                        moved = moved.index_fill(position, torch.tensor([end]), -1)
                    grown = torch.where(grown < 0, moved, grown)
            if torch.equal(grown, nearest):
                break  # no free cell in this category
            nearest = grown
        flat = nearest.reshape(-1)
        return torch.where(flat < 0, torch.arange(len(flat)), flat)

    def _position(self, name: str) -> int:
        """Return the position of an axis.

        Parameters
        ----------
        name : str
            Name of the axis.

        Returns
        -------
        int
            Its position in the shape.

        Raises
        ------
        ValueError
            If there is no such axis.
        """
        names = [axis.name for axis in self.axes]
        if name not in names:
            msg = f"the grid has no axis {name!r}; it has: {', '.join(names)}"
            raise ValueError(msg)
        return names.index(name)

    def _broadcastable(self, field: FieldLike, name: str) -> Tensor:
        """Evaluate a field without expanding it.

        Parameters
        ----------
        field : field
            The field.
        name : str
            Name used in error messages.

        Returns
        -------
        Tensor
            Values that broadcast to the shape of the grid.

        Raises
        ------
        ValueError
            If they do not.
        """
        if isinstance(field, str):
            values = self.states[field]
        elif isinstance(field, tuple):
            values = self._along(*field, name=name)
        elif callable(field):
            values = field(self.states)
        else:
            values = field
            if getattr(field, "ndim", 0) > 0 or isinstance(field, list):
                msg = (
                    f"give {name} as a pair of axis names and a tensor, for example "
                    f"(('x', 'y'), tensor), so that its dimensions are clear"
                )
                raise ValueError(msg)
        values = as_double(values)
        try:
            values.expand(self.shape)
        except RuntimeError:
            msg = (
                f"{name} has shape {tuple(values.shape)}, "
                f"which does not fit the grid {self.shape}"
            )
            raise ValueError(msg) from None
        return values

    def _along(self, axes: str | Sequence[str], values: Tensor, *, name: str) -> Tensor:
        """Arrange a tensor over some axes so that it broadcasts to the grid.

        Parameters
        ----------
        axes : str or sequence of str
            Axes of the tensor.
        values : Tensor
            One dimension per named axis.
        name : str
            Name used in error messages.

        Returns
        -------
        Tensor
            Values with one dimension per axis of the grid.

        Raises
        ------
        ValueError
            If the shape does not match the axes.
        """
        axes = (axes,) if isinstance(axes, str) else tuple(axes)
        values = as_double(values)
        positions = [self._position(axis) for axis in axes]
        expected = tuple(self.shape[position] for position in positions)
        if tuple(values.shape) != expected or len(set(axes)) != len(axes):
            msg = (
                f"{name} over {axes} must have shape {expected}, "
                f"got {tuple(values.shape)}"
            )
            raise ValueError(msg)
        order = sorted(range(len(axes)), key=positions.__getitem__)
        shape = [1] * len(self.shape)
        for position in positions:
            shape[position] = self.shape[position]
        return values.permute(order).reshape(shape)

    def _flat(self, density: Tensor, name: str) -> Tensor:
        """Check a density and flatten the dimensions of the grid.

        Parameters
        ----------
        density : Tensor
            Values ``(..., *shape)``.
        name : str
            Name used in error messages.

        Returns
        -------
        Tensor
            Double-precision values ``(..., size)``.

        Raises
        ------
        ValueError
            If the trailing shape is wrong.
        """
        density = as_double(density)
        dimensions = len(self.shape)
        if density.ndim < dimensions or density.shape[-dimensions:] != self.shape:
            msg = f"{name} must end in the grid shape {self.shape}, got "
            raise ValueError(msg + str(tuple(density.shape)))
        return density.reshape(*density.shape[: density.ndim - dimensions], self.size)

    def _groups(
        self,
        axes: Sequence[str],
        groups: Mapping[str | tuple[str, ...], Sequence[int] | Tensor] | None,
    ) -> CellGroups:
        """Assign every state to the count that contains it.

        Parameters
        ----------
        axes : sequence of str
            Observed axes.
        groups : mapping of str to sequence of int or None
            Merged cells along observed axes.

        Returns
        -------
        CellGroups
            The assignment.

        Raises
        ------
        ValueError
            If an axis is unknown or repeated, or a grouping is invalid.
        """
        if isinstance(axes, str):
            axes = (axes,)
        names = tuple(axes)
        if not names or len(set(names)) != len(names):
            raise ValueError(f"observed axes must be distinct, got {names}")
        given = {
            (key,) if isinstance(key, str) else tuple(key): value
            for key, value in (groups or {}).items()
        }
        index = torch.zeros(self.shape, dtype=torch.long)
        kept, sizes = [], []
        while names:
            key = next((key for key in given if names[: len(key)] == key), names[:1])
            positions = [self._position(name) for name in key]
            cells = tuple(self.shape[position] for position in positions)
            if key in given:
                merged = self._numbered(given.pop(key), key, cells)
            else:
                merged = torch.arange(cells[0])
            count = int(merged.max()) + 1
            shape = [1] * len(self.shape)
            for position in positions:
                shape[position] = self.shape[position]
            order = sorted(range(len(key)), key=positions.__getitem__)
            index = index * count + merged.permute(order).reshape(shape)
            kept.append(key)
            sizes.append(count)
            names = names[len(key) :]
        if given:
            msg = (
                f"groups are given for {[*given]}, which are not observed axes in this "
                "order"
            )
            raise ValueError(msg)
        return CellGroups(tuple(kept), tuple(sizes), index.reshape(-1))

    @staticmethod
    def _numbered(
        groups: Sequence[int] | Tensor, axes: tuple[str, ...], cells: tuple[int, ...]
    ) -> Tensor:
        """Check the group of every cell along some axes.

        Parameters
        ----------
        groups : sequence of int or Tensor
            The numbers.
        axes : tuple of str
            Names of the axes.
        cells : tuple of int
            Number of cells along each.

        Returns
        -------
        Tensor
            Integers with the shape ``cells``.

        Raises
        ------
        ValueError
            If the shape is wrong, or a number is missing.
        """
        merged = torch.as_tensor(groups)
        whole = not (merged.is_floating_point() or merged.dtype == torch.bool)
        name = ", ".join(map(repr, axes))
        if tuple(merged.shape) != cells or not whole:
            size = " by ".join(map(str, cells))
            msg = f"groups of axis {name} must be {size} integers"
            raise ValueError(msg)
        merged = merged.cpu().to(torch.long)
        present = torch.unique(merged)
        if not torch.equal(present, torch.arange(len(present))):
            raise ValueError(f"groups of axis {name} must use every number from 0 up")
        return merged


class HalvedGrid(DensityGrid):
    """The same surroundings with every cell cut in half along each axis with distances.

    Fields that are functions are evaluated at the new centers. Fields that were given
    as numbers keep the value of the old cell, and so do blocked cells.

    Parameters
    ----------
    whole : DensityGrid
        The grid.
    """

    def __init__(self, whole: DensityGrid) -> None:
        """Cut the cells.

        Parameters
        ----------
        whole : DensityGrid
            The grid.
        """
        self._whole = whole
        axes = [
            replace(axis, cells=2 * axis.cells) if self._cut(axis) else axis
            for axis in whole.axes
        ]
        super().__init__(axes, fields=whole._fields)
        self.free = self.spread(whole.free)

    @staticmethod
    def _cut(axis: DensityAxis) -> bool:
        """Return whether the cells along an axis are cut.

        Parameters
        ----------
        axis : DensityAxis
            Axis of the whole grid.

        Returns
        -------
        bool
            Whether it has distances and more than one cell.
        """
        return not axis.labels and axis.cells > 1

    def spread(self, values: Tensor) -> Tensor:
        """Give both halves of every cell the value of the cell.

        Parameters
        ----------
        values : Tensor
            Values that broadcast to the shape of the whole grid.

        Returns
        -------
        Tensor
            Values that broadcast to the shape of this grid.
        """
        for position, axis in enumerate(self._whole.axes):
            if self._cut(axis) and values.shape[position] > 1:
                values = values.repeat_interleave(2, dim=position)
        return values

    def _broadcastable(self, field: FieldLike, name: str) -> Tensor:
        """Evaluate a field without expanding it.

        Parameters
        ----------
        field : field
            The field, as given for the whole grid.
        name : str
            Name used in error messages.

        Returns
        -------
        Tensor
            Values that broadcast to the shape of the grid.
        """
        if isinstance(field, tuple):
            return self.spread(self._whole._broadcastable(field, name))
        if callable(field):
            values = as_double(field(self.states))
            if values.shape == self._whole.shape != self.shape:
                return self.spread(values)
            return values
        return super()._broadcastable(field, name)
