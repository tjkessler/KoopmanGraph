r"""What one individual does, and the moves between cells that follow from it.

An individual moves along the axes of a grid by the stochastic differential equation

.. math::

   dx_a = v_a\,dt + \sqrt{2 D_a}\,dW_a ,

and it may change category at random. :class:`Drift` adds to the velocity :math:`v_a`,
:class:`Diffusion` to the diffusivity :math:`D_a`, and :class:`Switch` sets the rate of
a change. Each has a coefficient, which is learned or known, and a field, which says how
the term depends on the state. The equation is meant in the sense of Itô: an individual
takes random steps whose size depends on where it is, so that many gather where
:math:`D` is small. The flux is :math:`v p - \partial_x (D p)`. For particles that are
stirred by a fluid it is :math:`v p - D\,\partial_x p` instead, which keeps a uniform
density uniform; see the ``kind`` of :class:`Diffusion`. The two differ only if
:math:`D` changes along its own axis.

Between neighboring cells of width :math:`h`, drift and diffusion become rates by
exponential fitting (Scharfetter and Gummel, 1969):

.. math::

   q_\pm = \frac{\max(\pm v, 0)}{h}
   + \frac{D}{h^2}\,B\!\left(\frac{|v| h}{D}\right),
   \qquad B(z) = \frac{z}{e^z - 1} .

They are never negative and keep the balance between drift and diffusion. But the first
part moves individuals at random times, which blurs a density like a diffusivity of
:math:`|v| h / 2`. The second part makes up for that only if :math:`D` is larger.

Forecasts therefore use these rates for the velocity up to :math:`D / (2 h)` only. The
rest need not be random. In a time step :math:`\tau` it carries an individual over
:math:`s = |v| \tau / h` cells: over all whole ones for certain, and over one more with
the probability that is left. This leaves a blur of at most :math:`h^2 / (8 \tau)`,
which is deducted from the diffusion as well.

The blur vanishes if :math:`s` is a whole number and not beside it. A fit would take
that for information about the speed. If steps go over more than one cell, the chance to
stop one cell earlier or to go one farther is therefore rounded, so that everything
changes smoothly with the speed and the blur is nearly the same at every speed.

References
----------
Scharfetter, D. L. and Gummel, H. K. (1969). Large-signal analysis of a silicon Read
diode oscillator. *IEEE Transactions on Electron Devices* 16(1), 64–77.
https://doi.org/10.1109/T-ED.1969.16566
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from numbers import Real
from typing import Literal, NamedTuple

import torch
from torch import Tensor

from koopman_graph.density.grid import DensityGrid, FieldLike, neighbors

__all__ = ["DensityTerm", "Diffusion", "Drift", "Switch"]

#: Drift divided by diffusion over one cell above which diffusion does not count.
_UPWIND = 1e12
#: Drift times cell width over diffusivity up to which moves happen at random times.
_BALANCED = 0.5
#: Diffusivity that counts as none, because dividing by it could overflow. Fields that
#: fade quickly, such as ``exp(-x**2)``, reach such values far away.
_NOTHING = 1e-200
#: Share of a cell that the fastest individuals cross in a short step. It leaves room
#: for them to become a little faster during a fit.
_ONE_CELL = 0.9
#: Where drift presses individuals against a wall and diffusion pushes them back, a step
#: may cover this share of a cell, or spread them by this many squared cells. Longer
#: steps would disturb the balance.
_AT_WALL, _SPREAD_AT_WALL = 0.9, 0.25


#: Largest change of the velocity in one time step, relative to the speed, along the way
#: and by chance. Chance acts only between steps, so it counts more.
_CHANGE, _CHANCE = 0.5, 0.2
#: Factor for the step that balances the two kinds of errors.
_BEST = 2.0
#: Largest product of the step, the cells that go by, and the change of a rate per cell.
_CHANGE_OF_RATE = 0.25
#: Number of random moves within which a state counts as nearby.
_NEARBY = 8


def _check_coefficient(coefficient: str | float, *, positive: bool) -> None:
    """Check the name or value of a coefficient.

    Parameters
    ----------
    coefficient : str or float
        A name if it is learned, a number if it is known.
    positive : bool
        Whether a number must not be negative.

    Raises
    ------
    TypeError
        If it is neither a name nor a number.
    ValueError
        If the name is empty, or the number is not finite or negative.
    """
    if isinstance(coefficient, str):
        if not coefficient:
            raise ValueError("a coefficient needs a name")
        return
    if isinstance(coefficient, bool) or not isinstance(coefficient, Real):
        msg = (
            "a coefficient is a name if it is learned and a number if it is known, "
            f"got {coefficient!r}"
        )
        raise TypeError(msg)
    if not math.isfinite(coefficient) or (positive and coefficient < 0):
        kind = "finite and not negative" if positive else "finite"
        raise ValueError(f"a known coefficient here must be {kind}, got {coefficient}")


@dataclass(frozen=True)
class Drift:
    """Steady motion along an axis with velocity ``coefficient * field``.

    Several drifts along one axis add up.

    Parameters
    ----------
    axis : str
        Axis along which individuals move.
    coefficient : str or float
        A name if the coefficient is learned, a number if it is known. It may be
        negative. Terms with the same name share one coefficient.
    field : field, optional
        Velocity for a coefficient of 1, in axis units per unit time: a constant, the
        name of a field, or a function of :class:`~koopman_graph.density.GridStates`.
        Default is ``1.0``.

    Examples
    --------
    Walking in the direction of the heading, at an unknown speed:

    >>> import torch
    >>> from koopman_graph.density import Drift
    >>> walk = [
    ...     Drift("x", "speed", lambda s: torch.cos(s["heading"])),
    ...     Drift("y", "speed", lambda s: torch.sin(s["heading"])),
    ... ]
    """

    axis: str
    coefficient: str | float
    field: FieldLike = 1.0

    def __post_init__(self) -> None:
        """Check the coefficient."""
        _check_coefficient(self.coefficient, positive=False)


@dataclass(frozen=True)
class Diffusion:
    """Random motion along an axis with diffusivity ``coefficient * field``.

    After a time ``t`` it has spread individuals by ``sqrt(2 * diffusivity * t)``. Along
    an angle it makes the direction wander.

    Parameters
    ----------
    axis : str
        Axis along which individuals move.
    coefficient : str or float
        A name if the coefficient is learned, a number if it is known. It is never
        negative. Terms with the same name share one coefficient.
    field : field, optional
        Diffusivity for a coefficient of 1, in squared axis units per unit time, given
        as in :class:`Drift`. It must not be negative. Default is ``1.0``.
    kind : {"walk", "mixing"}, optional
        What happens if the diffusivity changes along the axis. With ``"walk"``, every
        individual takes random steps of size ``sqrt(2 * diffusivity * dt)``, as animals
        do that move less in some places, and many gather where the diffusivity is
        small. With ``"mixing"``, a uniform density stays uniform, as for particles that
        a fluid stirs. Default is ``"walk"``.
    """

    axis: str
    coefficient: str | float
    field: FieldLike = 1.0
    kind: Literal["walk", "mixing"] = "walk"

    def __post_init__(self) -> None:
        """Check the coefficient and the kind.

        Raises
        ------
        ValueError
            If the kind is unknown.
        """
        _check_coefficient(self.coefficient, positive=True)
        if self.kind not in ("walk", "mixing"):
            raise ValueError(f"kind must be 'walk' or 'mixing', got {self.kind!r}")


@dataclass(frozen=True)
class Switch:
    """Random change of category at the rate ``coefficient * field``.

    Use it for individuals that stop and go, sink, or leave through an exit. If nothing
    leads back, the new category is final. Nobody changes into a state that is blocked.

    Parameters
    ----------
    axis : str
        Axis with labels.
    source, target : str
        Categories before and after the change.
    coefficient : str or float
        A name if the coefficient is learned, a number if it is known. It is never
        negative. Terms with the same name share one coefficient.
    field : field, optional
        Changes per unit time for a coefficient of 1, given as in :class:`Drift`. It
        must not be negative. Default is ``1.0``.
    """

    axis: str
    source: str
    target: str
    coefficient: str | float
    field: FieldLike = 1.0

    def __post_init__(self) -> None:
        """Check the coefficient and categories.

        Raises
        ------
        ValueError
            If both categories are the same.
        """
        _check_coefficient(self.coefficient, positive=True)
        if self.source == self.target:
            raise ValueError(f"a switch must change the category, got {self.source!r}")


#: One part of the motion of an individual.
DensityTerm = Drift | Diffusion | Switch


def bernoulli(z: Tensor) -> tuple[Tensor, Tensor]:
    """Return :math:`B(z) = z / (e^z - 1)` and its derivative.

    Parameters
    ----------
    z : Tensor
        Double-precision values.

    Returns
    -------
    tuple of Tensor
        ``B(z)`` and ``B'(z)``.
    """
    small = z.abs() < 1e-2
    safe = torch.where(small, 1.0, z)
    value = safe / torch.expm1(safe)
    slope = value * (1.0 / safe + 1.0 / torch.expm1(-safe))
    z2 = z * z
    value_series = 1 - z / 2 + z2 / 12 * (1 - z2 / 60 * (1 - z2 / 42))
    slope_series = -0.5 + z / 6 * (1 - z2 / 30 * (1 - z2 / 28))
    return (
        torch.where(small, value_series, value),
        torch.where(small, slope_series, slope),
    )


class Step(NamedTuple):
    """How drift is carried out in a forecast.

    Attributes
    ----------
    time : float
        Time step; 0 if all moves happen at random times.
    rounding : float
        Number of cells, at most 1/2, by which the end of a move is rounded.
    """

    time: float
    rounding: float = 0.0


def share_of_stage(
    crossed: Tensor, stage: int, rounding: float
) -> tuple[Tensor, Tensor]:
    """Return which share of the individuals moves in one stage of a step.

    Without rounding, stage ``k`` moves the share ``min(max(s - k, 0), 1)``, where ``s``
    is the number of cells to cross. Rounding makes the corners of this function smooth
    and keeps the mean distance.

    Parameters
    ----------
    crossed : Tensor
        Number of cells ``s``.
    stage : int
        Number of the stage ``k``, from 0.
    rounding : float
        Half of the width of a rounded corner.

    Returns
    -------
    tuple of Tensor
        The share and its derivative with respect to ``crossed``.
    """
    ahead = crossed - stage
    share = ahead.clamp(0.0, 1.0)
    slope = ((ahead > 0) & (ahead < 1)).to(ahead)
    if rounding > 0:
        for corner, side in ((0.0, 1.0), (1.0, -1.0)):
            if stage == 0 and corner == 0:
                continue  # nobody can move by less than no cell
            beyond = side * (ahead - corner) + rounding
            near = (beyond > 0) & (beyond < 2 * rounding)
            rounded = beyond.square() / (4 * rounding)
            share = torch.where(near, corner + side * rounded, share)
            slope = torch.where(near, beyond / (2 * rounding), slope)
    return share, slope


def _transport_blur(speed: Tensor, h: float, step: Step) -> tuple[Tensor, Tensor]:
    """Return the diffusivity by which moving over cells blurs steady motion.

    Parameters
    ----------
    speed : Tensor
        Speed between two cells.
    h : float
        Cell width.
    step : Step
        Time step of the transport.

    Returns
    -------
    tuple of Tensor
        The value and its derivative with respect to the speed.
    """
    if step.time == 0:
        return torch.zeros_like(speed), torch.zeros_like(speed)
    crossed = speed * step.time / h
    rest = crossed - crossed.floor()
    variance, slope = rest * (1 - rest), 1 - 2 * rest
    width = step.rounding
    if width > 0:
        beside = crossed - crossed.round()
        near = (beside.abs() < width) & (crossed > 0.5)
        more, less = [(width + way * beside) / (2 * width) for way in (1, -1)]
        farther, nearer = width * more.square(), width * less.square()
        rounded = farther * (1 - farther) + nearer * (1 - nearer)
        change = more * (1 - 2 * farther) - less * (1 - 2 * nearer)
        variance = torch.where(near, rounded, variance)
        slope = torch.where(near, change, slope)
    return 0.5 * h**2 / step.time * variance, 0.5 * h * slope


def _deduct(amount: Tensor, part: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Return ``max(amount - part, 0)`` with a rounded corner, and its derivatives.

    The result is exact while at least a fifth of the amount is left.

    Parameters
    ----------
    amount, part : Tensor
        Nonnegative values.

    Returns
    -------
    tuple of Tensor
        The difference, and its derivatives with respect to both arguments.
    """
    some = amount > 0
    # Nothing is left from a ratio of 1.2 on; a tiny amount could make it infinite.
    ratio = torch.where(some, part / torch.where(some, amount, 1.0), 2.0).clamp(max=2.0)
    corner = (1.2 - ratio).clamp(min=0.0)
    exact = ratio <= 0.8
    share = torch.where(exact, 1 - ratio, corner.square() / 0.8)
    slope = torch.where(exact, -1.0, -2.5 * corner)
    return amount * share, share - ratio * slope, slope


def _spreading_rate(
    v: Tensor, d: Tensor, h: float, step: Step
) -> tuple[tuple[Tensor, Tensor, Tensor], tuple[Tensor, Tensor, Tensor]]:
    """Return the rate of random moves to both sides, and its derivatives.

    Parameters
    ----------
    v, d : Tensor
        Velocity and diffusivity between two cells.
    h : float
        Cell width.
    step : Step
        Time step of the transport.

    Returns
    -------
    tuple of tuple of Tensor
        What is equal to both sides ``(faces,)``, and its derivatives with respect to
        ``v`` and ``d``; then the drift, to the right and to the left ``(2, faces)``,
        and its derivatives.
    """
    sign = v.sign()
    fast = (v.abs() * h > _BALANCED * d) & (step.time > 0)  # the excess is transported
    random = torch.where(fast, sign * _BALANCED * d / h, v)
    regular = random.abs() * h < _UPWIND * d
    z = torch.where(regular, random.abs() * h / torch.where(regular, d, 1.0), 0.0)
    value, slope = bernoulli(z)
    slope = torch.where(regular, slope, 0.0)
    own = torch.where(regular | (d == 0) & (random == 0), value - z * slope, 0.0)
    balanced = torch.where(regular, d * value, 0.0)
    blur, blur_slope = _transport_blur((v - random).abs(), h, step)
    even, by_balanced, by_blur = _deduct(balanced, blur)
    by_excess = by_blur * blur_slope
    even_by_v = torch.where(fast, by_excess * sign, by_balanced * slope * h * sign)
    # With fast motion, more diffusion turns transport into random moves.
    limit, _ = bernoulli(torch.full_like(d, _BALANCED))
    even_by_d = torch.where(fast, by_balanced * limit - by_excess * _BALANCED / h, own)
    ahead = torch.stack([random.clamp(min=0), (-random).clamp(min=0)]) * h
    side = torch.stack([(v > 0).to(v), (v < 0).to(v)]) + 0.5 * (v == 0)
    signed = side * torch.tensor([[1.0], [-1.0]], dtype=torch.float64) * h
    square = h**2
    onward = (
        ahead / square,
        torch.where(fast, 0.0, signed) / square,
        torch.where(fast, _BALANCED * side, 0.0) / square,
    )
    return (even / square, even_by_v / square, even_by_d / square), onward


#: What :class:`_Faces` stores about the terms along an axis.
_KINDS = ("drift", "diffusion", "gradient", "steepness", "tilt")
#: Coefficient of a term, as a position in the parameters or a known value, and its
#: field at the borders between cells.
_Part = tuple[int | float, Tensor]


@dataclass(frozen=True)
class _Faces:
    """Borders between neighboring cells along one axis.

    Attributes
    ----------
    left, right : Tensor
        States on both sides ``(faces,)``.
    width, length : float
        Cell width, and length of the axis.
    axis : str
        Name of the axis.
    drift, diffusion : tuple of (int or float, Tensor)
        Terms, with zeros at borders to a blocked cell.
    gradient, steepness : tuple of (int or float, Tensor)
        The same for the derivatives of drift and diffusivity along the axis.
    tilt : tuple of (int or float, Tensor)
        Half of the difference of the diffusivity on both sides, for ``"walk"``.
    """

    left: Tensor
    right: Tensor
    width: float
    length: float
    axis: str
    drift: tuple[_Part, ...]
    diffusion: tuple[_Part, ...]
    gradient: tuple[_Part, ...]
    steepness: tuple[_Part, ...]
    tilt: tuple[_Part, ...]


@dataclass(frozen=True)
class _Changes:
    """Changes of category by one term.

    Attributes
    ----------
    source, target : Tensor
        States before and after ``(changes,)``.
    terms : tuple of (int or float, Tensor)
        One entry: coefficient and field, with zeros where a state is blocked.
    """

    source: Tensor
    target: Tensor
    terms: tuple[_Part, ...]


@dataclass(frozen=True)
class Moves:
    """Some of the moves on a grid.

    Attributes
    ----------
    source, target : Tensor
        States before and after each move ``(moves,)``.
    size : int
        Number of states.
    rates : callable
        Function of the parameters, the time step of the transport, and whether
        derivatives are wanted. It returns the rates ``(moves,)`` and, if wanted,
        derivatives ``(k, moves)``.
    """

    source: Tensor
    target: Tensor
    size: int
    rates: Callable[[Tensor, Step, bool], tuple[Tensor, ...]]


@dataclass(frozen=True)
class Pace:
    """How fast things happen in every state, with lengths in cells.

    Attributes
    ----------
    velocities : Tensor
        Mean velocity, for each axis with a drift ``(axes, size)``.
    transported : Tensor
        The part of it that diffusion does not balance ``(axes, size)``.
    turning : Tensor
        Mean change of the velocity per unit time by random moves ``(axes, size)``.
    speed : Tensor
        Largest speed here or in a state that individuals can soon change to
        ``(size,)``.
    rates : Tensor
        Rate of every kind of random move: diffusion along each axis and the changes of
        category ``(kinds, size)``.
    cell : float
        Time in which the fastest individuals cross one cell; infinite if no drift
        exceeds what diffusion balances.
    at_wall : float
        Longest step that keeps the balance of drift and diffusion at walls.
    """

    velocities: Tensor
    transported: Tensor
    turning: Tensor
    speed: Tensor
    rates: Tensor
    cell: float
    at_wall: float


class RateTable:
    """All moves on one grid, as a function of the learned coefficients.

    Parameters
    ----------
    terms : sequence of DensityTerm
        Parts of the motion.
    names : sequence of str
        Learned coefficients, in the order of the parameters.
    grid : DensityGrid
        The grid.
    """

    def __init__(
        self, terms: Sequence[DensityTerm], names: Sequence[str], grid: DensityGrid
    ) -> None:
        """Evaluate the fields and list the moves.

        Parameters
        ----------
        terms : sequence of DensityTerm
            Parts of the motion.
        names : sequence of str
            Learned coefficients, in the order of the parameters.
        grid : DensityGrid
            The grid.

        Raises
        ------
        ValueError
            If a term does not fit the grid, or a field is negative where it must not
            be.
        """
        self.size = grid.size
        self.count = len(names)
        self.positive = torch.zeros(self.count, dtype=torch.bool)
        self.faces: list[_Faces] = []
        self.switches: list[_Changes] = []
        state = torch.arange(grid.size).reshape(grid.shape)
        free = grid.free.reshape(-1)
        position = {name: index for index, name in enumerate(names)}

        def key(term: DensityTerm) -> int | float:
            """Return the position of a learned coefficient or a known value.

            Parameters
            ----------
            term : DensityTerm
                The term.

            Returns
            -------
            int or float
                Position in the parameters, or the value.
            """
            if isinstance(term.coefficient, str):
                return position[term.coefficient]
            return float(term.coefficient)

        for place, axis in enumerate(grid.axes):
            moving = [
                term
                for term in terms
                if isinstance(term, Drift | Diffusion) and term.axis == axis.name
            ]
            if not moving:
                continue
            if axis.labels:
                msg = (
                    f"axis {axis.name!r} has labels, so individuals change category "
                    "with Switch, not with Drift or Diffusion"
                )
                raise ValueError(msg)
            here, there = neighbors(state, place, axis)
            if len(here) == 0:
                continue  # a single cell
            both_free = free[here] & free[there]
            parts: dict[str, list[_Part]] = {name: [] for name in _KINDS}
            for term in moving:
                field = self._field(term, grid)
                middle = 0.5 * (field[here] + field[there]) * both_free
                along = (field[there] - field[here]) / axis.width * both_free
                if isinstance(term, Drift):
                    parts["drift"].append((key(term), middle))
                    parts["gradient"].append((key(term), along))
                    continue
                parts["diffusion"].append((key(term), middle))
                parts["steepness"].append((key(term), along))
                if term.kind == "walk" and not isinstance(term.field, int | float):
                    # Everybody steps as far as the own cell says.
                    parts["tilt"].append((key(term), 0.5 * axis.width * along))
            sides = {name: tuple(entries) for name, entries in parts.items()}
            self.faces.append(
                _Faces(
                    here, there, axis.width, axis.upper - axis.lower, axis.name, **sides
                )
            )
        for term in terms:
            axis = grid.axis(term.axis)  # raises for an unknown axis
            if isinstance(term, Switch):
                place = grid._position(term.axis)
                here = state.select(place, axis.index(term.source)).reshape(-1)
                there = state.select(place, axis.index(term.target)).reshape(-1)
                field = self._field(term, grid)[here] * (free[here] & free[there])
                self.switches.append(_Changes(here, there, ((key(term), field),)))
            if isinstance(term, Diffusion | Switch) and isinstance(
                term.coefficient, str
            ):
                self.positive[position[term.coefficient]] = True
        #: Steps after which the order of the axes repeats: two if the drift along one
        #: axis depends on the position along another.
        self.cycle = 2 if self._mixes() else 1

    def equals(self, other: RateTable) -> bool:
        """Return whether another table gives the same rates for all coefficients.

        Parameters
        ----------
        other : RateTable
            Table for the same terms and axes.

        Returns
        -------
        bool
            Whether all fields are equal.
        """
        return all(
            torch.equal(mine[1], theirs[1])
            for mine, theirs in zip(self._entries(), other._entries(), strict=True)
        )

    def _entries(self) -> list[_Part]:
        """Return the coefficient and field of every term, in a fixed order.

        Returns
        -------
        list of (int or float, Tensor)
            The entries.
        """
        faces = [
            part
            for face in self.faces
            for kind in _KINDS
            for part in getattr(face, kind)
        ]
        return faces + [part for change in self.switches for part in change.terms]

    @classmethod
    def average(cls, tables: Sequence[RateTable], shares: Sequence[float]) -> RateTable:
        """Average the fields of tables for the same terms and axes over time.

        Parameters
        ----------
        tables : sequence of RateTable
            One table for each part of a time span.
        shares : sequence of float
            Shares of the parts, with sum 1.

        Returns
        -------
        RateTable
            Table for the whole span.
        """
        result = copy.copy(tables[0])
        result.cycle = max(table.cycle for table in tables)

        def mean(parts: Sequence[tuple[_Part, ...]]) -> tuple[_Part, ...]:
            """Average the fields of corresponding terms.

            Parameters
            ----------
            parts : sequence of tuple
                The same terms in every table.

            Returns
            -------
            tuple of (int or float, Tensor)
                Terms with average fields.
            """
            return tuple(
                (
                    same[0][0],
                    sum(
                        share * field
                        for share, (_, field) in zip(shares, same, strict=True)
                    ),
                )
                for same in zip(*parts, strict=True)
            )

        result.faces = [
            replace(
                same[0],
                **{kind: mean([getattr(one, kind) for one in same]) for kind in _KINDS},
            )
            for same in zip(*(table.faces for table in tables), strict=True)
        ]
        result.switches = [
            replace(same[0], terms=mean([one.terms for one in same]))
            for same in zip(*(table.switches for table in tables), strict=True)
        ]
        return result

    def _mixes(self) -> bool:
        """Return whether the order in which individuals take their steps matters.

        Returns
        -------
        bool
            Whether a drift changes along an axis with a drift.
        """
        moving = [face for face in self.faces if face.drift]
        for face in moving:
            fields = torch.zeros((len(face.drift), self.size), dtype=torch.float64)
            for row, (_, field) in enumerate(face.drift):
                fields[row, face.right] = field
                fields[row, face.left] = field
            for other in moving:
                change = fields[:, other.left] != fields[:, other.right]
                if bool(change.any()):
                    return True
        return False

    @staticmethod
    def _field(term: DensityTerm, grid: DensityGrid) -> Tensor:
        """Evaluate the field of a term.

        Parameters
        ----------
        term : DensityTerm
            The term.
        grid : DensityGrid
            The grid.

        Returns
        -------
        Tensor
            One value per state; 0 in blocked cells.

        Raises
        ------
        ValueError
            If a diffusivity or switching rate is negative.
        """
        name = f"the field of {type(term).__name__} along {term.axis!r}"
        values = grid.evaluate(term.field, name)
        values = torch.where(grid.free, values, 0.0).reshape(-1)
        if not isinstance(term, Drift) and bool((values < 0).any()):
            raise ValueError(f"{name} must not be negative")
        return values

    def _value(self, coefficient: int | float, parameters: Tensor) -> Tensor | float:
        """Return a coefficient.

        Parameters
        ----------
        coefficient : int or float
            Position in the parameters, or a known value.
        parameters : Tensor
            Drift coefficients, and logarithms of the others.

        Returns
        -------
        Tensor or float
            The value.
        """
        if isinstance(coefficient, float):
            return coefficient
        value = parameters[coefficient]
        return value.exp() if self.positive[coefficient] else value

    def _sum(
        self,
        terms: Sequence[_Part],
        parameters: Tensor,
        faces: int,
    ) -> tuple[Tensor, list[tuple[int, Tensor]]]:
        """Add up the terms of one kind at the faces of one axis.

        Parameters
        ----------
        terms : sequence of (int or float, Tensor)
            Coefficients and fields.
        parameters : Tensor
            Drift coefficients, and logarithms of the others.
        faces : int
            Number of faces.

        Returns
        -------
        tuple
            The sum, and for each learned term its position in the parameters and the
            derivative.
        """
        total = torch.zeros(faces, dtype=torch.float64)
        learned = []
        for coefficient, field in terms:
            part = self._value(coefficient, parameters) * field
            total = total + part
            if isinstance(coefficient, int):
                slope = part if self.positive[coefficient] else field
                learned.append((coefficient, slope))
        return total, learned

    def _transport_rates(
        self, face: _Faces, parameters: Tensor, step: Step, slopes: bool
    ) -> tuple[Tensor, ...]:
        """Return the rates of moving by drift along one axis.

        If the velocity changes along the axis, it is corrected so that the blur that is
        left acts like mixing and keeps a uniform density uniform.

        Parameters
        ----------
        face : _Faces
            The faces.
        parameters : Tensor
            Drift coefficients, and logarithms of the others.
        step : Step
            Time step.
        slopes : bool
            Whether derivatives are wanted.

        Returns
        -------
        tuple of Tensor
            Cells per unit time, forward and backward ``(2 * faces,)``, and derivatives.
        """
        count, width = len(face.left), face.width
        v, by_name = self._sum(face.drift, parameters, count)
        d, mixing = self._sum(face.diffusion, parameters, count)
        balanced = _BALANCED * d / width
        fast, sign = v.abs() > balanced, v.sign()
        excess = torch.where(fast, v - sign * balanced, 0.0)
        along, along_by_name = self._sum(face.gradient, parameters, count)
        steepness, steep_by_name = self._sum(face.steepness, parameters, count)
        along = along - sign * _BALANCED * steepness / width
        # What part of a move is left to chance; about half if it goes far.
        crossed = (excess.abs() * step.time / width).clamp(max=1.0)
        part = crossed * (1 - step.rounding * crossed)
        moved = excess - 0.5 * width * sign * part * along
        ahead = fast & (moved * excess > 0)
        moved = torch.where(ahead, moved, 0.0)
        rate = torch.cat([moved.clamp(min=0), (-moved).clamp(min=0)]) / width
        if not slopes:
            return (rate,)
        by_part = (1 - 2 * step.rounding * crossed) * (crossed < 1)
        by_excess = (1 - 0.5 * step.time * by_part * along) * ahead
        by_along = -0.5 * width * sign * part * ahead
        sides = torch.cat([(moved > 0).to(v), -(moved < 0).to(v)]) / width
        derivative = rate.new_zeros((self.count, 2 * count))
        for (position, slope), (_, change) in zip(by_name, along_by_name, strict=True):
            total = by_excess * slope + by_along * change
            derivative[position] += sides * total.repeat(2)
        for (position, slope), (_, change) in zip(mixing, steep_by_name, strict=True):
            total = by_excess * slope + by_along * change
            total = -_BALANCED * total * sign / width
            derivative[position] += sides * total.repeat(2)
        return rate, derivative

    def transport(self) -> list[Moves]:
        """Return the moves by drift, one entry per axis with a drift.

        Returns
        -------
        list of Moves
            The moves. Their rates are cells per unit time.
        """
        result = []
        for face in self.faces:
            if face.drift:

                def rates(
                    parameters: Tensor, step: Step, slopes: bool, face: _Faces = face
                ) -> tuple[Tensor, ...]:
                    """Return the rates of one axis.

                    Parameters
                    ----------
                    parameters : Tensor
                        Drift coefficients, and logarithms of the others.
                    step : Step
                        Time step.
                    slopes : bool
                        Whether derivatives are wanted.
                    face : _Faces
                        The faces of the axis.

                    Returns
                    -------
                    tuple of Tensor
                        Rates and, if wanted, derivatives.
                    """
                    return self._transport_rates(face, parameters, step, slopes)

                source = torch.cat([face.left, face.right])
                target = torch.cat([face.right, face.left])
                result.append(Moves(source, target, self.size, rates))
        return result

    def spreading(self) -> Moves:
        """Return the random moves: diffusion with slow drift, and changes of category.

        Returns
        -------
        Moves
            The moves.
        """
        faces = self.faces

        def rates(parameters: Tensor, step: Step, slopes: bool) -> tuple[Tensor, ...]:
            """Return the rates of all axes.

            Parameters
            ----------
            parameters : Tensor
                Drift coefficients, and logarithms of the others.
            step : Step
                Time step of the transport.
            slopes : bool
                Whether derivatives are wanted.

            Returns
            -------
            tuple of Tensor
                Rates and, if wanted, derivatives.
            """
            result = [torch.zeros(0, dtype=torch.float64)]
            derivative = [torch.zeros((self.count, 0), dtype=torch.float64)]
            for face in faces:
                count = len(face.left)
                v, moving = self._sum(face.drift, parameters, count)
                d, mixing = self._sum(face.diffusion, parameters, count)
                u, tilting = self._sum(face.tilt, parameters, count)
                even, onward = _spreading_rate(v, d, face.width, step)
                # With a random walk, the diffusivity is d - u to the right, from the
                # cell on the left, and d + u back. The drift follows as long as the
                # difference is small. It must not stop where one side is zero.
                some = d > _NOTHING
                per_d = torch.where(some, 1 / torch.where(some, d, 1.0), 0.0)
                tilt = torch.stack([-u, u]) * per_d
                weights = (1 + tilt, 1 + tilt - tilt**3)
                rate = weights[0] * even[0] + weights[1] * onward[0]
                result.append(rate.reshape(-1))
                if slopes:
                    part = rate.new_zeros((self.count, 2 * count))
                    by_v = weights[0] * even[1] + weights[1] * onward[1]
                    by_d = weights[0] * even[2] + weights[1] * onward[2]
                    by_tilt = even[0] + (1 - 3 * tilt**2) * onward[0]
                    ways = torch.tensor([[-1.0], [1.0]], dtype=torch.float64)
                    for position, slope in moving:
                        part[position] += (by_v * slope).reshape(-1)
                    for position, slope in mixing:
                        change = by_d - by_tilt * tilt * per_d
                        part[position] += (change * slope).reshape(-1)
                    for position, slope in tilting:
                        change = by_tilt * ways * per_d
                        part[position] += (change * slope).reshape(-1)
                    derivative.append(part)
            for change in self.switches:
                rate, learned = self._sum(change.terms, parameters, len(change.source))
                result.append(rate)
                if slopes:
                    part = rate.new_zeros((self.count, len(rate)))
                    for position, slope in learned:
                        part[position] = slope
                    derivative.append(part)
            if not slopes:
                return (torch.cat(result),)
            return torch.cat(result), torch.cat(derivative, dim=1)

        empty = [torch.zeros(0, dtype=torch.long)]
        source = [end for face in faces for end in (face.left, face.right)]
        target = [end for face in faces for end in (face.right, face.left)]
        source += [change.source for change in self.switches]
        target += [change.target for change in self.switches]
        return Moves(
            torch.cat(empty + source), torch.cat(empty + target), self.size, rates
        )

    def everything(self) -> Moves:
        """Return all moves together, at random times.

        Returns
        -------
        Moves
            The moves. The time step has no influence on them.
        """
        moves = self.spreading()

        def rates(parameters: Tensor, step: Step, slopes: bool) -> tuple[Tensor, ...]:
            """Return the rates without a time step.

            Parameters
            ----------
            parameters : Tensor
                Drift coefficients, and logarithms of the others.
            step : Step
                Time step of the transport.
            slopes : bool
                Whether derivatives are wanted.

            Returns
            -------
            tuple of Tensor
                Rates and, if wanted, derivatives.
            """
            return moves.rates(parameters, Step(0.0), slopes)

        return Moves(moves.source, moves.target, self.size, rates)

    def reach(self, parameters: Tensor) -> float:
        """Return the largest share of an axis that a drift crosses per unit time.

        Parameters
        ----------
        parameters : Tensor
            Drift coefficients, and logarithms of the others.

        Returns
        -------
        float
            The share.
        """
        result = 0.0
        for face in self.faces:
            v, _ = self._sum(face.drift, parameters, len(face.left))
            if len(v):
                result = max(result, float(v.abs().max()) / face.length)
        return result

    def pace(self, parameters: Tensor) -> Pace:
        """Return how fast things happen in every state.

        Parameters
        ----------
        parameters : Tensor
            Drift coefficients, and logarithms of the others.

        Returns
        -------
        Pace
            The velocities and rates.
        """
        empty = torch.zeros((0, self.size), dtype=torch.float64)
        velocities, transported, rates = [], [], []
        cell, at_wall = math.inf, math.inf
        for face in self.faces:
            count = len(face.left)
            v, _ = self._sum(face.drift, parameters, count)
            d, _ = self._sum(face.diffusion, parameters, count)
            v, d = v / face.width, d / face.width**2
            passable = ((v != 0) | (d != 0)).to(v)
            before, after = v.new_zeros(self.size), v.new_zeros(self.size)
            before.index_add_(0, face.right, passable)
            after.index_add_(0, face.left, passable)
            beside = (before + after).clamp(min=1)
            spread = v.new_zeros(self.size)
            for end in (face.left, face.right):
                spread.index_add_(0, end, d)
            spread = spread / beside
            if face.diffusion:
                rates.append(2 * spread)
            if not face.drift:
                continue
            excess = (v.abs() - _BALANCED * d).clamp(min=0)
            leaving = v.new_zeros(self.size)
            leaving.index_add_(0, face.left, torch.where(v > 0, excess, 0.0))
            leaving.index_add_(0, face.right, torch.where(v < 0, excess, 0.0))
            fastest = float(leaving.max())
            if fastest > 1e-9 * float(v.abs().max()):
                cell = min(cell, 1.0 / fastest)
            both = []
            for values in (v, excess * v.sign()):
                total = v.new_zeros(self.size)
                for end in (face.left, face.right):
                    total.index_add_(0, end, values)
                both.append(total / beside)
            velocity = both[0]
            velocities.append(both[0])
            transported.append(both[1])
            pressed = (velocity > 0) & (after == 0) | (velocity < 0) & (before == 0)
            pressed &= (velocity.abs() > _BALANCED * spread) & (spread > 0)
            if bool(pressed.any()):
                crossing = _AT_WALL / velocity[pressed].abs()
                spreading = _SPREAD_AT_WALL / spread[pressed]
                at_wall = min(at_wall, float(torch.maximum(crossing, spreading).min()))
        for one in self.switches:
            value, _ = self._sum(one.terms, parameters, len(one.source))
            rates.append(value.new_zeros(self.size).index_add_(0, one.source, value))
        moving = torch.stack(velocities) if velocities else empty
        random = self.spreading()
        rate, *_ = random.rates(parameters, Step(0.0), False)
        source, target = random.source[rate > 0], random.target[rate > 0]
        rate = rate[rate > 0]
        turning = torch.zeros_like(moving)
        turning.index_add_(1, source, rate * (moving[:, target] - moving[:, source]))
        speed = moving.abs().sum(0)
        for _ in range(_NEARBY):
            speed = speed.scatter_reduce(0, source, speed[target], "amax")
        return Pace(
            moving,
            torch.stack(transported) if transported else empty,
            turning,
            speed,
            torch.stack(rates) if rates else empty,
            cell,
            at_wall,
        )

    def blur(self, parameters: Tensor, step: Step) -> dict[str, Tensor]:
        """Return the extra diffusivity that the grid adds along each moving axis.

        It has two parts. Individuals that cross a part of a cell do so by chance. And
        if chance changes the velocity, it does so only between steps, which makes it
        last a little too long.

        Parameters
        ----------
        parameters : Tensor
            Drift coefficients, and logarithms of the others.
        step : Step
            Time step of the transport.

        Returns
        -------
        dict of str to Tensor
            Average over the faces next to every state ``(size,)``, by axis.
        """
        result = {}
        pace, row = self.pace(parameters), 0
        for face in self.faces:
            count = len(face.left)
            v, _ = self._sum(face.drift, parameters, count)
            d, _ = self._sum(face.diffusion, parameters, count)
            even, onward = _spreading_rate(v, d, face.width, step)
            random = 0.5 * face.width**2 * (2 * even[0] + onward[0].sum(0))
            excess = torch.zeros_like(v)
            if step.time > 0:
                excess = (v.abs() - _BALANCED * d / face.width).clamp(min=0)
            moved, _ = _transport_blur(excess, face.width, step)
            extra = (random + moved - d).clamp(min=0)
            total, beside = v.new_zeros(self.size), v.new_zeros(self.size)
            for end in (face.left, face.right):
                total.index_add_(0, end, extra)
                beside.index_add_(0, end, torch.ones_like(v))
            result[face.axis] = total / beside.clamp(min=1)
            if not face.drift:
                continue
            velocity, turning = pace.velocities[row], pace.turning[row]
            row += 1
            if step.time > 0:
                # A velocity that is forgotten at the rate r spreads individuals by
                # v^2 / r, and by v^2 t / 2 coth(r t / 2) if it is kept for steps t.
                still = velocity == 0
                forgotten = -turning / torch.where(still, 1.0, velocity)
                half = (0.5 * step.time * forgotten).clamp(min=1e-3)
                late = 0.5 * step.time * velocity**2 * (1 / torch.tanh(half) - 1 / half)
                late = torch.where(still | (forgotten <= 0), 0.0, late)
                result[face.axis] = result[face.axis] + face.width**2 * late
        return result


def longest_step(tables: Sequence[RateTable], parameters: Tensor, cells: float) -> Step:
    """Return a time step of the transport that suits several surroundings.

    A step of about one cell is always safe. More are allowed if the motion hardly
    changes along the way and in the meantime. That is judged by the largest change
    anywhere, so that no small place is skipped and nothing depends on how large the
    rest of the grid is. And it is judged for all surroundings together, because a step
    may begin in one and end in another.

    Parameters
    ----------
    tables : sequence of RateTable
        Moves in each of the surroundings, for the same terms and axes.
    parameters : Tensor
        Drift coefficients, and logarithms of the others.
    cells : float
        Largest number of cells that anybody may cross in a step.

    Returns
    -------
    Step
        The step; infinite if no drift exceeds what diffusion balances.
    """
    paces = [table.pace(parameters) for table in tables]
    cell = min(pace.cell for pace in paces)
    if not math.isfinite(cell):
        return Step(math.inf)
    at_wall = min(pace.at_wall for pace in paces)
    longest = cells * cell

    def restrict(change: Tensor, speed: Tensor, most: float) -> None:
        """Limit the step by a change of the velocity.

        Parameters
        ----------
        change : Tensor
            Change per unit time.
        speed : Tensor
            Speed in the same places.
        most : float
            Largest relative change in one step.
        """
        nonlocal longest
        some = change > 1e-9 * speed.square().clamp(min=1e-300)
        if not bool(some.any()):
            return
        relative = change[some] / speed[some]
        longest = min(longest, most / float(relative.max()))
        # The blur of the grid falls with the step, and the error of taking turns
        # between drift and chance grows with it. This is about where they meet.
        both = float((relative * speed[some].square()).max())
        longest = min(longest, _BEST * both ** (-1 / 3))

    if cells > 1:
        for pace in paces:
            restrict(pace.turning.abs().sum(0), pace.speed, _CHANCE)
        moving = [face for face in tables[0].faces if face.drift]
        for row, face in enumerate(moving):
            left, right = face.left, face.right
            crossing = torch.zeros(len(left), dtype=torch.float64)
            uneven = torch.zeros((len(paces[0].rates), len(left)), dtype=torch.float64)
            for pace in paces:
                for end in (left, right):
                    crossing = torch.maximum(crossing, pace.velocities[row, end].abs())
                change = (pace.rates[:, right] - pace.rates[:, left]).abs()
                uneven = torch.maximum(uneven, change)
            for pace in paces:
                speed = torch.maximum(pace.speed[left], pace.speed[right])
                for values in (pace.velocities, pace.transported):
                    along = (values[:, right] - values[:, left]).abs().sum(0)
                    restrict(along * crossing, speed, _CHANGE)
            worst = float((uneven.sum(0) * crossing).max()) if len(left) else 0.0
            if worst > 0:
                longest = min(longest, math.sqrt(_CHANGE_OF_RATE / worst))
    time = min(max(longest, _ONE_CELL * cell), at_wall)
    # Whoever crosses at most one cell needs no rounding, and nobody skips a cell.
    return Step(time, 0.5 * min(max(time / cell - _ONE_CELL, 0.0), 1.0))
