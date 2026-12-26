"""The usual level and daily or weekly course of every node.

Traffic, demand, and temperature follow the clock. A linear model has to spend its few
coefficients on that rhythm unless you remove it first. :class:`SeasonalProfile` learns
the average course of every node, subtracts it, and adds it back to forecasts.

A node that was recorded for a few cycles only has a noisy average. The profile
therefore borrows from the other nodes: it starts from the average shape of the network,
fitted to the level and the size of the swings of the node, and trusts the node's own
average more with every cycle. If the node has only a few readings, they do not tell the
size of its swings either. It is then close to the usual size.
"""

from __future__ import annotations

import copy
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor
from torch_geometric.data import Data

from koopman_graph.data.containers import GraphSnapshotSequence
from koopman_graph.data.scaling import (
    replace_sequence_features,
    stack_loss_masks,
    stack_sequence_features,
)

__all__ = ["SeasonalProfile"]

# Time steps count as uneven if more than this share of them is far from a whole number
# of typical steps.
_UNEVEN_SHARE = 0.01
_FAR = 0.25
_SHORT_GAP = 10
_MAX_SWEEPS = 100
# Standard deviation of the size of the swings between nodes, relative to the usual one.
_TYPICAL_VARIATION = 0.5
# A step given by the user may differ this much from the one that a prior has found.
_SAME_STEP = 1e-3
_SWEEP_TOLERANCE = 1e-6


@dataclass(frozen=True)
class SeasonalProfile:
    """Average course of every node over a day, a week, or another period.

    Create it with :meth:`fit`. Subtract it with :meth:`transform_sequence`, fit a model
    to the result, and add it back to the forecasts with :meth:`restore`.

    The profile has seen the training data, so their deviations are smaller than those
    of later data. Judge a model on later data.

    Attributes
    ----------
    values : Tensor
        Expected reading in each slot of the period, with shape ``(period, N, C)``.
    level : Tensor
        Average of each node over a period, with shape ``(N, C)``.
    shape : Tensor
        Average course of the network around the level, with shape ``(period, C)``.
    cycles : Tensor
        Number of readings behind each slot of each node, with shape ``(period, N)``.
    origin : float or None
        Time of the first slot, if timestamps tell it.
    step : float or None
        Time between slots, if timestamps tell it.
    entity_ids : tuple or None
        Names of the nodes, if the training data had them.

    Examples
    --------
    Two sensors with the same daily course of four readings, at different levels:

    >>> import torch
    >>> from koopman_graph.data import GraphSnapshotSequence, SeasonalProfile
    >>> day = torch.tensor([0.0, 3.0, 5.0, 0.0])
    >>> readings = torch.stack([10 + day.repeat(3), 50 + 2 * day.repeat(3)], dim=1)
    >>> edges = torch.tensor([[0, 1], [1, 0]])
    >>> train = GraphSnapshotSequence.from_arrays(readings[..., None], edges)
    >>> profile = SeasonalProfile.fit(train, period=4)
    >>> profile.level.flatten()
    tensor([12., 54.])
    >>> rest = profile.transform_sequence(train, start=0)
    >>> bool(rest[5].x.abs().max() < 1e-4)
    True
    """

    values: Tensor
    level: Tensor
    shape: Tensor
    cycles: Tensor
    origin: float | None = None
    step: float | None = None
    entity_ids: tuple[str | int, ...] | None = None

    @classmethod
    def fit(
        cls,
        readings: GraphSnapshotSequence | Tensor,
        mask: Tensor | None = None,
        *,
        period: int | None = None,
        borrow: float = 1.0,
        step: float | None = None,
        prior: SeasonalProfile | None = None,
        start: int | None = None,
    ) -> SeasonalProfile:
        """Learn the profile from training data.

        Parameters
        ----------
        readings : GraphSnapshotSequence or Tensor
            Training data, or values with shape ``(T, N, C)``. Do not include the data
            that you test on.
        mask : Tensor or None, optional
            Which readings were measured, with shape ``(T, N)``. The masks of a sequence
            are used anyway.
        period : int or None, optional
            Number of time steps in one cycle, for example ``288`` for a day or ``2016``
            for a week of five-minute readings. You need at least one full cycle. A
            week can only beat a day if weekdays differ, so compare both on later data.
            ``None`` (default) removes only the level of each node.
        borrow : float, optional
            How much a node leans on the average shape of the network. After ``n``
            cycles its own average has the weight ``n / (n + borrow)``. Default is
            ``1``. ``0`` borrows only where a node has no reading, and ``math.inf``
            gives every node the shape of the network.
        step : float or None, optional
            Length of one time step in the unit of the timestamps, so that a cycle lasts
            ``period * step``. Each snapshot belongs to the nearest step. Give it
            whenever the cycle follows the clock and the snapshots do not exactly. It is
            required if they are clearly uneven. By default it is the typical time
            between snapshots, and the attribute ``step`` tells which one was found.
        prior : SeasonalProfile or None, optional
            Profile of a similar network, or of a longer history, in the same unit. Its
            average shape replaces that of these data, which may then be shorter than
            one period. Its average size is the usual one as long as these data cover
            too little of the period to tell. ``period`` is taken from it.
        start : int or None, optional
            Only with ``prior``: number of steps from the first snapshot behind it to
            the first one here. Not needed if timestamps of both tell it, see
            :meth:`transform_sequence`. In all other methods, ``start`` counts from the
            first snapshot given here.

        Returns
        -------
        SeasonalProfile
            The fitted profile. A node without any reading gets the average level of the
            others and the shape of the network.

        Raises
        ------
        ValueError
            If a shape or an argument is invalid, a reading is not finite, nothing was
            measured, the data are shorter than one period, time steps are uneven and
            ``step`` is missing, or ``start`` is missing.
        TypeError
            If ``readings`` holds several recordings.

        Warns
        -----
        UserWarning
            If no node was measured in some slots, which are then filled in between
            their neighbors, if the profile repeats the training data, so that no
            deviations are left to fit a model to, or if ``start`` contradicts the
            timestamps.
        """
        timestamps = names = None
        if isinstance(readings, GraphSnapshotSequence):
            timestamps, names = readings.timestamps, readings.entity_ids
            measured = stack_loss_masks(readings)
            readings = stack_sequence_features(readings)
            if measured is not None:
                measured = measured.cpu()
                mask = (
                    measured
                    if mask is None
                    else measured & _checked_mask(mask, measured)
                )
        elif not isinstance(readings, Tensor):
            msg = (
                "readings must be one GraphSnapshotSequence or a tensor, got "
                f"{type(readings).__name__}. Fit one profile for each recording"
            )
            raise TypeError(msg)
        readings = readings.detach().cpu()
        weight = _checked_weight(readings, mask)
        if prior is not None:
            if period is not None and period != prior.period:
                msg = f"prior has a period of {prior.period} steps, got period={period}"
                raise ValueError(msg)
            if prior.shape.shape[1] != readings.shape[2]:
                msg = (
                    f"prior has {prior.shape.shape[1]} channels, the readings have "
                    f"{readings.shape[2]}"
                )
                raise ValueError(msg)
            period = prior.period
        slots = 1 if period is None else _checked_period(period)
        if not borrow >= 0:
            msg = f"borrow must be 0 or larger, got {borrow}"
            raise ValueError(msg)
        count = readings.shape[0]
        positions = torch.arange(count)
        origin = width = None
        shape = None if prior is None else prior.shape.detach().cpu().double()
        if step is not None and timestamps is None:
            msg = "step needs data with timestamps"
            raise ValueError(msg)
        times = None if timestamps is None else timestamps.detach().cpu().double()
        shift = 0
        if prior is not None:
            shift = prior._position_of_first(times, start, step=step, depth=3)
            if prior.origin is not None and prior.step is not None:
                if step is not None and abs(step / prior.step - 1) > _SAME_STEP:
                    msg = f"prior has steps of {prior.step:g}, got step={step:g}"
                    raise ValueError(msg)
                width = prior.step if step is None else float(step)
                # The slots stay in phase with those of the prior.
                origin = prior.origin + shift * width
        if times is not None:
            if width is None and count > 1:
                width = _checked_step(times, step, needed=slots > 1)
            if width is not None:
                if origin is None or start is not None:
                    origin = float(times[0])
                positions = _positions_of(times, origin, width)
        if shape is not None:
            shape = shape.roll(-shift, dims=0)
        elif int(positions[-1]) + 1 < slots:
            msg = (
                f"the data cover less than one period of {slots} steps. Use a shorter "
                "period, or pass the profile of a longer recording as prior"
            )
            raise ValueError(msg)
        slot = positions % slots
        double = torch.where(weight[..., None] > 0, readings.double(), 0.0)
        nodes, channels = double.shape[1:]
        cycles = torch.zeros(slots, nodes, dtype=torch.float64)
        cycles.index_add_(0, slot, weight)
        total = torch.zeros(slots, nodes, channels, dtype=torch.float64)
        total.index_add_(0, slot, double)
        average = total / cycles.clamp_min(1.0)[..., None]
        if shape is None:
            shape = _network_shape(average, cycles)
        level, swing = _fit_shape(average, cycles, shape, sized=prior is not None)
        borrowed = level + swing * shape[:, None]
        own = cycles / (cycles + borrow).clamp_min(1e-300)
        values = borrowed + own[..., None] * (average - borrowed)
        rest = ((double - values[slot]) * weight[..., None]).abs().max()
        if slots > 1 and float(rest) <= 1e-9 * float(double.abs().max()):
            warnings.warn(
                "The profile repeats the training data exactly, so no deviations are "
                "left to fit a model to. After one cycle this happens if a node has "
                "nothing to borrow from. Record more cycles or use a shorter period.",
                UserWarning,
                stacklevel=2,
            )
        dtype = readings.dtype if readings.is_floating_point() else torch.float32
        return cls(
            values=values.to(dtype),
            level=values.mean(dim=0).to(dtype),
            shape=shape.to(dtype),
            cycles=cycles.long(),
            origin=origin,
            step=width,
            entity_ids=None if names is None else tuple(names),
        )

    @property
    def period(self) -> int:
        """Return the number of steps in one cycle.

        Returns
        -------
        int
            The number, ``1`` if the profile holds only the level.
        """
        return self.values.shape[0]

    def at(
        self,
        count: int | None = None,
        *,
        start: int | None = None,
        times: Tensor | Sequence[float] | None = None,
    ) -> Tensor:
        """Return the expected readings at given times.

        Parameters
        ----------
        count : int or None, optional
            Number of successive steps. Required with ``start``.
        start : int or None, optional
            Number of steps from the first training snapshot to the first requested one.
        times : Tensor, sequence of float, or None, optional
            Times on the clock of the training timestamps, in place of ``start``. Each
            takes the nearest slot.

        Returns
        -------
        Tensor
            Values with shape ``(count, N, C)``.

        Raises
        ------
        ValueError
            If the times are missing, or given although the training data had none.
        """
        if times is not None:
            if self.origin is None or self.step is None:
                msg = (
                    "the profile was fitted without timestamps; pass start, the number "
                    "of steps since the first training snapshot"
                )
                raise ValueError(msg)
            moments = torch.as_tensor(times, dtype=torch.float64).reshape(-1)
            slot = _positions_of(moments, self.origin, self.step) % self.period
        else:
            if count is None:
                msg = "pass count, or times"
                raise ValueError(msg)
            if start is None and self.period > 1:
                msg = (
                    "pass start, the number of steps from the first training snapshot "
                    "to the first one here. It is 0 for the training data themselves"
                )
                raise ValueError(msg)
            slot = (torch.arange(count) + int(start or 0)) % self.period
        return self.values[slot.to(self.values.device)]

    def _position_of_first(
        self,
        times: Tensor | None,
        start: int | None,
        *,
        step: float | None = None,
        depth: int,
    ) -> int:
        """Return the number of steps from the first training snapshot to another one.

        Parameters
        ----------
        times : Tensor or None
            Times of the snapshots from the other one on, in double precision.
        start : int or None
            The number if the user gave it.
        step : float or None, optional
            Length of a time step if the user gave it. Default is that of the profile.
        depth : int
            Number of calls between a warning and the line of the user.

        Returns
        -------
        int
            The number.

        Raises
        ------
        ValueError
            If neither ``start`` nor the times tell it.

        Warns
        -----
        UserWarning
            If ``start`` contradicts the times.
        """
        start = None if start is None else int(start)
        if self.period == 1 and (times is None or self.origin is None):
            return start or 0
        found = None
        restarted = False
        if times is not None and self.origin is not None:
            assert self.step is not None
            # Clocks that start at 0 with every recording do not tell the time of day.
            restarted = float(times[0]) == 0.0 and self.origin >= 0.0
            if not restarted:
                length = self.step if step is None else step
                found = int(_positions_of(times[:1], self.origin, length))
        if start is None:
            if found is not None:
                return found
            if self.period == 1:
                return 0
            msg = (
                "pass start, the number of steps from the first training snapshot to "
                "the first one here. It is 0 for the training data themselves"
            )
            if restarted:
                msg = (
                    "the timestamps start at 0, so they may count from the first "
                    "snapshot of this recording and not from that of the training "
                    f"data; {msg}. GraphSnapshotSequence.from_frame gives several "
                    "tables one clock if you pass the same origin to all, a date "
                    "before the first row"
                )
            raise ValueError(msg)
        if found is not None and (found - start) % self.period != 0:
            warnings.warn(
                f"start={start} contradicts the timestamps, which put the first "
                f"snapshot {found} steps after the first training snapshot. start is "
                "used. It counts time steps, including those without a snapshot; "
                "leave it out to use the timestamps.",
                UserWarning,
                stacklevel=depth,
            )
        return start

    def _of_sequence(
        self, sequence: GraphSnapshotSequence, start: int | None
    ) -> Tensor:
        """Return the expected readings for every snapshot of a sequence.

        Parameters
        ----------
        sequence : GraphSnapshotSequence
            Snapshots.
        start : int or None
            As in :meth:`transform_sequence`.

        Returns
        -------
        Tensor
            Values with shape ``(T, N, C)``, on the device of the sequence.

        Raises
        ------
        ValueError
            If the nodes or channels differ from those of the training data, or the
            position in the cycle is unknown.
        """
        self._check_nodes(sequence.num_nodes, sequence.in_channels)
        names = sequence.entity_ids
        if None not in (names, self.entity_ids) and tuple(names) != self.entity_ids:
            same = set(names) == set(self.entity_ids)
            msg = "the nodes have other names than those of the training data" + (
                ", because they come in another order. Bring the columns into the "
                "order of profile.entity_ids"
                if same
                else ". Fit one profile for each network"
            )
            raise ValueError(msg)
        times = None
        if sequence.timestamps is not None:
            times = sequence.timestamps.detach().cpu().double()
        position = self._position_of_first(times, start, depth=4)
        steps = torch.arange(len(sequence))
        if times is not None and len(times) > 1:
            step = self.step or _checked_step(times, None, needed=False)
            by_clock = start is None and self.origin is not None
            origin = self.origin if by_clock else float(times[0])
            steps = _positions_of(times, origin, step)
            steps = steps - steps[0]
        slot = (position + steps) % self.period
        expected = self.values[slot.to(self.values.device)]
        first = sequence[0].x
        dtype = first.dtype if first.is_floating_point() else torch.float32
        return expected.to(device=first.device, dtype=dtype)

    def _check_nodes(self, nodes: int, channels: int) -> None:
        """Check that data have the nodes and channels of the training data.

        Parameters
        ----------
        nodes, channels : int
            Their numbers.

        Raises
        ------
        ValueError
            If they differ.
        """
        if (nodes, channels) != tuple(self.values.shape[1:]):
            msg = (
                f"the profile belongs to {self.values.shape[1]} nodes with "
                f"{self.values.shape[2]} channels, got {nodes} with {channels}. "
                "Fit one for each network"
            )
            raise ValueError(msg)

    def transform_sequence(
        self, sequence: GraphSnapshotSequence, *, start: int | None = None
    ) -> GraphSnapshotSequence:
        """Subtract the profile, which leaves the deviations from the usual course.

        Parameters
        ----------
        sequence : GraphSnapshotSequence
            Snapshots of the network of the training data.
        start : int or None, optional
            Number of time steps from the first training snapshot to the first one
            here: ``0`` for the training data, ``len(train)`` for data that follow
            directly if no snapshot is missing. Not needed without a period, or if both
            have timestamps of the same clock. Timestamps that start at 0 do not count
            as that, because the clock may start with every recording. They still tell
            the time between the snapshots.

        Returns
        -------
        GraphSnapshotSequence
            Copy with the deviations. Readings that are marked as missing become 0.

        Raises
        ------
        ValueError
            If ``start`` is needed and missing, or the nodes or channels differ.

        Warns
        -----
        UserWarning
            If ``start`` contradicts the timestamps.
        """
        rest = stack_sequence_features(sequence) - self._of_sequence(sequence, start)
        measured = stack_loss_masks(sequence)
        if measured is not None:
            rest = torch.where(measured.bool()[..., None].to(rest.device), rest, 0.0)
        return replace_sequence_features(sequence, rest)

    def inverse_transform_sequence(
        self, sequence: GraphSnapshotSequence, *, start: int | None = None
    ) -> GraphSnapshotSequence:
        """Add the profile to a sequence of deviations.

        Parameters
        ----------
        sequence : GraphSnapshotSequence
            Deviations.
        start : int or None, optional
            As in :meth:`transform_sequence`.

        Returns
        -------
        GraphSnapshotSequence
            Copy in the original units. Missing readings get the usual value.
        """
        values = stack_sequence_features(sequence) + self._of_sequence(sequence, start)
        return replace_sequence_features(sequence, values)

    def restore(
        self,
        forecast: Sequence[Data],
        *,
        start: int | None = None,
        times: Tensor | Sequence[float] | None = None,
    ) -> list[Data]:
        """Add the profile to the forecast of a model fitted to deviations.

        Parameters
        ----------
        forecast : sequence of Data
            Forecast of successive steps, as ``predict`` returns it.
        start : int or None, optional
            Number of steps from the first training snapshot to the first *forecast*
            one. If the last known snapshot has the position ``t``, it is ``t + 1``.
        times : Tensor, sequence of float, or None, optional
            Times of the forecast on the clock of the training timestamps, one per
            snapshot, in place of ``start``. If you needed ``start`` for the data that
            the forecast starts from, their clock is another one.

        Returns
        -------
        list of Data
            Copies with the readings in the original units.

        Raises
        ------
        ValueError
            If neither ``start`` nor ``times`` is given although the profile needs it,
            there is not one time per snapshot, or the nodes or channels differ.
        """
        if len(forecast):
            self._check_nodes(*forecast[0].x.shape)
        expected = self.at(len(forecast), start=start, times=times)
        if len(expected) != len(forecast):
            msg = f"got {len(expected)} times for {len(forecast)} snapshots"
            raise ValueError(msg)
        restored = []
        for snapshot, usual in zip(forecast, expected, strict=True):
            shifted = copy.copy(snapshot)
            shifted.x = snapshot.x + usual.to(snapshot.x)
            restored.append(shifted)
        return restored

    def state_dict(self) -> dict[str, Any]:
        """Return the profile as plain tensors and numbers, for saving.

        Returns
        -------
        dict
            Accepted by ``torch.save`` and :meth:`from_state_dict`.
        """
        tensors = {
            name: getattr(self, name).detach().cpu().clone()
            for name in ("values", "level", "shape", "cycles")
        }
        names = None if self.entity_ids is None else list(self.entity_ids)
        return {
            **tensors,
            "origin": self.origin,
            "step": self.step,
            "entity_ids": names,
        }

    @classmethod
    def from_state_dict(cls, state: Mapping[str, Any]) -> SeasonalProfile:
        """Rebuild a profile from the result of :meth:`state_dict`.

        Parameters
        ----------
        state : Mapping
            The saved values.

        Returns
        -------
        SeasonalProfile
            The profile.
        """
        names = state.get("entity_ids")
        return cls(**{**state, "entity_ids": None if names is None else tuple(names)})


def _checked_period(period: Any) -> int:
    """Return the number of steps in a cycle as an integer.

    Parameters
    ----------
    period : object
        Number given by the user.

    Returns
    -------
    int
        The number.

    Raises
    ------
    ValueError
        If it is not a whole number, or less than 1.
    """
    try:
        steps = int(period)
        valid = steps == period and steps >= 1
    except (TypeError, ValueError, OverflowError):
        valid = False
    if not valid:
        msg = f"period must be a whole number of steps, at least 1, got {period!r}"
        raise ValueError(msg)
    return steps


def _checked_mask(mask: Tensor, like: Tensor) -> Tensor:
    """Check the shape of a mask and return it as booleans on the CPU.

    Parameters
    ----------
    mask : Tensor
        Mask given by the user.
    like : Tensor
        Tensor whose first two dimensions it must have.

    Returns
    -------
    Tensor
        The mask.

    Raises
    ------
    ValueError
        If the shape is wrong.
    """
    if mask.shape != like.shape[:2]:
        msg = f"mask must have shape {tuple(like.shape[:2])}, got {tuple(mask.shape)}"
        raise ValueError(msg)
    return mask.bool().cpu()


def _checked_weight(values: Tensor, mask: Tensor | None) -> Tensor:
    """Check the readings and return 1 for each measured one.

    Parameters
    ----------
    values : Tensor
        Readings with shape ``(T, N, C)``.
    mask : Tensor or None
        Which readings were measured.

    Returns
    -------
    Tensor
        Zeros and ones with shape ``(T, N)`` in double precision.

    Raises
    ------
    ValueError
        If a shape is wrong, a measured value is not finite, or nothing was measured.
    """
    if values.ndim != 3:
        msg = f"readings must have shape (T, N, C), got {tuple(values.shape)}"
        raise ValueError(msg)
    if mask is None:
        mask = torch.ones(values.shape[:2], dtype=torch.bool)
    mask = _checked_mask(mask, values)
    if not bool(mask.any()):
        msg = "cannot fit a profile without any measured reading"
        raise ValueError(msg)
    if not bool(torch.isfinite(values.detach().cpu()[mask]).all()):
        msg = "readings contain NaN or infinite values; mark missing ones in the mask"
        raise ValueError(msg)
    return mask.double()


def _positions_of(times: Tensor, origin: float, step: float) -> Tensor:
    """Return the number of steps from the origin to each time, rounded.

    Parameters
    ----------
    times : Tensor
        Times in double precision.
    origin, step : float
        Time of the first slot, and time between slots.

    Returns
    -------
    Tensor
        Whole numbers.
    """
    return torch.floor((times - origin) / step + 0.5).long()


def _checked_step(times: Tensor, step: float | None, *, needed: bool) -> float:
    """Return the length of one time step.

    Parameters
    ----------
    times : Tensor
        Increasing times in double precision.
    step : float or None
        Length given by the user.
    needed : bool
        Whether the length matters, which it does not without a period.

    Returns
    -------
    float
        The length. It is fitted to all timestamps, so that rounded or late ones do not
        add up to a drift. After a pause of thousands of steps their number is
        uncertain; then ``step`` should be given.

    Raises
    ------
    ValueError
        If ``step`` is not positive, or it is missing and the steps are uneven.
    """
    if step is not None:
        if not step > 0:
            msg = f"step must be positive, got {step}"
            raise ValueError(msg)
        return float(step)
    gaps = times.diff()
    typical = gaps.median()
    counts = (gaps / typical).round()
    far = (gaps / typical - counts).abs() > _FAR
    if needed and float(far.double().mean()) > _UNEVEN_SHARE:
        msg = (
            f"time steps range from {float(gaps.min()):.3g} to "
            f"{float(gaps.max()):.3g}, so a number of steps does not tell how long a "
            "cycle is. Pass step, the "
            "length of one step in the unit of the timestamps: a cycle lasts period * "
            "step. For a day in hours that is period=24, step=1.0"
        )
        raise ValueError(msg)
    # Count the steps of a pause with a value that the short gaps have made precise.
    short = (counts >= 1) & (counts <= _SHORT_GAP)
    typical = gaps[short].sum() / counts[short].sum()
    counts = (gaps / typical).round()
    places = torch.cat([counts.new_zeros(1), counts.cumsum(0)])
    places = places - places.mean()
    return float(places @ (times - times.mean()) / places.square().sum())


def _network_shape(average: Tensor, cycles: Tensor) -> Tensor:
    """Return the course that all nodes share, up to their levels and sizes.

    Nodes can have gaps at different times of the day. Averaging what is left would mix
    nodes with large and small swings differently in every slot, so the level and the
    size of each node are fitted together with the shape, by turns. Every node counts
    alike, however large its swings are.

    Parameters
    ----------
    average : Tensor
        Mean reading per slot and node, with shape ``(P, N, C)``.
    cycles : Tensor
        Number of readings behind it, with shape ``(P, N)``.

    Returns
    -------
    Tensor
        Shape with ``(P, C)`` and mean 0. A node of average size has the factor 1.
    """
    weight = cycles[..., None]
    known = cycles.sum(dim=1) > 0
    seen = cycles.sum(dim=0) > 0
    total = weight.sum(dim=0).clamp_min(1.0)
    average = average - (weight * average).sum(dim=0) / total
    spread = ((weight * average.square()).sum(dim=0) / total).sqrt()
    usual = spread[seen].mean(dim=0)
    average = average / torch.where(
        spread > 1e-9 * usual, spread, usual.clamp_min(1e-300)
    )
    level = torch.zeros_like(usual)
    # Start from an average of all nodes. Those that run against one with many readings
    # count negatively, because opposite courses would cancel.
    course = weight * (average - level)
    leader = course.square().sum(dim=0).argmax(dim=0)
    leading = course.gather(1, leader[None, None].expand(len(course), 1, -1))
    size = torch.where((course * leading).sum(dim=0) < 0, -1.0, 1.0).to(level)
    shape = average.new_zeros(average.shape[0], average.shape[2])
    for _ in range(_MAX_SWEEPS):
        power = (weight * size.square()).sum(dim=1)
        course = (weight * size * (average - level)).sum(dim=1)
        course = torch.where(power > 0, course / power.clamp_min(1e-300), 0.0)
        course = _fill_slots(course, known)
        course = course - course.mean(dim=0)
        change = (course - shape).abs().max()
        shape = course
        if float(change) <= _SWEEP_TOLERANCE * float(shape.abs().max()):
            break
        level, size = _fit_shape(average, cycles, shape)
        # Only the product of size and shape is determined.
        typical = size[seen].abs().mean(dim=0)
        typical = torch.where(size[seen].sum(dim=0) < 0, -typical, typical)
        typical = torch.where(typical != 0, typical, torch.ones_like(typical))
        size, shape = size / typical, shape * typical
    if not bool(known.all()):
        warnings.warn(
            f"No node was measured in {int((~known).sum())} of {len(shape)} slots of "
            "the period. They are filled in between their neighbors. Use a longer "
            "recording, or a shorter period.",
            UserWarning,
            stacklevel=3,
        )
    return shape * usual


def _fill_slots(shape: Tensor, known: Tensor) -> Tensor:
    """Bridge unknown slots by straight lines, around the end of the period.

    Parameters
    ----------
    shape : Tensor
        Values with shape ``(P, C)``.
    known : Tensor
        Which slots are known, with shape ``(P,)``. At least one is.

    Returns
    -------
    Tensor
        Filled values.
    """
    if bool(known.all()):
        return shape
    period = len(shape)
    places = torch.nonzero(known)[:, 0]
    slots = torch.arange(period)
    after = torch.searchsorted(places, slots)
    right = places[after % len(places)] + period * (after == len(places))
    left = places[after - 1] - period * (after == 0)
    share = ((slots - left) / (right - left).clamp_min(1)).to(shape)[:, None]
    filled = shape[left % period] * (1 - share) + shape[right % period] * share
    return torch.where(known[:, None], shape, filled)


def _fit_shape(
    average: Tensor, cycles: Tensor, shape: Tensor, *, sized: bool = False
) -> tuple[Tensor, Tensor]:
    """Fit the level and the size of the swings of each node to a given shape.

    Parameters
    ----------
    average : Tensor
        Mean reading per slot and node, with shape ``(P, N, C)``.
    cycles : Tensor
        Number of readings behind it, with shape ``(P, N)``.
    shape : Tensor
        Shape of the network, with shape ``(P, C)``.
    sized : bool, optional
        Whether the shape comes from other data, which tell the usual size as well. They
        count as one more node. Default is ``False``.

    Returns
    -------
    tuple of Tensor
        Levels, and factors of the shape, both with shape ``(N, C)``. Nodes without
        readings get the average level and the usual factor.
    """
    weight = cycles[..., None]
    total = weight.sum(dim=0)
    safe = total.clamp_min(1.0)
    course = shape[:, None]
    mean = (weight * average).sum(dim=0) / safe
    middle = (weight * course).sum(dim=0) / safe
    spread = (weight * (course - middle).square()).sum(dim=0)
    together = (weight * (course - middle) * (average - mean)).sum(dim=0)
    factor = torch.where(spread > 0, together / spread.clamp_min(1e-300), 0.0)
    # A few readings do not tell the size of the swings. The usual size is worth as much
    # as it is certain: it varies between nodes, while readings vary around the shape.
    # Each node counts by how much it tells, compared with one full cycle.
    told = (spread / shape.square().sum(dim=0).clamp_min(1e-300)).clamp_max(1.0)
    usual = _weighted_median(factor, told)
    if sized:
        one = torch.ones_like(factor[:1])
        usual = _weighted_median(torch.cat([factor, one]), torch.cat([told, one]))
    # Few nodes do not tell how much sizes vary. A typical variation counts as one more.
    variation = (told * (factor - usual).square()).sum(dim=0)
    variation = variation + (_TYPICAL_VARIATION * usual).square()
    variation = variation / (told.sum(dim=0) + 1.0)
    slots = (cycles > 0).sum(dim=0)
    judged = slots > 2
    trust = told
    if bool(judged.any()):
        rest = weight * (average - mean - factor * (course - middle)).square()
        noise = rest.sum(dim=0)[judged] / (slots[judged, None] - 2)
        known = variation * spread
        both = known + noise.median(dim=0).values
        trust = torch.where(known > 0, known / both.clamp_min(1e-300), 0.0)
    swing = trust * factor + (1 - trust) * usual
    level = mean - swing * middle
    seen = total > 0
    others = (level * seen).sum(dim=0) / seen.sum(dim=0).clamp_min(1)
    return torch.where(seen, level, others), swing


def _weighted_median(values: Tensor, weights: Tensor) -> Tensor:
    """Return the value at which half of the weight is reached, for each column.

    Parameters
    ----------
    values, weights : Tensor
        Values and weights ``>= 0`` with shape ``(n, c)``.

    Returns
    -------
    Tensor
        Medians with shape ``(c,)``.
    """
    ordered, order = values.sort(dim=0)
    reached = weights.gather(0, order).cumsum(dim=0)
    place = (reached < 0.5 * reached[-1:]).sum(dim=0)
    return ordered.gather(0, place.clamp_max(len(values) - 1)[None])[0]
