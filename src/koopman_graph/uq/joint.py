"""Intervals for nodes, regions, and whole networks from joint forecast errors.

An interval for the total of a network does not follow from intervals for its nodes. If
all nodes are off in the same direction, for example because of the weather, their
errors add up, and if they are off independently, most of them cancel. A total whose
nodes are taken for independent then gets an interval that is far too narrow.
:class:`JointForecastUQ` keeps track of how the errors belong together.
"""

from __future__ import annotations

import inspect
import math
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import NormalDist
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor
from torch_geometric.data import Data

from koopman_graph.data import GraphSnapshotSequence, MultiTrajectory
from koopman_graph.data.missing import all_edges, fill_silent_nodes, forward_fill
from koopman_graph.data.scaling import replace_sequence_features, stack_loss_masks
from koopman_graph.graph_utils.topology import resolve_edge_index, snapshot_edge_weight
from koopman_graph.operators._kinds import graph_changes
from koopman_graph.uq.common import PredictionInterval, snapshot_with_features

if TYPE_CHECKING:
    from typing_extensions import Self

__all__ = ["JointForecastUQ", "SumForecast"]

# Numbers per batch when the influence of all nodes on all others is computed.
_BATCH = 2**22


@dataclass(frozen=True)
class SumForecast:
    """Forecast of weighted sums over nodes.

    Attributes
    ----------
    mean : Tensor
        Forecast with shape ``(steps, sums, channels)``.
    std : Tensor
        Typical size of its error, with the same shape.
    lower, upper : Tensor
        Ends of the interval.
    level : float
        Share of the intervals that should contain the true value.
    """

    mean: Tensor
    std: Tensor
    lower: Tensor
    upper: Tensor
    level: float


class JointForecastUQ:
    """Forecast intervals that account for related errors of different nodes.

    There are two ways to know the errors:

    * **Without further data**, for a
      :class:`~koopman_graph.baselines.GraphDMDBaseline`. The fit has estimated how
      strongly the nodes are disturbed in each step, how much of it is common to all,
      and how noisy the readings are, see
      :meth:`~koopman_graph.baselines.GraphDMDBaseline.noise_levels`. The class follows
      all of it through the forecast. This also works on a graph that the model has not
      seen. It assumes that disturbances are independent from step to step and equally
      strong at all nodes of a kind. If the model leaves something out, intervals are
      too narrow. With noisy readings, fit with ``correct_noise=True``: otherwise modes
      decay too fast, and so does the doubt about later steps. The coefficients count as
      exact, which takes a few hundred steps of training data: after fits to 40
      snapshots of 12 nodes, 90% intervals contained 67 to 73% of the totals six steps
      ahead. Common causes count as common to the whole network. If regions have causes
      of their own, their intervals are too narrow without :meth:`calibrate`.
    * **With** :meth:`calibrate`, for any model with ``predict``. Forecasts of held-out
      recordings of the same network show the errors as they are, all nodes together.
      This assumes only that later errors are like those. Prefer it if you have such
      recordings.

    Intervals are for what the sensors will show, so they include measurement noise.

    Parameters
    ----------
    model : object
        Fitted model with ``predict``. Without :meth:`calibrate` it must be a
        ``GraphDMDBaseline``.

    Examples
    --------
    Twelve nodes that share half of their disturbances:

    >>> import torch
    >>> from koopman_graph import GraphDMDBaseline, GraphSnapshotSequence
    >>> from koopman_graph.uq import JointForecastUQ
    >>> generator = torch.Generator().manual_seed(0)
    >>> first = torch.arange(12)
    >>> ring = torch.stack([torch.cat([first, (first + 1) % 12]),
    ...                     torch.cat([(first + 1) % 12, first])])
    >>> x = torch.zeros(600, 12, 1)
    >>> for t in range(599):
    ...     common = torch.randn(1, 1, generator=generator)
    ...     own = torch.randn(12, 1, generator=generator)
    ...     x[t + 1] = 0.9 * x[t] + (common + own) / 2**0.5
    >>> data = GraphSnapshotSequence.from_arrays(x, ring)
    >>> model = GraphDMDBaseline(adjacency="random_walk").fit(data)
    >>> total = JointForecastUQ(model).predict_sum(data[-1], steps=1)
    >>> bool(total.std[0, 0, 0] > 2 * 12**0.5)  # it would be 12**0.5 if independent
    True
    """

    def __init__(self, model: Any) -> None:
        """Store the model.

        Parameters
        ----------
        model : object
            Fitted model with ``predict``.

        Raises
        ------
        TypeError
            If the model cannot forecast.
        """
        if not callable(getattr(model, "predict", None)):
            msg = f"JointForecastUQ needs a model with predict, got {type(model)}"
            raise TypeError(msg)
        self.model = model
        self._errors: Tensor | None = None

    @property
    def calibrated_steps(self) -> int:
        """Return the number of steps for which errors were measured.

        Returns
        -------
        int
            ``0`` before :meth:`calibrate`.
        """
        return 0 if self._errors is None else self._errors.shape[1]

    def calibrate(
        self,
        recordings: GraphSnapshotSequence
        | MultiTrajectory
        | Sequence[GraphSnapshotSequence],
        *,
        steps: int,
        every: int | None = None,
    ) -> Self:
        """Measure the errors of forecasts of held-out recordings.

        The recordings must not have been used for the fit, and must be of the network
        that you want to forecast, with the nodes in the same order. Choose them like
        the future: if errors differ between day and night, include both.

        Where a reading is missing at the start of a forecast, the last one before it
        takes its place, so do the same when you forecast. Forecasts that start before
        the first reading of a node are left out. A node without any reading in a
        recording gets the mean of the nodes around it, as in
        :meth:`~koopman_graph.data.GraphSnapshotSequence.part`. Its own errors stay
        unknown, and its interval is infinite.

        Parameters
        ----------
        recordings : GraphSnapshotSequence, MultiTrajectory, or sequence
            One or more recordings. Known inputs and changing graphs are used as they
            were.
        steps : int
            Number of steps to forecast.
        every : int or None, optional
            Number of steps between the starts of two forecasts. Default is ``steps``,
            so that they do not overlap. Overlapping ones repeat much of each other.

        Returns
        -------
        Self
            The object.

        Raises
        ------
        ValueError
            If the recordings are too short, have different nodes, uneven time steps, or
            no complete forecast.
        """
        every = steps if every is None else every
        if steps < 1 or every < 1:
            msg = f"steps and every must be >= 1, got {steps} and {every}"
            raise ValueError(msg)
        if isinstance(recordings, GraphSnapshotSequence):
            recordings = [recordings]
        window = int(getattr(self.model, "n_delays", 1))
        kinds = bool(getattr(self.model, "edge_kinds", False))
        if any(graph_changes(item, edge_kinds=kinds) for item in recordings):
            known = inspect.signature(self.model.predict).parameters
            passes_on = any(item.kind is item.VAR_KEYWORD for item in known.values())
            if "future_topologies" not in known and not passes_on:
                msg = (
                    f"{type(self.model).__name__} cannot forecast with a changing "
                    "graph. Calibrate on recordings with a constant one"
                )
                raise ValueError(msg)
        parts, unread = [], 0
        nodes = {recording.num_nodes for recording in recordings}
        if not nodes:
            msg = "calibrate needs at least one recording"
            raise ValueError(msg)
        if len(nodes) != 1:
            msg = f"all recordings need the same nodes, got {sorted(nodes)} nodes"
            raise ValueError(msg)
        for recording in recordings:
            _check_even_steps(recording)
            masks = stack_loss_masks(recording)
            started = None
            if masks is not None:
                masks = masks.bool().cpu()
                silent = ~masks.any(dim=0)
                if bool(silent.all()):
                    unread += 1
                    continue
                started = (masks.cummax(dim=0).values | silent).all(dim=1)
                readings = torch.stack([graph.x.cpu() for graph in recording])
                readings = forward_fill(readings, masks)
                if bool(silent.any()):
                    edges = all_edges(recording)
                    readings = fill_silent_nodes(readings, ~silent, edges)
                recording = replace_sequence_features(recording, readings)
            for start in range(window - 1, len(recording) - steps, every):
                if started is not None and not bool(started[start - window + 1]):
                    continue
                errors = self._errors_from(recording, start, steps, window)
                if masks is not None:
                    seen = masks[start + 1 : start + 1 + steps]
                    errors = torch.where(seen[..., None], errors, torch.nan)
                parts.append(errors)
        if not parts:
            if unread == len(recordings):
                msg = "the recordings contain no reading"
                raise ValueError(msg)
            msg = (
                f"no recording is long enough for a forecast of {steps} steps from "
                f"{window} snapshot(s) after the first reading of every node"
            )
            raise ValueError(msg)
        self._errors = torch.stack(parts)
        return self

    def _errors_from(
        self, recording: GraphSnapshotSequence, start: int, steps: int, window: int
    ) -> Tensor:
        """Return what one forecast of a recording misses.

        Parameters
        ----------
        recording : GraphSnapshotSequence
            The recording.
        start : int
            Position of the last known snapshot.
        steps : int
            Number of steps.
        window : int
            Number of snapshots that the model needs.

        Returns
        -------
        Tensor
            Reading minus forecast with shape ``(steps, N, F)``.
        """
        options: dict[str, Any] = {}
        if recording.control_inputs is not None and getattr(
            self.model, "control_dim", 0
        ):
            options["controls"] = [
                recording.control_at(start + step) for step in range(steps)
            ]
        kinds = bool(getattr(self.model, "edge_kinds", False))
        if graph_changes(recording, edge_kinds=kinds):
            options["future_topologies"] = [
                recording[start + 1 + step] for step in range(steps)
            ]
        if window > 1:
            options["history"] = [
                recording[position] for position in range(start - window + 1, start)
            ]
        forecast = self.model.predict(recording[start], steps, **options)
        truth = [recording[start + 1 + step].x for step in range(steps)]
        return torch.stack(
            [
                reading.detach().cpu().double() - graph.x.detach().cpu().double()
                for reading, graph in zip(truth, forecast, strict=True)
            ]
        )

    def predict_interval(
        self,
        initial_graph: Data | Tensor,
        steps: int,
        *args: Any,
        level: float = 0.9,
        **options: Any,
    ) -> PredictionInterval:
        """Forecast every node with an interval.

        Parameters
        ----------
        initial_graph : Data or Tensor
            Latest snapshot.
        steps : int
            Number of steps.
        *args
            Not supported.
        level : float, optional
            Share of the intervals that should contain the true value, for each node on
            its own. Default is ``0.9``.
        **options
            Further arguments of ``predict`` of the model, such as ``history``,
            ``controls``, and ``future_topologies``.

        Returns
        -------
        PredictionInterval
            Forecast with lower and upper bounds.

        Raises
        ------
        TypeError
            If further arguments are passed by position.
        ValueError
            As for :meth:`predict_sum`.
        """
        if args:
            msg = "pass arguments after steps by name"
            raise TypeError(msg)
        forecast, values = self._forecast(initial_graph, steps, level, options)
        nodes = values.shape[1]
        if self._errors is None:
            parts = [
                self._spread(part, initial_graph, steps, options)
                for part in torch.eye(nodes, dtype=torch.float64).split(
                    self._batch(nodes)
                )
            ]
            half = _normal(level) * torch.cat(parts, dim=1)
        else:
            errors = self._known_errors(steps, nodes)
            half = _measured_width(errors.abs(), level)
        half = half.to(values)
        bounds = [
            tuple(
                snapshot_with_features(graph, value + sign * width)
                for graph, value, width in zip(forecast, values, half, strict=True)
            )
            for sign in (-1.0, 1.0)
        ]
        return PredictionInterval(
            mean=tuple(forecast),
            lower=bounds[0],
            upper=bounds[1],
            level=level,
            n_members=0 if self._errors is None else len(self._errors),
        )

    def predict_sum(
        self,
        initial_graph: Data | Tensor,
        steps: int,
        weights: Tensor | None = None,
        *,
        level: float = 0.9,
        **options: Any,
    ) -> SumForecast:
        """Forecast the total of the network, or of parts of it, with an interval.

        Parameters
        ----------
        initial_graph : Data or Tensor
            Latest snapshot.
        steps : int
            Number of steps.
        weights : Tensor or None, optional
            One row per sum with the weight of every node, with shape ``(sums, N)``, in
            the order of the nodes of ``initial_graph``. For data from a table, that is
            ``sequence.entity_ids``. For regions, use ``1`` for the nodes inside and
            ``0`` for the others. For a mean, divide by their number. Default is the
            total of all nodes.
        level : float, optional
            Share of the intervals that should contain the true value, for each sum on
            its own. Default is ``0.9``.
        **options
            Further arguments of ``predict`` of the model, such as ``history``.

        Returns
        -------
        SumForecast
            Forecast, typical error, and interval of every sum, channel, and step.

        Raises
        ------
        ValueError
            If ``weights`` do not fit, ``level`` is not between 0 and 1, there are too
            few measured errors for this level, or more steps than were calibrated.
        TypeError
            If the model needs :meth:`calibrate` first.
        """
        _, values = self._forecast(initial_graph, steps, level, options)
        nodes = values.shape[1]
        if weights is None:
            weights = torch.ones(1, nodes, dtype=torch.float64)
        weights = torch.as_tensor(weights).detach().cpu().double()
        if weights.ndim == 1:
            weights = weights[None]
        if weights.ndim != 2 or weights.shape[1] != nodes:
            msg = f"weights need shape (sums, {nodes}), got {tuple(weights.shape)}"
            raise ValueError(msg)
        if not bool(torch.isfinite(weights).all()):
            msg = "weights must be finite"
            raise ValueError(msg)
        mean = torch.einsum("sn,tnf->tsf", weights, values.double().cpu())
        if self._errors is None:
            std = self._spread(weights, initial_graph, steps, options)
            half = _normal(level) * std
        else:
            errors = self._known_errors(steps, nodes)
            # A missing reading only matters where it has a weight.
            used = (weights != 0).double()
            lost = torch.einsum("sn,otnf->otsf", used, errors.isnan().double()) > 0
            missed = torch.einsum("sn,otnf->otsf", weights, errors.nan_to_num(0.0))
            missed = torch.where(lost, torch.nan, missed)
            std = missed.square().nanmean(dim=0).sqrt().nan_to_num(torch.inf)
            half = _measured_width(missed.abs(), level)
        return SumForecast(mean, std, mean - half, mean + half, level)

    def _forecast(
        self,
        initial_graph: Data | Tensor,
        steps: int,
        level: float,
        options: dict[str, Any],
    ) -> tuple[list[Data], Tensor]:
        """Check the arguments and forecast.

        Parameters
        ----------
        initial_graph : Data or Tensor
            Latest snapshot.
        steps : int
            Number of steps.
        level : float
            Level of the intervals.
        options : dict
            Further arguments of ``predict``.

        Returns
        -------
        tuple
            Snapshots, and their values with shape ``(steps, N, F)``.

        Raises
        ------
        ValueError
            If ``level`` is out of range or more steps are asked for than calibrated.
        TypeError
            If there is no source for the errors.
        """
        if not 0.0 < level < 1.0:
            msg = f"level must be between 0 and 1, got {level}"
            raise ValueError(msg)
        if self._errors is None:
            if not callable(getattr(self.model, "noise_levels", None)):
                msg = (
                    f"{type(self.model).__name__} does not know its errors. Call "
                    "calibrate with held-out recordings first"
                )
                raise TypeError(msg)
            if getattr(self.model, "is_continuous", False):
                msg = (
                    f"{type(self.model).__name__} does not estimate noise levels. Call "
                    "calibrate with held-out recordings first"
                )
                raise TypeError(msg)
            self.model.noise_levels()
            if options.get("future_presence") is not None:
                msg = "future_presence needs calibrate with held-out recordings"
                raise ValueError(msg)
        elif steps > self.calibrated_steps:
            msg = (
                f"errors were measured for {self.calibrated_steps} steps, got {steps}. "
                "Calibrate again with more steps"
            )
            raise ValueError(msg)
        forecast = self.model.predict(initial_graph, steps, **options)
        return forecast, torch.stack([graph.x.detach() for graph in forecast])

    def _known_errors(self, steps: int, nodes: int) -> Tensor:
        """Return the measured errors for a forecast.

        Parameters
        ----------
        steps : int
            Number of steps.
        nodes : int
            Number of nodes of the forecast.

        Returns
        -------
        Tensor
            Errors with shape ``(forecasts, steps, N, F)``, ``nan`` where unknown.

        Raises
        ------
        ValueError
            If the network has another number of nodes.
        """
        assert self._errors is not None
        if self._errors.shape[2] != nodes:
            msg = (
                f"errors were measured on a network of {self._errors.shape[2]} nodes, "
                f"this one has {nodes}. Calibrate on this network, or use the noise "
                "levels of a GraphDMDBaseline without calibrate"
            )
            raise ValueError(msg)
        return self._errors[:, :steps]

    def _batch(self, nodes: int) -> int:
        """Return how many sums to follow at once.

        Parameters
        ----------
        nodes : int
            Number of nodes.

        Returns
        -------
        int
            The number, at least 1.
        """
        factors = self.model._factors_by_kind()
        channels = int(self.model.in_channels)
        return max(1, _BATCH // (nodes * channels * factors.shape[2]))

    def _spread(
        self,
        weights: Tensor,
        initial_graph: Data | Tensor,
        steps: int,
        options: dict[str, Any],
    ) -> Tensor:
        """Follow noise and disturbances through the forecast.

        The value of a sum at step ``h`` is a linear function of what happened before.
        That function is found by going back from ``h`` one step at a time.

        Parameters
        ----------
        weights : Tensor
            Weights with shape ``(sums, N)``.
        initial_graph : Data or Tensor
            Start of the forecast.
        steps : int
            Number of steps.
        options : dict
            Arguments of ``predict``.

        Returns
        -------
        Tensor
            Standard deviations with shape ``(steps, sums, channels)``.
        """
        from koopman_graph.baselines.graph_dmd import _graphs_of_steps

        model = self.model
        levels = model.noise_levels()
        channels, width = int(model.in_channels), model.latent_dim
        if isinstance(initial_graph, Tensor):
            edges = resolve_edge_index(initial_graph, options.get("edge_index"))
            initial_graph = Data(x=initial_graph, edge_index=edges)
            if options.get("edge_weight") is not None:
                initial_graph.edge_weight = options["edge_weight"]
        given = options.get("future_topologies")
        graphs = _graphs_of_steps(initial_graph, given, steps)
        sums, nodes = weights.shape
        start = weights.new_zeros(sums, channels, nodes, width)
        for channel in range(channels):
            start[:, channel, :, channel] = weights
        start = start.reshape(sums * channels, nodes, width)
        kind = torch.zeros(nodes, dtype=torch.long)
        if model._has_kinds:
            kind = model.koopman.rows_of(initial_graph, nodes)
        noise = self._start_noise(initial_graph, options.get("history") or ())
        # The reading at the end is noisy, too.
        ending = weights.square().sum(dim=1)[:, None] * levels.measurement

        def added(influence: Tensor) -> Tensor:
            """Return the variance that the disturbances of one step add.

            Parameters
            ----------
            influence : Tensor
                Effect of the state after that step, with shape ``(K, N, d)``.

            Returns
            -------
            Tensor
                Variances with shape ``(K,)``.
            """
            same = torch.arange(len(levels.process))
            own = (levels.process - levels.shared[same, same])[kind]
            single = torch.einsum("kna,nab,knb->k", influence, own, influence)
            whole = influence.new_zeros(len(influence), len(same), width)
            whole.index_add_(1, kind, influence)
            both = torch.einsum("kga,ghab,khb->k", whole, levels.shared, whole)
            return single + both

        def initial(influence: Tensor) -> Tensor:
            """Return the variance due to noise in the readings at the start.

            Parameters
            ----------
            influence : Tensor
                Effect of the first state, with shape ``(K, N, d)``.

            Returns
            -------
            Tensor
                Variances with shape ``(K,)``.
            """
            return torch.einsum("kna,naj->knj", influence, noise).square().sum((1, 2))

        variances = []
        if all(graph is graphs[0] for graph in graphs):
            influence, total = start, start.new_zeros(len(start))
            for _ in range(steps):
                total = total + added(influence)
                influence = _go_back(model, influence, graphs[0], kind)
                variances.append(total + initial(influence))
        else:
            for last in range(steps):
                influence, total = start, start.new_zeros(len(start))
                for step in range(last, -1, -1):
                    total = total + added(influence)
                    influence = _go_back(model, influence, graphs[step], kind)
                variances.append(total + initial(influence))
        found = torch.stack(variances).reshape(steps, sums, channels) + ending
        return found.clamp_min(0.0).sqrt()

    def _start_noise(self, initial_graph: Data, history: Sequence[Data]) -> Tensor:
        """Return how noise of the first readings moves the first state.

        Parameters
        ----------
        initial_graph : Data
            Latest snapshot.
        history : sequence of Data
            Snapshots before it.

        Returns
        -------
        Tensor
            Change of every observable of a node by one standard deviation of the noise
            in each of its readings, with shape ``(N, d, delays * F)``.
        """
        model = self.model
        window = [*history, initial_graph][-model.delays :]
        window = [window[0]] * (model.delays - len(window)) + window
        newest_first = [graph.x.detach().cpu().double() for graph in reversed(window)]
        states = torch.cat(newest_first, dim=-1)
        size = model.noise_levels().measurement_std.repeat(model.delays)
        columns = []
        for position, step in enumerate(size.tolist()):
            shift = torch.zeros_like(states)
            shift[:, position] = step
            change = 0.5 * (model._lift(states + shift) - model._lift(states - shift))
            columns.append(torch.where(torch.isfinite(change), change, 0.0))
        return torch.stack(columns, dim=-1)


def _go_back(model: Any, influence: Tensor, graph: Data, kind: Tensor) -> Tensor:
    """Turn the effect of the state after a step into that of the state before it.

    Parameters
    ----------
    model : GraphDMDBaseline
        The model.
    influence : Tensor
        Effect of the state after the step on ``K`` numbers, with shape ``(K, N, d)``.
    graph : Data
        Graph of the step.
    kind : Tensor
        Position of the kind of every node.

    Returns
    -------
    Tensor
        Effect of the state before the step, with the same shape.
    """
    from koopman_graph.identification.graph_operator import _regressors

    operator = model.koopman
    weight = snapshot_edge_weight(graph)
    groups = operator.edge_groups(graph) if model._has_kinds else None
    factors = model._factors_by_kind()[kind]
    with torch.enable_grad():
        state = torch.zeros_like(influence).requires_grad_(True)
        terms = _regressors(
            operator,
            state,
            graph.edge_index.cpu(),
            None if weight is None else weight.detach().cpu().double(),
            groups=groups,
        )
        after = torch.einsum("knp,nap->kna", terms, factors[:, :, : terms.shape[-1]])
        # The step is linear, so its derivative is the same everywhere.
        return torch.autograd.grad(after, state, influence)[0]


def _normal(level: float) -> float:
    """Return the half width of an interval of the normal distribution.

    Parameters
    ----------
    level : float
        Level of the interval.

    Returns
    -------
    float
        Half width in standard deviations.
    """
    return NormalDist().inv_cdf(0.5 + 0.5 * level)


def _measured_width(sizes: Tensor, level: float) -> Tensor:
    """Return the width that enough of the measured errors do not exceed.

    Parameters
    ----------
    sizes : Tensor
        Absolute errors, one forecast per entry of the first axis. ``nan`` if unknown.
    level : float
        Level of the interval.

    Returns
    -------
    Tensor
        Widths without the first axis, infinite where no error is known.

    Raises
    ------
    ValueError
        If there are too few errors for this level.
    """
    known = (~sizes.isnan()).sum(dim=0)
    rank = torch.ceil((known + 1) * level - 1e-9).long()
    few = (rank > known) & (known > 0)
    if bool(few.any()):
        needed = math.ceil(level / (1.0 - level) - 1e-9)
        msg = (
            f"a level of {level:g} needs at least {needed} measured errors, and there "
            f"are only {int(known[few].min())} for some node or sum. Calibrate with "
            "longer recordings, or with a smaller every"
        )
        raise ValueError(msg)
    # Unknown errors are sorted to the end.
    ordered = sizes.nan_to_num(torch.inf).sort(dim=0).values
    width = ordered.gather(0, (rank - 1).clamp_min(0)[None])[0]
    return torch.where(known > 0, width, torch.inf)


def _check_even_steps(recording: GraphSnapshotSequence) -> None:
    """Refuse recordings with uneven time steps.

    Parameters
    ----------
    recording : GraphSnapshotSequence
        The recording.

    Raises
    ------
    ValueError
        If the steps differ by more than 1%.
    """
    if recording.timestamps is None or len(recording) < 3:
        return
    steps = torch.diff(recording.timestamps.double())
    if float(steps.max() - steps.min()) > 0.01 * float(steps.mean()):
        msg = "calibrate needs evenly spaced snapshots, resample the recording first"
        raise ValueError(msg)
