"""Rates of change shared by all nodes of a graph, fitted by least squares.

:class:`~koopman_graph.baselines.GraphDMDBaseline` fits the map from one snapshot to the
next, which means something only if all steps are equally long.
:class:`GraphRateBaseline` fits the rates behind it,

.. math::

    \\frac{d\\psi}{dt} = \\psi L_{self}^\\top + \\hat A \\psi L_{nbr}^\\top + U B ,

so every interval may have its own length, and the coefficients have physical units.
"""

from __future__ import annotations

import itertools
import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor
from torch_geometric.data import Data

from koopman_graph._linalg import lstsq
from koopman_graph.baselines._graph_lift import GraphDictionary
from koopman_graph.baselines.graph_dmd import (
    GraphDMDBaseline,
    _edges_of,
    _places,
)
from koopman_graph.baselines.state_space import StateSpace
from koopman_graph.data import GraphSnapshotSequence
from koopman_graph.operators._growth import _growth_rate, graph_eigenvalues
from koopman_graph.operators.continuous_graph import ContinuousGraphKoopmanOperator
from koopman_graph.operators.graph import GraphKoopmanOperator
from koopman_graph.operators.graph_types import GraphAdjacency
from koopman_graph.spectrum_types import KoopmanSpectrum

if TYPE_CHECKING:
    from koopman_graph.identification import GraphRegression
    from koopman_graph.identification._instruments import CorrectedFit
    from koopman_graph.identification._rates import (
        NetworkFlow,
        RateRecording,
        RateSolution,
        Solver,
    )
    from koopman_graph.identification._running import DesignSummary

__all__ = ["GraphRateBaseline"]

# Fewer readings per cycle than this cannot be told from a slower oscillation if they
# are evenly spaced, or leave little margin.
_READINGS_PER_CYCLE = 3.0
# The fit starts with intervals up to this many times the median. Longer ones may turn
# the fastest oscillation by this angle at most.
_TYPICAL = 1.5
_LARGEST_TURN = 2.0
_EXTENSIONS = 4
_ROWS_PER_TERM = 10
# Error over an interval, relative to the change: good enough not to look for another
# solution, and too bad to use.
_WELL_EXPLAINED = 0.3
_USELESS = 1.5
# The same for the shortest intervals alone. The change over them is mostly noise if
# they are very short, and even the best forecast is then no better than no change.
_USELESS_SHORT = 1.2
# Two solutions are about equally good if their squared errors differ by less than this
# factor for every length of the intervals. Even without any dynamics, smoothing the
# noise of the readings can halve the error over a short interval.
_CLOSE = 2.0
# Of those, the better one leaves errors that earlier readings do not predict. This much
# more, relative and absolute, is no clear difference.
_AS_GOOD = 1.5
_BY_CHANCE = 10.0
# Among what is left, solutions are equally likely if the logarithms of their
# likelihoods differ by this at most.
_EQUAL = 5.0
# Squared errors beyond this many times the change are equally bad.
_LOST = 4.0
# The shortest intervals speak for other rates if those reduce the squared error over
# them by this factor.
_DISPUTED = 4.0
# They also do if earlier readings predict this much more of the errors, relative and
# absolute, than of those of the other rates.
_LEFT_OVER = 1.5
_LEFT_BY_CHANCE = 30.0
_CONTRADICTED = "the shortest intervals speak for other rates"
# Largest network with coupling in two directions that is decomposed.
_MAX_STATES = 1024


class GraphRateBaseline(GraphDMDBaseline):
    """Fit rates of change shared by all nodes, for snapshots at any times.

    Use it if the time between snapshots varies, or if you want coefficients per unit of
    time. For evenly spaced data and forecasts,
    :class:`~koopman_graph.baselines.GraphDMDBaseline` with
    :func:`~koopman_graph.baselines.select_graph_dmd` is faster and can use delays.

    A rate connects a node to its neighbors only. Over a step the influence travels
    farther, so one hop here often replaces several hops of a step model.

    The time between snapshots comes from ``timestamps``. Either all recordings have
    them or none, and then all steps last ``time_step``. Inputs count as constant from
    one snapshot to the next. The rest of :meth:`fit` works as in the base class.

    An oscillation needs about three snapshots per cycle, and the fit warns if a typical
    interval is longer. Pauses and bursts of readings do no harm: long intervals are
    left out if the fastest mode turns or decays far within them. :meth:`summary` tells
    how many.

    Parameters
    ----------
    time_step : float or None, optional
        Time between the forecasts of :meth:`predict`. ``None`` (default) takes the
        typical interval of the training data. It is also the interval of training data
        without timestamps, then ``1.0`` by default.
    adjacency : {"symmetric", "random_walk", "dual_random_walk", "laplacian"} or None, \
optional
        How a node sees its neighbors, as in
        :class:`~koopman_graph.baselines.GraphDMDBaseline`. ``"laplacian"`` fits
        diffusion, circuits, and power grids.
    filter_degree : {0, 1}, optional
        ``0`` ignores the graph. Default is ``1``.
    dictionary : {"linear", "affine", "quadratic"} or callable, optional
        Node-wise observables, as in :class:`~koopman_graph.baselines.GraphDMDBaseline`.
        Default is ``"affine"``.
    ridge : float, optional
        Relative ridge weight. Default is ``1e-8``.
    correct_noise : bool, optional
        Whether to correct the fit for measurement noise, as in
        :class:`~koopman_graph.baselines.GraphDMDBaseline`, and to compute standard
        errors for :meth:`mode_intervals` and :meth:`standard_errors`. The fit then
        needs four snapshots per recording. Default is ``True``, unlike there, because
        noise in short intervals distorts rates even more than steps. With ``False``,
        decay rates come out too fast if the readings are noisy.

    Attributes
    ----------
    operator : ContinuousGraphKoopmanOperator or None
        Fitted rates in double precision, ``None`` before :meth:`fit`.

    Examples
    --------
    Heat on a small ring, measured at random times. The rates come out exactly:

    >>> import torch
    >>> from koopman_graph.baselines import GraphRateBaseline
    >>> from koopman_graph.data import GraphSnapshotSequence
    >>> node = torch.arange(6)
    >>> ring = torch.stack([node, (node + 1) % 6])
    >>> ring = torch.cat([ring, ring.flip(0)], dim=1)
    >>> links = torch.zeros(6, 6, dtype=torch.float64)
    >>> links[ring[0], ring[1]] = 1.0
    >>> cooling = -0.1 * torch.eye(6) - 0.5 * (2 * torch.eye(6) - links)
    >>> times = torch.tensor([0.0, 0.3, 0.4, 1.1, 1.3, 2.4], dtype=torch.float64)
    >>> start = torch.tensor([5.0, 0, 1, 0, 0, 2], dtype=torch.float64)
    >>> heat = torch.stack([torch.matrix_exp(t * cooling) @ start for t in times])
    >>> data = GraphSnapshotSequence.from_arrays(
    ...     heat[..., None], ring, timestamps=times, dtype=torch.float64
    ... )
    >>> model = GraphRateBaseline(
    ...     adjacency="laplacian", dictionary="linear", correct_noise=False
    ... ).fit(data)
    >>> {term: round(rate, 4) for term, rate in model.coefficients()["x0"].items()}
    {'x0': -0.1, 'L(x0)': -0.5}
    """

    is_continuous = True
    dynamics_mode = "continuous"
    uses_graph_koopman = False
    uses_continuous_graph_koopman = True
    _format = "koopman_graph.GraphRateBaseline"
    _equations_heading = "Rate of change of each channel:"
    _table_prefix = "rate of"

    def __init__(
        self,
        *,
        time_step: float | None = None,
        adjacency: GraphAdjacency | None = None,
        filter_degree: int = 1,
        dictionary: GraphDictionary = "affine",
        ridge: float = 1e-8,
        correct_noise: bool = True,
    ) -> None:
        """Validate and store the settings.

        Parameters
        ----------
        time_step, adjacency, filter_degree, dictionary, ridge, correct_noise
            See the class docstring.

        Raises
        ------
        ValueError
            If a setting is out of range.
        """
        if filter_degree not in (0, 1):
            msg = (
                f"filter_degree must be 0 or 1, got {filter_degree}: rates act between "
                "neighbors, and influence travels farther with time"
            )
            raise ValueError(msg)
        super().__init__(
            time_step=1.0 if time_step is None else time_step,
            adjacency=adjacency,
            filter_degree=filter_degree,
            dictionary=dictionary,
            ridge=ridge,
            correct_noise=correct_noise,
        )
        self._names_time_step = time_step is not None

    @property
    def _error_share(self) -> float:
        """Return the share of the error of an interval that counts into its average.

        With instruments every share is right, and one half settles fastest.

        Returns
        -------
        float
            The share.
        """
        return 0.5 if self.correct_noise else 0.0

    def _settings(self) -> dict[str, Any]:
        """Return the arguments with which the model was created.

        Returns
        -------
        dict
            One entry per argument.
        """
        settings = super()._settings()
        for name in ("delays", "node_kinds", "edge_kinds"):
            del settings[name]
        return settings

    def _intervals_of(self, trajectory: GraphSnapshotSequence) -> Tensor:
        """Return the time between the snapshots of a trajectory.

        Parameters
        ----------
        trajectory : GraphSnapshotSequence
            The trajectory.

        Returns
        -------
        Tensor
            Lengths with shape ``(T - 1,)`` in double precision.
        """
        if trajectory.timestamps is None:
            return torch.full(
                (len(trajectory) - 1,), self.time_step, dtype=torch.float64
            )
        return trajectory.timestamps.detach().cpu().double().diff()

    def _remember(
        self,
        trajectories: Sequence[GraphSnapshotSequence],
        regressions: Sequence[GraphRegression],
        summary: DesignSummary,
    ) -> None:
        """Store what later calls need to know about the training data.

        Parameters
        ----------
        trajectories, regressions, summary
            As in the base class.
        """
        super()._remember(trajectories, regressions, summary)
        training = self._require_training()
        self._training = replace(
            training,
            rows=training.rows - self._too_long,
            too_long=self._too_long,
            problem=_CONTRADICTED if self._disputed else training.problem,
        )

    def _steps_of(self, trajectory: GraphSnapshotSequence) -> int:
        """Return the length of a trajectory in steps of ``time_step``.

        Parameters
        ----------
        trajectory : GraphSnapshotSequence
            Training trajectory.

        Returns
        -------
        int
            The number of steps, rounded up.
        """
        intervals = self._intervals_of(trajectory)
        # Pauses that the fit left out are no part of what the model describes.
        length = float(intervals[intervals <= self._longest].sum())
        return max(1, math.ceil(length / self.time_step - 1e-9))

    def _stretches_of(
        self, trajectory: GraphSnapshotSequence
    ) -> list[tuple[int, int, Tensor]]:
        """Split a trajectory at its pauses.

        A burst of readings within less than a usual interval is left out. Noise would
        make it seem to grow without bound.

        Parameters
        ----------
        trajectory : GraphSnapshotSequence
            Training trajectory.

        Returns
        -------
        list of (int, int, Tensor)
            First snapshot of each part, the one after its last, and the times of all
            snapshots in units of ``time_step``.
        """
        intervals = self._intervals_of(trajectory).double().cpu()
        times = torch.cat([intervals.new_zeros(1), intervals.cumsum(dim=0)])
        ends = torch.nonzero(intervals > self._longest)[:, 0] + 1
        return [
            (first, stop, times / self.time_step)
            for first, stop in itertools.pairwise([0, *ends.tolist(), len(trajectory)])
            if float(times[stop - 1] - times[first]) >= self._usual
        ]

    def _estimate(
        self,
        trajectories: Sequence[GraphSnapshotSequence],
        regressions: Sequence[GraphRegression],
        constant: int | None,
        num_inputs: int,
    ) -> tuple[Tensor, CorrectedFit | None]:
        """Solve for the rates.

        Parameters
        ----------
        trajectories, regressions, constant, num_inputs
            As in the base class. The regressions are those of the steps.

        Returns
        -------
        tuple
            Rates, and the result of the noise correction, or ``None`` without it.

        Raises
        ------
        ValueError
            If only some trajectories have timestamps.
        """
        timed = {trajectory.has_timestamps for trajectory in trajectories}
        if len(timed) > 1:
            msg = "either all trajectories need timestamps or none"
            raise ValueError(msg)
        if timed == {True} and not self._names_time_step:
            steps = torch.cat([self._intervals_of(item) for item in trajectories])
            self.time_step = float(steps.median())
        reader = self._require_operator()
        recordings = [
            self._recording(trajectory, regression)
            for trajectory, regression in zip(trajectories, regressions, strict=True)
        ]
        solve = partial(self._solve_rates, constant=constant, num_inputs=num_inputs)
        self._disputed = False
        solution, recordings_used = self._fit_by_length(
            recordings, trajectories, reader, solve
        )
        corrected = None
        if self.correct_noise:
            corrected = self._uncertainty(
                recordings_used, reader, solve, solution, constant, num_inputs
            )
            if self._disputed:
                corrected = replace(corrected, deviations=None, problem=_CONTRADICTED)
        # One warning is enough if the rates are of no use.
        self._distrusted = self._disputed or not solution.settled
        if not solution.settled:
            warnings.warn(
                "The rates did not settle, so do not use them. The usual reason is a "
                "mode that is too fast for the time between snapshots: an oscillation "
                "needs about three snapshots per cycle. Sample faster, or fit steps "
                "with GraphDMDBaseline if the snapshots are evenly spaced.",
                UserWarning,
                stacklevel=4,
            )
        elif self._disputed:
            warnings.warn(
                "The shortest intervals speak for other rates than those that explain "
                "all of the data best, so do not use the rates. The usual "
                "reason is an oscillation that is too fast for most of the intervals. "
                "Record more short ones, or fit only them.",
                UserWarning,
                stacklevel=4,
            )
        elif (corrected is None or corrected.problem is not None) and (
            self._contradicts(recordings_used, reader, solution.factors)
        ):
            warnings.warn(
                "The rates predict the change over an interval worse than no change "
                "at all, so do not use them. A mode may be too fast for the time "
                "between snapshots, or the model lacks a term that matters.",
                UserWarning,
                stacklevel=4,
            )
        else:
            self._warn_about_sampling(solution.factors, trajectories)
        self._recordings = recordings
        self._longest = max(
            float(used.weights().max())
            for used in recordings_used
            if len(used.regression.design)
        )
        self._usual = float(
            torch.cat([used.intervals.cpu() for used in recordings_used]).median()
        )
        self._too_long = sum(
            len(all_.regression.design) - len(used.regression.design)
            for all_, used in zip(recordings, recordings_used, strict=True)
        )
        return solution.factors, corrected

    def _fit_by_length(
        self,
        recordings: Sequence[RateRecording],
        trajectories: Sequence[GraphSnapshotSequence],
        reader: GraphKoopmanOperator,
        solve: Solver,
    ) -> tuple[RateSolution, Sequence[RateRecording]]:
        """Fit the rates to intervals that are short enough to tell them.

        Over a long interval an oscillation turns so far that wrong rates can explain
        the readings, too. Over a very short one, noise hides the change. The fit
        therefore starts several times: from all intervals, from those of typical
        length, and from the shortest ones up to every length. Each time it then leaves
        out intervals over which the fastest mode that it has found turns or decays too
        far. The solution wins that explains intervals of every length about as well as
        any other does. If several do, solutions drop out whose errors can be predicted
        from earlier readings: these show changes that the solution misses, but share
        no noise with them. The most likely one of the others is the result.

        Parameters
        ----------
        recordings : sequence of RateRecording
            Training data.
        trajectories : sequence of GraphSnapshotSequence
            The same recordings, for their graphs.
        reader : GraphKoopmanOperator
            Operator that sets how nodes read their neighbors.
        solve : callable
            Solver of the regressions.

        Returns
        -------
        tuple
            The rates, and the recordings with the rows that were used.
        """
        from koopman_graph.identification._rates import fit_rates

        lengths = torch.cat([recording.weights() for recording in recordings])
        typical = _TYPICAL * float(lengths.median())
        needed = _ROWS_PER_TERM * reader.latent_dim * (2 + self.control_dim)
        starts = [float(lengths.max()), typical]
        kind = self._kinds_of_length(lengths)
        starts += [float(lengths[kind == value].max()) for value in kind.unique()]
        longest = torch.stack([lengths[kind == value].max() for value in kind.unique()])
        rows_of_class = torch.bincount(kind)
        found: list[_Candidate] = []
        first: tuple[RateSolution, Sequence[RateRecording]] | None = None
        tried: list[int] = []
        for limit in starts:
            count = int((lengths <= limit).sum())
            if count in tried or (tried and count < needed):
                continue
            tried.append(count)
            used = [recording.up_to(limit) for recording in recordings]
            solution = fit_rates(used, reader, solve, self._error_share)
            for _ in range(_EXTENSIONS):
                if not solution.settled:
                    break
                turning, fastest, _ = self._fastest_modes(
                    solution.factors, trajectories
                )
                # An interval over which a mode has decayed does not tell its rate.
                allowed = max(typical, _LARGEST_TURN / max(fastest, 1e-300))
                allowed = min(allowed, _LARGEST_TURN / max(turning, 1e-300))
                if float((lengths <= allowed).sum()) < needed:
                    break
                same = torch.equal(lengths <= allowed, lengths <= limit)
                limit = allowed
                if same:
                    break
                used = [recording.up_to(limit) for recording in recordings]
                solution = fit_rates(
                    used, reader, solve, self._error_share, start=solution.factors
                )
            if first is None:
                first = solution, used
            if not solution.settled:
                continue
            errors = self._errors(recordings, reader, solution.factors)
            found.append(_Candidate(solution, used, errors, longest <= limit))
            if bool((errors.ratio < _WELL_EXPLAINED**2).all()):
                break
        if not found:
            assert first is not None
            return first
        # How much worse than the best solution each one is, for its worst length. Many
        # short intervals that hold little but noise must not outvote a few long ones.
        logs = torch.stack([entry.errors.logs(entry.known) for entry in found])
        enough = rows_of_class >= min(needed, int(rows_of_class.max()))
        excess = (logs - logs.amin(dim=0))[:, enough].amax(dim=1)
        close = excess <= excess.min() + math.log(_CLOSE)
        # A right solution leaves nothing that earlier readings could predict.
        left = torch.stack([entry.errors.left(entry.known) for entry in found])
        left = left[:, enough].sum(dim=1)
        good = close & (left <= _AS_GOOD * left[close].min() + _BY_CHANCE)
        # What remains differs by little per row, but there are many rows.
        channels = found[0].errors.missed.shape[1]
        surprise = 0.5 * channels * (logs @ (rows_of_class * enough).double())
        good &= surprise <= surprise[good].min() + _EQUAL
        chosen = max(
            (entry for entry, fine in zip(found, good, strict=True) if fine),
            key=lambda entry: sum(len(part.regression.design) for part in entry.used),
        )
        # The shortest intervals can still speak against the choice: they fit other
        # rates far better, or earlier readings predict what the chosen ones miss there.
        place = int(torch.nonzero(enough)[0])
        shortest = torch.stack([entry.errors.missed[place] for entry in found])
        most = _DISPUTED * shortest.amin(dim=0) + 1e-12 * chosen.errors.changed[place]
        remains = [entry.errors.left(entry.known)[place] for entry in found]
        beyond = _LEFT_OVER * min(remains) + _LEFT_BY_CHANCE
        self._disputed = bool(
            (chosen.errors.missed[place] > most).any()
            or chosen.errors.left(chosen.known)[place] > beyond
        )
        return chosen.solution, chosen.used

    @staticmethod
    def _kinds_of_length(lengths: Tensor) -> Tensor:
        """Sort intervals into classes whose lengths differ by a factor of two at most.

        Parameters
        ----------
        lengths : Tensor
            Lengths of the intervals.

        Returns
        -------
        Tensor
            Number of the class of each, larger for longer ones.
        """
        kind = torch.log2(lengths / lengths.median()).round().long()
        return kind.unique(return_inverse=True)[1]

    def _errors(
        self,
        recordings: Sequence[RateRecording],
        reader: GraphKoopmanOperator,
        factors: Tensor,
    ) -> _LengthErrors:
        """Return the errors over intervals of different lengths.

        Parameters
        ----------
        recordings : sequence of RateRecording
            Data to compare with.
        reader : GraphKoopmanOperator
            Operator that sets how nodes read their neighbors.
        factors : Tensor
            Rates.

        Returns
        -------
        _LengthErrors
            Errors of the measured channels for each class of lengths.
        """
        from koopman_graph.identification._instruments import _earlier_row

        channels = int(self.in_channels or 0)
        lengths = torch.cat([recording.weights() for recording in recordings])
        kind = self._kinds_of_length(lengths)
        errors, changes, readings = [], [], []
        for recording in recordings:
            assert recording.regression.rows is not None
            place, node = recording.positions(), recording.regression.rows[:, 1]
            end = recording.solve(reader, factors)[0]
            errors.append((end - recording.last)[place, node, :channels])
            changes.append((recording.last - recording.first)[place, node, :channels])
            readings.append(recording.last[place, node, :channels])
        rows = torch.bincount(kind)
        last = torch.cat(readings).double()
        around = last - last.mean(dim=0)
        error, change = torch.cat(errors).double(), torch.cat(changes).double()
        missed, changed, spread = (
            torch.zeros(len(rows), channels, dtype=torch.float64).index_add_(
                0, kind, values.square()
            )
            / rows[:, None]
            for values in (error, change, around)
        )
        regressions = [recording.regression for recording in recordings]
        before = _earlier_row(_places(regressions), 1)
        states = torch.cat([regression.design for regression in regressions]).double()
        return _LengthErrors(
            missed=torch.nan_to_num(missed, nan=math.inf, posinf=math.inf),
            changed=changed,
            idle=torch.minimum(changed, spread),
            predicted=_predicted(error, states, before, kind),
        )

    def _contradicts(
        self,
        recordings: Sequence[RateRecording],
        reader: GraphKoopmanOperator,
        factors: Tensor,
    ) -> bool:
        """Return whether rates are worse than useless for some of the data.

        Parameters
        ----------
        recordings, reader, factors
            As in :meth:`_errors`.

        Returns
        -------
        bool
            ``True`` if repeating the reading is a better forecast, over all of these
            intervals or over the shortest ones. Rates that only fit the long ones are
            an alias.
        """
        errors = self._errors(recordings, reader, factors)
        lengths = torch.cat([recording.weights() for recording in recordings])
        rows = torch.bincount(self._kinds_of_length(lengths))
        moving = (errors.changed > 0).sum(dim=1).clamp_min(1)
        ratio = errors.ratio.sum(dim=1) / moving
        # A class with a few rows shows nothing.
        ratio = ratio[rows >= min(_ROWS_PER_TERM * reader.latent_dim, int(rows.max()))]
        return bool(ratio.mean() > _USELESS**2 or ratio[0] > _USELESS_SHORT**2)

    def _fastest_modes(
        self, factors: Tensor, trajectories: Sequence[GraphSnapshotSequence]
    ) -> tuple[float, float, float]:
        """Return how fast modes turn, change, and decay at most on the training graphs.

        Parameters
        ----------
        factors : Tensor
            Rates.
        trajectories : sequence of GraphSnapshotSequence
            Training trajectories.

        Returns
        -------
        tuple of float
            Largest angular frequency, size of an eigenvalue, and rate of decay, per
            unit of time. ``0`` if they are not known.
        """
        turning = fastest = decay = 0.0
        for trajectory in trajectories:
            edges, weight = _edges_of(trajectory[0])
            values = self._network_rates(factors, edges, weight, trajectory.num_nodes)
            if values is not None:
                turning = max(turning, float(values.imag.abs().max()))
                fastest = max(fastest, float(values.abs().max()))
                decay = max(decay, float(-values.real.min()))
        return turning, fastest, decay

    def _recording(
        self, trajectory: GraphSnapshotSequence, regression: GraphRegression
    ) -> RateRecording:
        """Prepare one trajectory for the fit.

        Parameters
        ----------
        trajectory : GraphSnapshotSequence
            Training trajectory.
        regression : GraphRegression
            Regression of its steps.

        Returns
        -------
        RateRecording
            States, intervals, graphs, and inputs.
        """
        from koopman_graph.identification._rates import RateRecording

        steps = len(trajectory) - 1
        edges, weight = _edges_of(trajectory[0])
        owner = None
        if trajectory.is_dynamic_topology:
            graphs = [_edges_of(trajectory[step + 1]) for step in range(steps)]
            edges = torch.cat([graph[0] for graph in graphs], dim=1)
            counts = torch.tensor([graph[0].shape[1] for graph in graphs])
            owner = torch.arange(steps).repeat_interleave(counts)
            if any(graph[1] is not None for graph in graphs):
                weight = torch.cat(
                    [
                        torch.ones(graph[0].shape[1], dtype=torch.float64)
                        if graph[1] is None
                        else graph[1].double()
                        for graph in graphs
                    ]
                )
            else:
                weight = None
        inputs = trajectory.control_inputs
        if inputs is not None:
            inputs = inputs[:steps].detach().cpu().double()
            if inputs.ndim == 2:
                inputs = inputs[:, None].expand(-1, trajectory.num_nodes, -1)
        readings = self._fill_gaps(trajectory).readings
        states = self._lift_windows(readings, 0, len(trajectory))
        return RateRecording(
            first=states[:-1],
            last=states[1:],
            steps=torch.arange(steps),
            intervals=self._intervals_of(trajectory),
            edges=edges,
            weight=weight,
            owner=owner,
            inputs=inputs,
            regression=regression,
        )

    def _solve_rates(
        self,
        blocks: Sequence[GraphRegression],
        weight: Tensor,
        *,
        constant: int | None,
        num_inputs: int,
    ) -> Tensor:
        """Solve the regression for given average states.

        Parameters
        ----------
        blocks : sequence of GraphRegression
            Regressions of the rates.
        weight : Tensor
            Weight of every row.
        constant : int or None
            Position of the constant observable.
        num_inputs : int
            Number of control inputs.

        Returns
        -------
        Tensor
            Rates with shape ``(d, p)``.
        """
        from koopman_graph.identification.graph_operator import RowBlock, solve_rows

        if self.correct_noise:
            return self._solve_corrected(
                blocks, constant, num_inputs, weight=weight, with_errors=False
            ).solution
        root = weight[:, None]
        design = root * torch.cat([block.design for block in blocks])
        target = root * torch.cat([block.target for block in blocks])
        moved = (root * torch.cat([block.movement() for block in blocks])).square()
        guessed = torch.cat(
            [
                torch.zeros(len(block.design), dtype=torch.bool)
                if block.bridged is None
                else block.bridged
                for block in blocks
            ]
        )
        parts = [
            RowBlock(
                design[rows],
                target[rows],
                moved[rows].sum(dim=0),
                # The weights have mean square 1, over all rows.
                float(weight[rows].square().sum()),
                constant,
            )
            for rows in (~guessed, guessed)
        ]
        return solve_rows(*parts, ridge=self.ridge, channels=self.in_channels)[0]

    def _uncertainty(
        self,
        recordings: Sequence[RateRecording],
        reader: GraphKoopmanOperator,
        solve: Solver,
        solution: RateSolution,
        constant: int | None,
        num_inputs: int,
    ) -> CorrectedFit:
        """Compute how the rates change without each group of data.

        Parameters
        ----------
        recordings, reader, solve, solution
            As in :func:`~koopman_graph.identification._rates.settled_changes`.
        constant : int or None
            Position of the constant observable.
        num_inputs : int
            Number of control inputs.

        Returns
        -------
        CorrectedFit
            Changes of the rates.
        """
        from koopman_graph.identification._rates import settled_changes

        weight = torch.cat([recording.weights() for recording in recordings])
        weight = weight / weight.square().mean().sqrt()
        share = self._error_share
        blocks = [
            recording.at_average(reader, solution.factors, share)
            for recording in recordings
        ]
        result = self._solve_corrected(blocks, constant, num_inputs, weight=weight)
        if not solution.settled:
            return replace(result, deviations=None, problem="the rates did not settle")
        if result.deviations is None:
            return result
        moving = (result.deviations != 0).any(dim=0) & torch.isfinite(solution.units)
        if constant is not None:
            # Offsets of the equations do not feed back into the averages of deviations.
            moving[constant] = False
        scaled = (result.deviations / solution.units)[:, moving]
        full = settled_changes(
            recordings, reader, solve, share, solution, moving, scaled
        )
        deviations = result.deviations.clone()
        deviations[:, moving] = full * solution.units[moving]
        return replace(result, deviations=deviations)

    def _warn_about_sampling(
        self, factors: Tensor, trajectories: Sequence[GraphSnapshotSequence]
    ) -> None:
        """Warn if a mode is too fast for the time between snapshots.

        Parameters
        ----------
        factors : Tensor
            Fitted rates.
        trajectories : sequence of GraphSnapshotSequence
            Training trajectories.
        """
        lengths = torch.cat([self._intervals_of(item) for item in trajectories])
        turn, _, decay = self._fastest_modes(factors, trajectories)
        turn = turn * float(lengths.median())
        gone = decay * float(lengths.median())
        if turn * _READINGS_PER_CYCLE > 2 * math.pi * (1 + 1e-9):
            warnings.warn(
                f"The fastest oscillation has {2 * math.pi / turn:.2g} snapshots "
                "per cycle. With fewer than about three, a faster oscillation can look "
                "like this one, above all if the snapshots are evenly spaced. Sample "
                "faster, or check the frequency against what you know.",
                UserWarning,
                stacklevel=5,
            )
        elif gone > _LARGEST_TURN:
            factor = math.exp(min(gone, 99.0))
            warnings.warn(
                f"The fastest mode shrinks by a factor of {factor:.2g} "
                "between typical snapshots, so little is left of it to measure. An "
                "oscillation that is too fast for these snapshots looks the same. "
                "Sample faster, or do not rely on this mode.",
                UserWarning,
                stacklevel=5,
            )

    def _network_rates(
        self, factors: Tensor, edges: Tensor, weight: Tensor | None, nodes: int
    ) -> Tensor | None:
        """Return the eigenvalues of the rates of a network.

        Parameters
        ----------
        factors : Tensor
            Rates with shape ``(d, p)``.
        edges : Tensor
            Edges.
        weight : Tensor or None
            Edge weights.
        nodes : int
            Number of nodes.

        Returns
        -------
        Tensor or None
            Complex eigenvalues, or ``None`` if they would take too long.
        """
        width = factors.shape[0]
        own = factors[:, :width]
        if self.filter_degree == 0:
            return torch.linalg.eigvals(own)
        points = graph_eigenvalues(self.adjacency, edges, nodes, weight)
        if points is None:
            if nodes * width > _MAX_STATES:
                return None
            graph = Data(edge_index=edges, num_nodes=nodes)
            if weight is not None:
                graph.edge_weight = weight
            blocks = factors.split(width, dim=1)
            return torch.linalg.eigvals(
                sum(
                    torch.kron(matrix.contiguous(), block.contiguous())
                    for matrix, block in zip(
                        self._graph_filters(graph), blocks, strict=False
                    )
                )
            )
        points = points.to(torch.complex128)[:, None, None]
        return torch.linalg.eigvals(own + points * factors[:, width : 2 * width])

    def _one_step_errors(
        self,
        trajectories: Sequence[GraphSnapshotSequence],
        regressions: Sequence[GraphRegression],
    ) -> Tensor:
        """Return the errors of the fitted model over the training intervals.

        Parameters
        ----------
        trajectories : sequence of GraphSnapshotSequence
            Training trajectories.
        regressions : sequence of GraphRegression
            Regressions of their steps.

        Returns
        -------
        Tensor
            Errors with shape ``(M, d)``.
        """
        del trajectories
        factors = self._stacked_factors()
        reader = self._reader(factors.shape[0], self.control_dim)
        errors = []
        for recording, regression in zip(self._recordings, regressions, strict=True):
            assert regression.rows is not None
            step, node = regression.rows.T
            errors.append(
                recording.solve(reader, factors)[0][step, node] - regression.target
            )
        # Only needed during the fit.
        self._recordings = []
        return torch.cat(errors)

    def _build_operator(
        self, stacked: Tensor, width: int, num_inputs: int
    ) -> ContinuousGraphKoopmanOperator:
        """Create the fitted operator.

        Parameters
        ----------
        stacked : Tensor
            Rates in the form of :meth:`_stacked_factors`.
        width : int
            Number of observables.
        num_inputs : int
            Number of control inputs.

        Returns
        -------
        ContinuousGraphKoopmanOperator
            Operator in double precision that does not require gradients.
        """
        with torch.random.fork_rng(devices=[]):
            operator = ContinuousGraphKoopmanOperator(
                width, adjacency=self.adjacency, control_dim=num_inputs
            ).double()
        blocks = [stacked[:, :width], torch.zeros(width, width, dtype=torch.float64)]
        two_way = self.adjacency == "dual_random_walk"
        if two_way:
            blocks.append(torch.zeros(width, width, dtype=torch.float64))
        used = width
        if self.filter_degree:
            for index in range(1, len(blocks)):
                blocks[index] = stacked[:, used : used + width]
                used += width
        operator.set_dense_matrices(
            *blocks[:2],
            l_bwd=blocks[2] if two_way else None,
            control_matrix=stacked[:, used:].T if num_inputs else None,
        )
        return operator.requires_grad_(False)

    def _stacked_factors(self) -> Tensor:
        """Return all fitted matrices side by side.

        Returns
        -------
        Tensor
            Rates with shape ``(d, q d + m)``.
        """
        operator = self._require_operator()
        factors = [operator.L_self]
        if self.filter_degree:
            factors.append(operator.L_nbr)
            if self.adjacency == "dual_random_walk":
                factors.append(operator.L_bwd)
        if operator.control_dim:
            factors.append(operator.B.T)
        return torch.cat(factors, dim=1).detach()

    def _flow(self, graph: Data) -> NetworkFlow:
        """Return the solution of the fitted equations on a graph.

        Parameters
        ----------
        graph : Data
            The graph.

        Returns
        -------
        NetworkFlow
            The solver.
        """
        from koopman_graph.identification._rates import NetworkFlow

        factors = self._stacked_factors()
        reader = self._reader(factors.shape[0], self.control_dim)
        return NetworkFlow(reader, factors, *_edges_of(graph), int(graph.num_nodes))

    def _advance(
        self, state: Tensor, graph: Data, control: Tensor | None, interval: float
    ) -> Tensor:
        """Advance the observables over an interval.

        Parameters
        ----------
        state : Tensor
            Observables with shape ``(N, d)``.
        graph : Data
            Graph of the interval.
        control : Tensor or None
            Inputs, constant over the interval.
        interval : float
            Length of the interval.

        Returns
        -------
        Tensor
            Observables at its end.
        """
        inputs = None
        if control is not None:
            inputs = control.expand(len(state), -1)[None]
        length = torch.tensor([interval], dtype=torch.float64)
        return self._flow(graph).advance(state[None], length, inputs)[0][0]

    def predict_at(
        self,
        initial_graph: Data | Tensor,
        *,
        query_times: Sequence[float] | None = None,
        step_deltas: Sequence[float] | None = None,
        edge_index: Tensor | None = None,
        edge_weight: Tensor | None = None,
        controls: Sequence[Tensor] | None = None,
        future_topologies: Sequence[Data] | None = None,
        future_presence: Tensor | Sequence[Tensor] | None = None,
    ) -> list[Data]:
        """Forecast at any times.

        Give either ``query_times`` or ``step_deltas``.

        Parameters
        ----------
        initial_graph : Data or Tensor
            Latest snapshot, or its readings ``(N, F)``, at time 0.
        query_times : sequence of float or None, optional
            Times after the latest snapshot, positive and increasing.
        step_deltas : sequence of float or None, optional
            Positive times between successive forecasts.
        edge_index, edge_weight, controls, future_topologies, future_presence
            As in :meth:`predict`, with one entry per requested time. Inputs and graphs
            hold for the interval that ends there.

        Returns
        -------
        list of Data
            One forecast per requested time.

        Raises
        ------
        ValueError
            If both or neither of ``query_times`` and ``step_deltas`` are given, times
            do not increase, or as in :meth:`predict`.
        """
        from koopman_graph.model.timing import resolve_time_increments

        intervals = resolve_time_increments(
            query_times=query_times, step_deltas=step_deltas
        )
        return self._forecast(
            initial_graph,
            intervals,
            edge_index=edge_index,
            edge_weight=edge_weight,
            controls=controls,
            future_topologies=future_topologies,
            future_presence=future_presence,
        )

    def _spectrum_of(self, graph: Data) -> KoopmanSpectrum:
        """Return the spectrum of the rates on a graph.

        Parameters
        ----------
        graph : Data
            The graph.

        Returns
        -------
        KoopmanSpectrum
            Spectrum with ``is_generator=True``.
        """
        edges, weight = _edges_of(graph)
        return self._require_operator().spectrum(
            edges, int(graph.num_nodes), edge_weight=weight
        )

    def _rates_of(self, values: Tensor) -> Tensor:
        """Return growth rate and angular frequency of eigenvalues.

        Parameters
        ----------
        values : Tensor
            Eigenvalues of the rates.

        Returns
        -------
        Tensor
            The same values.
        """
        return values

    def _compute_radius(
        self, edges: Tensor, weight: Tensor | None, nodes: int
    ) -> float:
        """Compute the factor by which the fastest mode grows in one ``time_step``.

        Parameters
        ----------
        edges : Tensor
            Edges.
        weight : Tensor or None
            Edge weights.
        nodes : int
            Number of nodes.

        Returns
        -------
        float
            The factor.
        """
        values = self._network_rates(self._stacked_factors(), edges, weight, nodes)
        if values is not None:
            fastest = float(values.real.max()) * self.time_step
            return math.exp(fastest) if fastest < 700.0 else math.inf
        step = self._step_operator()
        generator = torch.Generator().manual_seed(0)
        start = torch.randn(
            nodes, self.latent_dim, dtype=torch.float64, generator=generator
        )
        return _growth_rate(
            lambda state: step(state, edges, weight), start / start.norm()
        )

    def _step_operator(self, graph: Data | None = None) -> _RateSteps:
        """Return an operator that advances by one ``time_step``.

        Parameters
        ----------
        graph : Data or None, optional
            Not used, because all nodes and edges are alike.

        Returns
        -------
        _RateSteps
            The operator.
        """
        del graph
        return _RateSteps(self)

    def _network_matrix(self, graph: Data) -> Tensor:
        """Assemble the rates of the whole network.

        Parameters
        ----------
        graph : Data
            The graph.

        Returns
        -------
        Tensor
            Matrix with shape ``(N d, N d)``.
        """
        edges, weight = _edges_of(graph)
        return (
            self._require_operator()
            .effective_generator(edges, int(graph.num_nodes), edge_weight=weight)
            .detach()
        )

    def state_space(
        self,
        edge_index: Tensor | Data,
        num_nodes: int | None = None,
        *,
        edge_weight: Tensor | None = None,
        feature_names: Sequence[str] | None = None,
        time_step: float | None = None,
    ) -> StateSpace:
        """Return the matrices of the whole network for steps of a given length.

        The rates are converted to steps exactly, for inputs that stay constant during a
        step.

        Parameters
        ----------
        edge_index, num_nodes, edge_weight, feature_names
            As in the base class.
        time_step : float or None, optional
            Length of a step. Default is :attr:`time_step`.

        Returns
        -------
        StateSpace
            Matrices in double precision, for one step.

        Raises
        ------
        ValueError
            If ``time_step`` is not positive.
        """
        step = self.time_step if time_step is None else float(time_step)
        if not step > 0:
            msg = f"time_step must be positive, got {time_step}"
            raise ValueError(msg)
        rates = super().state_space(
            self._as_graph(edge_index, num_nodes, edge_weight),
            feature_names=feature_names,
        )
        size, inputs = rates.B.shape
        joint = torch.zeros(size + inputs + 1, size + inputs + 1, dtype=torch.float64)
        joint[:size] = torch.cat([rates.A, rates.B, rates.offset[:, None]], dim=1)
        moved = torch.linalg.matrix_exp(step * joint)[:size]
        return replace(
            rates,
            A=moved[:, :size].contiguous(),
            B=moved[:, size:-1].contiguous(),
            offset=moved[:, -1].contiguous(),
            time_step=step,
        )

    def _target_name(self, feature: str) -> str:
        """Name the left side of an equation in the summary.

        Parameters
        ----------
        feature : str
            Name of the channel.

        Returns
        -------
        str
            The name.
        """
        return f"d({feature})/dt"

    def _table_rows(self, trajectory: GraphSnapshotSequence) -> GraphRegression:
        """Return the regression of the rates for one trajectory.

        Parameters
        ----------
        trajectory : GraphSnapshotSequence
            The trajectory.

        Returns
        -------
        GraphRegression
            Average states of the fitted model over each interval, and rates of change.
        """
        inputs = self.control_dim
        reader = self._reader(self.latent_dim, inputs)
        steps, _ = self._regression(trajectory, reader, inputs)
        return self._recording(trajectory, steps).at_average(
            reader, self._stacked_factors(), self._error_share
        )


def _predicted(values: Tensor, states: Tensor, before: Tensor, kind: Tensor) -> Tensor:
    """Return how much of some values the states one step earlier predict.

    Parameters
    ----------
    values : Tensor
        Values with shape ``(M, F)``.
    states : Tensor
        States of the node and its neighbors at the start of each row, ``(M, p)``.
    before : Tensor
        Position of the row one step earlier, ``-1`` if there is none.
    kind : Tensor
        Class of each row.

    Returns
    -------
    Tensor
        Share of the variance times the number of rows, summed over channels, for each
        class.
    """
    result = []
    for value in range(int(kind.max()) + 1):
        rows = torch.nonzero((kind == value) & (before >= 0))[:, 0]
        if len(rows) <= 2 * states.shape[1]:
            result.append(values.new_zeros(()))
            continue
        helpers = states[before[rows]]
        helpers = helpers - helpers.mean(dim=0)
        size = helpers.square().mean(dim=0).sqrt()
        helpers = helpers[:, size > 0] / size[size > 0]
        wanted = torch.nan_to_num(values[rows], posinf=0.0, neginf=0.0)
        wanted = wanted - wanted.mean(dim=0)
        fitted = helpers @ lstsq(helpers, wanted)
        total = wanted.square().sum(dim=0)
        share = fitted.square().sum(dim=0) / total.clamp_min(1e-300)
        result.append(len(rows) * share.sum())
    return torch.stack(result)


@dataclass(frozen=True)
class _Candidate:
    """Rates that agree with their averages, from one start.

    Attributes
    ----------
    solution : RateSolution
        The rates.
    used : sequence of RateRecording
        Recordings with the intervals that they were fitted to.
    errors : _LengthErrors
        Their errors over all intervals.
    known : Tensor
        Which classes of lengths they were fitted to.
    """

    solution: RateSolution
    used: Sequence[RateRecording]
    errors: _LengthErrors
    known: Tensor


@dataclass(frozen=True)
class _LengthErrors:
    """Errors over intervals of different lengths, shortest first.

    Attributes
    ----------
    missed : Tensor
        Mean square error for each class of lengths and channel, with shape ``(k, F)``.
    changed : Tensor
        Mean square change over the interval, with the same shape.
    idle : Tensor
        Mean square error of the better one of two forecasts that need no model, the
        last reading and the average of all readings, with the same shape.
    predicted : Tensor
        What the readings before the interval predict of the errors: the share of their
        variance times the number of rows, summed over channels, with shape ``(k,)``.
    """

    missed: Tensor
    changed: Tensor
    idle: Tensor
    predicted: Tensor

    @property
    def ratio(self) -> Tensor:
        """Return the errors relative to the change, ``0`` for a constant channel.

        Returns
        -------
        Tensor
            Ratios with shape ``(k, F)``.
        """
        ratio = self.missed / self.changed.clamp_min(1e-300)
        return torch.where(self.changed > 0, ratio, 0.0)

    def logs(self, used: Tensor) -> Tensor:
        """Return the logarithm of the error for each class, averaged over channels.

        Parameters
        ----------
        used : Tensor
            Which classes the fit has used, with shape ``(k,)``. It says nothing about
            the others. A mode may grow a little too fast over a pause, for example,
            but the forecast without a model is still there.

        Returns
        -------
        Tensor
            One number per class.
        """
        # Below this, only rounding is left. Above the other limit, a forecast is
        # useless anyway.
        least = 1e-20 * self.changed.clamp_min(1e-280)
        most = torch.where(used[:, None], _LOST * self.changed, self.idle)
        errors = torch.minimum(torch.maximum(self.missed, least), most + least)
        return errors.log().mean(dim=1)

    def left(self, used: Tensor) -> Tensor:
        """Return how much of the changes a solution misses for each class.

        Parameters
        ----------
        used : Tensor
            As for :meth:`logs`.

        Returns
        -------
        Tensor
            One number per class, small for a right solution. ``0`` if the solution
            does not say anything about the class.
        """
        idle = ~used & (self.missed > self.idle).any(dim=1)
        return torch.where(idle, 0.0, self.predicted)


class _RateSteps:
    """The rates of a model as a map over one ``time_step``.

    Parameters
    ----------
    model : GraphRateBaseline
        The fitted model.
    """

    def __init__(self, model: GraphRateBaseline) -> None:
        """Store the model.

        Parameters
        ----------
        model : GraphRateBaseline
            The fitted model.
        """
        self._model = model
        self._known: tuple[Tensor, Tensor | None, Tensor] | None = None
        self.latent_dim = model.latent_dim
        self.control_dim = 0
        self.K_self = model._require_operator().L_self

    def __call__(
        self,
        state: Tensor,
        edge_index: Tensor,
        edge_weight: Tensor | None,
        control: Tensor | None = None,
    ) -> Tensor:
        """Advance a state by one step without inputs.

        Parameters
        ----------
        state : Tensor
            Observables with shape ``(N, d)``.
        edge_index : Tensor
            Edges.
        edge_weight : Tensor or None
            Edge weights.
        control : Tensor or None, optional
            Ignored.

        Returns
        -------
        Tensor
            Next observables.
        """
        del control
        graph = Data(edge_index=edge_index, num_nodes=len(state))
        if edge_weight is not None:
            graph.edge_weight = edge_weight
        if state.numel() > _MAX_STATES:
            return self._model._advance(state, graph, None, self._model.time_step)
        # Many steps on the same graph are much faster with the matrix of one.
        known = self._known
        if (
            known is None
            or known[0] is not edge_index
            or (known[1] is None) != (edge_weight is None)
            or (edge_weight is not None and not torch.equal(known[1], edge_weight))
        ):
            size = state.numel()
            starts = torch.eye(size, dtype=torch.float64).reshape(size, *state.shape)
            length = torch.full((size,), self._model.time_step, dtype=torch.float64)
            ends = self._model._flow(graph).advance(starts, length)[0]
            known = (edge_index, edge_weight, ends.reshape(size, size).T)
            self._known = known
        return (known[2] @ state.reshape(-1).to(known[2])).reshape(state.shape)
