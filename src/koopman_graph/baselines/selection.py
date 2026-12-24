"""Choose the settings of the least-squares graph model on held-out recordings."""

from __future__ import annotations

import itertools
import math
import operator
import warnings
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from functools import reduce
from types import SimpleNamespace
from typing import Any

import torch
from torch import Tensor
from torch_geometric.data import Data

from koopman_graph.baselines._graph_lift import GraphDictionary
from koopman_graph.baselines.base import check_training_data
from koopman_graph.baselines.graph_dmd import (
    GraphDMDBaseline,
    _count_inputs,
    _distinct_graphs,
    _is_same_graph,
    as_trajectories,
)
from koopman_graph.baselines.growth import grows_beyond_training
from koopman_graph.data import (
    GraphSnapshotSequence,
    MultiTrajectory,
    forward_fill,
)
from koopman_graph.data.scaling import stack_loss_masks
from koopman_graph.graph_utils.topology import snapshot_edge_weight
from koopman_graph.operators._growth import (
    graph_eigenvalues,
    network_spectral_radius,
)
from koopman_graph.operators.graph import GraphKoopmanOperator
from koopman_graph.operators.graph_types import GraphAdjacency
from koopman_graph.operators.stable import is_undirected_topology

__all__ = ["GraphDMDSelection", "select_graph_dmd"]

#: Held-out error, relative to repeating the last value, above which the result comes
#: with a warning.
WEAK_ERROR = 1 / 3
# Settings with more growth than this over the forecast are passed over. ``predict``
# tolerates more, but while choosing there are other settings to take instead.
_GUARD_LIMIT = 1.5
# Settings whose error exceeds the lowest one by at most this share count as equal.
_EQUAL_ERROR = 0.05
# Wider dictionaries are not tried: they need much data and rarely win.
_MAX_OBSERVABLES = 64
_MAX_ORIGINS = 8
_DEFAULT_HORIZON = 20
# With one recording, the share of time before the first held-out block.
_FIRST_SHARE = 0.5
# Mean squared change, relative to the variance of the channel, below which the system
# counts as at rest. Forecasts of a system at rest do not tell settings apart.
_AT_REST = 1e-6
# Smallest ridge weight of the fits during the search.
_SMALLEST_RIDGE = 1e-13
# Errors relative to repeating the last value that count as an exact forecast.
_EXACT = 1e-9

_Graph = tuple[Tensor, "Tensor | None", int]


@dataclass(frozen=True)
class _Settings:
    """One combination of settings.

    Attributes
    ----------
    adjacency, filter_degree, delays, dictionary, ridge
        Arguments of :class:`~koopman_graph.baselines.GraphDMDBaseline`.
    """

    adjacency: GraphAdjacency
    filter_degree: int
    delays: int
    dictionary: GraphDictionary
    ridge: float

    def as_arguments(self) -> dict[str, Any]:
        """Return the settings as keyword arguments.

        Returns
        -------
        dict
            Arguments of the model.
        """
        return {
            "adjacency": self.adjacency,
            "filter_degree": self.filter_degree,
            "delays": self.delays,
            "dictionary": self.dictionary,
            "ridge": self.ridge,
        }


@dataclass(frozen=True)
class GraphDMDSelection:
    """Result of :func:`~koopman_graph.baselines.select_graph_dmd`.

    All errors are squared forecast errors on held-out recordings, divided by those of
    repeating the last value: 0 is perfect, and 1 is no better than that. They are
    geometric means over the folds. The error of the chosen settings is slightly
    optimistic, because they were chosen for it. Keep some recordings back for a final
    test.

    Attributes
    ----------
    model : GraphDMDBaseline
        Model with the chosen settings, fitted to all recordings.
    settings : dict
        The chosen settings.
    error : float
        Held-out error with these settings.
    error_without_graph : float or None
        Smallest held-out error of a setting that ignores the graph. ``None`` if none
        was tried.
    horizon : int
        Number of steps of the forecasts.
    folds : int
        Number of times that recordings were held out. Those that were at rest are not
        counted.
    rejected : int
        Number of settings with a lower error that were passed over because modes grow
        on the target graph.
    table : list of dict
        Settings and error of every combination, best first.
        ``pandas.DataFrame(result.table)`` shows it.
    """

    model: GraphDMDBaseline
    settings: dict[str, Any]
    error: float
    error_without_graph: float | None
    horizon: int
    folds: int
    rejected: int
    table: list[dict[str, Any]] = field(repr=False)

    def __str__(self) -> str:
        """Describe the result.

        Returns
        -------
        str
            The chosen settings, their error, and that without the graph.
        """
        settings = ", ".join(f"{key}={value!r}" for key, value in self.settings.items())
        lines = [
            f"chosen: {settings}",
            f"held-out error over {self.horizon} steps: {self.error:.2g} of the "
            f"squared error of repeating the last value ({self.folds} folds, "
            f"{len(self.table)} settings)",
        ]
        if self.error_without_graph is not None:
            lines.append(
                f"best without the graph: {self.error_without_graph:.2g}. A lower "
                "error with the graph helps forecasts, but does not show that nodes "
                "influence each other"
            )
        if self.rejected:
            lines.append(
                f"{self.rejected} settings with a lower error were passed over, "
                "because modes grow on the target graph"
            )
        return "\n".join(lines)


def select_graph_dmd(
    recordings: GraphSnapshotSequence
    | MultiTrajectory
    | Sequence[GraphSnapshotSequence]
    | Sequence[Data],
    *,
    target: Data | GraphSnapshotSequence | Sequence[Data] | None = None,
    horizon: int | None = None,
    time_step: float = 1.0,
    adjacency: Sequence[GraphAdjacency] | None = None,
    filter_degree: Sequence[int] = (0, 1, 2, 3),
    delays: Sequence[int] = (1, 2, 4),
    dictionary: Sequence[GraphDictionary] = ("affine", "quadratic"),
    ridge: Sequence[float] = (1e-8, 1e-4),
    max_folds: int = 4,
    allow_growth: bool = False,
) -> GraphDMDSelection:
    """Choose settings of the least-squares graph model by their held-out forecasts.

    Every combination is fitted without some of the recordings and then forecasts them
    from several starting points. Recordings of the same graph are held out together, so
    the error tells how well the settings transfer. If all recordings have one graph,
    single recordings are held out. If only one recording is long enough, it is split in
    time, and every forecast lies after the data used for the fit. If the system comes
    to rest, the split is made before that. If the graph or the inputs change in time,
    the forecasts use their true future values, so the errors assume that you know them
    in advance.

    Among settings whose error is within 5% of the lowest, the one with the fewest terms
    wins.

    A low held-out error does not protect against larger hubs. Give the graphs that you
    want to forecast as ``target``: settings whose modes grow there, but not on the
    training graphs, are passed over.

    Parameters
    ----------
    recordings : GraphSnapshotSequence, MultiTrajectory, or sequence
        Training data. Several recordings, best on different graphs, make the choice
        more reliable. Those too short for a forecast, or in which nothing moves, are
        only used to fit. Those too short for the delays of a setting are left out
        there.
    target : Data, GraphSnapshotSequence, sequence of Data, or None, optional
        Graphs that the model will be used on. Only their edges are read.
    horizon : int or None, optional
        Number of steps to forecast. Set it to what you need. Default is ``20``, or half
        the typical length of a recording if that is less, and a quarter if a single
        one has to be split.
    time_step : float, optional
        Time between snapshots. Default is ``1.0``.
    adjacency : sequence of str or None, optional
        Kinds of coupling to try. Default is ``("random_walk", "laplacian",
        "symmetric")`` for undirected graphs, and ``("random_walk", "laplacian",
        "dual_random_walk")`` otherwise.
    filter_degree, delays, dictionary, ridge : sequence, optional
        Values to try, see :class:`~koopman_graph.baselines.GraphDMDBaseline`.
        ``filter_degree=0`` ignores the graph. Combinations with more than 64
        observables per node are left out.
    max_folds : int, optional
        Largest number of times to hold out data. Default is ``4``.
    allow_growth : bool, optional
        Keep settings whose modes grow on ``target``. Use it if you expect growth there.
        Default is ``False``.

    Returns
    -------
    GraphDMDSelection
        The fitted model, its settings, and the errors of all combinations.

    Raises
    ------
    ValueError
        If the recordings are too short or at rest, no setting forecasts better than
        repeating the last value, or all settings grow on ``target``.

    Warns
    -----
    UserWarning
        If the held-out error exceeds a third of that of repeating the last value. Noisy
        or driven systems may not allow better forecasts.

    Examples
    --------
    >>> from koopman_graph.baselines import select_graph_dmd
    >>> from koopman_graph.data import MultiTrajectory
    >>> from koopman_graph.datasets import EpidemicNetworkBenchmark
    >>> outbreaks = MultiTrajectory([
    ...     EpidemicNetworkBenchmark.generate(
    ...         topology="small_world", num_nodes=30, num_timesteps=30, seed=seed
    ...     )
    ...     for seed in range(4)
    ... ])
    >>> result = select_graph_dmd(outbreaks, horizon=10)
    >>> result.settings["dictionary"]
    'quadratic'
    >>> result.error < 0.05
    True
    """
    # A single snapshot has no step to learn from.
    trajectories = [part for part in as_trajectories(recordings) if len(part) > 1]
    if not trajectories:
        msg = "select_graph_dmd needs recordings with at least 2 snapshots"
        raise ValueError(msg)
    for trajectory in trajectories:
        check_training_data(
            trajectory, uses_controls=True, uses_masks=True, uses_edge_weights=True
        )
    num_inputs = _count_inputs(trajectories)
    candidates = _candidates(
        trajectories,
        adjacency=adjacency,
        filter_degree=filter_degree,
        delays=delays,
        dictionary=dictionary,
        ridge=ridge,
    )
    longest_delay = max(choice.delays for choice in candidates)
    readings = [_Part.of(trajectory) for trajectory in trajectories]
    scale = _channel_scale(readings)
    # The others are used to fit, but forecasts of them would tell nothing.
    moving = [part for part in readings if part.moving_length(scale)]
    steps = _resolve_horizon(moving, horizon, longest_delay)
    parts, splits = _split(readings, scale, steps, longest_delay, max_folds)
    problems = _Problems([part.sequence for part in parts], candidates, num_inputs)
    folds, tests = [], []
    for train, held_out in splits:
        if not any(problems.can_fit(choice, train) for choice in candidates):
            continue
        forecasts = [
            _HeldOut(parts[index], scale, steps, longest_delay)
            for index in held_out
            if len(parts[index]) >= longest_delay + steps
        ]
        if any(part.moves for part in forecasts):
            folds.append(train)
            tests.append(forecasts)
    if not folds:
        msg = (
            f"no stretch of {steps} steps can be held out: the system is at rest in "
            "each, or missing readings leave no data for the fit. Use recordings, or a "
            "part of this one, in which the system moves and is measured"
        )
        raise ValueError(msg)
    logs = torch.stack(
        [
            torch.stack(
                [
                    _log_error(problems.fit(choice, train), choice, held_out)
                    for train, held_out in zip(folds, tests, strict=True)
                ]
            )
            for choice in candidates
        ]
    )
    means = logs.mean(dim=1)
    order = means.argsort().tolist()
    best = order[0]
    if not float(means[best]) < 0:
        msg = (
            f"no setting forecasts {steps} steps better than repeating the last "
            "value. Use more data, a shorter horizon, or other channels, and leave out "
            "recordings in which the system hardly moves"
        )
        raise ValueError(msg)
    simplest = _simplest(means, best, [problems.terms(item) for item in candidates])
    order.remove(simplest)
    order.insert(0, simplest)
    guard = None if target is None or allow_growth else _Guard(trajectories, target)
    chosen, rejected = None, 0
    for index in order:
        if not float(means[index]) < 0:
            break
        everything = range(len(parts))
        if guard is None or not guard.grows(
            candidates[index], problems.fit(candidates[index], everything), steps
        ):
            chosen = index
            break
        rejected += 1
    if chosen is None:
        msg = (
            "modes grow on the target graph with every setting that forecasts the "
            "held-out data, although they do not on the training graphs. Train on "
            "graphs with hubs like those of the target, or pass allow_growth=True if "
            "you expect growth"
        )
        raise ValueError(msg)
    error = math.exp(float(means[chosen]))
    if error > WEAK_ERROR:
        warnings.warn(
            f"The best settings leave {error:.0%} of the squared error of repeating "
            "the last value. If the system is noisy or driven from outside, forecasts "
            "may not get better. Otherwise try more delays, other channels, or known "
            "inputs before you interpret the model.",
            UserWarning,
            stacklevel=2,
        )
    without = [
        float(means[index])
        for index, choice in enumerate(candidates)
        if choice.filter_degree == 0
    ]
    settings = candidates[chosen].as_arguments()
    return GraphDMDSelection(
        model=GraphDMDBaseline(time_step=time_step, **settings).fit(
            [part for part in trajectories if len(part) > settings["delays"]]
        ),
        settings=settings,
        error=error,
        error_without_graph=math.exp(min(without)) if without else None,
        horizon=steps,
        folds=len(folds),
        rejected=rejected,
        table=[
            {**candidates[index].as_arguments(), "error": math.exp(float(means[index]))}
            for index in means.argsort().tolist()
        ],
    )


def _resolve_horizon(
    recordings: Sequence[_Part], horizon: int | None, delay: int
) -> int:
    """Return the number of steps to forecast.

    Parameters
    ----------
    recordings : sequence of _Part
        Recordings in which the system moves.
    horizon : int or None
        Number given by the user.
    delay : int
        Largest number of delays.

    Returns
    -------
    int
        The number.

    Raises
    ------
    ValueError
        If it is not positive, or the recordings are too short.
    """
    if horizon is not None and horizon < 1:
        msg = f"horizon must be >= 1, got {horizon}"
        raise ValueError(msg)
    lengths = sorted((len(recording) for recording in recordings), reverse=True)
    # At least half of all snapshots are in recordings as long as this one, so a few
    # short ones do not shorten the horizon.
    seen = list(itertools.accumulate(lengths))
    typical = next(
        length
        for length, count in zip(lengths, seen, strict=True)
        if 2 * count >= seen[-1]
    )
    steps = horizon or min(_DEFAULT_HORIZON, max(1, (typical - delay) // 2))
    longest = lengths[0]
    room = longest - delay
    if sum(length >= delay + steps for length in lengths) < 2:
        # One recording has to be split. Every held-out block has to hold a whole
        # forecast, and the first fit needs a step after its delays.
        half = int(_FIRST_SHARE * longest)
        room = int((1 - _FIRST_SHARE) * longest) // 2 if half > delay else 0
        steps = horizon or min(steps, max(1, room // 2))
    if room < steps:
        msg = (
            f"the longest moving recording has {longest} snapshots, too few to hold "
            f"out forecasts of {steps} steps with up to {delay} delays. Use a shorter "
            "horizon, fewer delays, or longer recordings"
        )
        raise ValueError(msg)
    return steps


@dataclass(frozen=True)
class _Part:
    """A recording, or a stretch of one, with its gaps filled from the past.

    Attributes
    ----------
    sequence : GraphSnapshotSequence
        The snapshots.
    truth : Tensor
        Readings with shape ``(T, N, F)``. They mean nothing where :attr:`seen` is
        ``False``.
    seen : Tensor
        Which readings exist, with shape ``(T, N)``.
    known : Tensor
        What is known at each time: the last reading of a node, or before its first one
        the mean of the others.
    started : Tensor
        Which nodes have had a reading by then, with shape ``(T, N)``.
    """

    sequence: GraphSnapshotSequence
    truth: Tensor
    seen: Tensor
    known: Tensor
    started: Tensor

    @classmethod
    def of(cls, sequence: GraphSnapshotSequence) -> _Part:
        """Read a whole recording.

        Parameters
        ----------
        sequence : GraphSnapshotSequence
            The recording.

        Returns
        -------
        _Part
            The part. It does not depend on the values that fill the gaps.
        """
        truth = torch.stack([snapshot.x.cpu().double() for snapshot in sequence])
        mask = stack_loss_masks(sequence)
        if mask is None:
            seen = torch.ones(truth.shape[:2], dtype=torch.bool)
        else:
            seen = mask.cpu().bool()
        started = seen.long().cummax(dim=0).values.bool()
        known = forward_fill(truth, seen)
        others = started[..., None].to(truth)
        mean = (others * known).sum(dim=1, keepdim=True)
        mean = mean / others.sum(dim=1, keepdim=True).clamp_min(1.0)
        known = torch.where(started[..., None], known, mean)
        return cls(sequence, truth, seen, known, started)

    def moving_length(self, scale: Tensor) -> int:
        """Return the number of snapshots until the system comes to rest.

        Parameters
        ----------
        scale : Tensor
            Variance of each channel.

        Returns
        -------
        int
            The number, the whole length if the system moves until the end, and ``0`` if
            it never moves or nothing was measured.
        """
        distance = (self.known - self.known[-1]).square() / scale
        distance = (distance * self.started[..., None]).mean(dim=(1, 2))
        moving = torch.nonzero(distance > _AT_REST)[:, 0]
        return min(len(self), int(moving[-1]) + 2) if len(moving) else 0

    def __len__(self) -> int:
        """Return the number of snapshots.

        Returns
        -------
        int
            The number.
        """
        return len(self.truth)

    def slice(self, start: int, stop: int) -> _Part:
        """Return a stretch, with gaps filled from readings before it as well.

        Parameters
        ----------
        start, stop : int
            First snapshot, and the one after the last.

        Returns
        -------
        _Part
            The stretch.
        """
        return _Part(
            self.sequence.slice(start, stop),
            self.truth[start:stop],
            self.seen[start:stop],
            self.known[start:stop],
            self.started[start:stop],
        )


def _split(
    recordings: Sequence[_Part],
    scale: Tensor,
    steps: int,
    delay: int,
    max_folds: int,
) -> tuple[list[_Part], list[tuple[list[int], list[int]]]]:
    """Decide which data are held out.

    Parameters
    ----------
    recordings : sequence of _Part
        Recordings.
    scale : Tensor
        Variance of each channel.
    steps : int
        Number of steps to forecast.
    delay : int
        Largest number of delays.
    max_folds : int
        Largest number of folds.

    Returns
    -------
    tuple
        Parts of the data, and for each fold the parts to fit and to forecast.

    Raises
    ------
    ValueError
        If ``max_folds`` is not positive.
    """
    if max_folds < 1:
        msg = f"max_folds must be >= 1, got {max_folds}"
        raise ValueError(msg)
    testable = [
        index
        for index, recording in enumerate(recordings)
        if len(recording) >= delay + steps and recording.moving_length(scale)
    ]
    if len(testable) == 1:
        # Holding out the only long recording would leave too little to fit.
        whole = recordings[testable[0]]
        others = [part for part in recordings if part is not whole]
        moving = whole.moving_length(scale)
        start = max(delay + 1, int(_FIRST_SHARE * moving))
        end = max(moving, start + steps)
        blocks = min(max_folds, (end - start) // steps)
        cuts = [
            start + round(index * (end - start) / blocks) for index in range(blocks + 1)
        ]
        # A block starts with the readings that its first forecast may use.
        parts = [whole.slice(0, start)] + [
            whole.slice(max(0, low - delay), high)
            for low, high in itertools.pairwise(cuts)
        ]
        always = list(range(len(parts), len(parts) + len(others)))
        folds = [([*range(k), *always], [k]) for k in range(1, len(parts))]
        return parts + others, folds
    groups: list[tuple[_Graph, list[int]]] = []
    for index, recording in enumerate(recordings):
        graph = _distinct_graphs([recording.sequence[0]], 1)[0]
        for known, members in groups:
            if _is_same_graph(known, graph):
                members.append(index)
                break
        else:
            groups.append((graph, [index]))
    units = [members for _, members in groups if set(members) & set(testable)]
    if len(units) == 1:
        units = [[index] for index in testable]
    count = min(max(2, max_folds), len(units))
    folds = []
    for fold in range(min(count, max_folds)):
        held_out = [index for unit in units[fold::count] for index in unit]
        folds.append(
            ([k for k in range(len(recordings)) if k not in held_out], held_out)
        )
    return list(recordings), folds


def _candidates(
    trajectories: Sequence[GraphSnapshotSequence],
    *,
    adjacency: Sequence[GraphAdjacency] | None,
    filter_degree: Sequence[int],
    delays: Sequence[int],
    dictionary: Sequence[GraphDictionary],
    ridge: Sequence[float],
) -> list[_Settings]:
    """List the combinations to try.

    Parameters
    ----------
    trajectories : sequence of GraphSnapshotSequence
        Recordings.
    adjacency, filter_degree, delays, dictionary, ridge
        As in :func:`select_graph_dmd`.

    Returns
    -------
    list of _Settings
        The combinations.

    Raises
    ------
    ValueError
        If a list is empty, or every combination has too many observables.
    """
    if adjacency is None:
        undirected = all(
            is_undirected_topology(
                trajectory[0].edge_index,
                trajectory.num_nodes,
                snapshot_edge_weight(trajectory[0]),
            )
            for trajectory in trajectories
        )
        third: GraphAdjacency = "symmetric" if undirected else "dual_random_walk"
        adjacency = ("random_walk", "laplacian", third)
    adjacency = _options("adjacency", adjacency)
    filter_degree = _options("filter_degree", filter_degree)
    delays = _options("delays", delays)
    dictionary = _options("dictionary", dictionary)
    ridge = _options("ridge", ridge)
    channels = trajectories[0].in_channels
    result = []
    for hops, lags, functions, weight in itertools.product(
        filter_degree, delays, dictionary, ridge
    ):
        # Without the graph, its normalization makes no difference.
        for kind in adjacency if hops else adjacency[:1]:
            choice = _Settings(kind, hops, lags, functions, weight)
            model = GraphDMDBaseline(**choice.as_arguments())
            probe = torch.zeros(1, channels * lags, dtype=torch.float64)
            if model._lift(probe).shape[-1] <= _MAX_OBSERVABLES:
                result.append(choice)
    if not result:
        msg = (
            f"every combination has more than {_MAX_OBSERVABLES} observables per node; "
            "use fewer delays or channels, or fit GraphDMDBaseline yourself"
        )
        raise ValueError(msg)
    return result


def _options(name: str, values: Any) -> list[Any]:
    """Return the values to try for a setting as a list.

    Parameters
    ----------
    name : str
        Name of the setting, for the message.
    values : object
        What the user passed.

    Returns
    -------
    list
        The values.

    Raises
    ------
    ValueError
        If it is a single value or empty.
    """
    found = values.tolist() if hasattr(values, "tolist") else values
    if isinstance(found, str) or not isinstance(found, Iterable) or not list(found):
        msg = f"{name} must be a non-empty list of values to try, got {values!r}"
        raise ValueError(msg)
    return list(found)


def _channel_scale(recordings: Sequence[_Part]) -> Tensor:
    """Return the variance over time of each channel, to compare their errors.

    Different levels of the nodes do not count, because nobody has to forecast them.

    Parameters
    ----------
    recordings : sequence of _Part
        Recordings.

    Returns
    -------
    Tensor
        Variances with shape ``(F,)``, ``inf`` for a channel that never changes.

    Raises
    ------
    ValueError
        If no channel changes in time.
    """
    changes = []
    values = []
    for part in recordings:
        change = (part.known[1:] - part.known[:-1]).abs() * part.started[:-1, :, None]
        changes.append(change.amax(dim=(0, 1)))
        weight = part.seen[..., None].to(part.truth)
        mean = (weight * part.truth).sum(dim=0) / weight.sum(dim=0).clamp_min(1.0)
        values.append((part.truth - mean)[part.seen])
    spread = torch.cat(values).square().mean(dim=0)
    moves = torch.stack(changes).amax(dim=0) > 0
    if not bool(moves.any()):
        msg = "no channel changes in time, so there is nothing to forecast"
        raise ValueError(msg)
    # Constant channels, such as node properties, are inputs and not scored.
    return torch.where(moves & (spread > 0), spread, torch.inf)


class _Problems:
    """Compressed regressions of all parts, to solve many fits quickly.

    Parameters
    ----------
    parts : sequence of GraphSnapshotSequence
        Parts of the data.
    candidates : sequence of _Settings
        Combinations to solve later.
    num_inputs : int
        Number of control inputs.
    """

    def __init__(
        self,
        parts: Sequence[GraphSnapshotSequence],
        candidates: Sequence[_Settings],
        num_inputs: int,
    ) -> None:
        """Build one problem per part, coupling, number of delays, and dictionary.

        Parameters
        ----------
        parts : sequence of GraphSnapshotSequence
            Parts of the data.
        candidates : sequence of _Settings
            Combinations to solve later.
        num_inputs : int
            Number of control inputs.
        """
        self._num_inputs = num_inputs
        self._parts = parts
        # The usable rows depend on the number of hops if nodes are missing.
        self._has_gaps = any(
            part.has_observation_masks or part.has_presence_masks for part in parts
        )
        self._hops: dict[tuple[Any, ...], int] = {}
        for choice in candidates:
            key = self._key(choice)
            self._hops[key] = max(self._hops.get(key, 0), choice.filter_degree)
        self._blocks: dict[tuple[Any, ...], list[tuple[Any, Any] | None]] = {}
        self._joined: dict[tuple[Any, ...], tuple[Any, Any] | None] = {}
        self._width: dict[tuple[Any, ...], int] = {}

    def _key(self, choice: _Settings) -> tuple[Any, ...]:
        """Return the settings that change the regressors or the usable rows.

        Parameters
        ----------
        choice : _Settings
            A combination.

        Returns
        -------
        tuple
            Coupling, delays, and dictionary, with gaps also the number of hops.
        """
        hops = choice.filter_degree if self._has_gaps else -1
        return choice.adjacency, choice.delays, choice.dictionary, hops

    def _build(self, choice: _Settings) -> list[tuple[Any, Any] | None]:
        """Return the compressed rows of every part for a combination.

        Parameters
        ----------
        choice : _Settings
            A combination.

        Returns
        -------
        list of tuple or None
            Rows made of measured values, and rows with a guessed neighbor. ``None`` for
            a part that is too short for the delays.
        """
        from koopman_graph.identification.graph_operator import RowBlock

        key = self._key(choice)
        if key in self._blocks:
            return self._blocks[key]
        arguments = {**choice.as_arguments(), "filter_degree": self._hops[key]}
        model = GraphDMDBaseline(**arguments)
        blocks: list[tuple[Any, Any] | None] = []
        koopman = constant = None
        for part in self._parts:
            if len(part) <= choice.delays:
                blocks.append(None)
                continue
            problem, koopman = model._regression(part, koopman, self._num_inputs)
            if model.encoder.has_constant:
                constant = koopman.latent_dim - 1
            guessed = problem.bridged
            if guessed is None:
                guessed = torch.zeros(len(problem.design), dtype=torch.bool)
            moved = problem.movement().square()
            exact, bridged = (
                RowBlock(
                    problem.design[rows],
                    problem.target[rows],
                    moved[rows].sum(dim=0),
                    int(rows.sum()),
                    constant,
                ).compress()
                for rows in (~guessed, guessed)
            )
            blocks.append((exact, bridged))
        assert koopman is not None
        self._width[key] = koopman.latent_dim
        self._blocks[key] = blocks
        return blocks

    def _join(self, choice: _Settings, parts: Sequence[int]) -> tuple[Any, Any] | None:
        """Return the rows of some parts together, computed once per combination.

        Parameters
        ----------
        choice : _Settings
            A combination.
        parts : sequence of int
            Positions of the parts.

        Returns
        -------
        tuple or None
            Rows made of measured values, and rows with a guessed neighbor. ``None`` if
            there are none.
        """
        key = (self._key(choice), tuple(parts))
        if key not in self._joined:
            built = self._build(choice)
            found = [built[index] for index in parts]
            used = [pair for pair in found if pair is not None]
            pair = None
            if sum(block.count for blocks in used for block in blocks):
                exact, guessed = (
                    reduce(operator.add, blocks).compress()
                    for blocks in zip(*used, strict=True)
                )
                pair = (exact, guessed)
            self._joined[key] = pair
        return self._joined[key]

    def terms(self, choice: _Settings) -> int:
        """Return the number of terms per equation.

        Parameters
        ----------
        choice : _Settings
            A combination.

        Returns
        -------
        int
            The number.
        """
        self._build(choice)
        return len(self._columns(choice))

    def can_fit(self, choice: _Settings, parts: Sequence[int]) -> bool:
        """Return whether some of the parts contain any row for a combination.

        Parameters
        ----------
        choice : _Settings
            A combination.
        parts : sequence of int
            Positions of the parts.

        Returns
        -------
        bool
            ``False`` if missing readings or short recordings leave nothing to fit.
        """
        return self._join(choice, parts) is not None

    def _columns(self, choice: _Settings) -> list[int]:
        """Return the regressors that a combination uses.

        Parameters
        ----------
        choice : _Settings
            A combination.

        Returns
        -------
        list of int
            Positions in the problem with the largest number of hops.
        """
        key = self._key(choice)
        most, hops = self._hops[key], choice.filter_degree
        directions = 2 if choice.adjacency == "dual_random_walk" else 1
        blocks = [0]
        if hops >= 1:
            blocks += range(1, 1 + directions)
        for direction in range(directions):
            first = 1 + directions + direction * (most - 1)
            blocks += range(first, first + hops - 1)
        width = self._width[key]
        total = (1 + directions * most) * width
        columns = [
            block * width + offset for block in blocks for offset in range(width)
        ]
        return columns + list(range(total, total + self._num_inputs))

    def fit(self, choice: _Settings, parts: Sequence[int]) -> Tensor:
        """Solve a combination on some of the parts.

        Parameters
        ----------
        choice : _Settings
            A combination.
        parts : sequence of int
            Positions of the parts.

        Returns
        -------
        Tensor
            Coefficients with shape ``(d, terms)``.
        """
        from koopman_graph.identification.graph_operator import solve_rows

        joined = self._join(choice, parts)
        columns = self._columns(choice)
        if joined is None:
            width = self._width[self._key(choice)]
            return torch.full((width, len(columns)), math.nan, dtype=torch.float64)
        exact, guessed = (block.select(columns) for block in joined)
        channels = self._parts[0].in_channels
        # Compressed rows hold rounding errors, which must not pass for data.
        ridge = max(choice.ridge, _SMALLEST_RIDGE)
        return solve_rows(exact, guessed, ridge=ridge, channels=channels)[0]


class _HeldOut:
    """A held-out part and the forecasts to make on it.

    Parameters
    ----------
    part : _Part
        The part.
    scale : Tensor
        Variance of each channel.
    steps : int
        Number of steps to forecast.
    delay : int
        Largest number of delays. All settings start at the same times.
    """

    def __init__(self, part: _Part, scale: Tensor, steps: int, delay: int) -> None:
        """Choose starting points and score the repeated last value.

        Parameters
        ----------
        part : _Part
            The part.
        scale : Tensor
            Variance of each channel.
        steps : int
            Number of steps to forecast.
        delay : int
            Largest number of delays.
        """
        self.sequence, self.scale, self.steps = part.sequence, scale, steps
        self.truth, self.known = part.truth, part.known
        last = len(self.truth) - 1 - steps
        first = min(delay - 1, last)
        count = min(_MAX_ORIGINS, 1 + (last - first) // max(1, steps // 2))
        self.origins = torch.linspace(first, last, count).round().long().unique()
        # A forecast counts where there is a reading, and one before the oldest value
        # that any setting starts from.
        ahead = self.origins + 1 + torch.arange(steps)[:, None]
        oldest = (self.origins - (delay - 1)).clamp_min(0)
        self.scored = part.seen[ahead] & part.started[oldest]
        held = self.known[self.origins].expand(steps, -1, -1, -1)
        self.reference = self._score(held)
        count = int(self.scored.sum())
        # Errors below this are rounding of the readings.
        precision = 4 * torch.finfo(part.sequence[0].x.dtype).eps
        readings = self.truth[part.seen]
        size = (readings.square().sum(dim=0) / max(1, len(readings)) / scale).sum()
        self.rounding = precision**2 * count * float(size)
        channels = int(torch.isfinite(scale).sum())
        self.moves = self.reference > _AT_REST * count * channels

    def _score(self, forecast: Tensor) -> float:
        """Return the sum of squared errors in units of the channel variances.

        Parameters
        ----------
        forecast : Tensor
            Forecasts with shape ``(steps, origins, N, F)``.

        Returns
        -------
        float
            The sum over measured values, ``inf`` if a forecast is not finite.
        """
        total = 0.0
        for step in range(self.steps):
            at = self.origins + step + 1
            error = ((forecast[step] - self.truth[at]).square() / self.scale).sum(-1)
            total += float(error[self.scored[step]].sum())
        return total if math.isfinite(total) else math.inf

    def error(self, factors: Tensor, choice: _Settings) -> float:
        """Forecast from every starting point and return the error.

        Parameters
        ----------
        factors : Tensor
            Coefficients with shape ``(d, terms)``.
        choice : _Settings
            Their settings.

        Returns
        -------
        float
            Sum of squared errors, as for :attr:`reference`.
        """
        from koopman_graph.identification.graph_operator import _regressors

        sequence = self.sequence
        channels = self.truth.shape[-1]
        lift = GraphDMDBaseline(**choice.as_arguments())._lift
        state = lift(
            torch.cat(
                [
                    self.known[(self.origins - lag).clamp_min(0)]
                    for lag in range(choice.delays)
                ],
                dim=-1,
            )
        )
        coupling: Any = SimpleNamespace(
            adjacency=choice.adjacency, filter_degree=choice.filter_degree
        )
        controls = sequence.control_inputs
        forecast = []
        for step in range(self.steps):
            if sequence.is_dynamic_topology:
                design = torch.cat(
                    [
                        self._terms(coupling, state[k : k + 1], int(origin) + step + 1)
                        for k, origin in enumerate(self.origins)
                    ]
                )
            else:
                design = _regressors(
                    coupling, state, sequence.edge_index.cpu(), self._weight(0)
                )
            if controls is not None:
                now = controls.cpu().double()[self.origins + step]
                if now.ndim == 2:
                    now = now[:, None].expand(-1, state.shape[1], -1)
                design = torch.cat([design, now], dim=-1)
            advanced = design @ factors.T
            if sequence.has_presence_masks:
                # As in ``predict``: a node keeps its state while it is absent.
                present = sequence.presence_masks.cpu().bool()[self.origins + step + 1]
                advanced = torch.where(present[..., None], advanced, state)
            state = advanced
            forecast.append(state[..., :channels])
        return self._score(torch.stack(forecast))

    def _weight(self, index: int) -> Tensor | None:
        """Return the edge weights of a snapshot in double precision.

        Parameters
        ----------
        index : int
            Position of the snapshot.

        Returns
        -------
        Tensor or None
            The weights.
        """
        weight = snapshot_edge_weight(self.sequence[index])
        return None if weight is None else weight.cpu().double()

    def _terms(self, coupling: Any, state: Tensor, index: int) -> Tensor:
        """Return the regressors on the graph of one snapshot.

        Parameters
        ----------
        coupling : object
            Coupling and number of hops.
        state : Tensor
            States with shape ``(1, N, d)``.
        index : int
            Position of the snapshot.

        Returns
        -------
        Tensor
            Regressors with shape ``(1, N, q d)``.
        """
        from koopman_graph.identification.graph_operator import _regressors

        edges = self.sequence[index].edge_index.cpu()
        return _regressors(coupling, state, edges, self._weight(index))


def _log_error(
    factors: Tensor, choice: _Settings, held_out: Sequence[_HeldOut]
) -> Tensor:
    """Return the logarithm of the error relative to repeating the last value.

    Parameters
    ----------
    factors : Tensor
        Coefficients.
    choice : _Settings
        Their settings.
    held_out : sequence of _HeldOut
        Parts to forecast.

    Returns
    -------
    Tensor
        Scalar, ``inf`` for a forecast that is not finite.
    """
    reference = sum(part.reference for part in held_out)
    rounding = sum(part.rounding for part in held_out)
    error = sum(part.error(factors, choice) for part in held_out)
    if not math.isfinite(error):
        return torch.tensor(math.inf, dtype=torch.float64)
    # Exact fits differ only by rounding and the ridge penalty, which must not decide.
    ratio = max(error / reference, rounding / reference, _EXACT)
    return torch.tensor(math.log(ratio), dtype=torch.float64)


def _simplest(means: Tensor, best: int, terms: Sequence[int]) -> int:
    """Return the settings with the fewest terms among those as good as the best.

    Parameters
    ----------
    means : Tensor
        Mean logarithm of the error of each setting.
    best : int
        Position of the settings with the lowest mean.
    terms : sequence of int
        Number of terms per equation of each setting.

    Returns
    -------
    int
        Position of the chosen settings.
    """
    # Never one that forecasts worse than repeating the last value.
    close = means <= means[best] + math.log(1 + _EQUAL_ERROR)
    equal = torch.nonzero(close & (means < 0))[:, 0]
    return min(
        [best, *equal.tolist()], key=lambda index: (terms[index], float(means[index]))
    )


class _Guard:
    """Compare the growth on the target graphs with that on the training graphs.

    Parameters
    ----------
    trajectories : sequence of GraphSnapshotSequence
        Recordings.
    target : Data, GraphSnapshotSequence, or sequence of Data
        Graphs to forecast.
    """

    def __init__(
        self,
        trajectories: Sequence[GraphSnapshotSequence],
        target: Data | GraphSnapshotSequence | Sequence[Data],
    ) -> None:
        """Collect the graphs.

        Parameters
        ----------
        trajectories : sequence of GraphSnapshotSequence
            Recordings.
        target : Data, GraphSnapshotSequence, or sequence of Data
            Graphs to forecast.
        """
        snapshots = [target] if isinstance(target, Data) else list(target)
        self._target = _distinct_graphs(snapshots, 8)
        self._training = _distinct_graphs(
            [
                snapshot
                for trajectory in trajectories
                for snapshot in (
                    trajectory if trajectory.is_dynamic_topology else [trajectory[0]]
                )
            ],
            16,
        )
        self._eigenvalues: dict[tuple[str, int, bool], Tensor | None] = {}

    def _radius(self, operator: GraphKoopmanOperator, target: bool) -> float:
        """Return the largest spectral radius on a set of graphs.

        Parameters
        ----------
        operator : GraphKoopmanOperator
            The operator.
        target : bool
            Whether to use the target graphs or the training graphs.

        Returns
        -------
        float
            The radius.
        """
        radii = []
        for index, graph in enumerate(self._target if target else self._training):
            edges, weight, nodes = graph
            key = (operator.adjacency, index, target)
            if key not in self._eigenvalues:
                self._eigenvalues[key] = graph_eigenvalues(
                    operator.adjacency, edges, nodes, weight
                )
            radii.append(
                network_spectral_radius(
                    operator,
                    edges,
                    nodes,
                    weight,
                    eigenvalues=self._eigenvalues[key],
                )
            )
        return max(radii)

    def grows(self, choice: _Settings, factors: Tensor, steps: int) -> bool:
        """Return whether modes grow on the target and not in training.

        Parameters
        ----------
        choice : _Settings
            Settings.
        factors : Tensor
            Coefficients of the fit to all data.
        steps : int
            Number of steps.

        Returns
        -------
        bool
            The verdict, ``False`` if the settings ignore the graph.
        """
        if choice.filter_degree == 0:
            return False
        width = factors.shape[0]
        operator = GraphKoopmanOperator(
            width, adjacency=choice.adjacency, filter_degree=choice.filter_degree
        ).double()
        with torch.no_grad():
            for index, module in enumerate(
                [operator._self, *operator._coupling_factors()]
            ):
                module.K.copy_(factors[:, index * width : (index + 1) * width])
        return grows_beyond_training(
            self._radius(operator, True),
            self._radius(operator, False),
            steps,
            limit=_GUARD_LIMIT,
        )
