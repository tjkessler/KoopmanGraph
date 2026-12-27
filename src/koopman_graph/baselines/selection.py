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
    _SMALLEST_RIDGE,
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
)
from koopman_graph.data.missing import all_edges, known_so_far
from koopman_graph.data.scaling import stack_loss_masks
from koopman_graph.graph_utils.topology import snapshot_edge_weight
from koopman_graph.operators._growth import (
    graph_eigenvalues,
    linear_step_radius,
    network_spectral_radius,
)
from koopman_graph.operators._kinds import KindGraphOperator, graph_changes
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
# Share of the nodes with complete neighborhoods that has to be left if the search looks
# farther than one hop for nodes without readings.
_ENOUGH_NODES = 0.25
# The nodes that can be judged say nothing about others with more links than this many
# times theirs.
_UNLIKE = 3.0
_DEFAULT_HORIZON = 20
# With one recording, the share of time before the first held-out block.
_FIRST_SHARE = 0.5
# Mean squared change, relative to the variance of the channel, below which the system
# counts as at rest. Forecasts of a system at rest do not tell settings apart.
_AT_REST = 1e-6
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
    node_kinds, edge_kinds : bool or None
        The same, ``None`` if the data do not have such kinds.
    """

    adjacency: GraphAdjacency
    filter_degree: int
    delays: int
    dictionary: GraphDictionary
    ridge: float
    node_kinds: bool | None = None
    edge_kinds: bool | None = None

    def as_arguments(self) -> dict[str, Any]:
        """Return the settings as keyword arguments.

        Returns
        -------
        dict
            Arguments of the model.
        """
        arguments: dict[str, Any] = {
            "adjacency": self.adjacency,
            "filter_degree": self.filter_degree,
            "delays": self.delays,
            "dictionary": self.dictionary,
            "ridge": self.ridge,
        }
        for name in ("node_kinds", "edge_kinds"):
            if getattr(self, name) is not None:
                arguments[name] = getattr(self, name)
        return arguments

    @property
    def has_kinds(self) -> bool:
        """Return whether nodes or edges are told apart by their kind.

        Returns
        -------
        bool
            ``True`` if they are.
        """
        return bool(self.node_kinds or self.edge_kinds)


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
        ``pandas.DataFrame(result.table)`` shows it. If :attr:`compared_share` is below
        1, these errors leave out the nodes that nobody can forecast, so they are
        usually smaller than :attr:`error`.
    compared_share : float
        Share of the nodes with readings on which the settings were compared, ``1.0``
        unless some nodes have no reading at all. See
        :func:`~koopman_graph.baselines.select_graph_dmd`.
    """

    model: GraphDMDBaseline
    settings: dict[str, Any]
    error: float
    error_without_graph: float | None
    horizon: int
    folds: int
    rejected: int
    table: list[dict[str, Any]] = field(repr=False)
    compared_share: float = 1.0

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
            meaning = (
                "A lower error with the graph helps forecasts, but does not show that "
                "nodes influence each other"
            )
            coupled = self.settings["filter_degree"] > 0
            if (
                self.compared_share < 1
                and coupled
                and self.error_without_graph < self.error
            ):
                meaning = (
                    "It is lower here, because forecasts with the graph rest on "
                    "guesses for nodes without readings"
                )
            lines.append(
                f"best without the graph: {self.error_without_graph:.2g}. {meaning}"
            )
        if self.compared_share < 1:
            lines.append(
                f"settings compared on {self.compared_share:.0%} of the measured "
                "nodes, because the others are close to a node without any reading; "
                "the errors above count all of them"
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
    node_kinds: Sequence[bool] | None = None,
    edge_kinds: Sequence[bool] | None = None,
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

    If some nodes of a recording have no reading at all, nobody can forecast the nodes
    close to them. The settings are then compared on the others, while the nodes close
    by follow their readings. The error of the result counts all measured nodes, with
    guesses for those without readings, so it is that of a real forecast. If only nodes
    with few links are left although others have many, the settings are compared on all
    nodes, with a warning, because coupling that suits the few can be far off at hubs.

    A low held-out error does not protect against larger hubs. Give the graphs that you
    want to forecast as ``target``: settings whose modes grow there, but not on the
    training graphs, or much faster than anything in the recordings, are passed over.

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
    node_kinds, edge_kinds : sequence of bool or None, optional
        Whether to tell nodes and edges apart by their kind. Default is to try both if
        all recordings, and ``target`` if given, have ``node_type`` or ``edge_type``
        with more than one kind. If these cannot be used, a warning says why. A kind
        that occurs in the held-out recordings only cannot be forecast, so every kind
        should be in several recordings.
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
        If the recordings are too short or at rest, no setting forecasts the nodes on
        which the settings are compared better than repeating the last value, or all
        settings grow on ``target``.

    Warns
    -----
    UserWarning
        If the held-out error exceeds a third of that of repeating the last value. Noisy
        or driven systems may not allow better forecasts. Also if nodes without any
        reading keep the search from judging nodes with many links.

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
        node_kinds=_kind_options("node_type", node_kinds, trajectories, target),
        edge_kinds=_kind_options("edge_type", edge_kinds, trajectories, target),
    )
    longest_delay = max(choice.delays for choice in candidates)
    readings = [_Part.of(trajectory) for trajectory in trajectories]
    scale = _channel_scale(readings)
    # The others are used to fit, but forecasts of them would tell nothing.
    moving = [part for part in readings if part.moving_length(scale)]
    steps = _resolve_horizon(moving, horizon, longest_delay)
    parts, splits = _split(readings, scale, steps, longest_delay, max_folds)
    problems = _Problems([part.sequence for part in parts], candidates, num_inputs)
    splits = [
        (train, held_out)
        for train, held_out in splits
        if any(problems.can_fit(choice, train) for choice in candidates)
    ]
    nothing = [torch.zeros_like(part.started[-1]) for part in parts]
    everywhere = _hold_out(parts, splits, scale, steps, longest_delay, nothing)
    if not everywhere[0]:
        msg = (
            f"no stretch of {steps} steps can be held out: the system is at rest in "
            "each, or missing readings leave no data for the fit. Use recordings, or a "
            "part of this one, in which the system moves and is measured"
        )
        raise ValueError(msg)
    # Forecasts of nodes close to one without any reading say little about the settings,
    # so these are compared on the others. The error is that of a forecast of all nodes.
    compared, doubt = everywhere, None
    follows = _near_silent_nodes(parts, candidates)
    if any(bool(nodes.any()) for nodes in follows):
        doubt = _why_not_to_judge(parts, follows)
        known = _hold_out(parts, splits, scale, steps, longest_delay, follows)
        if doubt is None and known[0]:
            compared = known
        elif doubt is None:
            doubt = (
                "No recording that can be held out has a moving node whose "
                "surroundings have readings"
            )
    logs = torch.stack(
        [_errors_of_folds(problems, choice, *compared) for choice in candidates]
    )
    means = logs.mean(dim=1)
    for index, choice in enumerate(candidates):
        if choice.has_kinds and problems.lacks_data(choice):
            means[index] = math.inf
    order = means.argsort().tolist()
    best = order[0]
    if not float(means[best]) < 0:
        empty = [item for item in candidates if item.has_kinds]
        if len(empty) == len(candidates) and all(map(problems.lacks_data, empty)):
            msg = (
                "some node kind has no usable reading in these recordings, so it can "
                "have no rule of its own. Leave out node_kinds, or give its nodes the "
                "number of a similar kind"
            )
            raise ValueError(msg)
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
            candidates[index],
            problems.fit(candidates[index], everything),
            steps,
            problems.reader(candidates[index]),
        ):
            chosen = index
            break
        rejected += 1
    if chosen is None:
        msg = (
            "modes grow on the target graph with every setting that forecasts the "
            "held-out data, more than on the training graphs or in the recordings. "
            "Train on graphs with hubs like those of the target, whose hubs have "
            'readings, try adjacency=("random_walk",), or pass allow_growth=True if '
            "you expect growth"
        )
        raise ValueError(msg)
    actual = means
    if compared is not everywhere:
        actual = means.clone()
        for index, choice in enumerate(candidates):
            needed = index == chosen or choice.filter_degree == 0
            # A setting that lacks data for a kind stays out.
            if needed and math.isfinite(means[index]):
                actual[index] = _errors_of_folds(problems, choice, *everywhere).mean()
    error = math.exp(float(actual[chosen]))
    if doubt is not None:
        warnings.warn(
            f"{doubt}. So the settings were compared by forecasts that rest on guesses "
            "for nodes without readings, and the search may ignore the graph although "
            "it matters. If the influence of neighbors adds up over links, as in "
            'diffusion, compare with GraphRateBaseline(adjacency="laplacian").',
            UserWarning,
            stacklevel=2,
        )
    without = [
        math.exp(float(actual[index]))
        for index, choice in enumerate(candidates)
        if choice.filter_degree == 0
    ]
    error_without_graph = min(without) if without else None
    if error > WEAK_ERROR:
        reason = (
            "If the system is noisy or driven from outside, forecasts may not get "
            "better. Otherwise try more delays, other channels, or known inputs before "
            "you interpret the model."
        )
        if compared is not everywhere:
            if (
                candidates[chosen].filter_degree > 0
                and error_without_graph is not None
                and error_without_graph < error
            ):
                reason = (
                    f"Without the graph it is {error_without_graph:.0%}, although the "
                    f"nodes with known surroundings favor the coupling. {reason}"
                )
            reason = (
                "Part of that comes from nodes close to one without any reading, whose "
                f"surroundings nobody knows. {reason}"
            )
        warnings.warn(
            f"The chosen settings leave {error:.0%} of the squared error of repeating "
            f"the last value. {reason}",
            UserWarning,
            stacklevel=2,
        )
    settings = candidates[chosen].as_arguments()
    return GraphDMDSelection(
        model=GraphDMDBaseline(time_step=time_step, **settings).fit(
            [part for part in trajectories if len(part) > settings["delays"]]
        ),
        settings=settings,
        error=error,
        error_without_graph=error_without_graph,
        horizon=steps,
        folds=len(everywhere[0]),
        rejected=rejected,
        table=[
            {**candidates[index].as_arguments(), "error": math.exp(float(means[index]))}
            for index in means.argsort().tolist()
        ],
        compared_share=sum(part.scored_nodes for test in compared[1] for part in test)
        / sum(part.measured_nodes for test in compared[1] for part in test),
    )


def _errors_of_folds(
    problems: _Problems,
    choice: _Settings,
    folds: Sequence[Sequence[int]],
    tests: Sequence[Sequence[_HeldOut]],
) -> Tensor:
    """Fit a combination for every fold and forecast what is held out.

    Parameters
    ----------
    problems : _Problems
        Regressions of all parts.
    choice : _Settings
        The combination.
    folds : sequence
        For each fold the parts to fit.
    tests : sequence
        For each fold the forecasts to make.

    Returns
    -------
    Tensor
        Results of :func:`_log_error`, one per fold.
    """
    reader = problems.reader(choice)
    return torch.stack(
        [
            _log_error(problems.fit(choice, train), choice, held_out, reader)
            for train, held_out in zip(folds, tests, strict=True)
        ]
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

    def near_silent_nodes(self, hops: int, both_ways: bool) -> list[Tensor]:
        """Return which nodes depend on a node that never had a reading.

        Parameters
        ----------
        hops : int
            Largest number of hops that a step reaches.
        both_ways : bool
            Whether nodes also read the nodes whose edges point to them.

        Returns
        -------
        list of Tensor
            For one hop, two hops, and so on, a boolean mask with shape ``(N,)``.
        """
        reached = ~self.started[-1]
        if not bool(reached.any()):
            return [reached] * hops
        node, read = all_edges(self.sequence)
        silent, result = reached, []
        for _ in range(hops):
            further = reached.clone()
            further[node[reached[read]]] = True
            if both_ways:
                further[read[reached[node]]] = True
            reached = further
            result.append(reached & ~silent)
        return result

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
        known, started = known_so_far(truth, seen)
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


def _hold_out(
    parts: Sequence[_Part],
    splits: Sequence[tuple[list[int], list[int]]],
    scale: Tensor,
    steps: int,
    delay: int,
    follows: Sequence[Tensor],
) -> tuple[list[list[int]], list[list[_HeldOut]]]:
    """Prepare the forecasts of every fold in which something moves.

    Parameters
    ----------
    parts : sequence of _Part
        Parts of the data.
    splits : sequence of tuple
        For each fold the parts to fit and to forecast.
    scale : Tensor
        Variance of each channel.
    steps : int
        Number of steps to forecast.
    delay : int
        Largest number of delays.
    follows : sequence of Tensor
        For each part the nodes that follow their readings.

    Returns
    -------
    tuple of list
        For each fold the parts to fit, and the forecasts.
    """
    folds, tests = [], []
    for train, held_out in splits:
        forecasts = [
            _HeldOut(parts[index], scale, steps, delay, follows[index])
            for index in held_out
            if len(parts[index]) >= delay + steps
        ]
        if any(part.moves for part in forecasts):
            folds.append(train)
            tests.append(forecasts)
    return folds, tests


def _near_silent_nodes(
    parts: Sequence[_Part], candidates: Sequence[_Settings]
) -> list[Tensor]:
    """Find the nodes whose forecasts depend on a node that was never read.

    They are those within as many hops as the settings reach. If that leaves too few
    nodes to judge the settings on, it takes fewer hops. Settings that reach farther
    then look worse than they are.

    Parameters
    ----------
    parts : sequence of _Part
        Parts of the data.
    candidates : sequence of _Settings
        Combinations to try.

    Returns
    -------
    list of Tensor
        One boolean mask with shape ``(N,)`` per part.
    """
    hops = max(choice.filter_degree for choice in candidates)
    if hops == 0:
        return [torch.zeros_like(part.started[-1]) for part in parts]
    coupled = {choice.adjacency for choice in candidates if choice.filter_degree}
    near = [
        part.near_silent_nodes(hops, "dual_random_walk" in coupled) for part in parts
    ]
    left = [
        sum(
            int((part.started[-1] & ~masks[hop]).sum())
            for part, masks in zip(parts, near, strict=True)
        )
        for hop in range(hops)
    ]
    chosen = max(hop for hop in range(hops) if left[hop] >= _ENOUGH_NODES * left[0])
    return [masks[chosen] for masks in near]


def _why_not_to_judge(parts: Sequence[_Part], follows: Sequence[Tensor]) -> str | None:
    """Tell why the nodes that can be judged say too little about the network.

    Coupling that suits nodes with few links can be far off at hubs.

    Parameters
    ----------
    parts : sequence of _Part
        Parts of the data.
    follows : sequence of Tensor
        For each part the nodes that cannot be judged.

    Returns
    -------
    str or None
        The reason, without a full stop. ``None`` if there is none.
    """
    judged: list[int] = []
    others: list[int] = []
    for part, nodes in zip(parts, follows, strict=True):
        reading = part.sequence[0].edge_index[0].cpu()
        links = torch.bincount(reading, minlength=part.sequence.num_nodes)
        measured = part.started[-1]
        judged += links[measured & ~nodes].tolist()
        others += links[measured].tolist()
    if not judged:
        return "Every measured node is close to a node without any reading"
    if max(others) <= _UNLIKE * max(1, *judged):
        return None
    return (
        "The nodes whose surroundings have readings have at most "
        f"{max(judged)} links, other measured nodes up to {max(others)}"
    )


def _candidates(
    trajectories: Sequence[GraphSnapshotSequence],
    *,
    adjacency: Sequence[GraphAdjacency] | None,
    filter_degree: Sequence[int],
    delays: Sequence[int],
    dictionary: Sequence[GraphDictionary],
    ridge: Sequence[float],
    node_kinds: Sequence[bool | None] = (None,),
    edge_kinds: Sequence[bool | None] = (None,),
) -> list[_Settings]:
    """List the combinations to try.

    Parameters
    ----------
    trajectories : sequence of GraphSnapshotSequence
        Recordings.
    adjacency, filter_degree, delays, dictionary, ridge
        As in :func:`select_graph_dmd`.
    node_kinds, edge_kinds : sequence of bool or None
        Results of :func:`_kind_options`.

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
    for hops, lags, functions, weight, nodes, edges in itertools.product(
        filter_degree, delays, dictionary, ridge, node_kinds, edge_kinds
    ):
        # Edges only matter for one hop, and their kinds are not defined over several.
        if edges and hops != 1:
            continue
        # Without the graph, its normalization makes no difference.
        for kind in adjacency if hops else adjacency[:1]:
            choice = _Settings(kind, hops, lags, functions, weight, nodes, edges)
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


def _kind_options(
    name: str,
    values: Sequence[bool] | None,
    trajectories: Sequence[GraphSnapshotSequence],
    target: Data | GraphSnapshotSequence | Sequence[Data] | None,
) -> list[bool | None]:
    """Decide whether to try telling nodes or edges apart.

    Parameters
    ----------
    name : {"node_type", "edge_type"}
        Attribute with the kinds.
    values : sequence of bool or None
        What the user asked for.
    trajectories : sequence of GraphSnapshotSequence
        Recordings.
    target : Data, GraphSnapshotSequence, sequence of Data, or None
        Graphs to forecast.

    Returns
    -------
    list
        Values to try, ``[None]`` if there are no kinds.
    """
    if values is not None:
        found = _options(name.replace("_type", "_kinds"), values)
        return [bool(value) for value in found]
    goals = []
    if target is not None:
        goals = [target] if isinstance(target, Data) else list(target)
    known = [trajectory[0] for trajectory in trajectories]
    if not all(name in snapshot for snapshot in [*known, *goals]):
        return [None]
    option = name.replace("_type", "_kinds")
    probe = GraphDMDBaseline(filter_degree=1, **{option: True})
    try:
        probe._read_labels(trajectories)
        reader = probe._reader(1)
        for goal in goals:
            reader.bind(goal)
    except (TypeError, ValueError) as error:
        warnings.warn(
            f"{name} is not used: {error}. Pass {option}=(False,) to silence this "
            "warning.",
            UserWarning,
            stacklevel=3,
        )
        return [None]
    labels = probe._node_labels if name == "node_type" else probe._edge_labels
    return [False, True] if labels is not None and len(labels) > 1 else [None]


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
        self._blocks: dict[tuple[Any, ...], list[list[tuple[Any, Any]] | None]] = {}
        self._joined: dict[tuple[Any, ...], list[tuple[Any, Any] | None]] = {}
        self._readers: dict[tuple[Any, ...], Any] = {}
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
        kinds = (bool(choice.node_kinds), bool(choice.edge_kinds))
        return choice.adjacency, choice.delays, choice.dictionary, hops, *kinds

    def reader(self, choice: _Settings) -> Any:
        """Return an operator that knows the kinds of nodes and edges.

        Parameters
        ----------
        choice : _Settings
            A combination.

        Returns
        -------
        KindGraphOperator or None
            The operator, without coefficients. ``None`` if the combination does not
            tell kinds apart.
        """
        if not choice.has_kinds:
            return None
        kinds = (bool(choice.node_kinds), bool(choice.edge_kinds))
        key = (*kinds, choice.adjacency, choice.filter_degree)
        if key not in self._readers:
            model = GraphDMDBaseline(**choice.as_arguments())
            model._read_labels(self._parts)
            self._readers[key] = model._reader(1)
        return self._readers[key]

    def _build(self, choice: _Settings) -> list[list[tuple[Any, Any]] | None]:
        """Return the compressed rows of every part for a combination.

        Parameters
        ----------
        choice : _Settings
            A combination.

        Returns
        -------
        list
            For each part and node kind the rows made of measured values, and those with
            a guessed neighbor. ``None`` for a part that is too short for the delays.
        """
        from koopman_graph.identification.graph_operator import RowBlock

        key = self._key(choice)
        if key in self._blocks:
            return self._blocks[key]
        arguments = {**choice.as_arguments(), "filter_degree": self._hops[key]}
        model = GraphDMDBaseline(**arguments)
        if choice.has_kinds:
            model._read_labels(self._parts)
        blocks: list[list[tuple[Any, Any]] | None] = []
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
            kind = torch.zeros(len(problem.design), dtype=torch.long)
            if choice.has_kinds:
                kind = model._kind_of_rows(part, problem)
            pairs = []
            for position in range(model._num_node_kinds):
                exact, bridged = (
                    RowBlock(
                        problem.design[rows],
                        problem.target[rows],
                        moved[rows].sum(dim=0),
                        int(rows.sum()),
                        constant,
                    ).compress()
                    for rows in (
                        ~guessed & (kind == position),
                        guessed & (kind == position),
                    )
                )
                pairs.append((exact, bridged))
            blocks.append(pairs)
        assert koopman is not None
        self._width[key] = koopman.latent_dim
        self._blocks[key] = blocks
        return blocks

    def _join(
        self, choice: _Settings, parts: Sequence[int]
    ) -> list[tuple[Any, Any] | None]:
        """Return the rows of some parts together, computed once per combination.

        Parameters
        ----------
        choice : _Settings
            A combination.
        parts : sequence of int
            Positions of the parts.

        Returns
        -------
        list of tuple or None
            For each node kind the rows made of measured values, and those with a
            guessed neighbor. ``None`` if there are none.
        """
        key = (self._key(choice), tuple(parts))
        if key not in self._joined:
            built = self._build(choice)
            found = [built[index] for index in parts]
            used = [pairs for pairs in found if pairs is not None]
            joined: list[tuple[Any, Any] | None] = []
            for blocks in zip(*used, strict=True):
                pair = None
                if sum(block.count for both in blocks for block in both):
                    exact, guessed = (
                        reduce(operator.add, same).compress()
                        for same in zip(*blocks, strict=True)
                    )
                    pair = (exact, guessed)
                joined.append(pair)
            self._joined[key] = joined or [None]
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
            The number, for all node kinds together.
        """
        kinds = next(pairs for pairs in self._build(choice) if pairs is not None)
        return len(kinds) * len(self._columns(choice))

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
        return any(pair is not None for pair in self._join(choice, parts))

    def lacks_data(self, choice: _Settings) -> bool:
        """Return whether some node kind has no row in any part.

        Parameters
        ----------
        choice : _Settings
            A combination.

        Returns
        -------
        bool
            ``True`` if it cannot be fitted to all data.
        """
        return None in self._join(choice, range(len(self._parts)))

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
        if choice.edge_kinds:
            directions *= len(self.reader(choice).edge_kinds)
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
            Coefficients with shape ``(G, d, terms)`` for ``G`` node kinds. ``nan`` for
            a kind without data.
        """
        from koopman_graph.identification.graph_operator import solve_rows

        joined = self._join(choice, parts)
        columns = self._columns(choice)
        channels = self._parts[0].in_channels
        # Compressed rows hold rounding errors, which must not pass for data.
        ridge = max(choice.ridge, _SMALLEST_RIDGE)
        solutions = []
        for pair in joined:
            if pair is None:
                width = self._width[self._key(choice)]
                shape = (width, len(columns))
                solutions.append(torch.full(shape, math.nan, dtype=torch.float64))
                continue
            exact, guessed = (block.select(columns) for block in pair)
            solutions.append(
                solve_rows(exact, guessed, ridge=ridge, channels=channels)[0]
            )
        return torch.stack(solutions)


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
    follows : Tensor or None, optional
        Nodes that follow their readings instead of the forecast, with shape ``(N,)``.
        They are not scored. Default is none.
    """

    def __init__(
        self,
        part: _Part,
        scale: Tensor,
        steps: int,
        delay: int,
        follows: Tensor | None = None,
    ) -> None:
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
        follows : Tensor or None, optional
            Nodes that follow their readings. Default is none.
        """
        if follows is None:
            follows = torch.zeros_like(part.started[-1])
        self.follows = torch.nonzero(follows)[:, 0]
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
        self.scored = part.seen[ahead] & part.started[oldest] & ~follows
        self.measured_nodes = int(part.started[-1].sum())
        self.scored_nodes = int((part.started[-1] & ~follows).sum())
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

    def error(self, factors: Tensor, choice: _Settings, reader: Any = None) -> float:
        """Forecast from every starting point and return the error.

        Parameters
        ----------
        factors : Tensor
            Coefficients with shape ``(G, d, terms)``, or ``(d, terms)`` for one kind.
        choice : _Settings
            Their settings.
        reader : KindGraphOperator or None, optional
            Tells the kinds of nodes and edges apart.

        Returns
        -------
        float
            Sum of squared errors, as for :attr:`reference`.
        """
        sequence = self.sequence
        channels = self.truth.shape[-1]
        factors = factors if factors.ndim == 3 else factors[None]
        kind = None
        if len(factors) > 1:
            kind = reader.rows_of(sequence[0], sequence.num_nodes)
        lift = GraphDMDBaseline(**choice.as_arguments())._lift
        state = lift(self._history(self.origins, choice.delays))
        coupling: Any = SimpleNamespace(
            adjacency=choice.adjacency, filter_degree=choice.filter_degree
        )
        controls = sequence.control_inputs
        forecast = []
        for step in range(self.steps):
            if graph_changes(sequence, edge_kinds=bool(choice.edge_kinds)):
                design = torch.cat(
                    [
                        self._terms(
                            coupling, state[k : k + 1], int(origin) + step + 1, reader
                        )
                        for k, origin in enumerate(self.origins)
                    ]
                )
            else:
                design = self._terms(coupling, state, 0, reader)
            if controls is not None:
                now = controls.cpu().double()[self.origins + step]
                if now.ndim == 2:
                    now = now[:, None].expand(-1, state.shape[1], -1)
                design = torch.cat([design, now], dim=-1)
            if kind is None:
                advanced = design @ factors[0].T
            else:
                advanced = torch.einsum("knp,ndp->knd", design, factors[kind])
            if sequence.has_presence_masks:
                # As in ``predict``: a node keeps its state while it is absent.
                present = sequence.presence_masks.cpu().bool()[self.origins + step + 1]
                advanced = torch.where(present[..., None], advanced, state)
            state = advanced
            if len(self.follows):
                read = self._history(self.origins + step + 1, choice.delays)
                state[:, self.follows] = lift(read[:, self.follows])
            forecast.append(state[..., :channels])
        return self._score(torch.stack(forecast))

    def _history(self, times: Tensor, delays: int) -> Tensor:
        """Return what is known at some times and shortly before.

        Parameters
        ----------
        times : Tensor
            Positions of the snapshots, with shape ``(K,)``.
        delays : int
            Number of successive snapshots, of which these are the last.

        Returns
        -------
        Tensor
            Values with shape ``(K, N, delays * F)``, newest first.
        """
        return torch.cat(
            [self.known[(times - lag).clamp_min(0)] for lag in range(delays)], dim=-1
        )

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

    def _terms(
        self, coupling: Any, state: Tensor, index: int, reader: Any = None
    ) -> Tensor:
        """Return the regressors on the graph of one snapshot.

        Parameters
        ----------
        coupling : object
            Coupling and number of hops.
        state : Tensor
            States with shape ``(K, N, d)``.
        index : int
            Position of the snapshot.
        reader : KindGraphOperator or None, optional
            Tells the kinds of edges apart.

        Returns
        -------
        Tensor
            Regressors with shape ``(K, N, q d)``.
        """
        from koopman_graph.identification.graph_operator import _regressors

        snapshot = self.sequence[index]
        groups = None if reader is None else reader.edge_groups(snapshot)
        edges = snapshot.edge_index.cpu()
        return _regressors(coupling, state, edges, self._weight(index), groups=groups)


def _log_error(
    factors: Tensor,
    choice: _Settings,
    held_out: Sequence[_HeldOut],
    reader: Any = None,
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
    reader : KindGraphOperator or None, optional
        Tells the kinds of nodes and edges apart.

    Returns
    -------
    Tensor
        Scalar, ``inf`` for a forecast that is not finite.
    """
    reference = sum(part.reference for part in held_out)
    rounding = sum(part.rounding for part in held_out)
    error = sum(part.error(factors, choice, reader) for part in held_out)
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
        self._snapshots = [target] if isinstance(target, Data) else list(target)
        self._known = [
            snapshot
            for trajectory in trajectories
            for snapshot in (
                trajectory
                if graph_changes(trajectory, edge_kinds="edge_type" in trajectory[0])
                else [trajectory[0]]
            )
        ]
        self._target = _distinct_graphs(self._snapshots, 8)
        self._training = _distinct_graphs(self._known, 16)
        self._eigenvalues: dict[tuple[str, int, bool], Tensor | None] = {}
        self._trajectories = trajectories
        self._recorded: dict[tuple[int, GraphDictionary], float | None] = {}

    def _recorded_growth(self, choice: _Settings) -> float | None:
        """Return how fast the observables of some settings grew in the recordings.

        Parameters
        ----------
        choice : _Settings
            Settings.

        Returns
        -------
        float or None
            Largest factor per step, if it is known.
        """
        key = (choice.delays, choice.dictionary)
        if key not in self._recorded:
            model = GraphDMDBaseline(delays=choice.delays, dictionary=choice.dictionary)
            self._recorded[key] = model._recorded_growth(self._trajectories)
        return self._recorded[key]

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
            edges, weight, nodes = graph[:3]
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

    def _kind_radius(self, operator: Any, choice: _Settings, target: bool) -> float:
        """Return the largest spectral radius with matrices for each kind.

        Parameters
        ----------
        operator : KindGraphOperator
            The operator.
        choice : _Settings
            Its settings.
        target : bool
            Whether to use the target graphs or the training graphs.

        Returns
        -------
        float
            The radius.
        """
        graphs = _distinct_graphs(
            self._snapshots if target else self._known,
            8 if target else 16,
            node_kinds=bool(choice.node_kinds),
            edge_kinds=bool(choice.edge_kinds),
        )
        return max(
            linear_step_radius(
                operator.bind(graph.as_data()), graph.edges, graph.nodes, graph.weight
            )
            for graph in graphs
        )

    def grows(
        self, choice: _Settings, factors: Tensor, steps: int, reader: Any = None
    ) -> bool:
        """Return whether modes grow on the target more than in training.

        Parameters
        ----------
        choice : _Settings
            Settings.
        factors : Tensor
            Coefficients of the fit to all data.
        steps : int
            Number of steps.
        reader : KindGraphOperator or None, optional
            Tells the kinds of nodes and edges apart.

        Returns
        -------
        bool
            The verdict, ``False`` if the settings ignore the graph.
        """
        if choice.filter_degree == 0:
            return False
        width = factors.shape[1]
        if reader is not None:
            states = reader.terms * width
            kinds = KindGraphOperator(
                width,
                adjacency=choice.adjacency,
                filter_degree=choice.filter_degree,
                control_dim=factors.shape[2] - states,
                node_kinds=reader.node_kinds,
                edge_kinds=reader.edge_kinds,
            )
            with torch.no_grad():
                kinds.factors.copy_(factors)
            return grows_beyond_training(
                self._kind_radius(kinds, choice, True),
                self._kind_radius(kinds, choice, False),
                steps,
                recorded=self._recorded_growth(choice),
                limit=_GUARD_LIMIT,
            )
        factors = factors[0]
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
            recorded=self._recorded_growth(choice),
            limit=_GUARD_LIMIT,
        )
