"""How far the steps of a least-squares model are off, and why.

A forecast misses for two reasons. Something pushes the nodes that the model does not
know (*process noise*), and the readings are off (*measurement noise*). Both make the
model err over one step, but only the first one adds up over a forecast.

They can be told apart. Noise of a reading enters the error of the step that ends there,
and, through the model, those of the steps that start from it. Errors of successive
steps are therefore related in a way that the model itself predicts. The levels that
explain the relation best follow from a small least-squares problem.

Errors of different nodes are related as well, for example if weather moves all of them.
That matters little for one node and very much for sums over many.
"""

from __future__ import annotations

import copy
import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor

from koopman_graph._student import student_quantile
from koopman_graph.baselines._graph_lift import DictionaryLift
from koopman_graph.data import GraphSnapshotSequence
from koopman_graph.operators._kinds import read_kinds

if TYPE_CHECKING:
    from koopman_graph.baselines.graph_dmd import GraphDMDBaseline
    from koopman_graph.identification import GraphRegression

__all__ = ["NoiseLevels"]

# The levels are estimated from about this many rows.
_ROWS = 50_000
# If the data are longer, from stretches of at least this many steps.
_SHORTEST = 64
_STRETCHES = 8
# Size of a test disturbance relative to the movement, for observables that are not
# linear in the readings.
_SMALL = 1e-3
_DRAWS = 8
# Coefficients without the bias of the noise are used if their errors are not much
# larger than those of plain least squares.
_MUCH_LARGER = 4.0
# Errors below this share of the movement are none.
_EXACT = 1e-5
# The data are cut into about this many blocks of time, and at least so many are needed.
_BLOCKS = 20
_MIN_BLOCKS = 5
# A node kind with fewer rows does not count, unless it has this share of the rows of
# the most frequent one.
_RARE_ROWS = 600
_RARE_SHARE = 0.05
# A noise level counts if it is this many standard errors above zero. If it does not, it
# is unknown if the error is larger than this share of the level that would explain all
# errors. It never counts if the error exceeds the second share of the largest level.
_CLEAR = 2.0
_VAGUE = 0.05
_TOO_VAGUE = 0.25
# Chance that plain least squares seems to leave related errors without any noise.
_CHANCE = 0.05
# Successive errors may have this correlation that neither noise nor chance explains.
_UNEXPLAINED = 0.1
# Messages name so many channels.
_NAMED = 5
# Rows with a guessed neighbor are left out if at least this many others are left, or
# this share of all.
_ENOUGH_ROWS = 2000
_ENOUGH_SHARE = 0.2


@dataclass(frozen=True)
class NoiseLevels:
    """What disturbs a network in every step, and how noisy its readings are.

    Get it from :meth:`~koopman_graph.baselines.GraphDMDBaseline.noise_levels`, and
    print it for a description.

    Attributes
    ----------
    process : Tensor
        Covariance of the disturbances of one node in a step, between its observables,
        with shape ``(G, d, d)`` for ``G`` node kinds. It is at least as large as
        ``shared``. For a kind that occurs in a small part of the data only, it also
        contains the noise of the readings.
    shared : Tensor
        Covariance of the disturbances of two different nodes at the same time, on
        average over all pairs of nodes of two kinds, with shape ``(G, G, d, d)``.
        Disturbances that are opposite on average count as independent. A single node
        of a kind has none to compare with. Its disturbances count as common to all
        nodes of its kind in another network, which is the worst case.
    measurement : Tensor
        Variance of the noise of each measured channel, with shape ``(F,)``. It assumes
        that the sensors of all nodes are equally good. Zero means that the noise is not
        clearly above zero, or unknown.
    measurement_error : Tensor
        Standard error of these variances, with the same shape. Infinite if the noise of
        a channel cannot be told apart from disturbances. ``process`` then contains it.
    problem : str or None
        Why the noise of at least one channel is unknown.
    """

    process: Tensor
    shared: Tensor
    measurement: Tensor
    measurement_error: Tensor
    problem: str | None = None

    @property
    def process_std(self) -> Tensor:
        """Return the size of the disturbances of each measured channel.

        Returns
        -------
        Tensor
            Standard deviations with shape ``(G, F)``.
        """
        channels = len(self.measurement)
        return self.process.diagonal(dim1=1, dim2=2)[:, :channels].sqrt()

    @property
    def measurement_std(self) -> Tensor:
        """Return the size of the measurement noise of each channel.

        Returns
        -------
        Tensor
            Standard deviations with shape ``(F,)``.
        """
        return self.measurement.sqrt()

    @property
    def shared_share(self) -> Tensor:
        """Return how much of the disturbances the nodes of a kind have in common.

        Returns
        -------
        Tensor
            Share of the variance of each measured channel with shape ``(G, F)``,
            between 0 and 1. This is the mean correlation between two nodes of the kind.
        """
        channels = len(self.measurement)
        own = self.process.diagonal(dim1=1, dim2=2)[:, :channels]
        both = torch.stack(
            [self.shared[kind, kind].diagonal() for kind in range(len(self.process))]
        )[:, :channels]
        return torch.where(own > 0, both / own.clamp_min(1e-300), 0.0)

    def without_shared(self) -> NoiseLevels:
        """Return the levels of nodes that are disturbed independently.

        Returns
        -------
        NoiseLevels
            The same with ``shared`` set to zero.
        """
        return replace(self, shared=torch.zeros_like(self.shared))

    def between_nodes(self, kind: Tensor) -> Tensor:
        """Return the covariance of the disturbances of a whole network.

        Parameters
        ----------
        kind : Tensor
            Position of the kind of every node, with shape ``(N,)``.

        Returns
        -------
        Tensor
            Matrix with shape ``(N d, N d)``.
        """
        nodes, width = len(kind), self.process.shape[1]
        blocks = self.shared[kind][:, kind]
        place = torch.arange(nodes)
        blocks[place, place] = self.process[kind]
        return blocks.transpose(1, 2).reshape(nodes * width, nodes * width)

    def describe(self, features: Sequence[str], kinds: Sequence[int] | None) -> str:
        """Describe the levels in words.

        Parameters
        ----------
        features : sequence of str
            Names of the channels.
        kinds : sequence of int or None
            Numbers of the node kinds.

        Returns
        -------
        str
            One line per channel and node kind.
        """
        lines = []
        alike = "all nodes" if kinds is None else "the nodes of this kind"
        shares = self.shared_share.tolist()
        for kind, row in enumerate(self.process_std.tolist()):
            for channel, name in enumerate(features):
                label = name if kinds is None else f"{name} (node kind {kinds[kind]})"
                text = f"  {label}: {row[channel]:.3g} per step"
                if shares[kind][channel] > 0.9999:
                    text += f", all of it common to {alike}, or there is only one"
                elif shares[kind][channel] >= 0.005:
                    share = f"{shares[kind][channel]:.0%}"
                    text += f", {share} of its variance common to {alike}"
                noise = float(self.measurement_std[channel])
                error = float(self.measurement_error[channel])
                if math.isinf(error):
                    text += "; readings unknown"
                elif noise == 0 and error > 0:
                    # A level below two standard errors, and two more for its own error.
                    text += f"; readings below {math.sqrt(4 * error):.2g}"
                else:
                    text += f"; readings {noise:.3g}"
                lines.append(text)
        if bool(torch.isinf(self.measurement_error).any()):
            lines.append(
                "  (noise of the readings that is unknown is part of the disturbances)"
            )
        return "\n".join(lines)

    def likely_measurement(self) -> Tensor:
        """Return the variance of the noise to reckon with in each measured channel.

        Returns
        -------
        Tensor
            The level, or its standard error if it is not clearly above zero, with shape
            ``(F,)``. Zero if the noise is unknown.
        """
        error = self.measurement_error
        error = torch.where(torch.isfinite(error), error, 0.0)
        return torch.where(self.measurement > 0, self.measurement, error)

    def __str__(self) -> str:
        """Describe the levels in words.

        Returns
        -------
        str
            One line per channel and node kind.
        """
        kinds = None if len(self.process) == 1 else range(len(self.process))
        names = [f"x{channel}" for channel in range(len(self.measurement))]
        return self.describe(names, kinds)


class _Products:
    """Mean products of numbers that belong to steps and nodes.

    Parameters
    ----------
    lags : int
        Largest number of steps between two numbers of a node.
    kinds : int
        Number of node kinds.
    """

    def __init__(self, lags: int, kinds: int) -> None:
        """Start without data.

        Parameters
        ----------
        lags : int
            Largest number of steps between two numbers of a node.
        kinds : int
            Number of node kinds.
        """
        self._lags, self._kinds = lags, kinds
        self._later: Tensor | None = None
        self._later_count = torch.zeros(lags + 1, kinds, dtype=torch.float64)
        self._pairs: Tensor | None = None
        self._pair_count = torch.zeros(kinds, kinds, dtype=torch.float64)

    def add(self, values: Tensor, known: Tensor, kind: Tensor) -> None:
        """Include one stretch of time.

        Parameters
        ----------
        values : Tensor
            Values with shape ``(T, N, m)``, zero where unknown.
        known : Tensor
            Which of them are known, with shape ``(T, N)``.
        kind : Tensor
            Position of the kind of each node.
        """
        width = values.shape[2]
        if self._later is None:
            shape = (self._lags + 1, self._kinds, width, width)
            self._later = values.new_zeros(shape)
            self._pairs = values.new_zeros(self._kinds, self._kinds, width, width)
        assert self._later is not None and self._pairs is not None
        weight = known.to(values)
        sums, counts = [], []
        for position in range(self._kinds):
            chosen = kind == position
            part, seen = values[:, chosen], weight[:, chosen]
            for lag in range(min(self._lags, len(part) - 1) + 1):
                late, early = part[lag:], part[: len(part) - lag]
                both = seen[lag:] * seen[: len(part) - lag]
                rows = (late * both[..., None]).reshape(-1, width)
                self._later[lag, position] += rows.T @ early.reshape(-1, width)
                self._later_count[lag, position] += both.sum()
            sums.append(part.sum(dim=1))
            counts.append(seen.sum(dim=1))
            flat = part.reshape(-1, width)
            # A node is no pair with itself.
            self._pairs[position, position] -= flat.T @ flat
            self._pair_count[position, position] -= seen.sum()
        for one in range(self._kinds):
            for other in range(self._kinds):
                self._pairs[one, other] += sums[one].T @ sums[other]
                self._pair_count[one, other] += counts[one] @ counts[other]

    @property
    def rows(self) -> Tensor:
        """Return the number of known rows of every kind.

        Returns
        -------
        Tensor
            Numbers with shape ``(G,)``.
        """
        return self._later_count[0]

    def own(self) -> Tensor:
        """Return the mean products of the values of a node with themselves.

        Returns
        -------
        Tensor
            Matrices with shape ``(G, m, m)``.
        """
        return self.every()[0]

    def every(self) -> Tensor:
        """Return the mean products of later values of a node with earlier ones.

        Returns
        -------
        Tensor
            Matrices with shape ``(lags + 1, G, m, m)``, those of ``own`` first.
        """
        assert self._later is not None
        return self._later / self._later_count.clamp_min(1.0)[..., None, None]

    def without(self, part: _Products) -> _Products:
        """Return the products of all data but one part.

        Parameters
        ----------
        part : _Products
            Products of some of the data.

        Returns
        -------
        _Products
            Products of the rest. Those of pairs of nodes are left out.
        """
        rest = _Products(self._lags, self._kinds)
        assert self._later is not None and part._later is not None
        rest._later = self._later - part._later
        rest._later_count = self._later_count - part._later_count
        return rest

    def include(self, part: _Products) -> None:
        """Add the products of further data.

        Parameters
        ----------
        part : _Products
            Their products.
        """
        if part._later is None:
            return
        assert part._pairs is not None
        if self._later is None:
            self._later = torch.zeros_like(part._later)
            self._pairs = torch.zeros_like(part._pairs)
        assert self._later is not None and self._pairs is not None
        self._later += part._later
        self._later_count += part._later_count
        self._pairs += part._pairs
        self._pair_count += part._pair_count

    def between(self) -> tuple[Tensor, Tensor]:
        """Return the mean products of the values of two nodes at the same time.

        Returns
        -------
        tuple of Tensor
            Matrices with shape ``(G, G, m, m)``, and for which kinds there are pairs.
        """
        assert self._pairs is not None
        count = self._pair_count
        return self._pairs / count.clamp_min(1.0)[..., None, None], count > 0.5


class _Slopes:
    """How the mean products of errors change with the coefficients of the model.

    Parameters
    ----------
    lags : int
        Largest number of steps between two errors of a node.
    kinds : int
        Number of node kinds.
    """

    def __init__(self, lags: int, kinds: int) -> None:
        """Start without data.

        Parameters
        ----------
        lags : int
            Largest number of steps between two errors of a node.
        kinds : int
            Number of node kinds.
        """
        self._lags, self._kinds = lags, kinds
        # Products of regressors and errors, with either of them later.
        self._ahead: Tensor | None = None
        self._behind: Tensor | None = None
        self._count = torch.zeros(lags + 1, kinds, dtype=torch.float64)

    def add(self, errors: Tensor, design: Tensor, known: Tensor, kind: Tensor) -> None:
        """Include one stretch of time.

        Parameters
        ----------
        errors : Tensor
            Errors with shape ``(T, N, c)``, zero where unknown.
        design : Tensor
            Regressors with shape ``(T, N, p)``, zero where unknown.
        known : Tensor
            Which of them are known, with shape ``(T, N)``.
        kind : Tensor
            Position of the kind of each node.
        """
        width, unknowns = errors.shape[2], design.shape[2]
        if self._ahead is None or self._behind is None:
            shape = (self._lags + 1, self._kinds, unknowns, width)
            self._ahead, self._behind = errors.new_zeros(shape), errors.new_zeros(shape)
        for position in range(self._kinds):
            chosen = kind == position
            miss, known_here = errors[:, chosen], known[:, chosen]
            read = design[:, chosen]
            for lag in range(min(self._lags, len(miss) - 1) + 1):
                late, early = slice(lag, None), slice(None, len(miss) - lag)
                self._ahead[lag, position] += read[late].reshape(-1, unknowns).T @ (
                    miss[early].reshape(-1, width)
                )
                self._behind[lag, position] += read[early].reshape(-1, unknowns).T @ (
                    miss[late].reshape(-1, width)
                )
                both = known_here[late] & known_here[early]
                self._count[lag, position] += both.sum()

    def change(self, coefficients: Tensor) -> Tensor:
        """Return the change of the products, to first order.

        Parameters
        ----------
        coefficients : Tensor
            Change of the coefficients with shape ``(G, c, p)``.

        Returns
        -------
        Tensor
            Matrices with shape ``(lags + 1, G, c, c)``, as those of
            ``_Products.every``.
        """
        assert self._ahead is not None and self._behind is not None
        count = self._count.clamp_min(1.0)[..., None, None]
        later = torch.einsum("gcp,lgpe->lgce", coefficients, self._ahead / count)
        return -later - torch.einsum(
            "gep,lgpc->lgce", coefficients, self._behind / count
        )


def _stretches(
    model: GraphDMDBaseline, trajectories: Sequence[GraphSnapshotSequence], rows: int
) -> list[GraphSnapshotSequence]:
    """Choose about as many data as the estimate needs.

    Parameters
    ----------
    model : GraphDMDBaseline
        The model.
    trajectories : sequence of GraphSnapshotSequence
        Training trajectories.
    rows : int
        Wanted number of rows.

    Returns
    -------
    list of GraphSnapshotSequence
        The trajectories, or stretches of them if they are long.
    """
    total = sum(len(item) * item.num_nodes for item in trajectories)
    if total <= rows:
        return list(trajectories)
    chosen = []
    share = rows / total
    shortest = max(_SHORTEST, 8 * model.delays)
    every = max(1, math.ceil(len(trajectories) / 200))
    for item in trajectories[::every]:
        steps = min(len(item), max(shortest, round(share * every * len(item))))
        count = max(1, min(_STRETCHES, steps // shortest))
        length = steps // count
        room = len(item) - length
        starts = {round(index * room / max(count - 1, 1)) for index in range(count)}
        chosen += [item.slice(start, start + length) for start in sorted(starts)]
    if model._node_labels is not None and every > 1:
        # A rare kind may occur in the other recordings only.
        found = {kind for item in chosen for kind in _kinds_in(item)}
        for item in trajectories:
            fresh = _kinds_in(item) - found
            if fresh:
                chosen.append(item.slice(0, min(len(item), 4 * shortest)))
                found |= fresh
    return chosen


def _kinds_in(item: GraphSnapshotSequence) -> set[int]:
    """Return the kinds of the nodes of a recording.

    Parameters
    ----------
    item : GraphSnapshotSequence
        The recording.

    Returns
    -------
    set of int
        Their numbers.
    """
    return set(read_kinds(item[0], "node_type", item.num_nodes).tolist())


def _time_blocks(data: Sequence[GraphSnapshotSequence], lags: int) -> list[Tensor]:
    """Cut the data into about twenty blocks of time.

    Parameters
    ----------
    data : sequence of GraphSnapshotSequence
        Stretches of the training data.
    lags : int
        Number of delays.

    Returns
    -------
    list of Tensor
        For each stretch, the number of the block of every step.
    """
    steps = sum(len(item) for item in data)
    length = max(_SHORTEST // 4, 4 * lags, math.ceil(steps / _BLOCKS))
    blocks, first = [], 0
    for item in data:
        pieces = max(1, len(item) // length)
        blocks.append(first + torch.arange(len(item)) * pieces // len(item))
        first += pieces
    return blocks


@dataclass(frozen=True)
class _Unbiased:
    """Coefficients that measurement noise does not bias.

    Attributes
    ----------
    factors : Tensor
        Coefficients with shape ``(G, d, p)``.
    changes : Tensor
        Their change without each block of time, with shape ``(Q, G, d, p)``.
    doubtful : Tensor
        For which kinds earlier readings say too little to rely on them.
    """

    factors: Tensor
    changes: Tensor
    doubtful: Tensor


@dataclass(frozen=True)
class _Stretch:
    """The regression of one stretch of data, and where its rows belong.

    Attributes
    ----------
    data : GraphSnapshotSequence
        The stretch.
    filled : object
        Its readings without gaps.
    block : GraphRegression
        Rows of the regression.
    kind : Tensor
        Position of the kind of the node of each row.
    of_node : Tensor
        The same for each node.
    used : Tensor
        Which rows count.
    blocks : Tensor
        Block of time of every step.
    """

    data: GraphSnapshotSequence
    filled: Any
    block: GraphRegression
    kind: Tensor
    of_node: Tensor
    used: Tensor
    blocks: Tensor

    def dense(self, values: Tensor) -> tuple[Tensor, Tensor]:
        """Sort values of the rows by step and node.

        Parameters
        ----------
        values : Tensor
            Values with shape ``(M, m)``.

        Returns
        -------
        tuple of Tensor
            Values with shape ``(steps, N, m)``, zero for rows that do not count, and
            which ones do.
        """
        assert self.block.rows is not None
        steps = int(self.block.rows[:, 0].max()) + 1 if len(values) else 1
        step, node = self.block.rows[self.used].T
        known = torch.zeros(steps, self.data.num_nodes, dtype=torch.bool)
        known[step, node] = True
        dense = values.new_zeros(steps, self.data.num_nodes, values.shape[1])
        dense[step, node] = values[self.used]
        return dense, known

    def misses(self, factors: Tensor, block: GraphRegression | None = None) -> Tensor:
        """Return target minus prediction for every row.

        Parameters
        ----------
        factors : Tensor
            Coefficients with shape ``(G, d, p)``.
        block : GraphRegression or None, optional
            Other values for the same rows.

        Returns
        -------
        Tensor
            Errors with shape ``(M, d)``.
        """
        block = self.block if block is None else block
        errors = block.target.clone()
        for position, matrix in enumerate(factors):
            rows = self.kind == position
            errors[rows] -= block.design[rows] @ matrix.T
        return errors


def _read(
    model: GraphDMDBaseline,
    data: Sequence[GraphSnapshotSequence],
    num_inputs: int,
    blocks: Sequence[Tensor],
) -> list[_Stretch]:
    """Build the regression of every stretch.

    Parameters
    ----------
    model : GraphDMDBaseline
        The fitted model.
    data : sequence of GraphSnapshotSequence
        Stretches of the training data.
    num_inputs : int
        Number of control inputs.
    blocks : sequence of Tensor
        Result of :func:`_time_blocks`.

    Returns
    -------
    list of _Stretch
        Those with at least one row.
    """
    found = []
    for item, times in zip(data, blocks, strict=True):
        if len(item) <= model.delays:
            continue
        filled = model._fill_gaps(item)
        block = model._regression(item, model.operator, num_inputs, filled=filled)[0]
        if not len(block.design):
            continue
        kind = torch.zeros(len(block.design), dtype=torch.long)
        if model._has_kinds:
            kind = model._kind_of_rows(item, block)
        of_node = torch.zeros(item.num_nodes, dtype=torch.long)
        of_node[block.rows[:, 1]] = kind
        used = torch.ones(len(kind), dtype=torch.bool)
        if block.bridged is not None:
            used = ~block.bridged
        found.append(_Stretch(item, filled, block, kind, of_node, used, times))
    rows = sum(len(part.kind) for part in found)
    clean = sum(int(part.used.sum()) for part in found)
    unknowns = model._factors_by_kind().shape[2]
    if clean < min(_ENOUGH_ROWS, max(_ENOUGH_SHARE * rows, 10 * unknowns)):
        # Rather with guesses than from next to nothing.
        found = [replace(part, used=torch.ones_like(part.used)) for part in found]
    return found


def _unbiased_factors(
    model: GraphDMDBaseline,
    stretches: Sequence[GraphSnapshotSequence],
    num_inputs: int,
    blocks: Sequence[Tensor],
) -> _Unbiased | str:
    """Fit the coefficients so that measurement noise does not bias them.

    Parameters
    ----------
    model : GraphDMDBaseline
        The fitted model.
    stretches : sequence of GraphSnapshotSequence
        Data.
    num_inputs : int
        Number of control inputs.
    blocks : sequence of Tensor
        Result of :func:`_time_blocks`.

    Returns
    -------
    _Unbiased or str
        The coefficients, or why there are none.
    """
    from koopman_graph.identification._instruments import WEAK

    probe = copy.copy(model)
    probe.correct_noise = True
    needed = 2 * model.delays + 2
    parts, labels, kinds = [], [], []
    for item, times in zip(stretches, blocks, strict=True):
        if len(item) < needed:
            continue
        part = probe._regression(item, model.operator, num_inputs)[0]
        assert part.rows is not None
        parts.append(part)
        labels.append(times[part.rows[:, 0]])
        kind = torch.zeros(len(part.design), dtype=torch.long)
        kinds.append(model._kind_of_rows(item, part) if model._has_kinds else kind)
    if not parts:
        return f"recordings with at least {needed} snapshots are needed"
    if not sum(len(part.design) for part in parts):
        return "missing readings leave no node with several successive readings"
    constant = model.latent_dim - 1 if model.encoder.has_constant else None
    fitted = model._factors_by_kind()
    factors = torch.zeros_like(fitted)
    changes = fitted.new_zeros(int(blocks[-1][-1]) + 1, *fitted.shape)
    doubtful = torch.zeros(len(fitted), dtype=torch.bool)
    label, every = torch.cat(labels), torch.cat(kinds)
    for position in range(len(fitted)):
        rows = [
            part.take(kind == position) for part, kind in zip(parts, kinds, strict=True)
        ]
        if not sum(len(part.design) for part in rows):
            continue
        present, own = label[every == position].unique(return_inverse=True)
        result = probe._solve_corrected(
            rows,
            constant,
            num_inputs,
            with_errors=False,
            unchecked=True,
            groups=(own, len(present), "blocks of time"),
        )
        factors[position] = result.solution
        doubtful[position] = result.strength < WEAK
        if result.deviations is not None:
            count = len(present)
            # Rows in a single block say nothing about the error of the coefficients.
            scale = math.sqrt(count / (count - 1)) if count > 1 else 0.0
            changes[present, position] = scale * result.deviations
    if model.correct_noise:
        # The model has such coefficients, perhaps from more data.
        factors = fitted
        if model._require_training().problem is not None:
            doubtful[:] = True
    return _Unbiased(factors, changes, doubtful)


def estimate_noise(
    model: GraphDMDBaseline,
    trajectories: Sequence[GraphSnapshotSequence],
    num_inputs: int,
) -> NoiseLevels:
    """Estimate process and measurement noise from the errors of a fitted model.

    It never fails: the fit is worth having without it.

    Parameters
    ----------
    model : GraphDMDBaseline
        The fitted model.
    trajectories : sequence of GraphSnapshotSequence
        Its training data.
    num_inputs : int
        Number of control inputs.

    Returns
    -------
    NoiseLevels
        The levels.
    """
    linear = model.dictionary in ("linear", "affine")
    # Every channel takes a regression of its own if the observables are not linear.
    rows = _ROWS if linear else _ROWS // max(1, int(model.in_channels or 1) // 2)
    unbiased: _Unbiased | None = None
    problem = None
    # A dictionary can refuse values that the data do not contain, with any exception.
    with warnings.catch_warnings():
        # The fit has already warned about the data.
        warnings.simplefilter("ignore")
        try:
            data = _stretches(model, trajectories, rows)
            blocks = _time_blocks(data, model.delays)
            found = _unbiased_factors(model, data, num_inputs, blocks)
            if isinstance(found, str):
                problem = found
            else:
                unbiased = found
        except Exception as error:  # noqa: BLE001
            problem = f"the levels could not be computed ({error})"
        for factors in (unbiased, None):
            try:
                levels = _separate(model, data, num_inputs, blocks, factors, problem)
            except Exception as error:  # noqa: BLE001
                problem = f"the levels could not be computed ({error})"
                continue
            parts = (levels.process, levels.shared, levels.measurement)
            if all(bool(torch.isfinite(part).all()) for part in parts):
                return levels
            problem = "the errors are out of range"
    residual = torch.tensor(model._require_training().residual, dtype=torch.float64)
    kinds, width = len(model._factors_by_kind()), model.latent_dim
    process = torch.zeros(kinds, width, width, dtype=torch.float64)
    place = torch.arange(len(residual))
    process[:, place, place] = residual.square().nan_to_num(posinf=1e300)
    shared = torch.zeros(kinds, kinds, width, width, dtype=torch.float64)
    unknown = torch.full_like(residual, math.inf)
    return NoiseLevels(process, shared, torch.zeros_like(residual), unknown, problem)


class _LinearAnswers:
    """What noise of a reading does to the errors, for a linear dictionary.

    The answer to noise in a channel is a sum of a few readings of the noise at the node
    and its neighbors. These do not depend on the channel, so one regression of random
    noise with the gaps, graphs, and delays of the data serves all of them.

    Parameters
    ----------
    model : GraphDMDBaseline
        The model.
    parts : sequence of _Stretch
        Data.
    unbiased : _Unbiased
        Coefficients that measurement noise does not bias.
    """

    def __init__(
        self, model: GraphDMDBaseline, parts: Sequence[_Stretch], unbiased: _Unbiased
    ) -> None:
        """Send random noise through the regression.

        Parameters
        ----------
        model : GraphDMDBaseline
            The model.
        parts : sequence of _Stretch
            Data.
        unbiased : _Unbiased
            Coefficients that measurement noise does not bias.
        """
        self._factors, self._unbiased = model._factors_by_kind(), unbiased
        self._channels, self._lags = int(model.in_channels or 0), model.delays
        lags, draws = self._lags, _number_of_draws(parts)
        generator = torch.Generator().manual_seed(0)
        probe = copy.copy(model)
        probe.dictionary, probe.in_channels = "linear", draws
        probe.encoder = DictionaryLift("linear", lags)
        reader = probe._reader(lags * draws)
        self._fields = _Products(lags, len(self._factors))
        # All draws go through one regression, as if they were channels.
        columns = torch.arange(lags) * draws
        for part in parts:
            shape = part.filled.readings.shape[:2]
            noise = _test_noise((*shape, draws), lags, generator)
            filled = replace(part.filled, readings=noise)
            block = probe._regression(part.data, reader, 0, filled=filled)[0]
            both = torch.cat([block.target, block.design], dim=1)
            dense, known = part.dense(both)
            blocks = dense.shape[2] // (lags * draws)
            starts = torch.arange(blocks) * lags * draws
            for draw in range(draws):
                chosen = (starts[:, None] + columns + draw).reshape(-1)
                self._fields.add(dense[..., chosen], known, part.of_node)

    def _mixes(self, factors: Tensor, keep: int) -> Tensor:
        """Return how the errors depend on the noise.

        Parameters
        ----------
        factors : Tensor
            Coefficients with shape ``(G, d, p)``.
        keep : int
            Number of leading errors.

        Returns
        -------
        Tensor
            Weights with shape ``(G, F, m, keep)`` of the ``m`` readings of the noise:
            that at the end of a step for each delay, and what each matrix reads.
        """
        channels, lags = self._channels, self._lags
        width, each = factors.shape[1], torch.arange(channels)
        terms = self._fields.every().shape[2] // lags - 1
        mix = factors.new_zeros(len(factors), channels, (terms + 1) * lags, width)
        for lag in range(lags):
            mix[:, each, lag, lag * channels + each] = 1.0
            for term in range(terms):
                column = term * width + lag * channels + each
                mix[:, :, (term + 1) * lags + lag] = -factors[:, :, column].mT
        return mix[..., :keep]

    def products(self, block: int | None = None) -> Tensor:
        """Return the products of the errors that noise of variance 1 causes.

        Parameters
        ----------
        block : int or None, optional
            Use the coefficients of a fit without this block of time.

        Returns
        -------
        Tensor
            For each channel with noise the result of ``_Products.every``, with shape
            ``(F, lags + 1, G, F, F)``.
        """
        factors = self._unbiased.factors
        if block is not None:
            factors = factors + self._unbiased.changes[block]
        mix = self._mixes(factors, self._channels)
        half = torch.einsum("lgij,gkjb->lgkib", self._fields.every(), mix)
        return torch.einsum("gkia,lgkib->klgab", mix, half)

    def between(self) -> Tensor:
        """Return the same for the products of the errors of two nodes.

        Returns
        -------
        Tensor
            Products with shape ``(F, G, G, F, F)``.
        """
        mix = self._mixes(self._unbiased.factors, self._channels)
        half = torch.einsum("ghij,hkjb->ghkib", self._fields.between()[0], mix)
        return torch.einsum("gkia,ghkib->kghab", mix, half)

    def caused(self, levels: Tensor) -> tuple[Tensor, Tensor]:
        """Return what noise adds to the products of the errors of the model itself.

        Parameters
        ----------
        levels : Tensor
            Variance of the noise in each channel, with shape ``(F,)``.

        Returns
        -------
        tuple of Tensor
            Results of ``own`` and ``between`` of :class:`_Products`.
        """
        mix = self._mixes(self._factors, self._factors.shape[1])
        half = torch.einsum("gij,gkjb->gkib", self._fields.own(), mix)
        own = torch.einsum("k,gkia,gkib->gab", levels, mix, half)
        half = torch.einsum("ghij,hkjb->ghkib", self._fields.between()[0], mix)
        return own, torch.einsum("k,gkia,ghkib->ghab", levels, mix, half)


class _SampledAnswers:
    """What noise of a reading does to the errors, for any dictionary.

    A little random noise is added to the data, one channel after the other.

    Parameters
    ----------
    model : GraphDMDBaseline
        The model.
    parts : sequence of _Stretch
        Data.
    unbiased : _Unbiased
        Coefficients that measurement noise does not bias.
    num_inputs : int
        Number of control inputs.
    """

    def __init__(
        self,
        model: GraphDMDBaseline,
        parts: Sequence[_Stretch],
        unbiased: _Unbiased,
        num_inputs: int,
    ) -> None:
        """Send the data with noise through the regression.

        Parameters
        ----------
        model : GraphDMDBaseline
            The model.
        parts : sequence of _Stretch
            Data.
        unbiased : _Unbiased
            Coefficients that measurement noise does not bias.
        num_inputs : int
            Number of control inputs.
        """
        factors, channels = model._factors_by_kind(), int(model.in_channels or 0)
        lags, kinds = model.delays, len(factors)
        self._changes = unbiased.changes[:, :, :channels]
        self._model = [_Products(lags, kinds) for _ in range(channels)]
        self._clean = [_Products(lags, kinds) for _ in range(channels)]
        self._slopes = [_Slopes(lags, kinds) for _ in range(channels)]
        size = model._sizes["movement"][:channels]
        size = _SMALL * torch.where(size > 0, size, 1.0)
        generator = torch.Generator().manual_seed(0)
        draws = _number_of_draws(parts)
        for part in parts:
            bases = [part.misses(matrix) for matrix in (factors, unbiased.factors)]
            for channel in range(channels):
                for _ in range(draws):
                    shape = part.filled.readings.shape[:2]
                    noise = _test_noise((*shape, 1), lags, generator)[..., 0]
                    readings = part.filled.readings.clone()
                    readings[..., channel] += size[channel] * noise
                    block = model._regression(
                        part.data,
                        model.operator,
                        num_inputs,
                        filled=replace(part.filled, readings=readings),
                    )[0]
                    changes = [
                        part.misses(factors, block) - bases[0],
                        part.misses(unbiased.factors, block)[:, :channels]
                        - bases[1][:, :channels],
                        block.design - part.block.design,
                    ]
                    change = torch.cat(changes, dim=1) / size[channel]
                    # Noise can leave the range in which a function is defined.
                    change = torch.where(torch.isfinite(change), change, 0.0)
                    dense, known = part.dense(change)
                    full, few = factors.shape[1], factors.shape[1] + channels
                    self._model[channel].add(dense[..., :full], known, part.of_node)
                    clean = dense[..., full:few]
                    self._clean[channel].add(clean, known, part.of_node)
                    self._slopes[channel].add(
                        clean, dense[..., few:], known, part.of_node
                    )

    def products(self, block: int | None = None) -> Tensor:
        """Return the products of the errors that noise of variance 1 causes.

        Parameters
        ----------
        block : int or None, optional
            Use the coefficients of a fit without this block of time.

        Returns
        -------
        Tensor
            For each channel with noise the result of ``_Products.every``, with shape
            ``(F, lags + 1, G, F, F)``.
        """
        found = torch.stack([store.every() for store in self._clean])
        if block is None:
            return found
        change = self._changes[block]
        return found + torch.stack([slope.change(change) for slope in self._slopes])

    def between(self) -> Tensor:
        """Return the same for the products of the errors of two nodes.

        Returns
        -------
        Tensor
            Products with shape ``(F, G, G, F, F)``.
        """
        return torch.stack([store.between()[0] for store in self._clean])

    def caused(self, levels: Tensor) -> tuple[Tensor, Tensor]:
        """Return what noise adds to the products of the errors of the model itself.

        Parameters
        ----------
        levels : Tensor
            Variance of the noise in each channel, with shape ``(F,)``.

        Returns
        -------
        tuple of Tensor
            Results of ``own`` and ``between`` of :class:`_Products`.
        """
        own = torch.stack([store.own() for store in self._model])
        between = torch.stack([store.between()[0] for store in self._model])
        return (
            torch.einsum("k,kgab->gab", levels, own),
            torch.einsum("k,kghab->ghab", levels, between),
        )


def _test_noise(
    shape: tuple[int, int, int], lags: int, generator: torch.Generator
) -> Tensor:
    """Return random numbers that act like independent noise of variance 1.

    Independent numbers have some correlation by chance, which distorts what they show.
    Here every node has a number other than zero only once in a while, at times of its
    own. Two numbers of a node never meet in a product of errors that are compared.

    Parameters
    ----------
    shape : tuple of int
        Steps, nodes, and draws.
    lags : int
        Number of delays, which is also the largest number of steps between two errors
        that are compared.
    generator : torch.Generator
        Source of random numbers.

    Returns
    -------
    Tensor
        Numbers with this shape.
    """
    steps, nodes, draws = shape
    period = 2 * lags + 1
    first = torch.randint(0, period, (1, nodes, draws), generator=generator)
    sign = 2.0 * torch.randint(0, 2, shape, generator=generator).double() - 1.0
    hit = torch.arange(steps)[:, None, None] % period == first
    return math.sqrt(period) * sign * hit


def _number_of_draws(parts: Sequence[_Stretch]) -> int:
    """Return how many times to send noise through the regression.

    Parameters
    ----------
    parts : sequence of _Stretch
        Data.

    Returns
    -------
    int
        A smaller number for more rows.
    """
    rows = sum(len(part.kind) for part in parts)
    return max(1, min(_DRAWS, 20_000 // max(rows, 1)))


def _separate(
    model: GraphDMDBaseline,
    data: Sequence[GraphSnapshotSequence],
    num_inputs: int,
    blocks: Sequence[Tensor],
    unbiased: _Unbiased | None,
    problem: str | None,
) -> NoiseLevels:
    """Split the errors into process and measurement noise.

    Parameters
    ----------
    model : GraphDMDBaseline
        The fitted model.
    data : sequence of GraphSnapshotSequence
        Data.
    num_inputs : int
        Number of control inputs.
    blocks : sequence of Tensor
        Result of :func:`_time_blocks`.
    unbiased : _Unbiased or None
        Coefficients that measurement noise does not bias. ``None`` counts everything as
        process noise.
    problem : str or None
        Why there are none.

    Returns
    -------
    NoiseLevels
        The levels.
    """
    factors = model._factors_by_kind()
    channels, kinds, lags = int(model.in_channels or 0), len(factors), model.delays
    parts = _read(model, data, num_inputs, blocks)
    seen = _Products(lags, kinds)
    for part in parts:
        seen.add(*part.dense(part.misses(factors)), part.of_node)
    rows = seen.rows
    # Coefficients that were fitted to the same rows make errors look smaller.
    freedom = (rows - factors.shape[2]).clamp_min(1.0)
    total = seen.own() * (rows / freedom).clamp(1.0, 4.0)[:, None, None]
    between, paired = seen.between()
    measurement = total.new_zeros(channels)
    error = total.new_full((channels,), math.inf)
    if unbiased is not None:
        clean, pieces, slopes = _clean_errors(parts, unbiased, channels, lags)
        # A kind with few rows, or in a few blocks of time only, cannot tell anything.
        spans = torch.stack([(piece.rows > 0).long() for piece in pieces]).sum(dim=0)
        telling = spans >= _MIN_BLOCKS
        frequent = clean.rows >= _RARE_SHARE * clean.rows.max()
        telling &= frequent | (clean.rows >= _RARE_ROWS)
        size = seen.own().diagonal(dim1=1, dim2=2)[:, :channels]
        larger = (clean.own().diagonal(dim1=1, dim2=2) / size)[telling]
        moved = model._sizes["movement"][:channels]
        if not bool(telling.any()):
            problem = "the data are too short to tell how successive errors are related"
        elif bool((size.sqrt() <= _EXACT * moved).all()):
            # The model explains the data, noise included.
            error, problem = torch.zeros_like(error), None
        elif float(larger.nan_to_num(1.0, posinf=1.0).max()) >= _MUCH_LARGER:
            problem = (
                "the data do not determine the coefficients without the bias of the "
                "noise. The model may have more delays, hops, or terms than needed"
            )
        else:
            answers: _LinearAnswers | _SampledAnswers
            if model.dictionary in ("linear", "affine"):
                answers = _LinearAnswers(model, parts, unbiased)
            else:
                answers = _SampledAnswers(model, parts, unbiased, num_inputs)
            plain, rows_of_it = factors, parts
            if model.correct_noise:
                # Plain least squares can use more rows if readings are missing.
                usual = copy.copy(model)
                usual.correct_noise = False
                rows_of_it = _read(usual, data, num_inputs, blocks)
            if model.correct_noise or not all(bool(part.used.all()) for part in parts):
                # Guessed neighbors bias the coefficients, which looks like noise.
                plain = _plain_factors(model, rows_of_it, num_inputs)
            related = _leaves_related_errors(rows_of_it, plain, telling, channels, lags)
            measurement, error, problem = _measurement_noise(
                clean, pieces, slopes, answers, unbiased, telling, related
            )
            own, pairs = answers.caused(measurement)
            total = total - own * telling[:, None, None]
            both = telling[:, None] & telling
            between = between - pairs * both[..., None, None]
    process = torch.stack([_nonnegative(matrix) for matrix in total])
    missing = rows < 1
    if bool(missing.any()) and not bool(missing.all()):
        # Nothing is known about a kind without rows. It may be like the loudest one.
        loud = process.diagonal(dim1=1, dim2=2).sum(dim=1).argmax()
        process[missing] = process[loud]
        problem = problem or "a node kind has no usable readings"
    # One node of a kind has no other to compare with. It could share everything.
    alone = ~paired
    between[alone] = 0.0
    for kind in range(kinds):
        if alone[kind, kind]:
            between[kind, kind] = process[kind]
    process, shared = _common(process, between)
    return NoiseLevels(process, shared, measurement, error, problem)


def _clean_errors(
    parts: Sequence[_Stretch], unbiased: _Unbiased, channels: int, lags: int
) -> tuple[_Products, list[_Products], _Slopes]:
    """Return the products of the errors with coefficients that noise does not bias.

    Parameters
    ----------
    parts : sequence of _Stretch
        Data.
    unbiased : _Unbiased
        The coefficients.
    channels, lags : int
        Number of channels and of delays.

    Returns
    -------
    tuple
        Products of all errors, those of each block of time, and how the former change
        with the coefficients.
    """
    kinds = len(unbiased.factors)
    clean, slopes = _Products(lags, kinds), _Slopes(lags, kinds)
    pieces = [_Products(lags, kinds) for _ in unbiased.changes]
    for part in parts:
        errors = part.misses(unbiased.factors)[:, :channels]
        both, known = part.dense(torch.cat([errors, part.block.design.double()], dim=1))
        misses = both[..., :channels]
        times = part.blocks[: len(both)]
        for number in times.unique().tolist():
            inside = times == number
            block = _Products(lags, kinds)
            block.add(misses[inside], known[inside], part.of_node)
            pieces[number].include(block)
            clean.include(block)
        slopes.add(misses, both[..., channels:], known, part.of_node)
    return clean, pieces, slopes


def _plain_factors(
    model: GraphDMDBaseline, parts: Sequence[_Stretch], num_inputs: int
) -> Tensor:
    """Fit the coefficients by plain least squares to the rows that count.

    Parameters
    ----------
    model : GraphDMDBaseline
        The model.
    parts : sequence of _Stretch
        Data.
    num_inputs : int
        Number of control inputs.

    Returns
    -------
    Tensor
        Coefficients with shape ``(G, d, p)``, zero for kinds without rows.
    """
    from koopman_graph.identification import identify_graph_operator

    found = torch.zeros_like(model._factors_by_kind())
    for kind in range(len(found)):
        blocks = [part.block.take(part.used & (part.kind == kind)) for part in parts]
        if sum(len(block.design) for block in blocks):
            factors = identify_graph_operator(
                blocks,
                ridge=model.ridge,
                num_inputs=num_inputs,
                constant=model.latent_dim - 1 if model.encoder.has_constant else None,
                channels=model.in_channels,
            )
            found[kind] = torch.cat(factors, dim=1)
    return found


def _leaves_related_errors(
    parts: Sequence[_Stretch],
    factors: Tensor,
    telling: Tensor,
    channels: int,
    lags: int,
) -> Tensor:
    """Tell for which channels plain least squares leaves related errors.

    Without noise of the readings it does not, however little the data determine the
    coefficients. If nodes forget their state quickly, a slow system with noisy sensors
    and a fast one with exact sensors explain the data nearly equally well. Coefficients
    that are corrected for noise can then be far off, and noise that follows from them
    looks certain. This test does not need them.

    Parameters
    ----------
    parts : sequence of _Stretch
        Data.
    factors : Tensor
        Coefficients of plain least squares with shape ``(G, d, p)``.
    telling : Tensor
        Which node kinds count.
    channels, lags : int
        Number of channels and of delays.

    Returns
    -------
    Tensor
        Boolean mask with shape ``(F,)``.
    """
    steps = lags + 1
    size = torch.zeros(len(factors), channels, dtype=torch.float64)
    count = size.new_zeros(len(factors), 1)
    series = []
    for part in parts:
        errors, known = part.dense(part.misses(factors)[:, :channels])
        size.index_add_(0, part.of_node, errors.square().sum(dim=0))
        count.index_add_(0, part.of_node, known.double().sum(dim=0)[:, None])
        series.append((errors, known))
    size = (size / count.clamp_min(1.0)).sqrt()
    scale = torch.where(size > 0, 1.0 / size.clamp_min(1e-300), 0.0)
    products, counts = [], []
    for part, (errors, known) in zip(parts, series, strict=True):
        chosen = telling[part.of_node]
        errors = (errors * scale[part.of_node])[:, chosen]
        known = known[:, chosen]
        times = part.blocks[: len(errors)]
        for number in times.unique().tolist():
            values, seen = errors[times == number], known[times == number]
            total = size.new_zeros(steps, channels)
            pairs = size.new_zeros(steps, 1)
            for lag in range(1, min(steps, len(values) - 1) + 1):
                total[lag - 1] = (values[lag:] * values[:-lag]).sum(dim=(0, 1))
                pairs[lag - 1] = (seen[lag:] & seen[:-lag]).sum()
            products.append(total)
            counts.append(pairs)
    product, pairs = torch.stack(products), torch.stack(counts)
    others = (product.sum(dim=0) - product) / (pairs.sum(dim=0) - pairs).clamp_min(1.0)
    error = _left_out_error(others.reshape(len(product), -1)).reshape(steps, channels)
    mean = product.sum(dim=0) / pairs.sum(dim=0).clamp_min(1.0)
    clear = student_quantile(1.0 - _CHANCE / (2 * steps), len(product) - 1)
    return (mean.abs() > clear * error).any(dim=0)


def _measurement_noise(
    clean: _Products,
    blocks: Sequence[_Products],
    slopes: _Slopes,
    answers: _LinearAnswers | _SampledAnswers,
    unbiased: _Unbiased,
    telling: Tensor,
    related: Tensor,
) -> tuple[Tensor, Tensor, str | None]:
    """Find the noise of every channel, and how well the data determine it.

    The levels follow from a small least-squares problem: noise of each channel relates
    successive errors in its own way. Their standard errors come from leaving out one
    block of time after the other, which also changes the coefficients of the model. A
    small error in these looks like noise if nodes forget their state quickly. It also
    changes the errors that noise causes, so every block gets a problem of its own.

    Parameters
    ----------
    clean : _Products
        Products of the errors of the channels, with coefficients that noise does not
        bias.
    blocks : sequence of _Products
        The same for blocks of time.
    slopes : _Slopes
        How the products change with the coefficients.
    answers : _LinearAnswers or _SampledAnswers
        What noise in each channel does to the errors.
    unbiased : _Unbiased
        The coefficients, and their change without each block. If they are doubtful,
        noise that is not seen with them can still exist.
    telling : Tensor
        Which node kinds count, with shape ``(G,)``.
    related : Tensor
        Result of :func:`_leaves_related_errors`. Without it, a channel has no noise
        that the data could show.

    Returns
    -------
    tuple
        Variances and their standard errors with shape ``(F,)``, and why some are
        unknown, or ``None``.
    """
    size = clean.own().diagonal(dim1=1, dim2=2).clamp_min(0.0)
    channels = size.shape[1]
    nothing = torch.zeros(channels, dtype=torch.float64)
    unknown = torch.full_like(nothing, math.inf)
    used = [place for place, block in enumerate(blocks) if float(block.rows.sum()) > 0]
    if len(used) < _MIN_BLOCKS:
        reason = "the data are too short to tell how successive errors are related"
        return nothing, unknown, reason
    whole, limit = _largest_levels(clean, answers, telling)
    scale = torch.where(size > 0, 1.0 / size.clamp_min(1e-300), 0.0).sqrt()
    rows = clean.rows * telling
    share = (rows / rows.sum()).sqrt()
    weight = share[:, None, None] * scale[:, :, None] * scale[:, None, :]

    def without(place: int | None) -> tuple[Tensor, Tensor, Tensor]:
        """Return the least-squares problem, for all data or without one block.

        Parameters
        ----------
        place : int or None
            Number of the block.

        Returns
        -------
        tuple of Tensor
            What noise of the largest level in each channel does to the products of
            successive errors, these products, and the level that would explain all
            errors of a channel, relative to the largest one.
        """
        seen, pattern = clean.every(), answers.products(place)
        if place is not None:
            change = unbiased.changes[place][:, :channels]
            seen = clean.without(blocks[place]).every() + slopes.change(change)
        columns = (weight * pattern[:, 1:]).reshape(channels, -1).T * limit
        all_noise = _ratio(seen[0], pattern[:, 0], telling)
        relative = all_noise / limit.clamp_min(1e-300)
        return columns, (weight * seen[1:]).reshape(-1), relative

    everywhere = [None, *used]
    grams = nothing.new_zeros(len(everywhere), channels, channels)
    right, most = grams.new_zeros(2, len(everywhere), channels)
    for index, place in enumerate(everywhere):
        columns, wanted, most[index] = without(place)
        grams[index], right[index] = columns.T @ columns, columns.T @ wanted
    ambiguous = (
        "noise of the readings and other disturbances would explain the errors equally "
        "well. The data may be too short, nodes may forget their state within a step "
        "or two, or the model may have more delays than needed"
    )
    if not bool(torch.isfinite(grams).all() & torch.isfinite(right).all()):
        return nothing, unknown, ambiguous
    levels, error = torch.zeros_like(right), nothing.clone()
    free = limit > 0
    while bool(free.any()):
        chosen = torch.nonzero(free)[:, 0]
        part = grams[:, chosen][:, :, chosen]
        ridge = 1e-12 * torch.eye(len(chosen), dtype=torch.float64)
        found = torch.linalg.solve(part + ridge, right[:, chosen])
        spread = _left_out_error(found[1:])
        seen = torch.isfinite(spread) & (part[0].diagonal() > 1e-12)
        spread = torch.where(seen, spread, math.inf)
        levels.zero_()
        levels[:, chosen], error[chosen] = found, spread
        clear = torch.where(seen, found[0] / spread.clamp_min(1e-300), -math.inf)
        if float(clear.min()) < _CLEAR:
            # What could be chance is no noise.
            free[chosen[clear.argmin()]] = False
        elif float(spread.max()) > _TOO_VAGUE:
            free[chosen[spread.argmax()]] = False
        elif not bool(related[chosen].all()):
            # The error of such a level is not to be trusted.
            hidden = chosen[~related[chosen]]
            free[hidden], error[hidden] = False, math.inf
        else:
            break
    levels = levels * free
    vague = (limit > 0) & ~free
    doubtful = bool(unbiased.doubtful[telling].any())
    vague &= (error * limit > _VAGUE * whole) | doubtful
    # What noise does not explain is a disturbance, at least as large as its own error.
    rest = _left_out_error(most[1:] - levels[1:]).clamp_max(1.0)
    levels[0] = torch.where(free, levels[0].minimum(1.0 - rest), 0.0)
    left = []
    for index, place in enumerate(everywhere):
        columns, wanted, _ = without(place)
        left.append(wanted - columns @ levels[index])
    remains = left[0].abs() - _CLEAR * _left_out_error(torch.stack(left[1:]))
    remains = remains.nan_to_num(0.0).clamp_min(0.0).square().mean().sqrt()
    if float(remains) * math.sqrt(len(telling)) > _UNEXPLAINED:
        return (
            nothing,
            unknown,
            "successive errors are related in a way that noise of the readings does "
            "not explain. The model may lack delays, hops, terms, or inputs",
        )
    problem = None
    if bool(vague.any()):
        names = [f"x{channel}" for channel in torch.nonzero(vague)[:, 0].tolist()]
        which = ", ".join(names[:_NAMED])
        if len(names) > _NAMED:
            which += f", and {len(names) - _NAMED} more channels"
        problem = ambiguous if bool(vague.all()) else f"for {which}, {ambiguous}"
    error = torch.where(vague, math.inf, error * limit)
    return levels[0] * limit, error, problem


def _ratio(errors: Tensor, answers: Tensor, present: Tensor) -> Tensor:
    """Return the variance of the noise that would explain all errors of a channel.

    Parameters
    ----------
    errors : Tensor
        Mean products of the errors of a node with shape ``(G, F, F)``.
    answers : Tensor
        The same if there is noise of variance 1 in one channel, with shape
        ``(F, G, F, F)``.
    present : Tensor
        Which node kinds have data.

    Returns
    -------
    Tensor
        Variances with shape ``(F,)``, those of the kind that allows least.
    """
    size = errors.diagonal(dim1=1, dim2=2)[present]
    single = answers.diagonal(dim1=2, dim2=3)[:, present]
    each = torch.arange(len(answers))
    return (size.T / single[each, :, each]).amin(dim=1)


def _left_out_error(values: Tensor) -> Tensor:
    """Return the standard errors of results from their values without each block.

    Parameters
    ----------
    values : Tensor
        Results with shape ``(Q, m)``, each without one of ``Q`` blocks.

    Returns
    -------
    Tensor
        Standard errors with shape ``(m,)``.
    """
    spread = (values - values.mean(dim=0)).square().sum(dim=0)
    return (spread * (len(values) - 1) / len(values)).sqrt()


def _largest_levels(
    clean: _Products, answers: _LinearAnswers | _SampledAnswers, telling: Tensor
) -> tuple[Tensor, Tensor]:
    """Return the variances of the noise that would explain all errors.

    Parameters
    ----------
    clean : _Products
        Products of the errors of the channels.
    answers : _LinearAnswers or _SampledAnswers
        What noise in each channel does to the errors.
    telling : Tensor
        Which node kinds count, with shape ``(G,)``.

    Returns
    -------
    tuple of Tensor
        Variances with shape ``(F,)``, and the largest possible ones. Errors that nodes
        have in common cannot come from their sensors.
    """
    pattern, pattern_between = answers.products()[:, 0], answers.between()
    pairs, paired = clean.between()
    whole = _ratio(clean.own(), pattern, telling)
    limit = whole.clone()
    each = torch.arange(len(whole))
    for kind in torch.nonzero(telling & paired.diagonal())[:, 0].tolist():
        common = pairs[kind, kind].diagonal()
        own = clean.own()[kind].diagonal() - common
        answer = pattern[each, kind, each, each]
        answer = answer - pattern_between[each, kind, kind, each, each]
        alone = own.clamp_min(0.0) / answer
        limit = torch.where((common > 0) & (answer > 0), limit.minimum(alone), limit)
    limits = torch.stack([whole, limit])
    whole, limit = torch.where(torch.isfinite(limits) & (limits > 0), limits, 0.0)
    return whole, limit


def _nonnegative(matrix: Tensor) -> Tensor:
    """Return the nearest covariance, measured in units of its own entries.

    Parameters
    ----------
    matrix : Tensor
        Symmetric matrix with shape ``(d, d)``.

    Returns
    -------
    Tensor
        Matrix without negative eigenvalues.
    """
    matrix = 0.5 * (matrix + matrix.T)
    size = matrix.diagonal().clamp_min(0.0).sqrt()
    scale = torch.where(size > 0, 1.0 / size.clamp_min(1e-300), 0.0)
    values, vectors = torch.linalg.eigh(scale[:, None] * matrix * scale)
    root = size[:, None] * vectors * values.clamp_min(0.0).sqrt()
    return root @ root.T


def _common(process: Tensor, between: Tensor) -> tuple[Tensor, Tensor]:
    """Return disturbances that are possible in a network of any size.

    What nodes share is measured better than the disturbances of one node, from which
    the noise of its sensor was subtracted. Where it exceeds these, they are raised.

    Parameters
    ----------
    process : Tensor
        Covariances of the disturbances of a node, with shape ``(G, d, d)``.
    between : Tensor
        Mean products of the disturbances of two nodes of two kinds, with shape
        ``(G, G, d, d)``.

    Returns
    -------
    tuple of Tensor
        Covariances with the same shapes. The second ones are what nodes share.
    """
    kinds, width = process.shape[:2]
    flat = between.transpose(1, 2).reshape(kinds * width, kinds * width)
    shared = _nonnegative(flat).reshape(kinds, width, kinds, width).transpose(1, 2)
    same = shared[torch.arange(kinds), torch.arange(kinds)]
    alone = torch.stack([_nonnegative(matrix) for matrix in process - same])
    return same + alone, shared.contiguous()
