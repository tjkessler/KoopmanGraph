"""Least squares that measurement noise does not bias, with standard errors.

Noise in a reading enters the regressors of one step and the target of the step before.
Ordinary least squares takes the first for real movement that did not continue, so modes
seem to decay too fast, however many data there are. The noise of *earlier* readings is
independent of both. Replacing every regressor by what earlier readings predict of it
removes the bias (two-stage least squares, or instrumental variables).

The errors of neighboring nodes and successive steps are related, so rows are not
independent samples. The standard errors come from leaving out whole recordings, or long
blocks of time, one after the other (the cluster jackknife).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from koopman_graph import _linalg
from koopman_graph._student import student_quantile
from koopman_graph.identification.graph_operator import (
    GraphRegression,
    RowBlock,
    typical_size,
)

__all__ = [
    "INSTRUMENT_LAGS",
    "MIN_GROUPS",
    "WEAK",
    "CorrectedFit",
    "fit_with_instruments",
    "group_rows",
]

#: Number of earlier states used as instruments.
INSTRUMENT_LAGS = 2
# Recordings are the groups if there are at least this many.
MIN_GROUPS = 5
# Otherwise the recordings are cut into about this many blocks of time ...
_BLOCKS = 20
# ... of at least this many steps.
_MIN_BLOCK = 8
# Below this F statistic, earlier readings say too little about the present ones. The
# usual rule of thumb for instruments.
WEAK = 10.0
# Directions of the regressors with less than this share of the variance of the others
# are not determined.
_UNDETERMINED = 1e-10
# An input reacts to a reading if their relation is larger than this correlation, and
# too clear to occur by chance in more than this share of all fits.
_RELATED = 0.03
_CHANCE = 0.005
# An input without this share of its size that the past does not explain cannot react.
_FOLLOWS = 1e-6
# The means of the errors of the nodes vary this many times more than expected if nodes
# rest at values of their own. For valid data the ratio is about 1, but uncertain with
# few nodes, for which the second number allows.
_LEVELS = 3.0
_LEVELS_SPREAD = 12.0
# With this many steps per recording, twice as much variation is accepted.
_SHORT = 40.0
# Successive errors nearly cancel in a mean, but not below this share of independent
# ones.
_CANCEL = 0.02
# Resting values matter if they move a coefficient by this many standard errors, and by
# more than this share of its natural size.
_MATTERS = 1.0
# A channel that moves by its noise only has an F statistic of about 1. It counts as
# still below this.
_STILL = 5.0
# The deviations of the nodes from their means do not tell the effect of an input if its
# error is this many times larger than in the fit to all data.
_LOOSE = 5.0
_NEGLIGIBLE = 1e-3


@dataclass(frozen=True)
class CorrectedFit:
    """Result of :func:`fit_with_instruments`.

    Attributes
    ----------
    solution : Tensor
        Coefficients with shape ``(d, p)``.
    deviations : Tensor or None
        Change of the coefficients without each group, with shape ``(G, d, p)``, scaled
        so that the sum of squares over the groups is the variance. For a quantity that
        depends smoothly on the coefficients, apply its derivative to every entry and
        sum the squares. ``None`` if the data do not determine all coefficients.
    groups : int
        Number of groups ``G``.
    grouping : str
        ``"recordings"`` or ``"blocks of time"``.
    strength : float
        F statistic of the earlier readings as predictors of the present ones, for the
        combination that they predict worst.
    problem : str or None
        Why there are no standard errors, or why they cannot be trusted.
    """

    solution: Tensor
    deviations: Tensor | None
    groups: int
    grouping: str
    strength: float
    problem: str | None


def group_rows(
    regressions: Sequence[GraphRegression], *, memory: int = 1
) -> tuple[Tensor, int, str]:
    """Sort the rows of a regression into groups with unrelated errors.

    Parameters
    ----------
    regressions : sequence of GraphRegression
        Problems with known ``rows``, one per recording.
    memory : int, optional
        Number of steps over which errors are related by construction. Default is ``1``.

    Returns
    -------
    tuple
        Group of each row, number of groups, and what they are.
    """
    used = [index for index, block in enumerate(regressions) if len(block.design)]
    if len(used) >= MIN_GROUPS:
        labels = [
            torch.full((len(regressions[index].design),), place)
            for place, index in enumerate(used)
        ]
        return torch.cat(labels), len(used), "recordings"
    spans = []
    for index in used:
        rows = regressions[index].rows
        assert rows is not None
        spans.append((rows[:, 0].cpu(), int(rows[:, 0].min()), int(rows[:, 0].max())))
    total = sum(last - first + 1 for _, first, last in spans)
    block = max(_MIN_BLOCK, 4 * memory, math.ceil(total / _BLOCKS))
    labels, count = [], 0
    for steps, first, last in spans:
        length = last - first + 1
        pieces = max(1, length // block)
        labels.append(count + (steps - first) * pieces // length)
        count += pieces
    # A gap in the data can leave a block empty.
    groups, label = torch.cat(labels).unique(return_inverse=True)
    return label, len(groups), "blocks of time"


def _independent_part(values: Tensor, known: Tensor) -> Tensor:
    """Remove from columns what other columns explain.

    Parameters
    ----------
    values : Tensor
        Columns with shape ``(M, a)``.
    known : Tensor
        Columns that explain them, with shape ``(M, b)``.

    Returns
    -------
    Tensor
        Residuals with the shape of ``values``.
    """
    if known.shape[1] == 0:
        return values
    return values - known @ _linalg.lstsq(known, values)


def _instrument_strength(
    states: Tensor, earlier: Tensor, given: Tensor, count: int
) -> float:
    """Return the F statistic of the combination that is predicted worst.

    Parameters
    ----------
    states : Tensor
        Regressors that contain noise.
    earlier : Tensor
        Earlier readings.
    given : Tensor
        Regressors without noise: the constant and the inputs.
    count : int
        Number of rows behind the columns.

    Returns
    -------
    float
        The statistic, ``inf`` if every combination is predicted exactly.
    """
    states = _independent_part(states, given)
    earlier = _independent_part(earlier, given)
    values, vectors = torch.linalg.eigh(states.T @ states)
    kept = values > _UNDETERMINED * values[-1].clamp_min(1e-300)
    white = states @ (vectors[:, kept] / values[kept].sqrt())
    predicted = earlier @ _linalg.lstsq(earlier, white)
    share = float(torch.linalg.eigvalsh(predicted.T @ predicted)[0].clamp(0.0, 1.0))
    freedom = max(count - earlier.shape[1] - given.shape[1], 1)
    if share >= 1.0 - 1e-12:
        return math.inf
    return share / (1.0 - share) * freedom / earlier.shape[1]


def fit_with_instruments(
    design: Tensor,
    target: Tensor,
    instruments: Tensor,
    groups: tuple[Tensor, int, str],
    *,
    movement: Tensor,
    ridge: float,
    constant: int | None = None,
    num_inputs: int = 0,
    weight: Tensor | None = None,
    names: Sequence[str] | None = None,
    place: Tensor | None = None,
    memory: int = 1,
    channels: int | None = None,
    with_errors: bool = True,
    unchecked: bool = False,
) -> CorrectedFit:
    """Fit coefficients with earlier readings as instruments.

    Parameters
    ----------
    design : Tensor
        Regressors with shape ``(M, p)``. Inputs come last.
    target : Tensor
        Targets with shape ``(M, d)``.
    instruments : Tensor
        Earlier regressors with shape ``(M, k)``. Inputs come last, for each of the
        :data:`INSTRUMENT_LAGS` lags.
    groups : tuple
        Result of :func:`group_rows`.
    movement : Tensor
        Mean squared movement of each regressor over time, with shape ``(p,)``.
    ridge : float
        Ridge weight relative to scaled regressors, as in
        :func:`~koopman_graph.identification.identify_graph_operator`.
    constant : int or None, optional
        Position of a regressor that is always 1.
    num_inputs : int, optional
        Number of inputs. They are known exactly and serve as their own instruments.
    weight : Tensor or None, optional
        Weight of each row, with shape ``(M,)``. Its square multiplies the squared error
        of the row.
    names : sequence of str or None, optional
        Names of the regressors, for messages.
    place : Tensor or None, optional
        Number of the node, step, and recording of each row, with shape ``(M, 3)``.
        Nodes of different recordings have different numbers. With it, the fit checks
        whether inputs react to readings and whether nodes rest at values of their own.
    memory : int, optional
        Number of readings in a state. Default is ``1``.
    channels : int or None, optional
        Number of leading targets and regressors that are measured values. Default is
        all targets.
    with_errors : bool, optional
        Whether to compute the uncertainty, and to check the assumptions. Default is
        ``True``.
    unchecked : bool, optional
        Whether to compute only the uncertainty and the F statistic, without checking
        the assumptions. Default is ``False``.

    Returns
    -------
    CorrectedFit
        The coefficients with their uncertainty.
    """
    design, target = design.double(), target.double()
    instruments = instruments.double()
    root = design.new_ones(len(design)) if weight is None else weight.double()
    count = float(root.square().sum())
    states = design.shape[1] - num_inputs
    mean, middle = design.new_zeros(design.shape[1]), target.new_zeros(target.shape[1])
    center = instruments.new_zeros(instruments.shape[1])
    if constant is not None:
        share = root.square() / count
        mean, middle = share @ design, share @ target
        center = share @ instruments
        # Keep the constant itself as a column.
        mean = torch.where(torch.arange(len(mean)) == constant, 0.0, mean)
    squares = root.square() @ (design - mean).square() / count
    scale = squares.sqrt()
    if constant is not None:
        scale = typical_size(squares, movement, mean)
        scale[constant] = 1.0
    kept = torch.nonzero(scale > 0)[:, 0]
    label, number, grouping = groups
    noisy = (kept < states) & (kept != (-1 if constant is None else constant))
    if not bool(noisy.any()):
        solution = target.new_zeros(target.shape[1], design.shape[1])
        if constant is not None:
            solution[:, constant] = middle
        problem = "nothing moves in the training data"
        return CorrectedFit(solution, None, number, grouping, 0.0, problem)
    x = root[:, None] * (design[:, kept] - mean[kept]) / scale[kept]
    y = root[:, None] * (target - middle)
    known = x[:, ~noisy]
    earlier = root[:, None] * (instruments - center)
    size = earlier.square().mean(dim=0).sqrt()
    floor = 1e-12 * root.square().mean().sqrt() * center.abs()
    recent = torch.arange(len(size)) < (len(size) // INSTRUMENT_LAGS - num_inputs)
    recent = recent[size > floor]
    earlier = earlier[:, size > floor] / size[size > floor]

    # The same inner products in a few rows.
    first = torch.cat([earlier, known], dim=1)
    small = RowBlock(
        first, torch.cat([x, y], dim=1), first.new_zeros(first.shape[1]), len(first)
    ).compress()
    small_x, small_y = small.target[:, : x.shape[1]], small.target[:, x.shape[1] :]
    to_x = _linalg.lstsq(small.design, small_x)
    fitted = small.design @ to_x
    unknowns = len(kept)
    # With kinds of edges, the averages of the constant over each kind can add up to
    # the constant. How they share it is arbitrary and changes no forecast.
    fixed = kept[noisy] % target.shape[1] == constant
    arbitrary = x.new_zeros(unknowns, 0)
    if constant is not None and int(fixed.sum()) > 1:
        places = torch.nonzero(noisy)[:, 0][fixed]
        arbitrary = _cancelling(x, places)
    share_out = arbitrary @ arbitrary.T
    penalty = ridge * count * torch.eye(unknowns, dtype=x.dtype) + count * share_out
    small_root, large_root = math.sqrt(ridge * count), math.sqrt((1 + ridge) * count)
    padding = small_root * torch.eye(unknowns, dtype=x.dtype)
    padded = torch.cat([fitted, padding + (large_root - small_root) * share_out])
    reduced = _linalg.lstsq(
        padded, torch.cat([small_y, small_y.new_zeros(unknowns, small_y.shape[1])])
    )

    def original(coefficients: Tensor) -> Tensor:
        """Undo scaling and centering.

        Parameters
        ----------
        coefficients : Tensor
            Values with shape ``(..., kept, d)``.

        Returns
        -------
        Tensor
            Values with shape ``(..., d, p)``.
        """
        full = coefficients.new_zeros(
            *coefficients.shape[:-2], design.shape[1], coefficients.shape[-1]
        )
        full[..., kept, :] = coefficients / scale[kept][:, None]
        if constant is not None:
            full[..., constant, :] -= torch.einsum("j,...jd->...d", mean, full)
        return full.transpose(-1, -2)

    solution = original(reduced)
    if constant is not None:
        solution[:, constant] += middle

    if not with_errors and not unchecked:
        return CorrectedFit(solution, None, number, grouping, math.inf, None)
    strength = _instrument_strength(
        small_x[:, noisy],
        small.design[:, : earlier.shape[1]],
        small_x[:, ~noisy],
        len(first),
    )
    members = [torch.nonzero(label == group)[:, 0] for group in range(number)]
    projected = first @ to_x
    errors = y - x @ reduced
    if unchecked:
        spread = _leave_one_out(projected, x, errors, penalty, members)
        return CorrectedFit(
            solution, original(spread), number, grouping, strength, None
        )
    gram = fitted.T @ small_x
    gram = 0.5 * (gram + gram.T) / count + share_out
    power, directions = torch.linalg.eigh(gram)
    problem = None
    if float(power[0]) < _UNDETERMINED * float(power[-1]):
        involved = kept[directions[:, 0].abs() > 0.1].tolist()
        listed = ", ".join(str(i if names is None else names[i]) for i in involved)
        problem = (
            f"the data do not tell the effects of these terms apart: {listed}. "
            "Leave out terms, delays, or hops that repeat the same information, or "
            "record movements that differ more"
        )
    elif number < MIN_GROUPS:
        problem = (
            f"the data form only {number} independent group(s) and at least "
            f"{MIN_GROUPS} are needed. Use {MIN_GROUPS} recordings, or longer ones"
        )
    if problem is not None:
        return CorrectedFit(solution, None, number, grouping, strength, problem)

    spread = _leave_one_out(projected, x, errors, penalty, members)
    measured = target.shape[1] if channels is None else channels
    if strength < WEAK:
        problem = (
            "earlier readings say too little about the present ones (F statistic "
            f"{strength:.1f}, at least {WEAK:.0f} is needed), so the noise correction "
            "is unreliable. Sample faster, use fewer delays, hops, or terms, or "
            "record larger movements"
        )
    elif (
        num_inputs
        and place is not None
        and _inputs_react(
            earlier[:, recent],
            torch.cat([earlier[:, ~recent], known[:, kept[~noisy] < states]], dim=1),
            known[:, kept[~noisy] >= states],
            errors[:, :measured],
            place,
            memory,
        )
    ):
        problem = (
            "the inputs depend on the readings of the same step, as in feedback, so "
            "the noise of a reading enters both, and the noise correction is wrong. "
            "Fit with correct_noise=False, or record the readings that the controller "
            "used as inputs of their own"
        )
    elif place is not None and _have_own_levels(
        first,
        projected,
        x,
        y[:, :measured],
        spread[..., :measured],
        penalty,
        root,
        place,
        memory,
        members,
        torch.where(noisy, kept % target.shape[1], -1),
    ):
        problem = (
            "nodes have errors of their own that the model does not explain. Either "
            "the kind of coupling is wrong, so try another adjacency, or nodes rest at "
            "values of their own, and decay then looks too slow. In that case give "
            "each node its resting value as a further channel, or subtract it; "
            "SeasonalProfile without a period does that if the recordings are long"
        )
    return CorrectedFit(solution, original(spread), number, grouping, strength, problem)


def _cancelling(regressors: Tensor, places: Tensor) -> Tensor:
    """Find combinations of some regressors that are zero in every row.

    Parameters
    ----------
    regressors : Tensor
        Centered regressors with shape ``(M, p)``.
    places : Tensor
        Positions of the regressors to combine, with shape ``(k,)``.

    Returns
    -------
    Tensor
        Orthonormal combinations with shape ``(p, r)``, zero for all other regressors.
    """
    columns = regressors[:, places]
    power, directions = torch.linalg.eigh(columns.T @ columns)
    directions = directions[:, power < _UNDETERMINED * power[-1]]
    found = regressors.new_zeros(regressors.shape[1], directions.shape[1])
    found[places] = directions
    return found


def _leave_one_out(
    projected: Tensor,
    regressors: Tensor,
    errors: Tensor,
    penalty: Tensor,
    members: Sequence[Tensor],
) -> Tensor:
    """Return the change of the coefficients without each group.

    Parameters
    ----------
    projected : Tensor
        What earlier readings predict of the regressors, with shape ``(M, p)``.
    regressors : Tensor
        Regressors with the same shape.
    errors : Tensor
        Residuals with shape ``(M, d)``.
    penalty : Tensor
        Ridge penalty with shape ``(p, p)``.
    members : sequence of Tensor
        Rows of each group.

    Returns
    -------
    Tensor
        Changes with shape ``(G, p, d)``, scaled so that their squares add up to the
        variance.
    """
    full = projected.T @ regressors + penalty
    changes = []
    for rows in members:
        within = projected[rows].T @ regressors[rows]
        score = projected[rows].T @ errors[rows]
        change, info = torch.linalg.solve_ex(full - within, -score)
        if int(info) != 0 or not bool(torch.isfinite(change).all()):
            change = torch.full_like(change, torch.inf)
        changes.append(change)
    count = len(members)
    return math.sqrt((count - 1) / count) * torch.stack(changes)


def _earlier_row(place: Tensor, lag: int) -> Tensor:
    """Find the row of the same node some steps earlier.

    Parameters
    ----------
    place : Tensor
        Number of the node and step of each row, in the first two columns.
    lag : int
        Number of steps.

    Returns
    -------
    Tensor
        Position of that row, ``-1`` if there is none.
    """
    span = int(place[:, 1].max()) + lag + 2
    key = place[:, 0] * span + place[:, 1]
    order = torch.argsort(key)
    found = torch.searchsorted(key[order], key - lag).clamp_max(len(key) - 1)
    match = order[found]
    # The step must exist, or the key would belong to the node before.
    valid = (key[match] == key - lag) & (place[:, 1] >= lag)
    return torch.where(valid, match, -1)


def _inputs_react(
    recent: Tensor,
    others: Tensor,
    inputs: Tensor,
    errors: Tensor,
    place: Tensor,
    memory: int,
) -> bool:
    """Return whether inputs follow what the model did not expect of a reading.

    An input that is set from outside cannot know the error with which the step before
    predicted the present reading. One that a controller computes from the reading
    contains that error, and with it the noise.

    The error also contains the noise of the reading before. A controller that needs a
    step to react knows that one, which does no harm. It drops out if that reading is
    taken into account. Inputs from outside can then seem related to the error, as the
    noise blurs what the reading tells about them. Real feedback shows both with that
    reading and without it.

    Parameters
    ----------
    recent : Tensor
        Readings of the step before with shape ``(M, k)``.
    others : Tensor
        Older readings, earlier inputs, and other regressors without noise, with shape
        ``(M, q)``.
    inputs : Tensor
        Inputs with shape ``(M, m)``.
    errors : Tensor
        Errors of the measured channels, with shape ``(M, c)``.
    place : Tensor
        Node and step of each row.
    memory : int
        Number of readings in a state.

    Returns
    -------
    bool
        ``True`` if the relation is clear.
    """
    actions = []
    for past in (others, torch.cat([recent, others], dim=1)):
        action = _independent_part(inputs, past)
        size = action.square().sum(dim=0)
        follows = size <= _FOLLOWS**2 * inputs.square().sum(dim=0)
        actions.append(torch.where(follows, 0.0, action))
    label, number = _short_blocks(place, memory)
    if number < MIN_GROUPS:
        return False
    # A relation can appear by chance for every pair of a reading and an input.
    pairs = memory * errors.shape[1] * inputs.shape[1]
    clear = student_quantile(1.0 - _CHANCE / (2 * pairs), number - 1)
    for lag in range(1, memory + 1):
        before = _earlier_row(place, lag)
        rows = torch.nonzero(before >= 0)[:, 0]
        if len(rows) == 0:
            continue
        surprise = errors[before[rows]]
        related = torch.ones(errors.shape[1], inputs.shape[1], dtype=torch.bool)
        for action in actions:
            product = surprise[:, :, None] * action[rows][:, None]
            parts = product.new_zeros(number, *product.shape[1:])
            parts.index_add_(0, label[rows], product)
            total = parts.sum(dim=0)
            error = (parts - total / number).square().sum(dim=0).sqrt()
            error = error * math.sqrt(number / (number - 1))
            size = surprise.norm(dim=0)[:, None] * action[rows].norm(dim=0)
            related &= total.abs() > torch.maximum(clear * error, _RELATED * size)
        if bool(related.any()):
            return True
    return False


def _short_blocks(place: Tensor, memory: int) -> tuple[Tensor, int]:
    """Cut recordings into about twenty blocks of time in all, or one per recording.

    Parameters
    ----------
    place : Tensor
        Number of the node, step, and recording of each row.
    memory : int
        Number of readings in a state.

    Returns
    -------
    tuple
        Block of each row, and number of blocks.
    """
    recordings, recording = place[:, 2].unique(return_inverse=True)
    pieces = math.ceil(_BLOCKS / len(recordings))
    length = int(place[:, 1].max()) + 1
    pieces = max(1, min(pieces, length // max(_MIN_BLOCK, 4 * memory)))
    blocks = recording * pieces + place[:, 1] * pieces // length
    blocks, label = blocks.unique(return_inverse=True)
    return label, len(blocks)


def _have_own_levels(
    instruments: Tensor,
    projected: Tensor,
    regressors: Tensor,
    targets: Tensor,
    deviations: Tensor,
    penalty: Tensor,
    root: Tensor,
    place: Tensor,
    memory: int,
    members: Sequence[Tensor],
    source: Tensor,
) -> bool:
    """Return whether nodes rest at values that the model does not explain.

    Such a value adds the same error to every step of a node. The fit hides it: it takes
    the value for a mode that never decays. The deviations of each node from its own
    mean do not contain it. With coefficients from a fit to these deviations, the errors
    of a node then have a mean of its own.

    Parameters
    ----------
    instruments : Tensor
        Earlier readings and regressors without noise, with shape ``(M, k)``.
    projected : Tensor
        What they predict of the regressors, with shape ``(M, p)``.
    regressors, targets : Tensor
        Regressors ``(M, p)`` and measured targets ``(M, c)``.
    deviations : Tensor
        Change of the coefficients without each group, with shape ``(G, p, c)``.
    penalty : Tensor
        Ridge penalty.
    root : Tensor
        Weight that multiplies each row, with shape ``(M,)``.
    place : Tensor
        Number of the node, step, and recording of each row.
    memory : int
        Number of readings in a state.
    members : sequence of Tensor
        Rows of each group.
    source : Tensor
        Number of the observable that each regressor contains, of the node itself or of
        its neighbors, with shape ``(p,)``. ``-1`` for those that are known exactly.

    Returns
    -------
    bool
        ``True`` if the means of the nodes of a recording differ far more than expected,
        and enough to shift the coefficients.
    """
    nodes, node = place[:, 0].unique(return_inverse=True)
    recording = torch.zeros(len(nodes), dtype=torch.long)
    recording[node] = place[:, 2]
    recording = recording.unique(return_inverse=True)[1]
    size = _sums(root.square()[:, None], node)
    total = _sums(size, recording)

    def means(rows: Tensor) -> Tensor:
        """Average over the rows of each node.

        Parameters
        ----------
        rows : Tensor
            Columns with one entry per row.

        Returns
        -------
        Tensor
            One row per node.
        """
        return _sums(root[:, None] * rows, node) / size

    def between(values: Tensor) -> Tensor:
        """Subtract the mean of the recording, as forces on all nodes move that.

        Parameters
        ----------
        values : Tensor
            One row per node.

        Returns
        -------
        Tensor
            Differences between the nodes of a recording.
        """
        return values - (_sums(size * values, recording) / total)[recording]

    inner, helpers, wanted = (
        values - root[:, None] * means(values)[node]
        for values in (regressors, instruments, targets)
    )
    power = regressors.square().mean(dim=0)
    moves = inner.square().mean(dim=0) > 1e-12 * power
    if not bool(moves.any()):
        return False
    inner = inner[:, moves]
    guide = helpers @ _linalg.lstsq(helpers, inner)
    pull = penalty[moves][:, moves]
    coefficients = _linalg.lstsq(guide.T @ inner + pull, guide.T @ wanted)
    errors = wanted - inner @ coefficients
    changes = _leave_one_out(guide, inner, errors, pull, members)

    level = between(means(targets - regressors[:, moves] @ coefficients))
    course = between(means(regressors[:, moves]))
    # Regressors that hardly move can explain a resting value, for example a channel
    # that holds it, or an input near a level of its own for each node. The deviations
    # then say little about their effect. A channel may move by its noise only, which
    # earlier readings do not predict, neither at the node nor at its neighbors. If
    # they predict no channel at all, any of them may be a state with a resting value. A
    # known input has a much larger error than in the fit to all data.
    share = guide.square().sum(dim=0) / inner.square().sum(dim=0)
    # Without noise, rounding can make the share larger than 1.
    strength = share * len(root) / instruments.shape[1]
    strength = strength / (1.0 - share).clamp_min(1e-15)
    source = source[moves]
    unmoved = torch.zeros_like(source, dtype=torch.bool)
    visible = False
    for observable in source[source >= 0].unique():
        terms = source == observable
        largest = float(strength[terms].max())
        unmoved |= terms & (largest < _STILL)
        visible |= largest >= WEAK
    unmoved &= visible
    doubt = (
        changes.square().sum(dim=0) > _LOOSE**2 * deviations.square().sum(dim=0)[moves]
    )
    still = ~moves
    still[moves] = torch.where(source >= 0, unmoved, doubt.any(dim=1))
    fixed = size.sqrt() * between(means(regressors[:, still]))
    fixed = fixed[:, fixed.square().sum(dim=0) > 1e-12 * len(root) * power[still]]
    rank = 0
    if fixed.shape[1]:
        fixed = fixed / fixed.norm(dim=0)
        rank = int(torch.linalg.matrix_rank(fixed, rtol=1e-8))
        both = size.sqrt() * torch.cat([level, course], dim=1)
        both = (both - fixed @ _linalg.lstsq(fixed, both)) / size.sqrt()
        level, course = both[:, : level.shape[1]], both[:, level.shape[1] :]
    freedom = len(nodes) - len(total) - rank
    if freedom < 1:
        return False

    # Noise enters the errors of successive steps with opposite signs.
    # Rows with a large weight can also have larger errors.
    freed = len(errors) / max(len(errors) - len(nodes), 1)
    single = (root[:, None] * errors).square().sum(dim=0) / size.sum() * freed
    single = torch.maximum(single, 1e-24 * targets.square().mean(dim=0))
    joint = size * single
    for lag in range(1, memory + 1):
        before = _earlier_row(place, lag)
        rows = torch.nonzero(before >= 0)[:, 0]
        if len(rows):
            before = before[rows]
            pairs = (root[rows] * root[before])[:, None]
            related = (pairs * errors[rows] * errors[before]).sum(dim=0) / pairs.sum()
            joint = joint + 2 * related * _sums(pairs, node[rows], len(nodes))
    joint = torch.maximum(joint, _CANCEL * size * single)

    def ratio(level: Tensor, course: Tensor, variance: Tensor, count: int) -> Tensor:
        """Compare the means with those of a model that explains the resting values.

        Parameters
        ----------
        level, course : Tensor
            Means of the errors and of the regressors.
        variance : Tensor
            Variance of the first from the errors of single steps.
        count : int
            Degrees of freedom.

        Returns
        -------
        Tensor
            Their size relative to what is allowed, for each channel.
        """
        doubt = torch.einsum("np,gpc->gnc", course, changes).square().sum(dim=0)
        found = (level.square() / (variance + doubt).clamp_min(1e-300)).sum(dim=0)
        limit = max(_LEVELS, 1.0 + _LEVELS_SPREAD * math.sqrt(2.0 / count))
        return found / count / limit

    seen = ratio(level, course, joint / size.square(), freedom)
    # With few recordings the doubt about the coefficients is large.
    seen = torch.maximum(seen, ratio(level, 0 * course, single / size, freedom))
    alike = torch.bincount(recording)
    if len(alike) > 1 and bool((alike == alike[0]).all()) and freedom > len(alike):
        # The same node may rest at the same value in every recording.
        same = torch.arange(int(alike[0])).repeat(len(alike))
        count = _sums(size, same)
        seen = torch.maximum(
            seen,
            ratio(
                _sums(size * level, same) / count,
                _sums(size * course, same) / count,
                _sums(joint, same) / count.square(),
                max(1, min(len(count) - 1, freedom)),
            ),
        )
    # Rows with a small weight do not make a recording longer.
    steps = float(size.sum().square() / root.square().square().sum()) / len(nodes)
    clear = seen > 1.0 + _SHORT / steps
    if not bool(clear.any()):
        return False
    shift = torch.linalg.solve(
        projected.T @ regressors + penalty,
        projected.T @ (root[:, None] * level[node]),
    )
    error = deviations.square().sum(dim=0).sqrt()
    natural = targets.square().mean(dim=0).sqrt() / power.sqrt()[:, None]
    least = torch.maximum(_MATTERS * error, _NEGLIGIBLE * natural)
    return bool(((shift.abs() > least) & clear).any())


def _sums(values: Tensor, group: Tensor, count: int | None = None) -> Tensor:
    """Add up the rows of each group.

    Parameters
    ----------
    values : Tensor
        Values with shape ``(n, c)``.
    group : Tensor
        Group of each row.
    count : int or None, optional
        Number of groups. By default the largest one tells it.

    Returns
    -------
    Tensor
        One row per group.
    """
    groups = int(group.max()) + 1 if count is None else count
    total = values.new_zeros(groups, values.shape[1])
    return total.index_add_(0, group, values)
