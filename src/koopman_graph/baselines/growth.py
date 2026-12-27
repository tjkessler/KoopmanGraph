"""Whether a fitted graph operator grows on a graph it has not seen."""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import Tensor

__all__ = ["GraphGrowthWarning", "GrowthReport"]

#: A mode counts as growing if it grows by this factor over the forecast, and by as much
#: more than the fastest mode of the training graphs.
GROWTH_LIMIT = 10.0
# Changes are measured over the first share of a recording, and compared between moments
# that lie at least the second share apart.
_CHANGE = 1 / 8
_APART = 1 / 4
# Numbers held at once while moments are compared, and the largest exponent.
_VALUES_AT_ONCE = 2**22
_LARGEST_EXPONENT = 700.0


class GraphGrowthWarning(UserWarning):
    """Modes grow on this graph although they did not in training.

    The usual cause is a node with more links than any training node, or a hub of the
    training graphs that has no readings, so that nothing constrains the model there.
    The forecast is then probably wrong. Growth can also be correct, for example in a
    system that loses its stability on large networks. Then silence the warning with
    ``warnings.simplefilter("ignore", GraphGrowthWarning)``.
    """


@dataclass(frozen=True)
class GrowthReport:
    """Growth of a fitted model on one graph, next to that on the training graphs.

    Attributes
    ----------
    steps : int
        Number of time steps considered.
    spectral_radius : float
        Largest factor per step by which a mode grows on this graph.
    training_spectral_radius : float
        The same on the training graphs, the largest of them.
    amplification : float
        Largest factor by which any disturbance of the state grows within ``steps``
        steps, with every coordinate measured in units of its variation in training. On
        graphs with one-way edges it can be large although all modes decay, because a
        chain of nodes can enlarge a disturbance from node to node. Such growth can be
        right: compare it with what you know about the system.
    amplification_step : int
        Step at which the disturbance is largest.
    recorded_growth : float or None
        Largest factor per step by which the observables of the model grew in the
        training data. If the state grows by a factor, its squares grow by the square of
        it. If this is smaller than ``training_spectral_radius``, the model grows on its
        own training graphs more than the system did. ``None`` if it is not known: with
        control inputs, which can hold an unstable system still, with recordings too
        short to tell, and for models saved by version 0.21 or earlier.
    """

    steps: int
    spectral_radius: float
    training_spectral_radius: float
    amplification: float
    amplification_step: int
    recorded_growth: float | None = None

    @property
    def grows(self) -> bool:
        """Return whether modes grow here that did not in training.

        Returns
        -------
        bool
            ``True`` if the fastest mode grows more than tenfold in ``steps`` steps, and
            more than ten times as much as on the training graphs or as the recordings
            did. ``predict`` warns in this case. ``amplification`` does not count.
        """
        return grows_beyond_training(
            self.spectral_radius,
            self.training_spectral_radius,
            self.steps,
            recorded=self.recorded_growth,
        )

    def __str__(self) -> str:
        """Return the numbers in words.

        Returns
        -------
        str
            Three lines, or four if the growth of the recordings is known.
        """
        verdict = (
            "modes grow here that did not in training"
            if self.grows
            else "no mode grows here that did not in training"
        )
        recorded = (
            ""
            if self.recorded_growth is None
            else f"recordings: factor {self.recorded_growth:.4g} per step at most\n"
        )
        return (
            f"over {self.steps} steps: {verdict}\n"
            f"fastest mode: factor {self.spectral_radius:.4g} per step, "
            f"{self.training_spectral_radius:.4g} on the training graphs\n"
            f"{recorded}"
            f"largest growth of a disturbance: factor {self.amplification:.3g} after "
            f"{self.amplification_step} steps"
        )


class Moments(NamedTuple):
    """Observables at some moments of an uninterrupted recording.

    Attributes
    ----------
    values : Tensor
        Observables with shape ``(M, N, d)``. Where they are not known, any finite
        value.
    known : Tensor
        Which nodes were measured, with shape ``(M, N)``.
    times : Tensor
        Times in steps, ascending, with shape ``(M,)``.
    """

    values: Tensor
    known: Tensor
    times: Tensor


def recorded_growth(recordings: Sequence[Moments]) -> float | None:
    """Measure how fast the observables grew in the training data.

    A mode that grows makes the *changes* of an observable grow, whatever its level. So
    changes over an eighth of a recording are compared between moments that lie at least
    a quarter of it apart, over the nodes that were measured each time. The distance
    from the mean would not do: it seems to grow fast whenever readings cross the mean.
    A single jump also counts as growth.

    Parameters
    ----------
    recordings : sequence of Moments
        Uninterrupted recordings.

    Returns
    -------
    float or None
        Largest factor per step of any observable, ``1.0`` if nothing grew. ``None`` if
        no recording is long enough to tell.
    """
    largest = None
    for values, known, times in recordings:
        if len(times) < 3:
            continue
        duration = float(times[-1] - times[0])
        end = torch.searchsorted(times, times + _CHANGE * duration)
        start = torch.arange(len(times))
        end = torch.maximum(end, start + 1)
        start, end = start[end < len(times)], end[end < len(times)]
        both = (known[start] & known[end]).to(values)
        # Uneven moments are not exactly as far apart as they should be.
        slope = (values[end] - values[start]) / (times[end] - times[start])[
            :, None, None
        ]
        squares = slope.square() * both[..., None]
        apart = times[start][None, :] - times[start][:, None]
        distant = (apart > 0) & (apart >= _APART * duration) & (both @ both.T > 0)
        if not bool(distant.any()):
            continue
        largest = 0.0 if largest is None else largest
        for block in squares.split(max(1, _VALUES_AT_ONCE // len(start) ** 2), dim=-1):
            # Entry (k, a, b) is the size of change a over the nodes known at a and b.
            size = torch.einsum("ank,bn->kab", block, both)
            later = size.transpose(1, 2)
            usable = distant & (size > 0) & (later > 0)
            if bool(usable.any()):
                rates = (later[usable] / size[usable]).log()
                rates /= 2 * apart.expand_as(size)[usable]
                largest = max(largest, float(rates.max()))
    if largest is None:
        return None
    return math.exp(largest) if largest < _LARGEST_EXPONENT else math.inf


def grows_beyond_training(
    radius: float,
    training_radius: float,
    steps: int,
    *,
    recorded: float | None = None,
    limit: float = GROWTH_LIMIT,
) -> bool:
    """Return whether a mode grows much, and much more than in training.

    The model on the training graphs alone is no safe reference. If a hub has no
    readings, nothing constrains the model there, and it can explode on its own training
    graphs. The growth of the recordings alone is none either, because it is measured
    roughly. So a mode grows beyond training if it does so by one of them.

    Parameters
    ----------
    radius : float
        Spectral radius on the graph.
    training_radius : float
        Largest spectral radius on the training graphs.
    steps : int
        Number of steps.
    recorded : float or None, optional
        Largest growth per step in the recordings, from :func:`recorded_growth`.
        ``None`` (default) if it is not known.
    limit : float, optional
        Growth relative to the training graphs that is too much. Default is ``10``. For
        the recordings the limit is always at least ``10``.

    Returns
    -------
    bool
        The verdict.
    """
    if _exceeds(radius, training_radius, steps, limit):
        return True
    if recorded is None:
        return False
    return _exceeds(radius, recorded, steps, max(limit, GROWTH_LIMIT))


def _exceeds(radius: float, reference: float, steps: int, limit: float) -> bool:
    """Return whether one factor per step outgrows another by more than a limit.

    Parameters
    ----------
    radius, reference : float
        Factors per step. A reference below ``1`` counts as ``1``.
    steps : int
        Number of steps.
    limit : float
        Ratio that is too much.

    Returns
    -------
    bool
        The verdict.
    """
    # Compare logarithms, because powers can overflow.
    reference = max(1.0, reference)
    if radius <= reference:
        return False
    if radius == float("inf"):
        return True
    return steps * math.log(radius / reference) > math.log(limit)


def warn_about_growth(
    radius: float,
    training_radius: float,
    steps: int,
    *,
    recorded: float | None = None,
    selectable: bool = True,
    stacklevel: int = 3,
) -> None:
    """Warn if modes grow on a graph that did not grow in training.

    Parameters
    ----------
    radius : float
        Spectral radius on the graph.
    training_radius : float
        Largest spectral radius on the training graphs.
    steps : int
        Number of steps.
    recorded : float or None, optional
        Largest growth per step of the recordings, if known.
    selectable : bool, optional
        Whether ``select_graph_dmd`` can choose the settings of this kind of model.
        Default is ``True``.
    stacklevel : int, optional
        Stack level for the warning. Default is ``3``.
    """
    if not grows_beyond_training(radius, training_radius, steps, recorded=recorded):
        return
    if not grows_beyond_training(radius, training_radius, steps):
        advice = (
            'Use adjacency="random_walk" or GraphRateBaseline, or let '
            "select_graph_dmd(..., target=graph) choose the settings"
            if selectable
            else 'Measure that hub, or use adjacency="random_walk"'
        )
        warnings.warn(
            f"Modes of the model grow on this graph by a factor {radius:.4g} per step, "
            f"and on the training graphs by {training_radius:.4g}, but what it "
            f"describes grew by at most {recorded:.4g} in the recordings. Over {steps} "
            "steps the forecast is probably wrong. The usual cause is a hub of the "
            "training graphs that has no readings, so that nothing constrains the "
            f"model there. {advice}.",
            GraphGrowthWarning,
            stacklevel=stacklevel,
        )
        return
    advice = "Train on graphs with similar hubs"
    if selectable:
        advice += (
            ", use fewer hops, or let select_graph_dmd(..., target=graph) choose the "
            "settings"
        )
    warnings.warn(
        f"Modes grow on this graph and did not in training: the fastest by a factor "
        f"{radius:.4g} per step, against {training_radius:.4g} on the training graphs. "
        f"Over {steps} steps the forecast is probably wrong, unless you expect growth "
        "on this graph. The usual cause is a node with more links than any training "
        f"node. {advice}.",
        GraphGrowthWarning,
        stacklevel=stacklevel,
    )
