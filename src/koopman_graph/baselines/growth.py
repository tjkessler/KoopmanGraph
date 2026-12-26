"""Whether a fitted graph operator grows on a graph it has not seen."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

__all__ = ["GraphGrowthWarning", "GrowthReport"]

#: A mode counts as growing if it grows by this factor over the forecast, and by as much
#: more than the fastest mode of the training graphs.
GROWTH_LIMIT = 10.0


class GraphGrowthWarning(UserWarning):
    """Modes grow on this graph although they did not on the training graphs.

    The usual cause is a node with more links than any training node. The forecast is
    then probably wrong. Growth can also be correct, for example in a system that loses
    its stability on large networks. Then silence the warning with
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
    """

    steps: int
    spectral_radius: float
    training_spectral_radius: float
    amplification: float
    amplification_step: int

    @property
    def grows(self) -> bool:
        """Return whether modes grow here that did not in training.

        Returns
        -------
        bool
            ``True`` if the fastest mode grows more than tenfold in ``steps`` steps, and
            more than ten times as much as on the training graphs. ``predict`` warns in
            this case. ``amplification`` does not count.
        """
        return grows_beyond_training(
            self.spectral_radius, self.training_spectral_radius, self.steps
        )

    def __str__(self) -> str:
        """Return the numbers in words.

        Returns
        -------
        str
            Three lines.
        """
        verdict = (
            "modes grow here that did not in training"
            if self.grows
            else "no mode grows here that did not in training"
        )
        return (
            f"over {self.steps} steps: {verdict}\n"
            f"fastest mode: factor {self.spectral_radius:.4g} per step, "
            f"{self.training_spectral_radius:.4g} on the training graphs\n"
            f"largest growth of a disturbance: factor {self.amplification:.3g} after "
            f"{self.amplification_step} steps"
        )


def grows_beyond_training(
    radius: float, training_radius: float, steps: int, *, limit: float = GROWTH_LIMIT
) -> bool:
    """Return whether a mode grows much, and much more than in training.

    Parameters
    ----------
    radius : float
        Spectral radius on the graph.
    training_radius : float
        Largest spectral radius on the training graphs.
    steps : int
        Number of steps.
    limit : float, optional
        Growth that is too much. Default is ``10``.

    Returns
    -------
    bool
        The verdict.
    """
    # Compare logarithms, because powers can overflow.
    reference = max(1.0, training_radius)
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
    selectable : bool, optional
        Whether ``select_graph_dmd`` can choose the settings of this kind of model.
        Default is ``True``.
    stacklevel : int, optional
        Stack level for the warning. Default is ``3``.
    """
    if not grows_beyond_training(radius, training_radius, steps):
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
