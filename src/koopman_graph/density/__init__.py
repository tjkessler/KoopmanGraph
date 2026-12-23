"""Densities of many individuals, moved by a rule that is learned from counts.

Instead of following hundreds or thousands of individuals, describe where they are by a
density over a grid. Its axes can be position, heading, and other properties such as a
type. You write down how *one* individual moves, with unknown coefficients:

* :class:`Drift`: steady motion, for example at a speed in the direction of the heading;
* :class:`Diffusion`: random spreading, also of the heading;
* :class:`Switch`: change of category, for example from walking to resting.

:class:`DensityModel` turns this into the linear operator that moves the density, learns
the coefficients from counts per cell, and forecasts on any :class:`DensityGrid`. No
individual has to be tracked, and unobserved properties may be part of the grid.
"""

from koopman_graph.density.grid import DensityAxis, DensityGrid, FieldLike, GridStates
from koopman_graph.density.model import (
    DensityFitReport,
    DensityFitWarning,
    DensityGoodnessOfFit,
    DensityModel,
    misplaced_share,
)
from koopman_graph.density.recording import DensityRecording
from koopman_graph.density.terms import DensityTerm, Diffusion, Drift, Switch

__all__ = [
    "DensityAxis",
    "DensityFitReport",
    "DensityFitWarning",
    "DensityGoodnessOfFit",
    "DensityGrid",
    "DensityModel",
    "DensityRecording",
    "DensityTerm",
    "Diffusion",
    "Drift",
    "FieldLike",
    "GridStates",
    "Switch",
    "misplaced_share",
]
