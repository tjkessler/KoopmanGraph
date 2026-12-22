"""Shared look of the documentation figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize

OUTPUT = Path(__file__).resolve().parents[1] / "source" / "_static" / "figures"

INK, MUTED, FAINT = "#191919", "#666666", "#d5d5d5"
NEURAL, LEAST_SQUARES, OTHER, REFERENCE = "#257de0", "#f47230", "#00b894", "#8a8a8a"
SIGNED = LinearSegmentedColormap.from_list(
    "signed",
    ["#0f4a96", "#338ced", "#9dc8f7", "#ececec", "#f6b3a5", "#e2574b", "#a11f22"],
)

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 11,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "axes.edgecolor": "#c2c2c2",
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": 12.5,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 10,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "lines.linewidth": 2,
        "lines.solid_capstyle": "round",
        "legend.frameon": False,
        "legend.fontsize": 10.5,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "svg.fonttype": "none",
    }
)


def draw_network(
    axes: Axes,
    points: np.ndarray,
    edges: np.ndarray,
    values: np.ndarray,
    *,
    norm: Normalize,
    size: float = 34,
    cmap: LinearSegmentedColormap = SIGNED,
):
    """Draw a network colored by node values and return the node artist."""
    axes.add_collection(LineCollection(points[edges.T], colors=FAINT, linewidths=0.8))
    nodes = axes.scatter(
        *points.T,
        c=values,
        cmap=cmap,
        norm=norm,
        s=size,
        zorder=2,
        edgecolors="white",
        linewidths=0.5,
    )
    axes.set_aspect("equal")
    axes.set_axis_off()
    return nodes


def save(figure: plt.Figure, name: str, dpi: int = 160) -> Path:
    """Write a PNG and close the figure."""
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / f"{name}.png"
    figure.savefig(path, dpi=dpi)
    plt.close(figure)
    return path
