"""Schematic of the workflow: snapshots, a shared linear step, and what it gives."""

from __future__ import annotations

import numpy as np
from grid_waves import grid_network
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from matplotlib.patches import Circle, FancyArrowPatch
from style import INK, LEAST_SQUARES, MUTED, NEURAL, SIGNED, plt, save

NODES = np.array(
    [
        [0.08, 0.62],
        [0.3, 0.92],
        [0.42, 0.5],
        [0.22, 0.12],
        [0.66, 0.84],
        [0.72, 0.3],
        [0.96, 0.6],
    ]
)
LINKS = [
    (0, 1),
    (0, 2),
    (0, 3),
    (1, 2),
    (1, 4),
    (2, 3),
    (2, 4),
    (2, 5),
    (3, 5),
    (4, 6),
    (5, 6),
]
VALUES = np.array(
    [
        [0.9, 0.35, 0.2, 0.5, 0.0, 0.0, -0.05],
        [0.4, 0.7, 0.55, 0.45, 0.2, 0.15, 0.0],
        [-0.3, 0.45, 0.75, 0.1, 0.6, 0.5, 0.25],
    ]
)


def arrow(axes, start, end, color=INK, width=1.8, bend=0.0) -> None:
    """Draw one arrow in data coordinates."""
    axes.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=13,
            lw=width,
            color=color,
            connectionstyle=f"arc3,rad={bend}",
            shrinkA=0,
            shrinkB=0,
            zorder=5,
        )
    )


def small_network(axes, origin, scale, values, size=70) -> None:
    """Draw the seven-node network at a position."""
    points = np.array(origin) + scale * NODES
    axes.add_collection(
        LineCollection(
            [points[list(e)] for e in LINKS], colors="#bdbdbd", linewidths=1.3, zorder=2
        )
    )
    axes.scatter(
        *points.T,
        c=values,
        cmap=SIGNED,
        norm=Normalize(-1, 1),
        s=size,
        edgecolors="white",
        linewidths=1,
        zorder=3,
    )


def make() -> None:
    """Write ``concept.png``."""
    figure = plt.figure(figsize=(11, 3.9))
    axes = figure.add_axes([0, 0, 1, 1])
    axes.set_xlim(0, 11)
    axes.set_ylim(0, 3.9)
    axes.set_axis_off()

    def heading(x: float, title: str, subtitle: str) -> None:
        axes.text(x, 3.6, title, fontsize=13, fontweight="bold", ha="left")
        axes.text(x, 3.33, subtitle, fontsize=10.3, color=MUTED, ha="left")

    heading(0.25, "Your data", "node measurements over time, and the graph")
    for index, (x, y, label) in enumerate(
        ((0.25, 2.05, "$t$"), (0.8, 1.15, "$t + 1$"), (1.35, 0.25, "$t + 2$"))
    ):
        small_network(axes, (x, y), 1.02, VALUES[index])
        axes.text(x + 1.12, y + 0.6, label, fontsize=11, color=MUTED, va="center")

    arrow(axes, (3.0, 2.0), (3.85, 2.0))
    axes.text(3.42, 2.14, "lift", ha="center", fontsize=11.5, fontweight="bold")
    axes.text(
        3.42,
        1.86,
        "as measured,\nwith delays, or\nby a neural\nnetwork",
        ha="center",
        va="top",
        fontsize=9.8,
        color=MUTED,
        linespacing=1.25,
    )

    heading(
        4.2,
        "One linear step, shared by all nodes",
        "the same small matrices, whatever the graph",
    )
    center = np.array([5.75, 2.05])
    around = center + 1.0 * np.array(
        [[-1.05, 0.45], [-0.95, -0.55], [0.35, -0.85], [1.05, 0.1]]
    )
    for point in around:
        axes.plot(*np.stack([center, point]).T, color="#bdbdbd", lw=1.3, zorder=1)
        direction = (center - point) / np.linalg.norm(center - point)
        arrow(
            axes,
            point + 0.2 * direction,
            center - 0.27 * direction,
            color=LEAST_SQUARES,
            width=2.2,
        )
        axes.add_patch(Circle(point, 0.13, fc="#9dc8f7", ec="white", lw=1.2, zorder=4))
    axes.add_patch(Circle(center, 0.2, fc=NEURAL, ec="white", lw=1.5, zorder=6))
    arrow(
        axes,
        center + [-0.12, 0.2],
        center + [0.15, 0.2],
        color=INK,
        width=2.2,
        bend=-1.9,
    )
    axes.text(center[0] + 0.3, center[1] + 0.42, r"$K_{\mathrm{self}}$", fontsize=13)
    axes.text(
        center[0] + 0.62,
        center[1] - 0.62,
        r"$K_{\mathrm{nbr}}$",
        fontsize=13,
        color="#b04a12",
    )
    axes.text(
        5.75,
        0.42,
        r"$z_i(t{+}1) \;=\; K_{\mathrm{self}}\, z_i(t) \;+\; "
        r"\sum_j \hat{A}_{ij}\, K_{\mathrm{nbr}}\, z_j(t)$",
        fontsize=13.5,
        ha="center",
    )

    arrow(axes, (7.3, 2.0), (7.85, 2.0))

    heading(8.1, "What you get", "from one fitted operator")
    time = np.linspace(0, 1, 120)
    rows = (2.55, 1.75, 0.95, 0.2)
    wave = np.exp(-1.2 * time) * np.cos(11 * time)
    axes.plot(
        8.15 + 0.75 * time[:52], rows[0] + 0.24 + 0.2 * wave[:52], color=INK, lw=1.8
    )
    axes.plot(
        8.15 + 0.75 * time[51:],
        rows[0] + 0.24 + 0.2 * wave[51:],
        color=LEAST_SQUARES,
        lw=1.8,
        ls=(0, (2.4, 1.2)),
    )
    circle = np.exp(1j * np.linspace(0, 2 * np.pi, 100))
    axes.plot(
        8.52 + 0.27 * circle.real,
        rows[1] + 0.25 + 0.27 * circle.imag,
        color="#bdbdbd",
        lw=1.3,
    )
    eig = np.array([0.8 + 0.45j, 0.8 - 0.45j, 0.55 + 0.2j, 0.55 - 0.2j, 0.92 + 0j])
    axes.scatter(
        8.52 + 0.27 * eig.real,
        rows[1] + 0.25 + 0.27 * eig.imag,
        s=17,
        color=NEURAL,
        zorder=4,
        lw=0,
    )
    level = np.exp(-1.7 * time)
    axes.fill_between(
        8.15 + 0.75 * time,
        rows[2] + 0.05,
        rows[2] + 0.05 + 0.42 * level,
        color=NEURAL,
        alpha=0.13,
        lw=0,
    )
    axes.plot(
        8.15 + 0.75 * time,
        rows[2] + 0.05 + 0.42 * level,
        color=MUTED,
        lw=1.2,
        ls=(0, (5, 3)),
    )
    axes.plot(
        8.15 + 0.75 * time,
        rows[2] + 0.05 + 0.42 * level * (0.45 + 0.4 * np.cos(14 * time)),
        color=NEURAL,
        lw=1.6,
    )
    dots, links = grid_network(40, 3)
    dots = dots * [0.74, 0.46] + [8.16, rows[3] + 0.02]
    axes.add_collection(LineCollection(dots[links.T], colors="#c9c9c9", linewidths=0.7))
    axes.scatter(*dots.T, s=9, color=NEURAL, lw=0, zorder=3)
    for y, title, text in zip(
        rows,
        ("Forecasts", "Modes", "Stability", "Transfer"),
        (
            "many steps, at every node",
            "frequency, growth, shape",
            "a limit, with a neural lift",
            "to graphs of any size",
        ),
        strict=True,
    ):
        axes.text(9.08, y + 0.3, title, fontsize=11.5, fontweight="bold")
        axes.text(9.08, y + 0.08, text, fontsize=9.8, color=MUTED)
    save(figure, "concept", dpi=190)


if __name__ == "__main__":
    make()
