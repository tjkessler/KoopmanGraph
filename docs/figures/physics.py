"""Compare the learned spectrum with the exact one, and draw the slowest modes."""

from __future__ import annotations

import numpy as np
from grid_waves import (
    exact_rate,
    fit_operator,
    graph_modes,
    grid_network,
    learned_rate,
    training_data,
)
from matplotlib.colors import Normalize
from style import INK, LEAST_SQUARES, MUTED, draw_network, plt, save


def make() -> dict[str, float]:
    """Write ``physics.png`` and return the numbers in the caption."""
    model = fit_operator(training_data())
    points, edges = grid_network(300, 99)
    gap, shapes = graph_modes(edges, 300)
    learned, exact = learned_rate(model, gap), exact_rate(gap)

    figure = plt.figure(figsize=(11, 7))
    grid = figure.add_gridspec(
        2,
        6,
        height_ratios=[1, 1.12],
        left=0.065,
        right=0.985,
        top=0.93,
        bottom=0.05,
        hspace=0.38,
        wspace=1.1,
    )
    line = np.linspace(0, gap.max(), 400)
    for column, (part, title) in enumerate(
        ((np.imag, "Oscillation frequency (rad/s)"), (np.real, "Growth rate (1/s)"))
    ):
        axes = figure.add_subplot(grid[0, 3 * column : 3 * column + 3])
        axes.plot(
            line, part(exact_rate(line)), color=INK, label="exact, linearized", zorder=1
        )
        axes.scatter(
            gap[::3],
            part(learned[::3]),
            s=26,
            color=LEAST_SQUARES,
            edgecolors="white",
            linewidths=0.6,
            zorder=2,
            label="learned, unseen 300-node grid",
        )
        axes.set_title(title)
        axes.set_xlabel("Laplacian eigenvalue (smooth to rough patterns)")
        if column == 0:
            axes.legend(loc="lower right")
            axes.set_ylim(bottom=0)
        else:
            axes.set_ylim(-0.12, 0.015)
            axes.axhline(0, color=MUTED, lw=1, ls=(0, (6, 4)))
            axes.text(
                gap.max(),
                0.003,
                "stable below this line",
                ha="right",
                color=MUTED,
                fontsize=10,
            )
    for column, mode in enumerate((1, 3, 9)):
        axes = figure.add_subplot(grid[1, 2 * column : 2 * column + 2])
        shape = shapes[:, mode] / np.abs(shapes[:, mode]).max()
        draw_network(axes, points, edges, shape, norm=Normalize(-1, 1), size=22)
        rate = learned[mode]
        axes.set_title(
            f"Period {2 * np.pi / rate.imag:.1f} s, decay time {-1 / rate.real:.0f} s",
            fontsize=11.5,
            loc="center",
        )
        axes.text(
            0.5,
            -0.02,
            f"exact: {2 * np.pi / exact[mode].imag:.1f} s "
            f"and {-1 / exact[mode].real:.0f} s",
            transform=axes.transAxes,
            ha="center",
            va="top",
            color=MUTED,
            fontsize=10.5,
        )
    save(figure, "physics")
    oscillating = exact.imag > 0.1
    offset = 100 * (learned.imag[oscillating] / exact.imag[oscillating] - 1)
    return {
        "median frequency offset (%)": float(np.median(offset)),
        "largest frequency offset (%)": float(offset[np.abs(offset).argmax()]),
        "median decay rate offset (%)": float(
            np.median(100 * (learned.real / exact.real - 1)[1:])
        ),
        "growth rate range": (float(learned.real.min()), float(learned.real.max())),
    }


if __name__ == "__main__":
    print(make())
