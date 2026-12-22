"""Animate a disturbance crossing an unseen 300-node network, next to its forecast."""

from __future__ import annotations

import numpy as np
import torch
from grid_waves import (
    NOISE,
    TIME_STEP,
    as_sequence,
    fit_operator,
    training_data,
    unseen_disturbance,
)
from matplotlib.colors import AsinhNorm, to_rgb
from matplotlib.patheffects import withStroke
from PIL import Image
from style import FAINT, INK, LEAST_SQUARES, MUTED, OUTPUT, SIGNED, draw_network, plt

STEPS = 75


def compute() -> tuple[np.ndarray, ...]:
    """Fit on small networks and forecast the large one from its first snapshot."""
    operator = fit_operator(training_data())
    points, edges, truth = unseen_disturbance(steps=STEPS + 1)
    # The forecast starts from a measured snapshot, with noise.
    noise = NOISE * np.random.default_rng(0).standard_normal(truth[:2].shape)
    start = as_sequence(truth[:2] + noise, edges)[0]
    forecast = torch.stack([start.x, *[g.x for g in operator.predict(start, STEPS)]])
    return points, edges, truth, forecast.numpy()


def make() -> dict[str, float]:
    """Write ``hero.gif`` and ``hero.png`` and return the numbers in the caption."""
    points, edges, truth, forecast = compute()
    omega, predicted = truth[..., 1], forecast[..., 1]
    norm = AsinhNorm(linear_width=0.08, vmin=-1.0, vmax=1.0)
    source = int(np.abs(omega[0]).argmax())
    distance = np.linalg.norm(points - points[source], axis=1)
    watched = [int(np.abs(distance - d).argmin()) for d in (0.0, 0.28, 0.62)]

    figure = plt.figure(figsize=(11, 4.7), dpi=100)
    grid = figure.add_gridspec(
        3,
        3,
        width_ratios=[1, 1, 0.78],
        left=0.01,
        right=0.985,
        top=0.85,
        bottom=0.125,
        wspace=0.11,
        hspace=0.3,
    )
    panels = [figure.add_subplot(grid[:, column]) for column in range(2)]
    nodes = [
        draw_network(axes, points, edges, field[0], norm=norm, size=40)
        for axes, field in zip(panels, (omega, predicted), strict=True)
    ]
    headings = (
        ("Simulated grid", "300 nodes, nonlinear swing equation"),
        ("Forecast from one noisy snapshot", "operator fitted on eight 30-node grids"),
    )
    for axes, (title, subtitle) in zip(panels, headings, strict=True):
        left = axes.get_position().x0 + 0.012
        figure.text(left, 0.945, title, fontsize=13, fontweight="bold")
        figure.text(left, 0.895, subtitle, fontsize=10.5, color=MUTED)
        axes.scatter(
            *points[watched].T,
            s=105,
            facecolors="none",
            edgecolors=INK,
            linewidths=1.6,
            zorder=3,
        )
        for label, node in zip("ABC", watched, strict=True):
            axes.annotate(
                label,
                points[node],
                xytext=(8, 6),
                textcoords="offset points",
                fontsize=12,
                fontweight="bold",
                zorder=4,
                path_effects=[withStroke(linewidth=3.5, foreground="white")],
            )
    time = np.arange(STEPS + 1) * TIME_STEP
    cursors = []
    for row, (label, node) in enumerate(zip("ABC", watched, strict=True)):
        axes = figure.add_subplot(grid[row, 2])
        axes.plot(time, omega[:, node], color=INK, label="simulated")
        axes.plot(
            time,
            predicted[:, node],
            color=LEAST_SQUARES,
            ls=(0, (3, 1.6)),
            label="forecast",
        )
        axes.set_xlim(0, time[-1])
        axes.margins(y=0.15)
        axes.text(
            0.985,
            0.99,
            f"node {label}",
            transform=axes.transAxes,
            ha="right",
            va="bottom",
            color=MUTED,
        )
        axes.locator_params(axis="y", nbins=3)
        if row < 2:
            axes.set_xticklabels([])
        else:
            axes.set_xlabel("time (s)")
        if row == 0:
            left = axes.get_position().x0
            figure.text(
                left,
                0.945,
                "Frequency deviation (rad/s)",
                fontsize=13,
                fontweight="bold",
            )
            figure.legend(
                *axes.get_legend_handles_labels(),
                loc="lower left",
                ncols=2,
                bbox_to_anchor=(left - 0.012, 0.868),
                handlelength=1.7,
                columnspacing=1.4,
            )
        cursors.append(axes.axvline(0, color=MUTED, lw=1))
    bar_axes = figure.add_axes([0.2, 0.075, 0.27, 0.022])
    bar = figure.colorbar(
        nodes[0],
        cax=bar_axes,
        orientation="horizontal",
        ticks=[-1, -0.1, 0, 0.1, 1],
        extend="both",
    )
    bar.ax.set_xticklabels(["−1", "−0.1", "0", "0.1", "1"])
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0, labelsize=9.5)
    figure.text(
        0.19, 0.074, "rad/s, asinh scale", ha="right", color=MUTED, fontsize=9.5
    )
    clock = figure.text(0.5, 0.062, "", color=INK, fontsize=12.5, fontweight="bold")

    frames = []
    for step in range(STEPS + 1):
        nodes[0].set_array(omega[step])
        nodes[1].set_array(predicted[step])
        for cursor in cursors:
            cursor.set_xdata([time[step]] * 2)
        clock.set_text(f"t = {time[step]:4.1f} s")
        figure.canvas.draw()
        frames.append(Image.fromarray(np.asarray(figure.canvas.buffer_rgba())[..., :3]))
        if step == 24:
            figure.savefig(OUTPUT / "hero.png", dpi=170)
    plt.close(figure)
    # One hand-made palette without dithering keeps white white and the file small.
    ramp = [to_rgb(SIGNED(x)) for x in np.linspace(0, 1, 90)]
    for ink in (INK, MUTED, LEAST_SQUARES, FAINT):
        ramp += [
            tuple(1 - a * (1 - c) for c in to_rgb(ink))
            for a in (0.0, *np.linspace(0.1, 1, 31))
        ]
    flat = [round(255 * channel) for color in ramp for channel in color]
    palette = Image.new("P", (1, 1))
    palette.putpalette(flat + flat[-3:] * (256 - len(ramp)))
    white = ramp.index((1.0, 1.0, 1.0))
    images = []
    for frame in frames:
        image = frame.quantize(palette=palette, dither=Image.Dither.NONE)
        # Pillow's nearest-color search is approximate, so set the background exactly.
        background = (np.asarray(frame) == 255).all(axis=2)
        image.paste(white, mask=Image.fromarray(background))
        images.append(image)
    durations = [700, *[90] * (len(images) - 2), 1800]
    images[0].save(
        OUTPUT / "hero.gif",
        save_all=True,
        append_images=images[1:],
        duration=durations,
        loop=0,
        optimize=True,
        disposal=1,
    )

    def relative_error(estimate: np.ndarray, target: np.ndarray) -> float:
        difference = ((estimate - target)[1:] ** 2).sum()
        return float(difference / (target[1:] ** 2).sum())

    return {
        "relative squared error of the frequencies over 75 steps": relative_error(
            predicted, omega
        ),
        "with the angles, which are not shown": relative_error(forecast, truth),
    }


if __name__ == "__main__":
    print(make())
