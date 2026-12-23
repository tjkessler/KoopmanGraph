"""The figures of the paper. ``make_figures.py`` calls them with the recorded results."""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).parent
STUDY = HERE.parents[1] / "benchmarks" / "size_transfer"
sys.path.insert(0, str(STUDY))

import common as c  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import topology  # noqa: E402
from matplotlib.cm import ScalarMappable  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from scipy.sparse.csgraph import shortest_path  # noqa: E402

WIDTH = 6.5  # Text width of the paper in inches, so that font sizes are true.
INK, MUTED, FAINT, GRID = "#191919", "#5f5f5f", "#a8a8a8", "#e4e4e4"
STEP, RATE, SAFE, IMPLICIT = "#f47230", "#6aabf1", "#1757ac", "#00a183"
FAILED = "#dc3c3d"
CEILING = 1e6
EXAMPLE_PIECE = 0  # The piece drawn in the figure on partial recordings.
LABELS = {
    "diffusion": "Diffusion",
    "kuramoto": "Kuramoto",
    "radiation": "Radiation",
    "swing": "Swing",
    "circuit": "Circuit",
    "transport": "Transport",
}
MODELS = {
    "step": {"color": STEP, "label": "step", "marker": "o"},
    "rate": {"color": RATE, "label": "rate", "marker": "s"},
    "dissipative": {"color": SAFE, "label": "dissipative rate", "marker": "D"},
    "implicit": {"color": IMPLICIT, "label": "implicit step", "marker": "^"},
}
DIVERGING = LinearSegmentedColormap.from_list(
    "angle", ["#0f4a96", "#519ced", "#cfd6dd", "#f18a59", "#b3261e"]
)
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "stixsans",
        "font.size": 7.5,
        "axes.titlesize": 8,
        "axes.titlelocation": "left",
        "axes.titlepad": 5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": FAINT,
        "axes.linewidth": 0.7,
        "axes.labelcolor": INK,
        "axes.labelpad": 2.5,
        "xtick.color": FAINT,
        "ytick.color": FAINT,
        "xtick.labelcolor": MUTED,
        "ytick.labelcolor": MUTED,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "text.color": INK,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.5,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "legend.fontsize": 7,
        "lines.linewidth": 1.6,
        "lines.solid_capstyle": "round",
        "pdf.fonttype": 42,
        "savefig.dpi": 300,
    }
)


def value(error: float | None) -> float:
    """Return the error, infinite where it overflowed."""
    return np.inf if error is None else error


def median(errors: list) -> float:
    """Return the median, which may be infinite."""
    return float(np.median([value(e) for e in errors]))


def error_of(row: dict, model: str) -> float:
    """Return the error of a model, for ``step`` that of the chosen hop count."""
    name = row["chosen_step"] if model == "step" else model
    return value(row[f"{name}_error"])


def save(figure: plt.Figure, name: str) -> None:
    """Write one figure."""
    figure.savefig(HERE / "figures" / f"{name}.pdf")
    figure.savefig(HERE / "figures" / f"{name}.png", dpi=220)
    plt.close(figure)


def best_cut(score: list[float], failed: list[bool]) -> tuple[float, int]:
    """Return the threshold with the fewest errors, chosen in hindsight, and its errors.

    A forecast is predicted to fail if its score exceeds the threshold, so forecasts with
    the same score are always treated alike.
    """
    order = np.argsort(score, kind="stable")
    ranked, bad = np.asarray(score)[order], np.asarray(failed, dtype=int)[order]
    misses = np.concatenate([[0], np.cumsum(bad)])
    alarms = np.concatenate([[0], np.cumsum(1 - bad)])
    wrong = misses + alarms[-1] - alarms
    distinct = np.concatenate([[True], ranked[1:] != ranked[:-1], [True]])
    spot = int(np.flatnonzero(distinct)[wrong[distinct].argmin()])
    return float(ranked[max(spot - 1, 0)]), int(wrong[spot])


def heading(axis: plt.Axes, letter: str, text: str, x: float = 0.0) -> None:
    """Write a panel title that states what the panel shows."""
    axis.set_title(f"$\\bf{{{letter}}}$   {text}", x=x, ha="left")


def shade_failure(axis: plt.Axes, top: float) -> None:
    """Tint errors above that of predicting the mean."""
    axis.axhspan(1, top, color=FAILED, alpha=0.07, lw=0, zorder=0)
    axis.axhline(1, color=FAILED, lw=0.8, zorder=1)


def error_axis(axis: plt.Axes, low: float = 1e-5, labels: bool = True) -> None:
    """Prepare a logarithmic error axis; larger errors are drawn at the top."""
    axis.set_yscale("log")
    axis.set_ylim(low, CEILING * 5)
    names = ["$10^{-4}$", "$10^{-2}$", "1", "$10^{2}$", "$10^{4}$", "\u2265$10^{6}$"]
    axis.set_yticks([1e-4, 1e-2, 1, 1e2, 1e4, 1e6], names if labels else [""] * 6)
    axis.minorticks_off()


def rings(
    edges: np.ndarray, guide: np.ndarray, centers: int = 1
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Place the largest hubs in the center and other nodes in rings by their distance.

    Every ring has an area in proportion to its number of nodes. Nodes are ordered along a
    ring by the direction of the nodes that link them to the center; ``guide``, a drawing
    of the network, orders the first ring if there is only one hub. Also returns the
    distance of every node and the radii between the rings.
    """
    nodes, degree = len(guide), np.bincount(edges[0])
    hubs = np.argsort(-degree, kind="stable")[:centers]
    links = c.laplacian(edges, nodes) != 0
    distance = shortest_path(links, indices=hubs, unweighted=True).min(axis=0)
    angle, places = np.zeros(nodes), np.zeros((nodes, 2))
    count = 1 if centers == 1 else 0.035 * nodes
    radii = [float(np.sqrt(count / nodes))]
    if centers > 1:
        angle[hubs] = np.pi / 2 + np.arange(centers) * 2 * np.pi / centers
        spot = np.stack([np.cos(angle[hubs]), np.sin(angle[hubs])], axis=1)
        places[hubs] = 0.56 * radii[0] * spot
    for ring in range(1, int(distance.max()) + 1):
        members = np.flatnonzero(distance == ring)
        if ring == 1 and centers == 1:
            wish = np.arctan2(*(guide[members] - guide[hubs[0]]).T[::-1])
        else:
            wish = []
            for node in members:
                near = edges[1, edges[0] == node]
                inner = angle[near[distance[near] == ring - 1]]
                wish.append(np.arctan2(np.sin(inner).sum(), np.cos(inner).sum()))
        order = members[np.argsort(wish, kind="stable")]
        # Turn the ring so that nodes end up close to the wished directions.
        slots = np.linspace(-np.pi, np.pi, len(order), endpoint=False)
        gap = np.sort(wish) - slots
        slots = slots + np.arctan2(np.sin(gap).mean(), np.cos(gap).mean())
        angle[order] = slots
        # A low-discrepancy sequence fills the ring evenly without visible rows.
        share = (np.arange(len(order)) * 0.618034) % 1 * 0.84 + 0.08
        radius = np.sqrt((count + share * len(order)) / nodes)
        places[order] = radius[:, None] * np.stack(
            [np.cos(slots), np.sin(slots)], axis=1
        )
        count += len(order)
        radii.append(float(np.sqrt(count / nodes)))
    return places / radii[-1], distance, np.array(radii) / radii[-1]


def draw_links(
    axis: plt.Axes, edges: np.ndarray, places: np.ndarray, **look: object
) -> None:
    """Draw every link once."""
    pairs = edges[:, edges[0] < edges[1]]
    lines = np.stack([places[pairs[0]], places[pairs[1]]], axis=1)
    look = {"color": INK, "lw": 0.2, "alpha": 0.1, "rasterized": True} | look
    axis.add_collection(LineCollection(lines, **look), autolim=False)


def blank(axis: plt.Axes, limit: float = 1.04) -> None:
    """Prepare an axis for a drawing without scales."""
    axis.set(xlim=(-limit, limit), ylim=(-limit, limit), aspect="equal")
    axis.axis("off")


def network(name: str) -> np.ndarray:
    """Return the edges of a network by its name without the version."""
    return next(e for n, e in topology.load_networks().items() if n.split()[0] == name)


def draw_failure(data: dict) -> list[str]:
    """One forecast on a real network: the error starts at the hubs and spreads."""
    edges = network("torch-geometric")
    places, distance, radii = rings(edges, data["layout_torch-geometric"], centers=3)
    degree = np.bincount(edges[0])
    size = 1.8 + 30 * degree / degree.max()
    truth = data["example_truth"][1:]
    paths = {
        "true system": truth,
        "step model": data["example_step1"],
        "dissipative rate": data["example_dissipative"],
    }
    reach, spread, said = np.abs(data["example_truth"]).max(), truth.std(), []
    shown = (1, 3, 6, 8, 20)
    figure = plt.figure(figsize=(WIDTH, 3.62))

    axis = figure.add_axes([0.0, 0.545, 0.262, 0.4])
    blank(axis, 1.02)
    draw_links(axis, edges, places, alpha=0.1)
    recorded, used = data["example_recorded"], data["example_complete"]
    most = degree[used].max()
    groups = (
        (~recorded, "#c9c9c9", f"{(~recorded).sum()} not recorded"),
        (recorded & ~used, "#8fbdf3", f"{(recorded & ~used).sum()} recorded, not used"),
        (used, SAFE, f"{used.sum()} used in the fit (up to {most} links)"),
    )
    for row, (group, color, text) in enumerate(groups):
        edge = {"ec": SAFE, "lw": 0.45} if row == 1 else {"lw": 0}
        axis.scatter(
            *places[group].T, s=size[group] * 1.5, color=color, zorder=3, **edge
        )
        height = 0.432 + 0.035 * row
        figure.add_artist(
            Line2D(
                [0.03],
                [height + 0.009],
                marker="o",
                ms=4,
                color=color,
                lw=0,
                mec=SAFE if row == 1 else color,
                mew=0.5,
            )
        )
        figure.text(0.043, height, text, fontsize=6.8)
    figure.text(0.004, 0.955, "$\\bf{a}$   Fit: parts of the network", fontsize=8)

    axis = figure.add_axes([0.062, 0.105, 0.125, 0.235])
    steps = np.arange(1, 21)
    zones = (
        ("hubs", 0, 1.9),
        ("neighbors", 1, 1.3),
        ("all others", 2, 0.8),
    )
    for name, near, width in zones:
        zone = distance == near if near < 2 else distance >= 2
        for path, color in (("step model", STEP), ("dissipative rate", SAFE)):
            gap = np.median(np.abs(paths[path] - truth)[:, zone], axis=1)
            axis.plot(steps, gap, color=color, lw=width)
            if path == "step model":
                shift = {"hubs": 2, "neighbors": 1, "all others": 0.4}[name]
                axis.text(21, gap[-1] * shift, name, fontsize=6.5, va="center")
    axis.text(
        21, 2e-2, "dissipative,\nall nodes", fontsize=6.5, va="center", linespacing=1.15
    )
    axis.set(
        yscale="log",
        xlim=(1, 20),
        ylim=(1e-4, 1e13),
        xlabel="time step",
        xticks=[1, 10, 20],
        ylabel="error of the angle",
    )
    axis.yaxis.labelpad = 0
    axis.set_yticks(
        [1e-3, 1, 1e4, 1e8, 1e12],
        ["$10^{-3}$", "1", "$10^{4}$", "$10^{8}$", "$10^{12}$"],
    )
    axis.minorticks_off()
    figure.text(0.004, 0.37, "$\\bf{c}$   The error spreads from the hubs", fontsize=8)

    left, side = 0.31, 0.138
    tall = side * WIDTH / 3.62
    norm = Normalize(-0.8, 0.8)
    figure.text(
        left - 0.022, 0.955, "$\\bf{b}$   Forecast: the whole network", fontsize=8
    )
    for row, (name, path) in enumerate(paths.items()):
        bottom = 0.89 - (row + 1) * tall - row * 0.012
        figure.text(
            left - 0.012, bottom + tall / 2, name, rotation=90, ha="center", va="center"
        )
        for column, step in enumerate(shown):
            axis = figure.add_axes([left + column * side, bottom, side, tall])
            blank(axis)
            state = path[step - 1]
            lost = np.abs(state) > reach
            draw_links(axis, edges, places, alpha=0.05)
            for radius in radii[:2]:
                axis.add_patch(
                    plt.Circle((0, 0), radius, fill=False, ec="white", lw=1.6, zorder=2)
                )
                axis.add_patch(
                    plt.Circle((0, 0), radius, fill=False, ec=MUTED, lw=0.4, zorder=2)
                )
            axis.scatter(
                *places[~lost].T,
                s=size[~lost],
                c=state[~lost],
                cmap=DIVERGING,
                norm=norm,
                lw=0,
                zorder=3,
                rasterized=True,
            )
            axis.scatter(
                *places[lost].T,
                s=size[lost],
                color="black",
                lw=0,
                zorder=4,
                rasterized=True,
            )
            if row == 0:
                axis.text(0, 1.1, f"step {step}", ha="center", va="bottom", color=MUTED)
            else:
                wrong = (np.abs(state - truth[step - 1]) > spread).mean()
                said.append(f"figure 1, {name}, step {step}: {wrong:.1%} of nodes off")
                axis.text(
                    1.02,
                    -1.04,
                    "<1%" if 0 < wrong < 0.01 else f"{wrong:.0%}",
                    ha="right",
                    va="bottom",
                    color=FAILED if wrong > 0.01 else MUTED,
                    fontweight="bold",
                    bbox={"fc": "white", "ec": "none", "pad": 0.6, "alpha": 0.85},
                    zorder=6,
                )
    bar = figure.add_axes([left + 0.045, 0.045, 0.13, 0.02])
    scale = figure.colorbar(
        ScalarMappable(norm, DIVERGING),
        cax=bar,
        orientation="horizontal",
        ticks=[-0.8, 0, 0.8],
        extend="both",
        extendfrac=0.09,
    )
    bar.set_xticklabels(["\u22120.8", "0", "0.8"])
    bar.tick_params(length=0, pad=1.5, labelsize=6.5)
    scale.outline.set_visible(False)
    figure.text(left + 0.032, 0.055, "angle", ha="right", va="center", fontsize=7)
    figure.text(
        left + 0.2,
        0.055,
        f"\u25cf beyond any true state (\u00b1{reach:.2f})      %  of nodes off by more than one s.d.",
        va="center",
        fontsize=7,
    )
    save(figure, "failure")
    order = np.argsort(-degree)[:4]
    said.append(
        f"figure 1: largest degrees {degree[order]}, linked to a hub {(distance == 1).sum()}, "
        f"others {(distance > 1).sum()}, used {used.sum()}, up to {most} links"
    )
    return said


def draw_mechanism(data: dict, networks: list[dict]) -> None:
    """Fitted factors above the eigenvalues at which each graph evaluates them."""
    grid = data["grid"]
    figure = plt.figure(figsize=(WIDTH, 3.45))
    outer = figure.add_gridspec(
        1,
        2,
        width_ratios=[1.2, 1],
        left=0.1,
        right=0.99,
        top=0.925,
        bottom=0.115,
        wspace=0.2,
    )
    left = outer[0].subgridspec(2, 1, height_ratios=[2.4, 1], hspace=0.07)
    axis = figure.add_subplot(left[0])
    seen = float(data["training_diffusion"])
    axis.axhspan(-1, 1, color=SAFE, alpha=0.07, lw=0)
    axis.axvspan(0, seen, color=INK, alpha=0.07, lw=0)
    hops = ((1, (0, (1, 1.4))), (2, (0, (4, 1.6))), (3, "-"))
    for count, style in hops:
        curve = data[f"factor_diffusion_step{count}"]
        axis.plot(grid, curve, color=STEP, ls=style)
        stop = float(data[f"critical_diffusion_step{count}"])
        axis.plot(
            stop,
            np.interp(stop, grid, curve),
            "o",
            ms=5.5,
            color=INK,
            mec="white",
            mew=1,
            zorder=5,
        )
    axis.plot(grid, data["factor_diffusion_implicit"], color=IMPLICIT)
    axis.plot(grid, data["factor_diffusion_dissipative"], color=SAFE, lw=2.2)
    axis.plot(
        grid, data["factor_diffusion_exact"], color="white", lw=0.8, ls=(0, (2, 2))
    )
    for x, y, text in (
        (208, -2.5, "1 hop"),
        (162, 2.5, "2 hops"),
        (92, -2.5, "3 hops"),
        (404, 0.36, "implicit step"),
        (404, -0.27, "rate models and true system (dashed)"),
    ):
        axis.text(
            x, y, text, ha="right" if x > 340 else "left", va="center", fontsize=7
        )
    axis.text(404, 0.83, "stable", fontsize=7, color=SAFE, ha="right", va="center")
    axis.text(
        seen / 2,
        -1.95,
        "seen in training",
        fontsize=6.5,
        color=MUTED,
        ha="center",
        va="center",
        rotation=90,
    )
    axis.annotate(
        r"$\lambda_\mathrm{c}$",
        (105.8, -1.12),
        (60, -1.75),
        fontsize=8.5,
        arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.6, "shrinkB": 3},
    )
    axis.set(xlim=(0, 410), ylim=(-3, 3), ylabel="factor per step", yticks=range(-3, 4))
    axis.tick_params(labelbottom=False)
    heading(axis, "a", "Diffusion: polynomials leave the stable band", -0.17)
    below = figure.add_subplot(left[1], sharex=axis)
    for row, nodes in enumerate((64, 1024, 4096)):
        values, height = data[f"spectrum_{nodes}"], 2 - row
        below.vlines(values, height - 0.3, height + 0.3, color=INK, lw=0.5, alpha=0.35)
        below.vlines(
            values.max(),
            height - 0.34,
            height + 0.34,
            color=FAILED if row else INK,
            lw=2,
        )
        below.text(
            values.max() + 5,
            height,
            rf"$\lambda_{{\max}} = {values.max():.0f}$",
            fontsize=7,
            va="center",
        )
    below.set_yticks([2, 1, 0], ["64 nodes", "1024 nodes", "4096 nodes"])
    below.tick_params(axis="y", length=0)
    below.grid(axis="y", visible=False)
    below.set(ylim=(-0.55, 2.55), xlabel=r"Laplacian eigenvalue $\lambda$")

    right = outer[1].subgridspec(2, 1, height_ratios=[2.4, 1], hspace=0.07)
    axis = figure.add_subplot(right[0])
    axis.axhspan(1e-1, 1, color=SAFE, alpha=0.07, lw=0)
    axis.axvspan(1, float(data["training_swing"]), color=INK, alpha=0.07, lw=0)
    for count, style in hops:
        curve = data[f"factor_swing_step{count}"]
        axis.plot(grid, curve, color=STEP, ls=style)
        stop = float(data[f"critical_swing_step{count}"])
        axis.plot(
            stop,
            np.interp(stop, grid, curve),
            "o",
            ms=5.5,
            color=INK,
            mec="white",
            mew=1,
            zorder=5,
        )
    axis.plot(grid, data["factor_swing_implicit"], color=IMPLICIT)
    axis.plot(grid, data["factor_swing_dissipative"], color=SAFE, lw=2.2)
    for x, y, text, side in (
        (100, 1.75, "1 hop", "right"),
        (150, 5.2, "3 hops", "right"),
        (480, 5.2, "2 hops", "left"),
        (1.3, 0.82, "dissipative rate", "left"),
        (34, 0.6, "implicit step", "right"),
    ):
        axis.text(x, y, text, fontsize=7, ha=side, va="center")
    axis.set(
        xscale="log",
        yscale="log",
        xlim=(1, 2000),
        ylim=(0.4, 20),
        ylabel=r"growth per step $\rho(F(\lambda))$",
    )
    axis.set_yticks([0.5, 1, 2, 5, 10, 20], ["0.5", "1", "2", "5", "10", "20"])
    axis.set_xticks([1, 10, 100, 1000], ["1", "10", "100", "1000"])
    axis.minorticks_off()
    axis.tick_params(labelbottom=False)
    axis.annotate(
        r"$\lambda_\mathrm{c}$",
        (61, 1.13),
        (15, 1.45),
        fontsize=8.5,
        arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.6, "shrinkB": 3},
    )
    heading(axis, "b", "Swing: software networks exceed the limits", -0.16)
    below = figure.add_subplot(right[1], sharex=axis)
    names = ("IEEE", "scipy", "torch-geometric", "sympy", "torch")
    for row, name in enumerate(names):
        top = next(
            r["largest_eigenvalue"] for r in networks if r["network"].split()[0] == name
        )
        height = len(names) - row
        below.barh(height, top, left=0, height=0.72, color="#d9d9d9", lw=0)
        below.vlines(
            top, height - 0.36, height + 0.36, color=FAILED if row else INK, lw=2
        )
        below.text(
            1.15,
            height,
            "IEEE 118-bus" if row == 0 else name,
            fontsize=6.5,
            va="center",
        )
        inside = row > 0
        below.text(
            top * (0.92 if inside else 1.12),
            height,
            f"{top:.0f}",
            fontsize=6.5,
            va="center",
            ha="right" if inside else "left",
        )
    below.set(ylim=(0.4, 5.6), yticks=[], xlabel=r"Laplacian eigenvalue $\lambda$")
    below.grid(axis="y", visible=False)
    save(figure, "mechanism")


def draw_sizes(rows: list[dict]) -> None:
    """Errors against network size for every system."""
    figure, axes = plt.subplots(1, 5, figsize=(WIDTH, 2.2), sharey=True)
    figure.subplots_adjust(left=0.085, right=0.995, top=0.8, bottom=0.15, wspace=0.09)
    sizes = sorted({r["nodes"] for r in rows})
    for axis, system in zip(axes, c.SYSTEMS, strict=True):
        group = [
            r
            for r in rows
            if (r["system"], r["family"], r["noise"]) == (system, "hubs-2.1", 0.01)
        ]
        shade_failure(axis, CEILING * 10)
        for model in ("step", "implicit", "rate", "dissipative"):
            style = MODELS[model]
            lines = np.array(
                [
                    [
                        min(CEILING, error_of(r, model))
                        for r in sorted(group, key=lambda r: r["seed"])
                        if r["nodes"] == n
                    ]
                    for n in sizes
                ]
            )
            axis.plot(sizes, lines, color=style["color"], lw=0.5, alpha=0.55)
            dashed = {"ls": (0, (3, 1.5))} if model == "rate" else {}
            axis.plot(
                sizes,
                np.median(lines, axis=1),
                color=style["color"],
                ms=4.4,
                marker=style["marker"],
                mec="white",
                mew=0.5,
                label=style["label"],
                **dashed,
            )
        hubs = [
            np.median([r["largest_degree"] for r in group if r["nodes"] == n])
            for n in sizes
        ]
        axis.set(xscale="log", xlim=(48, 5500))
        error_axis(axis)
        axis.set_xticks(
            sizes, [f"{n}\n{h:.0f}" for n, h in zip(sizes, hubs, strict=True)]
        )
        axis.minorticks_off()
        axis.tick_params(axis="x", labelsize=6.3)
        axis.set_title(LABELS[system], pad=3)
    axes[0].set_ylabel("relative squared error")
    axes[0].text(
        0.03,
        0.965,
        "worse than\npredicting\nthe mean",
        transform=axes[0].transAxes,
        fontsize=6.3,
        color=FAILED,
        va="top",
    )
    figure.text(
        0.08,
        0.035,
        "nodes\nlargest hub",
        fontsize=6.3,
        color=INK,
        ha="right",
        va="bottom",
        linespacing=1.2,
    )
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="upper right",
        ncols=4,
        bbox_to_anchor=(1.0, 1.0),
        borderaxespad=0.2,
    )
    save(figure, "sizes")


def draw_collapse(rows: list[dict]) -> None:
    """The same forecasts against what the graphs show and what the model shows."""
    figure = plt.figure(figsize=(WIDTH, 3.3))
    grid = figure.add_gridspec(
        2,
        2,
        height_ratios=[1, 3.1],
        left=0.085,
        right=0.99,
        top=0.93,
        bottom=0.125,
        hspace=0.09,
        wspace=0.09,
    )
    error = np.array([min(CEILING, value(r["error"])) for r in rows])
    failed = error > 1
    hops = np.array([int(r["model"][4]) for r in rows])
    top = np.array([r["largest_eigenvalue"] for r in rows])
    scales = {
        "a": top / np.array([r["training_eigenvalue"] for r in rows]),
        "b": top / np.array([value(r["critical_eigenvalue"]) for r in rows]),
    }
    shades = {1: "#f9b48f", 2: "#f47230", 3: "#9c3b0c"}
    mix = np.random.default_rng(0).permutation(len(rows))
    jitter = np.random.default_rng(1).uniform(-0.18, 0.55, len(rows))
    drawn = np.where(error >= CEILING, 10 ** (6 + jitter), error)
    for column, (letter, ratio) in enumerate(scales.items()):
        bins = 1.25 ** np.arange(-16.0, 21.0)  # One edge lies at a ratio of exactly 1.
        middle = np.sqrt(bins[1:] * bins[:-1])
        place = np.digitize(ratio, bins) - 1
        count = np.array([(place == k).sum() for k in range(len(middle))])
        share = np.array(
            [failed[place == k].mean() if n else np.nan for k, n in enumerate(count)]
        )
        axis = figure.add_subplot(grid[0, column])
        good = count >= 10
        for k in np.flatnonzero(good):
            # The line at the top of each bar keeps a share of zero visible.
            span = bins[k : k + 2] * [1.02, 0.98]
            axis.fill_between(span, share[k], color=FAILED, lw=0)
            axis.plot(
                span,
                [share[k]] * 2,
                color=FAILED,
                lw=1,
                solid_capstyle="butt",
                clip_on=False,
            )
        limits = (0.4, 95) if letter == "a" else (0.03, 45)
        axis.set(xscale="log", xlim=limits, ylim=(0, 1.08))
        inside = np.flatnonzero(good)
        for start, stop in (
            (limits[0], bins[inside[0]]),
            (bins[inside[-1] + 1], limits[1]),
        ):
            axis.fill_between(
                [start, stop], 1.08, fc="none", ec="#b5b5b5", hatch="//////", lw=0
            )
        assert good[inside[0] : inside[-1] + 1].all()
        if letter == "b":
            below = ratio <= 1
            axis.text(
                0.24,
                0.5,
                f"below the limit,\n{(below & failed).sum()} of {below.sum()} failed",
                fontsize=7,
                ha="center",
                va="center",
                linespacing=1.2,
            )
        axis.set_yticks([0, 0.5, 1], ["0", "50%", "100%"] if column == 0 else [])
        axis.tick_params(labelbottom=False, which="both", bottom=False)
        if column == 0:
            axis.set_ylabel("failed")
        heading(
            axis,
            letter,
            f"Relative to the training graphs: {best_cut(ratio, failed)[1]} errors at best"
            if letter == "a"
            else "Relative to the critical eigenvalue: "
            f"{((ratio > 1) != failed).sum()} errors",
            -0.17 if column == 0 else 0,
        )
        axis = figure.add_subplot(grid[1, column])
        shade_failure(axis, CEILING * 10)
        axis.scatter(
            ratio[mix],
            drawn[mix],
            s=3.2,
            c=[shades[h] for h in hops[mix]],
            alpha=0.5,
            lw=0,
            rasterized=True,
            zorder=2,
        )
        if column == 0:
            cut = best_cut(ratio, failed)[0]
            axis.axvspan(limits[0], 1, color=INK, alpha=0.07, lw=0, zorder=0)
            axis.axvline(cut, color=INK, lw=0.9, ls=(0, (4, 2)), zorder=3)
            axis.text(
                0.43,
                3e6,
                "within the\ntraining\nrange",
                fontsize=6.5,
                color=MUTED,
                va="top",
                linespacing=1.15,
            )
            axis.text(
                85,
                2e-3,
                "dashed: best cut,\nchosen in hindsight",
                ha="right",
                va="center",
                fontsize=7,
                color=MUTED,
                linespacing=1.2,
            )
        assert ratio.min() > limits[0] and ratio.max() < limits[1], (
            ratio.min(),
            ratio.max(),
        )
        if column:
            axis.axvline(1, color=INK, lw=0.9, zorder=3)
        axis.set(
            xscale="log",
            xlim=limits,
            xlabel=r"$\lambda_{\max}$ / largest eigenvalue seen in training"
            if column == 0
            else r"$\lambda_{\max}$ / critical eigenvalue $\lambda_\mathrm{c}$",
        )
        error_axis(axis, 2e-8, column == 0)
        ticks = [1, 3, 10, 30] if column == 0 else [0.1, 1, 10]
        axis.set_xticks(ticks, [f"{t:g}" for t in ticks])
        axis.minorticks_off()
        if column == 0:
            axis.set_ylabel("relative squared error")
            marks = [
                Line2D(
                    [],
                    [],
                    marker="o",
                    ls="",
                    ms=4,
                    color=shades[h],
                    label=f"{h} hop{'s' * (h > 1)}",
                )
                for h in (1, 2, 3)
            ]
            axis.legend(
                handles=marks,
                loc="lower right",
                ncols=3,
                handletextpad=0.1,
                columnspacing=0.9,
                borderpad=0.0,
            )
        else:
            beyond = ratio > 1
            for x, y, count, text, side in (
                (0.034, 1e4, (~beyond & failed).sum(), "failures missed", "left"),
                (
                    0.034,
                    1.1e-6,
                    (~beyond & ~failed).sum(),
                    "held, as predicted",
                    "left",
                ),
                (40, 1e4, (beyond & failed).sum(), "failures predicted", "right"),
                (40, 1.1e-6, (beyond & ~failed).sum(), "false alarms", "right"),
            ):
                axis.text(
                    x,
                    y,
                    f"{count}",
                    ha=side,
                    va="bottom",
                    fontsize=10,
                    fontweight="bold",
                )
                axis.text(x, y, text, ha=side, va="top", fontsize=7, color=MUTED)
    save(figure, "collapse")


def group_error(data: dict, stem: str, label: str, inside: np.ndarray) -> float:
    """Return the error of a group of nodes relative to the variance in the group."""
    total, square = data[f"{stem}sum"][inside], data[f"{stem}square"][inside]
    spread = square.sum(axis=0) - total.sum(axis=0) ** 2 / (c.STEPS * inside.sum())
    return float(data[f"{stem}{label}"][inside].sum() / spread.sum())


def draw_pieces(data: dict, networks: list[dict]) -> list[str]:
    """Which nodes of a piece can be used, how the fits grow, and errors by degree."""
    edges = network("torch-geometric")
    degree = np.bincount(edges[0])
    figure = plt.figure(figsize=(WIDTH, 2.75))

    axis = figure.add_axes([0.0, 0.1, 0.325, 0.8])
    nodes = data["example_pieces"][EXAMPLE_PIECE]
    rank = np.full(len(degree), -1)
    rank[nodes] = np.arange(len(nodes))
    links = rank[edges]
    links = links[:, (links >= 0).all(axis=0)]
    known = np.bincount(links[0], minlength=len(nodes))
    missing = degree[nodes] - known
    places = data["piece_layout"]
    places = places - (places.max(0) + places.min(0)) / 2
    places = places / np.abs(places).max()
    blank(axis, 1.16)
    draw_links(axis, links, places, lw=0.7, alpha=1, color="#b0b0b0", rasterized=False)
    center = places.mean(axis=0)
    for place, lost in zip(places, missing, strict=True):
        if lost:
            middle = np.arctan2(*(place - center)[::-1])
            shown = min(lost, 24)
            width = min(2 * np.pi, 0.32 * shown)
            for turn in np.linspace(-width / 2, width / 2, shown, endpoint=shown < 20):
                way = np.array([np.cos(middle + turn), np.sin(middle + turn)])
                axis.plot(
                    *np.stack([place, place + 0.13 * way]).T,
                    color=INK,
                    lw=0.5,
                    zorder=1,
                )
    whole = missing == 0
    axis.scatter(*places[whole].T, s=22, color=SAFE, ec="white", lw=0.7, zorder=4)
    axis.scatter(*places[~whole].T, s=17, color="white", ec=INK, lw=0.8, zorder=3)
    figure.text(0.004, 0.945, "$\\bf{a}$   One recorded piece", fontsize=8)
    marks = [
        Line2D(
            [],
            [],
            marker="o",
            ls="",
            ms=5,
            color=SAFE,
            label=f"all neighbors recorded ({whole.sum()}): used",
        ),
        Line2D(
            [],
            [],
            marker="o",
            ls="",
            ms=4.5,
            mfc="white",
            mec=INK,
            label=f"some missing ({(~whole).sum()}): not used",
        ),
        Line2D([], [], color=INK, lw=0.8, label="link to a node that was not recorded"),
    ]
    figure.legend(
        handles=marks,
        loc="lower left",
        bbox_to_anchor=(-0.005, -0.03),
        fontsize=6.5,
        handletextpad=0.4,
        labelspacing=0.25,
        handlelength=1.2,
    )

    axis = figure.add_axes([0.418, 0.15, 0.222, 0.745])
    horizon = c.STEPS * c.SYSTEMS["swing"]
    limit = np.log(c.AMPLIFICATION_LIMIT) / horizon
    axis.axhspan(limit, 1e3, color=FAILED, alpha=0.07, lw=0)
    axis.axhline(limit, color=FAILED, lw=0.8)
    counts = {}
    for label, color in (("rate", RATE), ("dissipative", SAFE)):
        ends = []
        for key, weights in data.items():
            if not (key.startswith("rates_") and key.endswith(f"_{label}")):
                continue
            name = key.split("_")[1]
            top = next(
                r["largest_eigenvalue"]
                for r in networks
                if r["network"].split()[0] == name
            )
            grid = np.concatenate([[0], np.geomspace(1, top, 400)])
            own, pair = np.split(weights, 2, axis=1)
            roots = np.linalg.eigvals(own + grid[:, None, None] * pair)
            curve = roots.real.max(axis=1)
            ends.append(np.maximum.accumulate(curve)[-1])
            axis.plot(grid, curve, color=color, lw=1)
            axis.plot(
                grid[-1],
                curve[-1],
                "o",
                ms=3.4,
                color=color,
                mec="white",
                mew=0.4,
                clip_on=False,
                zorder=5,
            )
        counts[label] = sum(e > limit for e in ends)
    axis.set(
        xscale="log",
        xlim=(1, 2000),
        xlabel=r"Laplacian eigenvalue $\lambda$",
        ylabel="growth rate of the fastest mode",
    )
    axis.set_yscale("symlog", linthresh=0.1, linscale=0.7)
    axis.set_yticks(
        [-0.5, -0.1, 0, 0.1, 1, 10, 100],
        ["\u22120.5", "\u22120.1", "0", "0.1", "1", "10", "100"],
    )
    axis.set_xticks([1, 10, 100, 1000], ["1", "10", "100", "1000"])
    axis.set_ylim(-0.9, 200)
    axis.minorticks_off()
    axis.text(
        1.25,
        100,
        "amplified more\nthan tenfold\nin 20 steps",
        fontsize=6.5,
        color=FAILED,
        va="top",
        linespacing=1.15,
    )
    for height, color in ((0.42, RATE), (-0.255, SAFE)):
        axis.plot([1.25, 2.1], [height] * 2, color=color, lw=2)
    axis.text(
        2.5,
        0.3,
        f"rate:\n{counts['rate']} of 20 cross",
        fontsize=6.5,
        va="center",
        linespacing=1.15,
    )
    axis.text(
        2.5,
        -0.36,
        f"dissipative rate:\n{counts['dissipative']} of 20 cross",
        fontsize=6.5,
        va="center",
        linespacing=1.15,
    )
    figure.text(0.362, 0.945, "$\\bf{b}$   Swing: 20 local fits per model", fontsize=8)

    axis = figure.add_axes([0.735, 0.15, 0.192, 0.745])
    last = figure.add_axes([0.942, 0.15, 0.055, 0.745], sharey=axis)
    bins = np.array([1, 2, 3, 5, 9, 17, 33, 65, 129, 2000])
    stems = [
        k[: -len("degree")]
        for k in data
        if k.startswith("nodes_") and k.endswith("_degree")
    ]
    fitted = max(int(data[f"{stem}fitted"]) for stem in stems)
    shade_failure(axis, 1e3)
    shade_failure(last, 1e3)
    axis.axvspan(0.8, fitted, color=INK, alpha=0.07, lw=0)
    for spot, (label, color, name, marker) in enumerate(
        (
            ("exact", MUTED, "exact linearization", "X"),
            ("dissipative", SAFE, "dissipative rate", "D"),
        )
    ):
        spots, errors = [], []
        for start, stop in zip(bins[:-1], bins[1:], strict=True):
            groups, sizes = [], []
            for stem in stems:
                degree = data[f"{stem}degree"]
                inside = (degree >= start) & (degree < stop) & (degree < degree.max())
                if inside.any():
                    groups.append(group_error(data, stem, label, inside))
                    sizes.append(np.median(degree[inside]))
            spots.append(np.median(sizes))
            errors.append(np.percentile(groups, [0, 50, 100]))
        low, middle, high = np.array(errors).T
        axis.fill_between(spots, low, high, color=color, alpha=0.1, lw=0)
        for edge in (low, high):
            axis.plot(
                spots, edge, color=color, lw=0.6, ls="-" if spot else (0, (3, 1.5))
            )
        look = {"color": color, "marker": marker, "mec": "white", "mew": 0.5}
        axis.plot(spots, middle, ms=4.6, label=name, **look)
        hubs = []
        for stem in stems:
            hub = (
                np.arange(len(data[f"{stem}degree"])) == data[f"{stem}degree"].argmax()
            )
            hubs.append(group_error(data, stem, label, hub))
        low, middle, high = np.percentile(hubs, [0, 50, 100])
        last.plot([1 - spot] * 2, [low, high], color=color, lw=1)
        last.plot(1 - spot, middle, ms=5.5, **look)
    last.set(xlim=(-0.7, 1.7), xticks=[0.5], xticklabels=["largest\nhub"])
    last.tick_params(labelleft=False, left=False)
    last.spines["left"].set_visible(False)
    last.grid(axis="x", visible=False)
    axis.set(
        xscale="log",
        yscale="log",
        xlabel="neighbors of the node",
        ylim=(1e-3, 100),
        xlim=(0.8, 260),
        ylabel="relative squared error",
    )
    axis.set_xticks([1, 10, 100], ["1", "10", "100"])
    axis.set_yticks(
        [1e-3, 1e-2, 0.1, 1, 10, 100], ["0.001", "0.01", "0.1", "1", "10", "100"]
    )
    axis.minorticks_off()
    axis.text(0.9, 1.2e-3, "degrees in the fit", fontsize=6.3, color=MUTED, va="bottom")
    axis.legend(loc="upper left", fontsize=6.5, borderpad=0.1)
    figure.text(0.672, 0.945, "$\\bf{c}$   Swing: error by degree", fontsize=8)
    save(figure, "pieces")
    return [
        f"figure on pieces: complete {whole.sum()}, incomplete {(~whole).sum()}, fits that "
        f"amplify more than tenfold {counts}, largest fitted degree {fitted}"
    ]


SECTIONS = (
    (
        "isolated",
        "Pieces simulated\non their own",
        ("step", "implicit", "rate", "dissipative"),
    ),
    (
        "embedded",
        "Pieces recorded in\nthe whole network",
        ("step", "implicit", "rate", "dissipative"),
    ),
    (
        "embedded",
        "... fit only where all\nneighbors are known",
        ("local_step1", "local_implicit", "local_rate", "local_dissipative"),
    ),
    (
        "hidden hub",
        "... and the largest\nhub never recorded",
        ("local_step1", "local_implicit", "local_rate", "local_dissipative"),
    ),
)
SHORT = {
    "step": "step",
    "local_step1": "step",
    "implicit": "implicit step",
    "local_implicit": "implicit step",
    "rate": "rate",
    "local_rate": "rate",
    "dissipative": "dissipative rate",
    "local_dissipative": "dissipative rate",
}


def draw_networks(data: dict, rows: list[dict]) -> None:
    """Every median error on the real networks, below a drawing of each network."""
    names = ("torch", "sympy", "torch-geometric", "scipy", "IEEE")
    figure = plt.figure(figsize=(WIDTH, 4.55))
    left, right, top, bottom, gap = 0.255, 0.998, 0.735, 0.085, 0.008
    wide = (right - left - 4 * gap) / 5
    colors = LinearSegmentedColormap.from_list(
        "error",
        [
            (0, "#0e3d7e"),
            (0.25, "#2370cd"),
            (0.42, "#9dc8f7"),
            (0.4999, "#e8f1fb"),
            (0.5, "#fbd9d2"),
            (0.62, "#f08a75"),
            (0.8, "#dc3c3d"),
            (1, "#8e1418"),
        ],
    )
    norm = Normalize(-5, 5)
    space, line = 0.35, (top - bottom) / (16 + 3 * 0.35)
    for column, name in enumerate(names):
        x = left + column * (wide + gap)
        group = [r for r in rows if r["network"].split()[0] == name]
        edges = network(name)
        places, distance, _ = rings(edges, data[f"layout_{name}"])
        degree = np.bincount(edges[0])
        near = distance <= 1
        axis = figure.add_axes([x, 0.83, wide, 0.168])
        blank(axis, 1.03)
        busy = len(degree) > 500
        draw_links(
            axis, edges, places, alpha=0.05 if busy else 0.5, lw=0.2 if busy else 0.4
        )
        size = np.where(degree == degree.max(), 22, 380 / len(degree) + 1.2)
        axis.scatter(
            *places[~near].T,
            s=size[~near],
            color="#b9b9b9",
            lw=0,
            zorder=3,
            rasterized=True,
        )
        axis.scatter(
            *places[near].T, s=size[near], color=SAFE, lw=0, zorder=4, rasterized=True
        )
        label = "IEEE 118-bus" if name == "IEEE" else name
        figure.text(
            x + wide / 2, 0.803, label, ha="center", fontsize=7.5, fontweight="bold"
        )
        figure.text(
            x + wide / 2,
            0.754,
            f"{len(degree)} nodes\nhub with {degree.max()} links",
            ha="center",
            fontsize=6.5,
            color=MUTED,
            linespacing=1.15,
        )
        height = top
        for number, (setting, title, models) in enumerate(SECTIONS):
            cells = np.full((4, 5), np.nan)
            axis = figure.add_axes([x, height - 4 * line, wide, 4 * line])
            for k, model in enumerate(models):
                for m, system in enumerate(c.SYSTEMS):
                    errors = [
                        error_of(r, model)
                        for r in group
                        if (r["setting"], r["system"]) == (setting, system)
                        and (model == "step" or f"{model}_error" in r)
                    ]
                    if not errors:
                        continue
                    cells[k, m] = np.log10(np.clip(np.median(errors), 1e-9, 1e9))
                    lost = sum(e > 1 for e in errors)
                    if lost:
                        axis.text(
                            m,
                            k,
                            f"{lost}",
                            ha="center",
                            va="center",
                            fontsize=6,
                            color="white"
                            if cells[k, m] > 1.2 or cells[k, m] < -1.8
                            else INK,
                        )
            axis.imshow(cells, cmap=colors, norm=norm, aspect="auto")
            axis.set_xticks(np.arange(-0.5, 5), minor=True)
            axis.set_yticks(np.arange(-0.5, 4), minor=True)
            axis.grid(which="major", visible=False)
            axis.grid(which="minor", color="white", lw=1.2)
            axis.tick_params(which="both", length=0)
            axis.spines[:].set_visible(False)
            axis.set_xticks([])
            axis.set_yticks([])
            if column == 0:
                for k, model in enumerate(models):
                    axis.text(
                        -0.7, k, SHORT[model], ha="right", va="center", fontsize=6.8
                    )
                figure.text(
                    0.003,
                    height - 2 * line,
                    title,
                    va="center",
                    fontsize=7,
                    linespacing=1.25,
                )
            if number == 3:
                axis.set_xticks(
                    range(5), [LABELS[q][0] for q in c.SYSTEMS], fontsize=6.5
                )
            height -= (4 + space) * line
    figure.text(
        0.003,
        0.028,
        "D diffusion   K Kuramoto   R radiation   S swing   C circuit",
        fontsize=6.8,
        va="center",
    )
    bar = figure.add_axes([0.63, 0.024, 0.18, 0.014])
    scale = figure.colorbar(
        ScalarMappable(norm, colors),
        cax=bar,
        orientation="horizontal",
        ticks=[-4, -2, 0, 2, 5],
        extend="max",
        extendfrac=0.07,
    )
    bar.set_xticklabels(
        ["$10^{-4}$", "$10^{-2}$", "1", "$10^{2}$", "\u2265$10^{5}$"], fontsize=6.3
    )
    bar.tick_params(length=0, pad=1)
    scale.outline.set_visible(False)
    figure.text(0.62, 0.028, "median error", ha="right", va="center", fontsize=6.8)
    figure.text(0.838, 0.028, "number: fits failed (of 5)", va="center", fontsize=6.8)
    save(figure, "networks")


def draw_neural(data: dict, rows: list[dict], fine: list[dict]) -> list[str]:
    """Neural simulators against the largest degree, with the predicted limit."""
    figure = plt.figure(figsize=(WIDTH, 2.45))
    grid = figure.add_gridspec(
        1, 3, left=0.075, right=0.72, top=0.79, bottom=0.155, wspace=0.09
    )
    first = None
    looks = {
        "step": {"color": STEP, "label": "step", "marker": "o"},
        "step_unrolled": {
            "color": STEP,
            "label": "step, trained on five steps",
            "marker": "o",
            "ls": (0, (1, 1.3)),
        },
        "step_mean": {
            "color": MUTED,
            "label": "step, averaged messages",
            "marker": "v",
        },
        "rate_fixed": {
            "color": RATE,
            "label": "rate, two solver steps",
            "marker": "s",
            "ls": (0, (3, 1.5)),
        },
        "rate": {"color": RATE, "label": "rate", "marker": "s"},
    }
    for column, system in enumerate(("kuramoto", "radiation", "transport")):
        axis = figure.add_subplot(grid[column], sharey=first)
        first = first or axis
        shade_failure(axis, 1e3)
        limits = [
            r["critical_degree"]
            for r in fine
            if r["system"] == system and r["model"] == "step"
        ]
        if max(limits) < 600:
            axis.axvspan(min(limits), max(limits), color=INK, alpha=0.18, lw=0)
            axis.text(
                max(limits) * 1.07 if column == 0 else min(limits) * 0.94,
                16,
                "predicted limit",
                fontsize=6.5,
                ha="left" if column == 0 else "right",
                va="center",
            )
        else:
            axis.text(
                685,
                16,
                f"predicted limit: {min(limits):.0f} to {max(limits):.0f} \u2192",
                fontsize=6.5,
                ha="right",
                va="center",
            )
        for model, look in looks.items():
            source = fine if any(r["model"] == model for r in fine) else rows
            some = [
                r
                for r in source
                if (r["system"], r["family"], r["model"]) == (system, "hubs-2.1", model)
            ]
            for seed in range(5):
                line = sorted(
                    (r["largest_degree"], r["error"]) for r in some if r["seed"] == seed
                )
                axis.plot(*np.array(line).T, color=look["color"], lw=0.4, alpha=0.4)
            sizes = sorted({r["nodes"] for r in some})
            spots = [
                np.median([r["largest_degree"] for r in some if r["nodes"] == n])
                for n in sizes
            ]
            middle = [
                median([r["error"] for r in some if r["nodes"] == n]) for n in sizes
            ]
            hollow = (
                {"mfc": "white", "mec": look["color"]}
                if "ls" in look
                else {"mec": "white"}
            )
            axis.plot(spots, middle, ms=3.6, mew=0.6, **hollow, **look)
        axis.set(
            xscale="log",
            yscale="log",
            xlim=(18, 720),
            ylim=(5e-5, 40),
            xlabel="largest degree",
        )
        axis.set_xticks([20, 50, 100, 200, 400], ["20", "50", "100", "200", "400"])
        axis.set_yticks(
            [1e-4, 1e-3, 1e-2, 0.1, 1, 10],
            ["$10^{-4}$", "$10^{-3}$", "$10^{-2}$", "0.1", "1", "10"],
        )
        axis.minorticks_off()
        axis.tick_params(labelleft=column == 0)
        heading(axis, "abc"[column], LABELS[system])
    first.set_ylabel("relative squared error")
    handles, labels = first.get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="upper left",
        ncols=5,
        bbox_to_anchor=(0.0, 1.0),
        borderaxespad=0.2,
        fontsize=6.8,
        columnspacing=1.3,
        handlelength=2.2,
        handletextpad=0.5,
    )

    axis = figure.add_axes([0.803, 0.155, 0.19, 0.635])
    state, error = data["neural_state"], data["neural_error"] / data["neural_spread"]
    outside = state > 1
    for group, color in ((~outside, RATE), (outside, INK)):
        axis.scatter(
            state[group],
            error[group],
            s=3,
            color=color,
            lw=0,
            alpha=0.5,
            rasterized=True,
        )
    axis.axvspan(state.min() * 0.7, 1, color=INK, alpha=0.07, lw=0)
    axis.set(
        xscale="log",
        yscale="log",
        xlim=(state.min() * 0.7, state.max() * 1.3),
        ylim=(1e-9, 1e2),
        xlabel="largest state / training range",
        ylabel="error of the node",
    )
    axis.set_xticks([0.1, 1, 10], ["0.1", "1", "10"])
    axis.set_yticks(
        [1e-8, 1e-6, 1e-4, 1e-2, 1],
        ["$10^{-8}$", "$10^{-6}$", "$10^{-4}$", "$10^{-2}$", "1"],
    )
    axis.minorticks_off()
    share = error[outside].sum() / error.sum()
    axis.text(
        1.25,
        1.5e-9,
        f"unseen\nstates:\n{outside.mean():.0%} of\nnodes,\n{share:.0%} of\nthe error",
        fontsize=6.3,
        va="bottom",
        linespacing=1.15,
    )
    axis.yaxis.labelpad = 1
    heading(axis, "d", "Transport, by node")
    said = [
        f"figure on neural simulators: {outside.sum()} of {len(state)} nodes outside, "
        f"{share:.1%} of the error"
    ]
    save(figure, "neural")
    return said
