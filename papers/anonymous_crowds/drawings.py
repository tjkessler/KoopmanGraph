"""The figures of the paper. ``make_figures.py`` calls :func:`draw_all`.

Colors and markers have one meaning in all figures. Orange circles are fits to two counts,
violet squares fits to three counts with an assumed density, and green diamonds the joint fit.
Black is the truth or a prediction. Blue shades show people; red and blue show fewer and more
people than expected. Olive is a pace that is too slow, and magenta one that is too fast. Open
markers and gray bands show fits that ended at a limit of the search.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Rectangle

HERE = Path(__file__).parent
STUDY = HERE.parents[1] / "benchmarks" / "anonymous_crowds"
WIDTH = 6.5
INK, MUTED, FAINT, GRID, PALE = "#1b1c22", "#5a5d66", "#b3b6bd", "#e8e9ed", "#f5f5f7"
TWO, THREE, JOINT = "#ef8229", "#8a5fd3", "#00694f"
MARK = {"two": "o", "three_flat": "s", "joint": "D"}
WALL = "#2c2e36"
PEOPLE = LinearSegmentedColormap.from_list(
    "people", ["#f5f8fc", "#c9daee", "#8fb4db", "#4c80ba", "#2a4f8c", "#131f47"]
)
SIGNED = LinearSegmentedColormap.from_list(
    "signed",
    ["#8e1b33", "#cf5a68", "#efb9bd", "#f4f4f5", "#b3cbe6", "#4c80ba", "#1b3a70"],
)
PACE = LinearSegmentedColormap.from_list(
    "pace",
    ["#4f5a00", "#8f9a1e", "#d3d99a", "#f3f3f4", "#efbcd9", "#cf4f98", "#7f0b54"],
)
for ramp in (PEOPLE, SIGNED, PACE):
    ramp.set_bad(WALL)
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "stixsans",
        "font.size": 7,
        "axes.titlesize": 8,
        "axes.titlelocation": "left",
        "axes.titlepad": 5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": FAINT,
        "axes.linewidth": 0.7,
        "axes.labelcolor": INK,
        "axes.labelsize": 7.5,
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
        "lines.linewidth": 1.5,
        "lines.solid_capstyle": "round",
        "pdf.fonttype": 42,
    }
)


# --- Records and small helpers ----------------------------------------------------------


def load(name: str) -> list[dict]:
    """Read a record."""
    return json.loads((STUDY / f"results_{name}.json").read_text())


def pick(rows: list[dict], **want) -> list[dict]:
    """Rows with the given values."""
    return [r for r in rows if all(r[k] == v for k, v in want.items())]


def spread(rows: list[dict], name: str) -> tuple[float, float, float]:
    """Median and quartiles."""
    return tuple(np.quantile([r[name] for r in rows], (0.5, 0.25, 0.75)))


def save(figure: plt.Figure, name: str) -> None:
    """Write one figure."""
    figure.savefig(HERE / "figures" / f"{name}.pdf")
    figure.savefig(HERE / "figures" / f"{name}.png", dpi=220)
    plt.close(figure)


def inches(figure: plt.Figure, x: float, y: float, w: float, h: float) -> plt.Axes:
    """Axes at a place in inches, measured from the upper left corner of the figure."""
    width, height = figure.get_size_inches()
    return figure.add_axes([x / width, 1 - (y + h) / height, w / width, h / height])


def write(figure: plt.Figure, x: float, y: float, text: str, **how) -> None:
    """Text at a place in inches, measured from the upper left corner of the figure."""
    width, height = figure.get_size_inches()
    figure.text(x / width, 1 - y / height, text, **({"va": "baseline"} | how))


def heading(figure: plt.Figure, x: float, y: float, letter: str, text: str) -> None:
    """Letter and title of a panel."""
    write(figure, x, y, letter, fontsize=9, fontweight="bold")
    write(figure, x + 0.15, y, text, fontsize=8)


def arrow(figure: plt.Figure, start: tuple, end: tuple, **how) -> None:
    """Arrow between two places in inches."""
    width, height = figure.get_size_inches()
    ends = [(x / width, 1 - y / height) for x, y in (start, end)]
    style = {"color": MUTED, "lw": 0.9, "arrowstyle": "-|>", "mutation_scale": 7}
    figure.add_artist(
        FancyArrowPatch(
            *ends, transform=figure.transFigure, shrinkA=0, shrinkB=0, **(style | how)
        )
    )


def hall(axis: plt.Axes, values=None, *, frame: str = FAINT, lw: float = 0.7, **how):
    """Map of the hall with its wall. ``values``: 20 by 20 cells, the first index is x."""
    image = None
    if values is not None:
        image = axis.imshow(
            np.asarray(values).T,
            origin="lower",
            extent=(0, 10, 0, 10),
            interpolation="nearest",
            **how,
        )
    for low in (0, 6):
        axis.add_patch(Rectangle((5, low), 0.5, 4, color=WALL, lw=0, zorder=4))
    axis.set(xlim=(0, 10), ylim=(0, 10), xticks=[], yticks=[], aspect="equal")
    axis.grid(False)
    for side in axis.spines.values():
        side.set(visible=True, color=frame, linewidth=lw)
        side.set_zorder(5)
    return image


def limit_band(axis: plt.Axes, low: float, high: float, text: str = "", x: float = 0.5):
    """Gray band for fits that found no maximum inside the search."""
    axis.axhspan(low, high, color="#e9eaee", lw=0, zorder=0.5)
    if text:
        axis.text(
            x,
            (low * high) ** 0.5,
            text,
            transform=axis.get_yaxis_transform(),
            fontsize=6.5,
            color=MUTED,
            ha="center",
            va="center",
            zorder=1,
        )


def dots(axis: plt.Axes, x, y, name: str, color: str, size: float = 14, **how) -> None:
    """Markers of one estimator; those at a limit of the search are open."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ends = (y < 0.0801) | (y > 31.9)
    for some, face, edge in ((~ends, color, "white"), (ends, "white", color)):
        axis.scatter(
            x[some],
            y[some],
            **(
                {"s": size, "marker": MARK[name], "color": face, "edgecolor": edge}
                | {"lw": 0.45 if face == color else 0.9, "zorder": 5}
                | how
            ),
        )


def pace_axis(axis: plt.Axes, low: float, high: float, *, label: bool = True) -> None:
    """Logarithmic axis of the fitted pace; the true pace is a line."""
    axis.set_yscale("log")
    axis.set_ylim(low, high)
    ticks = [t for t in (0.1, 0.25, 0.5, 1, 2, 4, 8, 16, 32) if low <= t <= high]
    axis.set_yticks(ticks, [f"{t:g}" for t in ticks])
    axis.minorticks_off()
    axis.axhline(1, color=INK, lw=0.9, zorder=2)
    if label:
        axis.set_ylabel("fitted / true pace")


def size_axis(axis: plt.Axes, ticks: tuple, low: float, high: float) -> None:
    """Logarithmic axis of the number of people."""
    names = {1e3: "1,000", 1e4: "10,000", 1e5: "100,000", 1e6: "1 million"}
    names |= {1e7: "10 million", 3e7: "30 million"}
    axis.set_xscale("log")
    axis.set_xlim(low, high)
    axis.set_xticks(ticks, [names[t] for t in ticks])
    axis.minorticks_off()


def tag(axis: plt.Axes, x: float, y: float, text: str, **how) -> None:
    """Small label on a white ground."""
    how = {"fontsize": 6.8, "va": "center", "zorder": 9} | how
    ground = {"facecolor": "white", "edgecolor": "none", "pad": 0.8, "alpha": 0.85}
    axis.text(x, y, text, bbox=ground, **how)


NOTE = {"fontsize": 6.8}
LEAD = {"arrowstyle": "-", "lw": 0.6, "color": MUTED, "shrinkA": 1, "shrinkB": 1}


# --- Figure 1: the problem --------------------------------------------------------------


def inside(values: np.ndarray, share: float) -> float:
    """Level above which the given share of a density lies."""
    ranked = np.sort(values[np.isfinite(values)])[::-1]
    return ranked[np.searchsorted(np.cumsum(ranked), share * ranked.sum())]


def draw_overview(data) -> None:
    """Hidden movement, two equal counts, a pace that falls, and forecasts that fail."""
    size, gap, left = 1.36, 0.1, 0.02
    figure = plt.figure(figsize=(WIDTH, 4.24))
    column = [left + k * (size + gap) for k in range(3)]
    last = column[2] + size + 0.6
    rows = (0.42, 2.5)
    blocked = data["blocked"]

    heading(
        figure,
        left,
        0.16,
        "a",
        "Everybody moves, but the anonymous counts hardly change",
    )
    axis = inches(figure, column[0], rows[0], size, size)
    walks = data["paths_walks"][:420]
    trail = LinearSegmentedColormap.from_list("trail", ["#dfe8f3", "#4c80ba"])
    parts = np.stack([walks[:, :-1], walks[:, 1:]], 2)
    age = np.broadcast_to(np.linspace(0, 1, parts.shape[1]), parts.shape[:2])
    axis.add_collection(
        LineCollection(
            parts.reshape(-1, 2, 2), array=age.ravel(), cmap=trail, lw=0.6, zorder=1
        )
    )
    axis.scatter(*walks[:, -1].T, s=3.4, color="#2a4f8c", lw=0, zorder=2)
    far = np.linalg.norm(walks[:, -1] - walks[:, 0], axis=1)
    whole = (walks[..., 0].min(1) > 0.5) & (walks[..., 0].max(1) < 4.7)
    typical = whole & (np.abs(far / np.median(far) - 1) < 0.08)
    low, high = (
        np.flatnonzero(typical & (walks[:, 0, 1] < 5) == side) for side in (True, False)
    )
    high = np.array([k for k in high if typical[k]])
    for one in walks[[low[0], high[0]]]:
        axis.plot(*one.T, color="white", lw=2.4, zorder=2.5)
        axis.plot(*one.T, color=INK, lw=0.8, zorder=3)
        axis.scatter(*one[-1], s=9, color=INK, zorder=3.2, lw=0.5, edgecolor="white")
    hall(axis)
    counts = np.where(blocked, np.nan, data["counts"][:2])
    top = np.nanmax(counts)
    for k, x in enumerate(column[1:]):
        axis = inches(figure, x, rows[0], size, size)
        image = hall(axis, np.sqrt(counts[k]), cmap=PEOPLE, vmin=0, vmax=np.sqrt(top))
    for x, text in zip(
        column, ("what happens (hidden)", "first count", "second count"), strict=True
    ):
        write(figure, x, rows[0] - 0.05, text, fontsize=7, color=MUTED)
    scale = inches(figure, column[1] + 0.92, rows[0] + size + 0.07, size, 0.055)
    bar = figure.colorbar(image, cax=scale, orientation="horizontal")
    bar.set_ticks([0, 10, 20, 30], labels=["0", "100", "400", "900"])
    bar.outline.set_visible(False)
    scale.tick_params(length=0, pad=1.5, labelsize=6.5)
    write(
        figure,
        column[1] + 0.86,
        rows[0] + size + 0.12,
        "people per cell",
        fontsize=6.8,
        color=MUTED,
        ha="right",
    )

    axis = inches(figure, last, rows[0], WIDTH - last - 0.1, size)
    laws = pick(load("laws"), law=1, pattern="center", strength=1.5, lag=1.0)
    laws = [r for r in laws if r["people"] <= 1e6]
    sizes = np.array([r["people"] for r in laws])
    fits = np.array([np.quantile(r["fits"], (0.5, 0.05, 0.95)) for r in laws])
    axis.fill_between(sizes, fits[:, 1], fits[:, 2], color=TWO, alpha=0.25, lw=0)
    axis.plot(sizes, fits[:, 0], color=TWO)
    dots(axis, sizes, fits[:, 0], "two", TWO, 18)
    here = np.flatnonzero(sizes == 100_000)[0]
    axis.annotate(
        "crowd in a",
        (sizes[here], fits[here, 0] * 1.08),
        (1.7e5, 0.5),
        ha="center",
        arrowprops=LEAD | {"shrinkB": 3},
        **NOTE,
    )
    pace_axis(axis, 0.066, 1.45)
    limit_band(axis, 0.066, 0.08, "limit of the search", 0.4)
    axis.text(3e3, 1.09, "true pace", **NOTE)
    size_axis(axis, (1e4, 1e6), 2.4e3, 1.5e6)
    axis.set_xticklabels(["10,000", "1 million"])
    axis.set_xlabel("people counted")
    heading(figure, last - 0.5, 0.16, "b", "More people, more wrong")

    kinds = (
        ("true", "true motion", "pace 1", INK),
        ("two", "fit to two counts", "pace 0.19", TWO),
        ("three", "fit to three counts", "pace 0.84", JOINT),
    )
    later = {k: np.where(blocked, np.nan, data[f"later_{k}"]) for k, *_ in kinds}
    top = max(np.nanmax(v) for v in later.values())
    middle = (np.arange(20) + 0.5) / 2
    heading(
        figure,
        left,
        rows[1] - 0.26,
        "c",
        "Forecast for a group from the corner, 8 time units later",
    )
    for x, (kind, title, pace, color) in zip(column, kinds, strict=True):
        assert abs(float(pace.split()[1]) - data[f"pace_{kind}"]) < 0.005
        axis = inches(figure, x, rows[1], size, size)
        hall(axis, np.sqrt(later[kind] / top), cmap=PEOPLE, vmin=0, vmax=1)
        axis.contour(
            middle,
            middle,
            np.nan_to_num(later[kind]).T,
            levels=[inside(later[kind], 0.9)],
            colors=[color],
            linewidths=1.6,
            zorder=3,
        )
        axis.plot([0, 2, 2], [2, 2, 0], color="white", lw=0.9, ls=(0, (2, 1.4)))
        axis.add_patch(Rectangle((9, 9), 1, 1, fc="white", ec=INK, lw=0.8, zorder=6))
        axis.text(8.8, 9.45, "exit", ha="right", va="center", **NOTE)
        axis.text(9.7, 0.45, pace, ha="right", fontsize=7.5, fontweight="bold")
        write(figure, x, rows[1] - 0.05, title, fontsize=7, color=MUTED)
    axis = figure.axes[-3]
    axis.text(1.0, 1.0, "start", ha="center", va="center", color="white", **NOTE)
    axis.annotate(
        "holds 90%\nof the group",
        (2.9, 4.05),
        (2.9, 7.6),
        ha="center",
        va="center",
        arrowprops=LEAD,
        **NOTE,
    )

    heading(figure, last - 0.5, rows[1] - 0.26, "d", "Mean time to the exit")
    beliefs = {
        "true": data["recovered_1.5_true"],
        "two": np.full((20, 20), 1 / 384),
        "three": data["steady"],
    }
    most = np.nanmax(beliefs["true"])
    small = 0.37
    axis = inches(figure, last, rows[1], WIDTH - last - 0.1, size)
    for k, (kind, _, _, color) in enumerate(kinds):
        time = float(data[f"time_{kind}"])
        axis.barh(-k - 0.12, time, height=0.36, color=color, lw=0)
        wide = time > 3000
        axis.text(
            time - 110 if wide else time + 110,
            -k - 0.13,
            f"{time:,.0f}",
            ha="right" if wide else "left",
            va="center",
            fontsize=7.5,
            fontweight="bold",
        )
        axis.text(
            60,
            -k + 0.14,
            ("true motion", "two counts", "three counts")[k],
            va="bottom",
            **NOTE,
        )
        place = inches(
            figure, last - 0.47, rows[1] + 0.045 + k * size / 3, small, small
        )
        hall(
            place,
            np.sqrt(np.where(blocked, np.nan, beliefs[kind]) / most),
            cmap=PEOPLE,
            vmin=0,
            vmax=1,
            frame=color,
            lw=1.0,
        )
    axis.set(xlim=(0, 4250), ylim=(-2.5, 0.5), yticks=[], xlabel="time units")
    axis.set_xticks([0, 2000, 4000], ["0", "2,000", "4,000"])
    axis.grid(axis="y", visible=False)
    write(
        figure,
        last - 0.49,
        rows[1] - 0.05,
        "assumed or estimated steady density",
        fontsize=6.8,
        color=MUTED,
    )
    save(figure, "overview")


# --- Figure 2: why larger crowds mislead ------------------------------------------------


def draw_mechanism(data) -> None:
    """A fixed amount of information against an error that grows with the crowd."""
    figure = plt.figure(figsize=(WIDTH, 2.42))
    top, tall = 0.36, 1.68
    paces, cost = data["law_paces"], data["law_mismatch"]
    known = data["law_information"]
    shades = {
        1000: "#f8c79b",
        10_000: "#f2a05c",
        100_000: "#d8690f",
        1_000_000: "#8a3d02",
    }
    names = {
        1000: "1,000",
        10_000: "10,000",
        100_000: "100,000",
        1_000_000: "1 million",
    }

    axis = inches(figure, 0.42, top, 1.66, tall)
    axis.plot([1, 1], [-24, 10], color=INK, lw=0.9)
    axis.plot(
        paces,
        np.where(known > -20, known, np.nan),
        color=INK,
        lw=2.2,
        ls=(0, (4, 1.6)),
        zorder=4,
    )
    for people, color in shades.items():
        curve = people * cost
        axis.plot(paces, np.where(curve > -24, curve, np.nan), color=color, zorder=3)
        end = min(np.interp(24, -curve, paces), 5.6)
        axis.text(
            end,
            -24.7 if end < 5 else -17.2,
            names[people],
            ha="center",
            va="top",
            **NOTE,
        )
    axis.set_xscale("log")
    axis.set(xlim=(0.08, 9), ylim=(-33.5, 9), xlabel="pace of the model / true pace")
    axis.set_xticks([0.1, 0.25, 1, 4], ["0.1", "0.25", "1", "4"])
    axis.minorticks_off()
    axis.set_yticks([0, -10, -20])
    axis.set_ylabel("log-likelihood", labelpad=0)
    axis.text(
        0.87, 4.6, "information,\nsame for any crowd", ha="right", va="center", **NOTE
    )
    axis.text(
        0.85,
        -31,
        "cost of the wrong density, by people",
        ha="center",
        va="center",
        **NOTE,
    )
    heading(figure, 0.02, 0.17, "a", "Two terms compete")

    axis = inches(figure, 2.34, top, 1.62, tall)
    for level, (people, color) in enumerate(reversed(shades.items())):
        total = people * cost + known
        shape = np.exp(total - total.max())
        axis.fill_between(paces, level, level + 0.84 * shape, color=color, lw=0)
        axis.plot(paces, np.full(len(paces), level), color=FAINT, lw=0.6)
        axis.text(8.6, level + 0.1, names[people], ha="right", **NOTE)
        best = paces[total.argmax()]
        left = paces[np.flatnonzero(shape > 0.3)[0]]
        axis.text(
            left * 0.93,
            level + 0.45,
            f"{best:.2f}",
            ha="right",
            va="center",
            fontsize=7.5,
            fontweight="bold",
        )
    axis.axvline(1, color=INK, lw=0.9, zorder=6)
    axis.text(1.1, 4.08, "true pace", va="center", **NOTE)
    axis.text(8.6, 3.5, "people:", ha="right", color=MUTED, **NOTE)
    axis.set_xscale("log")
    axis.set(
        xlim=(0.08, 9),
        ylim=(-0.05, 4.25),
        yticks=[],
        xlabel="pace of the model / true pace",
    )
    axis.set_xticks([0.1, 0.25, 1, 4], ["0.1", "0.25", "1", "4"])
    axis.minorticks_off()
    axis.spines["left"].set_visible(False)
    heading(figure, 2.26, 0.17, "b", "Sharper, and farther away")

    axis = inches(figure, 4.68, top, 1.76, tall)
    lags, critical = data["law_lags"], data["law_critical"]
    seen, sharp = data["law_noticed"], data["law_noticed_slow"]
    low, high = 100, 2e6
    axis.fill_between(lags, low, critical, color="#eef0f4", lw=0)
    axis.fill_between(lags, np.maximum(critical, seen), high, color="#fbdcbf", lw=0)
    axis.fill_between(
        lags, critical, seen, where=critical < seen, color=TWO, lw=0, interpolate=True
    )
    axis.fill_between(
        lags,
        critical,
        sharp,
        where=critical < sharp,
        color="#8a3d02",
        lw=0,
        interpolate=True,
    )
    axis.plot(lags, critical, color=INK, lw=1.8)
    axis.axhline(seen[0], color=INK, lw=0.9, ls=(0, (4, 2)))
    axis.axhline(sharp[0], color=INK, lw=0.8, ls=(0, (1, 1.6)))
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set(
        xlim=(lags[0], lags[-1]), ylim=(low, high), xlabel="time between the counts"
    )
    axis.set_xticks([0.25, 1, 4, 10], ["0.25", "1", "4", "10"])
    axis.set_yticks(
        [1e2, 1e3, 1e4, 1e5, 1e6], ["100", "1,000", "10,000", "100,000", "1 million"]
    )
    axis.set_ylabel("people counted", labelpad=0)
    axis.minorticks_off()
    axis.grid(False)
    axis.text(
        9.4,
        3.2e5,
        "bias dominates\nand can be noticed",
        ha="right",
        va="center",
        **NOTE,
    )
    axis.annotate(
        "missed by the\ntest of all cells",
        (4.6, 3.2e3),
        (9.4, 1.75e4),
        ha="right",
        va="center",
        arrowprops=LEAD,
        **NOTE,
    )
    axis.annotate(
        "missed\nby both",
        (8.3, 640),
        (4.1, 235),
        ha="center",
        va="center",
        arrowprops=LEAD,
        **NOTE,
    )
    axis.text(0.22, 190, "noise dominates", va="center", **NOTE)
    axis.text(0.22, seen[0] * 0.92, "test of all cells", va="top", **NOTE)
    axis.text(0.22, sharp[0] * 0.92, "test of wide patterns", va="top", **NOTE)
    axis.text(0.52, 2.6e5, "$N^*$", fontsize=8.5)
    heading(figure, 4.12, 0.17, "c", "The trap can be invisible")
    save(figure, "mechanism")


# --- Figure 3: two exact counts fit any pace, three do not ------------------------------


def draw_identify(data) -> None:
    """Counts in a corridor, densities for every pace, and what the third count decides."""
    figure = plt.figure(figsize=(WIDTH, 3.86))
    wide, tall = 2.72, 1.2
    x, paces = data["line_x"], data["line_paces"]
    left, right, upper, lower = 0.42, 3.72, 0.34, 2.24
    colors = [
        INK if abs(np.log2(p)) < 1e-9 else PACE(0.5 + np.log2(p) / 4) for p in paces
    ]
    gain, loss = "#b3cbe6", "#f0c3c6"

    axis = inches(figure, left, upper, wide, tall)
    first, second, third = (
        100 * data[f"line_{n}"] for n in ("first", "second", "third")
    )
    axis.fill_between(
        x, first, third, where=first > third, color=loss, lw=0, interpolate=True
    )
    axis.fill_between(
        x, first, third, where=first < third, color=gain, lw=0, interpolate=True
    )
    for values, color in ((first, "#8fb4db"), (second, "#4c80ba"), (third, "#131f47")):
        axis.plot(x, values, color=color)
    axis.set(
        xlim=(0, 10),
        ylim=(0, 5.6),
        xlabel="place in the corridor",
        ylabel="people per cell (%)",
    )
    for at, values, place, text in (
        (3.0, first, (3.0, 4.35), "first count"),
        (3.45, second, (4.5, 3.75), "second"),
        (1.55, third, (0.75, 3.2), "third"),
    ):
        axis.annotate(
            text,
            (at, np.interp(at, x, values)),
            place,
            ha="center",
            arrowprops=LEAD,
            **NOTE,
        )
    axis.text(6.5, 5.0, "where people gather", ha="center", **NOTE)
    axis.annotate(
        "extra people\nspread out",
        (3.0, 2.55),
        (3.0, 0.75),
        ha="center",
        va="center",
        arrowprops=LEAD,
        **NOTE,
    )
    heading(figure, 0.02, 0.17, "a", "Three exact counts of one crowd")

    axis = inches(figure, right, upper, wide - 0.6, tall)
    for k in sorted(range(len(paces)), key=lambda k: -abs(k - len(paces) // 2)):
        true = colors[k] == INK
        axis.plot(
            x,
            100 * data[f"line_steady_{k}"],
            color=colors[k],
            lw=2.0 if true else 1.0,
            zorder=5 if true else 3,
        )
    axis.set(
        xlim=(0, 10),
        ylim=(0, 7.4),
        xlabel="place in the corridor",
        ylabel="steady density (%)",
    )
    bar = inches(figure, right + wide - 0.48, upper + 0.08, 0.09, tall - 0.16)
    bar.imshow(
        np.arange(len(paces))[:, None],
        cmap=ListedColormap(colors),
        aspect="auto",
        origin="lower",
        extent=(0, 1, -2.125, 2.125),
    )
    bar.set(xticks=[], ylim=(-2.125, 2.125))
    bar.set_yticks([-2, -1, 0, 1, 2], ["1/4", "1/2", "1", "2", "4"])
    bar.yaxis.tick_right()
    bar.tick_params(length=0, pad=2)
    bar.grid(False)
    for side in bar.spines.values():
        side.set_visible(False)
    write(
        figure,
        right + wide - 0.12,
        upper + tall / 2,
        "assumed pace",
        fontsize=7,
        rotation=90,
        va="center",
    )
    heading(figure, 3.36, 0.17, "b", "A steady density for every pace")

    axis = inches(figure, left, lower, wide, tall)
    place, change = data["nodal_x"], 100 * data["nodal_change"] * (x[1] - x[0])
    axis.fill_between(place, 0, change, where=change > 0, color=gain, lw=0)
    axis.fill_between(place, 0, change, where=change < 0, color=loss, lw=0)
    axis.plot(place, change, color=INK, lw=1.2)
    axis.axhline(0, color=INK, lw=0.7)
    main = data["nodal_flows"] > 0.05 * data["nodal_flows"].max()
    for node, side in zip(data["nodal_nodes"][main], (1, -1), strict=True):
        axis.plot([node] * 2, [-1.12, 0.6], color=INK, lw=0.7, ls=(0, (1, 2)))
        axis.annotate(
            "",
            (node + 0.55 * side, 0),
            (node - 0.55 * side, 0),
            arrowprops={
                "arrowstyle": "-|>",
                "lw": 1.6,
                "color": INK,
                "mutation_scale": 9,
            },
            zorder=6,
        )
    axis.set(
        xlim=(0, 10),
        ylim=(-1.17, 0.66),
        xlabel="place in the corridor",
        ylabel="change per cell (%)",
    )
    axis.annotate(
        "people\nleave",
        (2.62, -0.66),
        (1.0, -0.8),
        ha="center",
        va="center",
        arrowprops=LEAD,
        **NOTE,
    )
    axis.annotate(
        "people arrive", (4.6, 0.33), (6.3, 0.45), va="center", arrowprops=LEAD, **NOTE
    )
    axis.text(
        4.25,
        -0.64,
        "On these lines the change is zero, and\nthe flow across them does not depend\non where people are attracted to.",
        va="center",
        **NOTE,
    )
    heading(figure, 0.02, lower - 0.17, "c", "Why a third count helps")

    axis = inches(figure, right, lower, wide, tall)
    off = 100 * np.array([float(data[f"line_off_{k}"]) for k in range(len(paces))])
    axis.plot(paces, off, color=FAINT, lw=1.2, zorder=2)
    axis.scatter(paces, off, c=colors, s=20, lw=0.5, edgecolor="white", zorder=4)
    axis.axhline(0, color=INK, lw=0.7, zorder=1)
    axis.scatter(
        paces, np.zeros(len(paces)), s=11, fc="white", ec=MUTED, lw=0.8, zorder=3
    )
    axis.text(
        4.0,
        -0.13,
        "second count: every pace fits exactly",
        ha="right",
        va="center",
        **NOTE,
    )
    axis.text(
        1.0,
        0.86,
        "third count: only\nthe true pace fits",
        ha="center",
        va="center",
        **NOTE,
    )
    axis.set_xscale("log")
    axis.set_xticks([0.25, 0.5, 1, 2, 4], ["1/4", "1/2", "1", "2", "4"])
    axis.minorticks_off()
    axis.set(
        xlim=(0.23, 4.35),
        ylim=(-0.24, 1.18),
        xlabel="assumed / true pace",
        ylabel="misplaced people (%)",
    )
    axis.set_yticks([0, 0.5, 1])
    heading(figure, 3.36, lower - 0.17, "d", "The third count decides")
    save(figure, "identify")


# --- Figure 4: how the joint fit separates pace and density -----------------------------


def draw_contrast(data) -> None:
    """Two forecast errors, their difference, and their sum."""
    figure = plt.figure(figsize=(WIDTH, 3.5))
    counts = np.where(data["blocked"], np.nan, data["counts"])
    top = np.nanmax(counts)
    small, middle, large = 0.8, 1.0, 1.16
    ys = [0.42 + k * (small + 0.14) for k in range(3)]
    heading(figure, 0.02, 0.17, "a", "Three counts")
    for k, y in enumerate(ys):
        axis = inches(figure, 0.2, y, small, small)
        hall(axis, np.sqrt(counts[k] / top), cmap=PEOPLE, vmin=0, vmax=1)
        write(
            figure,
            0.15,
            y + small / 2,
            ("first", "second", "third")[k],
            fontsize=7,
            color=MUTED,
            rotation=90,
            ha="right",
            va="center",
        )
    how = {"cmap": SIGNED, "vmin": -8, "vmax": 8}
    x = 1.5
    heading(figure, x - 0.12, 0.17, "b", "Two errors")
    for k, y in enumerate((0.72, 2.0)):
        axis = inches(figure, x, y, middle, middle)
        image = hall(axis, data["errors_maps"][k], **how)
        for source in (k, k + 1):
            arrow(
                figure,
                (0.2 + small + 0.05, ys[source] + small / 2),
                (x - 0.05, y + middle / 2),
                lw=0.8,
            )
        write(
            figure,
            x,
            y - 0.05,
            ("second \u2212 forecast", "third \u2212 forecast")[k],
            fontsize=7,
            color=MUTED,
        )
    scale = inches(figure, x, 3.13, middle, 0.06)
    bar = figure.colorbar(image, cax=scale, orientation="horizontal", extend="both")
    bar.set_ticks([-8, 0, 8], labels=["\u22128", "0", "8"])
    bar.outline.set_visible(False)
    scale.tick_params(length=0, pad=1.5)
    write(
        figure,
        x + middle / 2,
        3.45,
        "standard deviations",
        fontsize=6.8,
        color=MUTED,
        ha="center",
    )
    x = 3.06
    heading(figure, x - 0.12, 0.17, "c", "Cancels, or stays")
    for k, y in enumerate((0.55, 2.13)):
        axis = inches(figure, x, y, large, large)
        hall(axis, data["errors_maps"][2 + k], frame=JOINT, lw=1.3, **how)
        for source in (0.72, 2.0):
            arrow(
                figure,
                (1.5 + middle + 0.05, source + middle / 2),
                (x - 0.05, y + large / 2),
                lw=0.8,
            )
        write(
            figure,
            x,
            y - 0.05,
            ("difference: only noise", "sum: the pattern")[k],
            fontsize=7,
            color=MUTED,
        )
        write(
            figure,
            x - 0.17,
            y + large / 2 + (-0.2 if k == 0 else 0.3),
            ("\u2212", "+")[k],
            fontsize=12,
            ha="center",
            va="center",
            fontweight="bold",
        )

    x = 4.96
    heading(figure, x - 0.42, 0.17, "d", "The noise gives the pace")
    axis = inches(figure, x, 0.42, WIDTH - x - 0.06, 1.13)
    decay = data["errors_decay"]
    edges = np.array([0, 10, 30, 70, 150, 383])
    grid = np.exp(np.linspace(np.log(0.012), np.log(8), 200))
    s = np.exp(-grid)
    colors = (PACE(0.1), INK, PACE(0.9))
    for k, (pace, color) in enumerate(
        zip(data["errors_ratio_paces"], colors, strict=True)
    ):
        q = np.exp(-pace * grid)
        size = (
            1
            + (1 + q) ** 2
            + q**2
            - 2 * (1 + q) * s
            - 2 * q * (1 + q) * s
            + 2 * q * s**2
        )
        axis.plot(grid, size / (2 * (1 - q**2)), color=color, lw=1.4)
        for low, high in zip(edges[:-1], edges[1:], strict=True):
            some = data["errors_ratios"][k, low:high]
            place = np.exp(np.log(decay[low:high]).mean()) * (0.92, 1, 1.08)[k]
            noise = np.sqrt(2 / len(some))
            axis.plot(
                [place] * 2,
                some.mean() * np.exp([-noise, noise]),
                color=color,
                lw=0.8,
                zorder=3,
            )
            axis.scatter(
                place,
                some.mean(),
                s=13,
                color=color,
                lw=0.5,
                edgecolor="white",
                zorder=4,
            )
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set(xlim=(grid[0], 8), ylim=(0.07, 7.5))
    axis.set_xticks([0.1, 1], ["0.1", "1"])
    axis.set_yticks([0.25, 1, 4], ["1/4", "1", "4"])
    axis.minorticks_off()
    axis.set_ylabel("observed / expected size", labelpad=1, fontsize=7)
    axis.set_xlabel("decay rate of the pattern", fontsize=7)
    axis.text(0.0135, 0.08, "wide", color=MUTED, **NOTE)
    axis.text(7.6, 0.08, "fine", ha="right", color=MUTED, **NOTE)
    for y, text in ((4.7, "pace 1/4"), (1.17, "pace 1"), (0.3, "pace 4")):
        axis.text(0.0135, y, text, **NOTE)
    heading(figure, x - 0.42, 2.02, "e", "The pattern gives the density")
    arrow(figure, (3.06 + large + 0.06, 1.13), (4.5, 1.13), color=JOINT, lw=1.6)
    size = 0.74
    truth = data["recovered_1.5_true"]
    for k, (values, title) in enumerate(
        ((data["steady"], "recovered"), (truth, "true"))
    ):
        px = x - 0.14 + k * (size + 0.12)
        axis = inches(figure, px, 2.33, size, size)
        hall(
            axis,
            np.sqrt(np.where(data["blocked"], np.nan, values) / np.nanmax(truth)),
            cmap=PEOPLE,
            vmin=0,
            vmax=1,
            frame=(JOINT, INK)[k],
            lw=1.0,
        )
        write(figure, px, 2.28, title, fontsize=7, color=MUTED)
    arrow(figure, (3.06 + large + 0.06, 2.71), (x - 0.2, 2.71), color=JOINT, lw=1.6)
    save(figure, "contrast")


# --- Figure 5: the library fails as predicted -------------------------------------------


def intervals(
    axis: plt.Axes, at: float, paces, low, high, color: str, name: str, span: float
) -> int:
    """Error bars of all crowds of one size, ordered by pace; returns how many hold the truth."""
    order = np.argsort(paces)
    places = at + np.linspace(-span, span, len(order))
    paces, low, high = (np.asarray(v)[order] for v in (paces, low, high))
    good = (low < 1) & (high > 1)
    for some, shade, width in ((good, "#a7abb5", 0.7), (~good, color, 0.9)):
        axis.vlines(
            places[some],
            np.maximum(low[some], 0.01),
            high[some],
            color=shade,
            lw=width,
            zorder=3,
        )
        axis.scatter(
            places[some],
            paces[some],
            s=5,
            marker=MARK[name],
            color=shade if shade == color else "#6f737e",
            lw=0,
            zorder=4,
        )
    for place in places[high > 4.0]:  # Error bars that leave the axis.
        axis.plot(place, 3.75, marker="^", ms=2.8, color="#6f737e", lw=0, zorder=6)
    for place in places[low < 0.24]:
        axis.plot(place, 0.257, marker="v", ms=2.8, color="#6f737e", lw=0, zorder=6)
    return int(good.sum())


def kept(rows: list[dict]) -> np.ndarray:
    """Settings that are compared with a law: enough people, prediction inside the search."""
    return np.array([r["emptiest"] >= 10 and 0.0801 < r["limit"] < 31.9 for r in rows])


def draw_trap() -> None:
    """Error bars of the library and of the joint fit, and both laws in all settings."""
    rows, laws, all_laws = load("trap"), load("trap_law"), load("laws")
    critical = {
        (r["pattern"], r["strength"], r["lag"]): r["critical"] for r in load("sizes")
    }
    figure = plt.figure(figsize=(WIDTH, 4.92))
    left, upper, tall = 0.44, 0.34, 1.62

    axis = inches(figure, left, upper, 3.98, tall)
    sizes = np.array(sorted({r["people"] for r in rows}))
    limit = next(one["limit"] for one in laws if one["strength"] == 0.3)
    for k, n in enumerate(sizes):
        some = pick(rows, strength=0.3, people=int(n))
        pace, error = (np.array([r[v] for r in some]) for v in ("pace", "error"))
        good = intervals(
            axis, k, pace, pace - 2 * error, pace + 2 * error, TWO, "two", 0.36
        )
        axis.text(
            k,
            5.0,
            f"{good} of {len(some)}",
            ha="center",
            va="center",
            fontsize=7.5,
            fontweight="bold",
            zorder=8,
        )
        axis.plot(
            [k - 0.42, k + 0.42],
            [limit[str(n)]] * 2,
            color=INK,
            lw=1.3,
            ls=(0, (3, 1.4)),
            zorder=6,
        )
        flat = np.median([r["pace"] for r in pick(rows, strength=0.0, people=int(n))])
        axis.plot(
            [k - 0.42, k + 0.42],
            [flat] * 2,
            color=MUTED,
            lw=1.0,
            ls=(0, (1, 1.2)),
            zorder=6,
        )
    pace_axis(axis, 0.24, 6.2)
    axis.set_yticks([0.25, 0.5, 1, 2], ["0.25", "0.5", "1", "2"])
    axis.axhspan(4.0, 6.2, color="white", lw=0, zorder=5)
    axis.set_xlim(-0.55, 5.55)
    axis.set_xticks(range(len(sizes)), [f"{n:,}" for n in sizes])
    axis.tick_params(axis="x", length=0)
    axis.grid(axis="x", visible=False)
    axis.set_xlabel("people counted")
    axis.annotate(
        "first law",
        (4.75, 0.47),
        (4.15, 0.31),
        ha="center",
        va="center",
        arrowprops=LEAD,
        **NOTE,
    )
    axis.annotate(
        "median if the density is flat",
        (4.75, 1.4),
        (4.45, 2.35),
        ha="center",
        va="center",
        arrowprops=LEAD,
        **NOTE,
    )
    heading(
        figure,
        0.02,
        0.17,
        "a",
        "Library, two counts: how many error bars hold the true pace?",
    )

    x = 5.0
    axis = inches(figure, x, upper, WIDTH - x - 0.06, tall)
    errors = load("errors")
    for k, n in enumerate((100_000, 3_000_000)):
        some = pick(errors, strength=3.0, lag=6.0, extra=0.1, people=n, seen=1.0)
        pace, error = (np.array([r[v] for r in some]) for v in ("pace", "error"))
        good = intervals(
            axis,
            k,
            pace,
            pace * np.exp(-2 * error),
            pace * np.exp(2 * error),
            JOINT,
            "joint",
            0.36,
        )
        axis.text(
            k,
            5.0,
            f"{good} of {len(some)}",
            ha="center",
            va="center",
            fontsize=7.5,
            fontweight="bold",
            zorder=8,
        )
    pace_axis(axis, 0.24, 6.2, label=False)
    axis.set_yticks([0.25, 0.5, 1, 2], ["0.25", "0.5", "1", "2"])
    axis.axhspan(4.0, 6.2, color="white", lw=0, zorder=5)
    axis.set_xlim(-0.55, 1.55)
    axis.set_xticks(range(2), ["100,000", "3 million"])
    axis.tick_params(axis="x", length=0)
    axis.grid(axis="x", visible=False)
    axis.set_xlabel("people counted")
    heading(figure, x - 0.4, 0.17, "b", "Joint fit, three counts")

    lower, tall, wide = 2.92, 1.18, 1.62
    patterns = (
        ("waves", 0.1, "waves, \u00b10.2", "#fac795"),
        ("waves", 0.3, "waves, \u00b10.6", "#f2a05c"),
        ("center", 1.5, "4-fold center", "#d8690f"),
        ("center", 3.0, "16-fold center", "#7a3400"),
    )
    styles = {0.25: "-", 1.0: (0, (4, 1.5)), 4.0: (0, (1, 1.1))}
    axis = inches(figure, left, lower, wide, tall)
    rest = inches(figure, left, lower + tall + 0.07, wide, 0.3)
    scaled = inches(figure, 2.62, lower, wide, tall + 0.37)
    for pattern, strength, _, color in patterns:
        for lag, style in styles.items():
            some = pick(all_laws, law=1, pattern=pattern, strength=strength, lag=lag)
            people, law = (np.array([r[v] for r in some]) for v in ("people", "limit"))
            found, keep = np.array([np.median(r["fits"]) for r in some]), kept(some)
            unit = critical[pattern, strength, lag]
            for where, places in ((axis, people), (scaled, people / unit)):
                where.plot(places, law, color=color, lw=1.0, ls=style, zorder=2)
                dots(where, places[keep], found[keep], "two", color, 13)
            dots(rest, people[keep], (found / law)[keep], "two", color, 8)
    pace_axis(axis, 0.066, 1.35)
    limit_band(axis, 0.066, 0.08)
    pace_axis(scaled, 0.066, 1.35, label=False)
    limit_band(scaled, 0.066, 0.08, "limit of the search", 0.25)
    size_axis(axis, (1e4, 1e6), 2.3e3, 4.2e6)
    axis.set_xticklabels([])
    heading(figure, 0.02, lower - 0.42, "c", "Two counts: the first law")
    write(figure, left, lower - 0.2, "lag", fontsize=6.8, color=MUTED)
    for (lag, style), dx in zip(styles.items(), (0.2, 0.72, 1.12), strict=True):
        figure.add_artist(
            Line2D(
                [(left + dx) / WIDTH, (left + dx + 0.2) / WIDTH],
                [1 - (lower - 0.225) / 4.92] * 2,
                color=INK,
                lw=1.0,
                ls=style,
            )
        )
        write(figure, left + dx + 0.24, lower - 0.2, f"{lag:g}", fontsize=6.8)
    scaled.set_xscale("log")
    scaled.set_xlim(4e-3, 6e3)
    scaled.set_xticks([0.01, 1, 100], ["0.01", "1", "100"])
    scaled.minorticks_off()
    scaled.axvline(1, color=INK, lw=0.7, ls=(0, (1, 2)))
    scaled.set_xlabel("people counted / critical size $N^*$")
    heading(figure, 2.24, lower - 0.42, "d", "The bias sets in at $N^*$")
    place = 2.62
    for (*_, color), text, step in zip(
        patterns,
        ("\u00b10.2", "\u00b10.6", "4-fold", "16-fold"),
        (0.42, 0.42, 0.46, 0),
        strict=True,
    ):
        figure.add_artist(
            Line2D(
                [place / WIDTH, (place + 0.12) / WIDTH],
                [1 - (lower - 0.225) / 4.92] * 2,
                color=color,
                lw=2.6,
                solid_capstyle="butt",
            )
        )
        write(figure, place + 0.15, lower - 0.2, text, fontsize=6.8)
        place += step

    x = 4.82
    axis = inches(figure, x, lower, WIDTH - x - 0.06, tall)
    spare = inches(figure, x, lower + tall + 0.07, WIDTH - x - 0.06, 0.3)
    for strength in (1.5, 3.0):
        for lag, color in ((1.0, "#cdbcf0"), (3.0, "#9a75db"), (6.0, "#4f2c9c")):
            for extra in (0.1, 0.3):
                some = pick(all_laws, law=2, strength=strength, lag=lag, extra=extra)
                people, law = (
                    np.array([r[v] for r in some]) for v in ("people", "limit")
                )
                found, keep = np.array([np.median(r["fits"]) for r in some]), kept(some)
                axis.plot(
                    people,
                    law,
                    color=color,
                    lw=1.0,
                    ls="-" if strength > 2 else (0, (1, 1.1)),
                    zorder=2,
                )
                dots(axis, people[keep], found[keep], "three_flat", color, 12)
                dots(spare, people[keep], (found / law)[keep], "three_flat", color, 7)
    pace_axis(axis, 0.62, 16, label=False)
    axis.set_yticks([1, 2, 4, 8], ["1", "2", "4", "8"])
    size_axis(axis, (1e4, 1e6), 2.3e3, 4.5e7)
    axis.set_xticklabels([])
    axis.text(4e7, 11.2, "16-fold center, lag 6", ha="right", va="center", **NOTE)
    axis.text(4e7, 2.42, "16-fold, lag 3", ha="right", va="center", **NOTE)
    axis.text(2.7e3, 7.6, "30%", va="center", **NOTE)
    axis.text(6.2e4, 3.6, "10%", va="center", **NOTE)
    axis.text(4e7, 0.76, "all others", ha="right", va="center", **NOTE)
    write(
        figure,
        x,
        lower - 0.2,
        "10%, 30% extra; dotted: 4-fold",
        fontsize=6.8,
        color=MUTED,
    )
    heading(figure, x - 0.38, lower - 0.42, "e", "Three counts: second law")
    for one, ends in ((rest, (2.3e3, 4.2e6)), (spare, (2.3e3, 4.5e7))):
        size_axis(one, (1e4, 1e6), *ends)
        one.axhline(1, color=INK, lw=0.8, zorder=1)
        one.set(ylim=(0.7, 1.3), xlabel="people counted")
        one.set_yticks([0.8, 1, 1.2], ["0.8", "1", "1.2"])
        one.tick_params(axis="y", labelsize=6.5)
    rest.set_ylabel("fit / law", fontsize=7)
    save(figure, "trap")


# --- Figure 6: the remedy, and what more people buy -------------------------------------


def draw_growth() -> None:
    """All estimators against the size of the crowd, and the scatter of the joint fit."""
    rows, laws = load("growth"), load("laws")
    figure = plt.figure(figsize=(WIDTH, 4.56))
    left, wide, tall, top = 0.44, 2.86, 2.2, 0.34
    settings = ((1.5, 1.0, "4-fold center, lag 1"), (3.0, 6.0, "16-fold center, lag 6"))
    sizes = np.array(sorted({r["people"] for r in rows}))
    for k, (strength, lag, title) in enumerate(settings):
        x = left + k * (wide + 0.28)
        axis = inches(figure, x, top, wide, tall)
        for name, color, width, style in (
            ("two_estimated", "#a3a7b1", 1.1, "-"),
            ("two_change", "#a3a7b1", 1.1, (0, (3, 1.5))),
            ("two", TWO, 1.7, "-"),
            ("three_flat", THREE, 1.7, "-"),
            ("joint", JOINT, 2.3, "-"),
        ):
            values = np.array(
                [
                    spread(pick(rows, strength=strength, lag=lag, people=int(n)), name)
                    for n in sizes
                ]
            )
            main = name in MARK
            axis.fill_between(
                sizes,
                values[:, 1],
                values[:, 2],
                color=color,
                alpha=0.24 if main else 0.16,
                lw=0,
            )
            axis.plot(
                sizes,
                values[:, 0],
                color=color,
                lw=width,
                ls=style,
                zorder=5 if name == "joint" else 3,
            )
            if main:
                dots(
                    axis,
                    sizes,
                    values[:, 0],
                    name,
                    color,
                    {"two": 20, "three_flat": 17, "joint": 19}[name],
                    zorder=6 if name == "joint" else 5,
                )
        law = sorted(
            (r["people"], r["limit"])
            for r in laws
            if r["law"] == 2
            and (r["strength"], r["lag"], r["extra"]) == (strength, lag, 0.1)
        )
        axis.plot(
            *zip(*law, strict=True), color=INK, lw=1.0, ls=(0, (4, 2)), zorder=5.5
        )
        pace_axis(axis, 0.058, 52, label=k == 0)
        limit_band(axis, 0.058, 0.08)
        limit_band(
            axis, 32, 52, "limit of the search: no pace found", 0.6 if k == 0 else 0.62
        )
        if k:
            axis.set_yticklabels([])
        size_axis(axis, (1e3, 1e5, 1e7), 700, 4.6e7)
        axis.set_xlabel("people counted")
        heading(figure, x - (0.42 if k == 0 else 0), 0.17, "ab"[k], title)
        if k == 0:
            axis.text(
                3.8e7, 21, "two counts,\nrepaired", ha="right", va="center", **NOTE
            )
            axis.annotate(
                "change only",
                (1.2e4, 5.2),
                (2.2e3, 11),
                ha="center",
                va="center",
                arrowprops=LEAD,
                **NOTE,
            )
            axis.annotate(
                "density from\nthe counts",
                (5.4e4, 5.0),
                (2.2e5, 6.4),
                ha="left",
                va="center",
                arrowprops=LEAD,
                **NOTE,
            )
            axis.text(
                3.8e7,
                1.55,
                "three counts: joint fit and flat density",
                ha="right",
                va="center",
                **NOTE,
            )
            axis.text(
                3.8e7,
                0.135,
                "two counts, flat density",
                ha="right",
                va="center",
                **NOTE,
            )
        else:
            axis.text(
                3.8e7, 21, "two counts, repaired", ha="right", va="center", **NOTE
            )
            axis.text(
                3.8e7,
                5.3,
                "three counts, flat density",
                ha="right",
                va="center",
                **NOTE,
            )
            axis.annotate(
                "second law",
                (5.2e4, 4.4),
                (5.6e3, 6.6),
                ha="center",
                va="center",
                arrowprops=LEAD,
                **NOTE,
            )
            axis.text(
                3.8e7, 0.66, "three counts, joint fit", ha="right", va="center", **NOTE
            )
            axis.text(
                3.8e7,
                0.115,
                "two counts, flat density",
                ha="right",
                va="center",
                **NOTE,
            )

    start, tall = 3.2, 0.98
    axis = inches(figure, left, start, wide, tall)
    many = inches(figure, left + wide + 0.28, start, wide, tall)
    balance = pick(load("limits"), kind="balance")
    calm = {100_000: load("sweep_small"), 3_000_000: load("sweep")}
    for (strength, lag, _), style in zip(settings, ("-", (0, (3, 1.5))), strict=True):
        scatter = [
            np.std(
                [
                    r["joint"]
                    for r in pick(rows, strength=strength, lag=lag, people=int(n))
                ],
                ddof=1,
            )
            for n in sizes
        ]
        axis.plot(sizes, scatter, color=JOINT, ls=style, lw=1.6)
        axis.scatter(
            sizes, scatter, s=17, marker="D", color=JOINT, ec="white", lw=0.45, zorder=5
        )
        still = {10_000: pick(balance, strength=strength, lag=lag, crowds=1)}
        still |= {
            n: pick(r, strength=strength, lag=lag, extra=0.0) for n, r in calm.items()
        }
        level = [np.std([r["joint"] for r in some], ddof=1) for some in still.values()]
        axis.plot(list(still), level, color="#7d9c93", ls=style, lw=1.6)
        axis.scatter(
            list(still),
            level,
            s=17,
            marker="D",
            color="#c9dcd6",
            ec=JOINT,
            lw=0.9,
            zorder=5,
        )
        crowds = (1, 4, 16, 64)
        level = [
            np.std(
                [
                    r["joint"]
                    for r in pick(balance, strength=strength, lag=lag, crowds=m)
                ],
                ddof=1,
            )
            for m in crowds
        ]
        many.plot(crowds, level, color="#7d9c93", ls=style, lw=1.6)
        many.scatter(
            crowds, level, s=17, marker="D", color="#c9dcd6", ec=JOINT, lw=0.9, zorder=5
        )
    for one in (axis, many):
        one.set_yscale("log")
        one.set_ylim(0.006, 1.6)
        one.set_yticks([0.01, 0.1, 1], ["0.01", "0.1", "1"] if one is axis else [])
        one.minorticks_off()
    many.tick_params(axis="y", length=0)
    size_axis(axis, (1e3, 1e5, 1e7), 700, 4.6e7)
    axis.set(xlabel="people counted")
    axis.set_ylabel("scatter of the joint fit")
    axis.text(3.8e7, 0.9, "one crowd in balance", ha="right", va="center", **NOTE)
    axis.text(2.2e5, 0.03, "10% extra people", ha="right", va="center", **NOTE)
    many.set_xscale("log")
    many.set(xlim=(0.8, 80), xlabel="crowds in balance, 10,000 people each")
    many.set_xticks([1, 4, 16, 64], ["1", "4", "16", "64"])
    many.minorticks_off()
    keys = [
        Line2D([], [], color=MUTED, lw=1.4, ls=ls, label=t)
        for (*_, t), ls in zip(settings, ("-", (0, (3, 1.5))), strict=True)
    ]
    many.legend(handles=keys, loc="lower left", borderpad=0.1, labelspacing=0.25)
    heading(figure, 0.02, start - 0.17, "c", "More people help only out of balance")
    heading(
        figure, left + wide + 0.28, start - 0.17, "d", "In balance, more crowds help"
    )
    save(figure, "growth")


# --- Figure 7: all settings -------------------------------------------------------------


def draw_sweep() -> None:
    """Medians and ranges over lag, imbalance, and pattern, for two sizes of the crowd."""
    big, few = load("sweep"), load("sweep_small")
    lags = sorted({r["lag"] for r in big})
    figure = plt.figure(figsize=(WIDTH, 3.9))
    left, wide, gap = 0.72, 1.84, 0.1
    kinds = (
        ("two", TWO, "Two counts, flat density"),
        ("three_flat", THREE, "Three counts, flat density"),
        ("joint", JOINT, "Three counts, joint fit"),
    )
    for j, (name, color, title) in enumerate(kinds):
        x = left + j * (wide + gap)
        for i, (strength, top, tall) in enumerate(
            ((1.5, 0.5, 1.2), (3.0, 1.8, 1.2), (0.0, 3.1, 0.36))
        ):
            axis = inches(figure, x, top, wide, tall)
            for rows, shade in ((few, 0.38), (big, 1.0)):
                for e, shift in ((0.05, -0.25), (0.1, 0.0), (0.3, 0.25)):
                    fits = [
                        [
                            r[name]
                            for r in pick(rows, lag=lag, extra=e, strength=strength)
                        ]
                        for lag in lags
                    ]
                    low, middle, high = np.quantile(fits, (0.05, 0.5, 0.95), axis=1)
                    places = (
                        np.arange(len(lags))
                        + shift
                        + (0.045 if rows is big else -0.045)
                    )
                    axis.vlines(
                        places,
                        low,
                        high,
                        color=color,
                        lw=1.0 if rows is big else 1.6,
                        alpha=shade,
                        zorder=3,
                    )
                    if rows is few:
                        axis.scatter(
                            places,
                            middle,
                            s=9,
                            marker="_",
                            color=color,
                            lw=1.0,
                            zorder=3.5,
                        )
                    else:
                        axis.plot(
                            places, middle, color=color, lw=0.6, alpha=0.6, zorder=2.5
                        )
                        dots(
                            axis,
                            places,
                            middle,
                            name,
                            color,
                            {0.05: 7, 0.1: 13, 0.3: 21}[e],
                        )
            low, high = (0.06, 13) if i < 2 else (0.4, 2.5)
            pace_axis(axis, low, high, label=False)
            ticks = [0.1, 0.25, 0.5, 1, 2, 4, 8] if i < 2 else [0.5, 1, 2]
            axis.set_yticks(ticks, [f"{t:g}" for t in ticks] if j == 0 else [])
            if i < 2:
                limit_band(axis, 0.06, 0.08)
            axis.set_xlim(-0.5, 4.5)
            axis.set_xticks(
                range(len(lags)), [f"{v:g}" for v in lags] if i == 2 else []
            )
            axis.grid(axis="x", visible=False)
            for k in range(1, len(lags)):
                axis.axvline(k - 0.5, color=GRID, lw=0.6, zorder=0.6)
            axis.tick_params(axis="x", length=0)
            if i == 2:
                axis.set_xlabel("time between counts")
            if j == 0:
                write(
                    figure,
                    0.14,
                    top + tall / 2,
                    ("4-fold center", "16-fold center", "flat")[i],
                    fontsize=7.5,
                    rotation=90,
                    ha="center",
                    va="center",
                )
        heading(figure, x - (0.0 if j else 0.7), 0.17, "abc"[j], title)
    write(
        figure,
        0.36,
        1.75,
        "fitted / true pace",
        fontsize=7.5,
        rotation=90,
        ha="center",
        va="center",
    )
    y, height = 0.37, 3.9
    write(figure, left, y, "extra people:", fontsize=6.8, color=MUTED)
    place = left + 0.72
    for text, size in (("5%", 7), ("10%", 13), ("30%", 21)):
        figure.add_artist(
            Line2D(
                [place / WIDTH],
                [1 - (y - 0.03) / height],
                marker="o",
                ms=size**0.5,
                color=MUTED,
                lw=0,
            )
        )
        write(figure, place + 0.06, y, text, fontsize=6.8)
        place += 0.36
    place += 0.25
    for text, width, shade in (
        ("3 million people", 1.0, 1.0),
        ("100,000 people", 1.6, 0.38),
    ):
        figure.add_artist(
            Line2D(
                [place / WIDTH] * 2,
                [1 - (y - 0.08) / height, 1 - (y + 0.02) / height],
                color=MUTED,
                lw=width,
                alpha=shade,
            )
        )
        write(figure, place + 0.06, y, text, fontsize=6.8)
        place += 1.02
    write(
        figure,
        WIDTH - 0.06,
        y,
        "bars: 90% of the fits",
        fontsize=6.8,
        color=MUTED,
        ha="right",
    )
    save(figure, "sweep")


# --- Figure 8: where the extra people are -----------------------------------------------


def draw_zones() -> None:
    """Second law for every zone, for two centers and four lags, and fits for random zones."""
    laws, fits = load("zones_law"), load("zones")
    figure = plt.figure(figsize=(WIDTH, 3.42))
    shown, tall, gap, left, top = 7.5, 1.2, 0.07, 0.24, 0.5
    size = tall * shown / 10
    edges = [0.5, 0.8, 0.9, 1.1, 1.5, 2, 4, 32]
    colors = [
        "#a3ad3a",
        "#dfe3b8",
        "#f1f1f3",
        "#f3cbe1",
        "#dc7fb3",
        "#b52e80",
        "#6d0a49",
    ]
    how = {"cmap": ListedColormap(colors), "norm": BoundaryNorm(edges, len(colors))}
    how["cmap"].set_bad(WALL)
    for i, strength in enumerate((1.5, 3.0)):
        y = top + i * (tall + 0.24)
        for k, lag in enumerate((1.0, 3.0, 6.0, 10.0)):
            law = pick(laws, strength=strength, lag=lag)[0]
            table = np.full((20, 20), np.nan)
            for (a, b), value in zip(law["zones"], law["limit"], strict=True):
                table[int(a * 2), int(b * 2)] = value
            assert np.nanmin(table) > edges[0]
            axis = inches(figure, left + k * (size + gap), y, size, tall)
            image = hall(axis, table, **how)
            axis.set_xlim(10 - shown, 10)
            for a, b in np.argwhere(table > 31.9):
                axis.plot(
                    a / 2 + 0.25,
                    b / 2 + 0.25,
                    marker="x",
                    ms=2.4,
                    mew=0.7,
                    color="white",
                    zorder=6,
                )
            for a, b in np.argwhere(table < 0.9):
                # Next to the cross, the dashes move outward to stay visible.
                dx = {14: -0.1, 15: 0.1}.get(a, 0) if b in (9, 10) else 0
                dy = {9: -0.08, 10: 0.08}.get(b, 0) if a in (14, 15) else 0
                axis.plot(
                    a / 2 + 0.25 + dx,
                    b / 2 + 0.25 + dy,
                    marker="_",
                    ms=2.2,
                    mew=0.7,
                    color="#3f4700",
                    zorder=6,
                )
            axis.plot(7.5, 5, marker="+", ms=5.5, mew=1.1, color=INK, zorder=7)
            dark = table[15, 7] > 1.5
            axis.plot(
                7.5,
                3.5,
                marker="o",
                ms=4.2,
                mfc="none",
                mec="white" if dark else INK,
                mew=1.0,
                zorder=7,
            )
            axis.plot(
                [2.9, 2.9],
                [0.6, 0.6 + lag**0.5],
                color=INK,
                lw=1.4,
                solid_capstyle="butt",
                zorder=7,
            )
            share = np.mean(np.array(law["limit"]) > 2)
            write(
                figure,
                left + k * (size + gap) + size,
                y + tall + 0.11,
                f"{share:.0%}" if share == 0 or share >= 0.01 else f"{share:.1%}",
                fontsize=7.5,
                fontweight="bold",
                ha="right",
            )
            if k == 0:
                write(
                    figure, left, y + tall + 0.11, "above 2:", fontsize=6.8, color=MUTED
                )
            if i == 0:
                write(
                    figure,
                    left + k * (size + gap) + size / 2,
                    y - 0.05,
                    f"lag {lag:g}",
                    fontsize=7,
                    ha="center",
                    color=MUTED,
                )
        write(
            figure,
            left - 0.06,
            y + tall / 2,
            ("4-fold center", "16-fold center")[i],
            fontsize=7,
            rotation=90,
            ha="right",
            va="center",
            color=MUTED,
        )
    first = figure.axes[0]
    first.annotate(
        "center",
        (7.5, 5.5),
        (7.6, 8.6),
        ha="center",
        va="center",
        arrowprops=LEAD,
        **NOTE,
    )
    first.annotate(
        "zone used\nelsewhere",
        (7.5, 3.1),
        (7.8, 1.25),
        ha="center",
        va="center",
        arrowprops=LEAD,
        **NOTE,
    )
    first.text(2.62, 2.0, "reach", ha="left", fontsize=6.5)
    heading(
        figure,
        0.02,
        0.17,
        "a",
        "Predicted pace with a flat density, by the place of the extra people",
    )
    x = left + 4 * (size + gap) + 0.02
    scale = inches(figure, x, top + 0.2, 0.09, 2 * tall - 0.16)
    bar = figure.colorbar(image, cax=scale, spacing="uniform")
    bar.set_ticks(edges[1:-1], labels=[f"{e:g}" for e in edges[1:-1]])
    bar.outline.set_visible(False)
    scale.tick_params(length=0, pad=2)
    write(figure, x, top + 0.13, "too fast", fontsize=6.8, color=MUTED)
    write(
        figure,
        x,
        top + 0.2 + 2 * tall - 0.16 + 0.11,
        "too slow",
        fontsize=6.8,
        color=MUTED,
    )

    x = 4.98
    limits = np.array([r["limit"] for r in fits])
    for name, color, y, tall, low, high in (
        ("three_flat", THREE, top, 1.44, 0.68, 11),
        ("joint", JOINT, top + 1.62, 0.92, 0.72, 1.4),
    ):
        axis = inches(figure, x, y, WIDTH - x - 0.06, tall)
        found = np.array([np.quantile(r[name], (0.5, 0, 1)) for r in fits])
        axis.vlines(limits, found[:, 1], found[:, 2], color=color, lw=0.8, alpha=0.35)
        axis.scatter(
            limits,
            found[:, 0],
            s=11,
            color=color,
            marker=MARK[name],
            lw=0.3,
            edgecolor="white",
            alpha=0.8,
            zorder=4,
        )
        pace_axis(axis, low, high, label=False)
        axis.set_xscale("log")
        axis.set_xlim(0.72, 9)
        axis.set_xticks([1, 2, 4, 8], ["1", "2", "4", "8"] if name == "joint" else [])
        axis.minorticks_off()
        if name == "joint":
            axis.set_yticks([0.8, 1, 1.25], ["0.8", "1", "1.25"])
            axis.set_xlabel("predicted pace with a flat density")
            axis.text(8.5, 1.3, "joint fit", ha="right", va="center", **NOTE)
        else:
            axis.set_yticks([1, 2, 4, 8], ["1", "2", "4", "8"])
            axis.plot(
                [0.68, 11], [0.68, 11], color=INK, lw=1.0, ls=(0, (4, 2)), zorder=2
            )
            axis.text(0.8, 8.3, "flat density", va="center", **NOTE)
            axis.annotate(
                "second law",
                (4.4, 4.4),
                (4.6, 1.75),
                ha="center",
                va="center",
                arrowprops=LEAD,
                **NOTE,
            )
    write(
        figure,
        4.68,
        top + 1.28,
        "fitted / true pace",
        fontsize=7.5,
        rotation=90,
        ha="center",
        va="center",
    )
    heading(figure, 4.6, 0.17, "b", "Fits for 40 random places")
    save(figure, "zones")


# --- Figure 9: the steady density -------------------------------------------------------


def draw_density(data) -> None:
    """Steady densities returned by the joint fit, their errors, and the share misplaced."""
    rows = load("growth")
    figure = plt.figure(figsize=(WIDTH, 2.6))
    blocked, size, gap = data["blocked"], 0.8, 0.07
    left, top = 0.52, 0.52
    truth = np.where(blocked, np.nan, data["recovered_1.5_true"])
    columns = [
        ("flat density", np.where(blocked, np.nan, 1 / 384), THREE),
        *(
            (name, np.where(blocked, np.nan, data[f"recovered_1.5_{n}"]), JOINT)
            for name, n in (
                ("10,000", 10_000),
                ("100,000", 100_000),
                ("3 million", 3_000_000),
            )
        ),
        ("truth", truth, INK),
    ]
    heading(
        figure, 0.02, 0.17, "a", "The joint fit draws the map of where people gather"
    )
    for k, (name, values, color) in enumerate(columns):
        x = left + k * (size + gap) + (0.06 if k else 0) + (0.06 if k == 4 else 0)
        axis = inches(figure, x, top, size, size)
        density = hall(
            axis,
            np.sqrt(values / np.nanmax(truth)),
            cmap=PEOPLE,
            vmin=0,
            vmax=1,
            frame=color,
            lw=1.1,
        )
        write(
            figure,
            x + size / 2,
            top - 0.05,
            name,
            fontsize=7,
            ha="center",
            color=MUTED if k in (0, 4) else INK,
        )
        if k < 4:
            axis = inches(figure, x, top + size + 0.1, size, size)
            error = hall(
                axis, 100 * (values / truth - 1), cmap=SIGNED, vmin=-60, vmax=60
            )
            wrong = 50 * np.nansum(np.abs(values - truth))
            write(
                figure,
                x + size / 2,
                top + 2 * size + 0.23,
                f"{wrong:.1f}%",
                fontsize=7.5,
                fontweight="bold",
                ha="center",
            )
    write(
        figure,
        0.44,
        top + size / 2,
        "density",
        fontsize=7,
        rotation=90,
        ha="right",
        va="center",
        color=MUTED,
    )
    write(
        figure,
        0.44,
        top + size * 1.5 + 0.1,
        "error",
        fontsize=7,
        rotation=90,
        ha="right",
        va="center",
        color=MUTED,
    )
    write(figure, 0.02, top + 2 * size + 0.23, "misplaced", fontsize=6.8, color=MUTED)
    x = left + 4 * (size + gap) + 0.16
    for k, (image, ticks, labels, text) in enumerate(
        (
            (density, [0, 0.5, 1], ["0", "1/4", "1"], "density / highest"),
            (error, [-60, 0, 60], ["\u221260", "0", "60"], "error (%)"),
        )
    ):
        y = top + size + 0.24 + 0.42 * k
        bar = figure.colorbar(
            image, cax=inches(figure, x, y, size - 0.04, 0.06), orientation="horizontal"
        )
        bar.set_ticks(ticks, labels=labels)
        bar.outline.set_visible(False)
        bar.ax.tick_params(length=0, pad=1.5, labelsize=6.5)
        write(figure, x - 0.03, y - 0.04, text, fontsize=6.5, color=MUTED)

    x = 5.5
    axis = inches(figure, x, top, WIDTH - x - 0.06, 2 * size + 0.1)
    for strength, style, name in (
        (1.5, "-", "4-fold"),
        (3.0, (0, (3, 1.5)), "16-fold"),
    ):
        some = [r for r in rows if r["strength"] == strength]
        sizes = np.array(sorted({r["people"] for r in some}))
        errors = np.array(
            [
                np.quantile(
                    [100 * r["steady_error"] for r in pick(some, people=int(n))],
                    (0.5, 0.25, 0.75),
                )
                for n in sizes
            ]
        )
        flat = 100 * some[0]["flat_error"]
        axis.fill_between(
            sizes, errors[:, 1], errors[:, 2], color=JOINT, alpha=0.2, lw=0
        )
        axis.plot(sizes, errors[:, 0], color=JOINT, ls=style)
        axis.scatter(
            sizes,
            errors[:, 0],
            s=14,
            marker="D",
            color=JOINT,
            ec="white",
            lw=0.45,
            zorder=5,
        )
        axis.axhline(flat, color=THREE, lw=1.2, ls=style)
        axis.text(4e7, flat * 1.06, f"flat, {name}", ha="right", va="bottom", **NOTE)
    axis.set_yscale("log")
    size_axis(axis, (1e4, 1e6), 700, 4.6e7)
    axis.set_ylim(0.25, 45)
    axis.set_yticks([0.3, 1, 3, 10, 30], ["0.3", "1", "3", "10", "30"])
    axis.minorticks_off()
    axis.set(xlabel="people counted")
    axis.set_ylabel("misplaced people (%)", labelpad=0)
    axis.text(
        1.0e3, 0.55, "joint fit:\n4-fold solid,\n16-fold\ndashed", va="center", **NOTE
    )
    heading(figure, x - 0.42, 0.17, "b", "Error by crowd size")
    save(figure, "density")


# --- Figure 10: limits ------------------------------------------------------------------


def draw_limits() -> None:
    """Every fit of the tests in which an assumption is broken."""
    rows = load("limits")
    small, usual, large = 10_000, 100_000, 3_000_000
    counters = {"kind": "counters"}
    moved = {"kind": "door", "strength": 1.5, "lag": 6.0}
    groups = (
        (
            "Counters miss people",
            0.102,
            (
                ("nobody missed", counters | {"flaw": "none"}, (small, usual, large)),
                (
                    "10% missed",
                    counters | {"flaw": "10% missed"},
                    (small, usual, large),
                ),
                (
                    "30% missed",
                    counters | {"flaw": "30% missed"},
                    (small, usual, large),
                ),
                (
                    "half missed in one quarter",
                    counters | {"flaw": "half missed in a quarter"},
                    (small, usual, large),
                ),
            ),
        ),
        (
            "The rule is wrong",
            0.102,
            (
                (
                    "half the pace left of the wall",
                    {"kind": "rule"},
                    (small, usual, large),
                ),
            ),
        ),
        (
            "People are replaced",
            0.102,
            tuple(
                (
                    f"{v:.0%} between two counts",
                    {"kind": "turnover", "strength": 1.5, "replaced": v},
                    (usual, large),
                )
                for v in (0.02, 0.05, 0.1)
            ),
        ),
        (
            "Crowd starts left of the wall",
            0.102,
            tuple(
                (f"{v:.0%} of the people", moved | {"extra": v}, (usual, large))
                for v in (0.1, 0.5, 1.0)
            ),
        ),
        (
            "Too few modes, 16-fold center",
            0.279,
            tuple(
                (f"{v} modes", {"kind": "smoothness", "smooth": v}, (small, large))
                for v in (10, 20, 40, 60, 120)
            ),
        ),
        (
            "Too few modes, five waves",
            0.188,
            tuple(
                (
                    f"{v} modes",
                    {
                        "kind": "fine",
                        "pattern": "ripples",
                        "strength": 0.6,
                        "lag": 1.0,
                        "smooth": v,
                    },
                    (large,),
                )
                for v in (60, 120)
            ),
        ),
    )
    step, space, top = 0.172, 0.1, 0.5
    count = sum(len(g[2]) for g in groups)
    tall = count * step + len(groups) * (0.15 + space)
    figure = plt.figure(figsize=(WIDTH, top + tall + 0.42))
    left, wide = 1.72, 2.86
    pace = inches(figure, left, top, wide, tall)
    wrong = inches(figure, left + wide + 0.16, top, WIDTH - left - wide - 0.24, tall)
    shades = {small: "#7fbfab", usual: "#23816a", large: "#003528"}
    y = 0.0
    for title, flat, lines in groups:
        y += 0.15
        write(figure, 0.02, top + y, title, fontsize=7.2, fontweight="bold")
        first = y + 0.03
        for name, want, sizes in lines:
            y += step
            write(figure, left - 0.08, top + y, name, fontsize=7, ha="right")
            for k, n in enumerate(sizes):
                some = pick(rows, people=n, **want)
                at = y - 0.035 + (k - (len(sizes) - 1) / 2) * 0.052
                for axis, values in (
                    (pace, np.array([r["joint"] for r in some])),
                    (wrong, 100 * np.array([r["steady_error"] for r in some])),
                ):
                    ends = values > 4 if axis is pace else np.zeros(len(values), bool)
                    assert (values[ends] > 27).all()
                    assert values.min() > (0.1 if axis is pace else 0.2)
                    assert values[~ends].max() < (4 if axis is pace else 60)
                    axis.scatter(
                        values[~ends],
                        np.full((~ends).sum(), at),
                        s=5,
                        marker="D",
                        color=shades[n],
                        alpha=0.7,
                        lw=0,
                        zorder=3,
                    )
                    axis.scatter(
                        np.linspace(4.7, 5.35, 2)[: ends.sum()]
                        if ends.sum() > 1
                        else np.full(ends.sum(), 5.0),
                        np.full(ends.sum(), at),
                        s=13,
                        marker="D",
                        color="white",
                        ec=shades[n],
                        lw=1.0,
                        zorder=4,
                    )
                    axis.plot(
                        [np.median(values)] * 2,
                        [at - 0.034, at + 0.034],
                        color=INK,
                        lw=1.3,
                        zorder=5,
                        solid_capstyle="butt",
                    )
        wrong.plot([100 * flat] * 2, [first, y + 0.05], color=THREE, lw=1.3, zorder=2)
        y += space
        for axis in (pace, wrong):
            axis.axhline(y - 0.02, color=GRID, lw=0.7, zorder=0)
    for axis in (pace, wrong):
        axis.set_ylim(tall, 0)
        axis.set_yticks([])
        axis.set_xscale("log")
        axis.minorticks_off()
        axis.spines["left"].set_visible(False)
    pace.axvline(1, color=INK, lw=0.9, zorder=2)
    pace.axvspan(4.2, 6, color="#e9eaee", lw=0, zorder=0.5)
    pace.set_xlim(0.1, 6)
    pace.set_xticks(
        [0.1, 0.25, 0.5, 1, 2, 5], ["0.1", "0.25", "0.5", "1", "2", "failed"]
    )
    pace.minorticks_off()
    pace.set_xlabel("fitted / true pace")
    wrong.set_xlim(0.2, 60)
    wrong.set_xticks([0.3, 1, 3, 10, 30], ["0.3", "1", "3", "10", "30"])
    wrong.minorticks_off()
    wrong.set_xlabel("misplaced people (%)")
    heading(figure, left - 0.15, 0.17, "a", "Pace")
    heading(figure, left + wide + 0.02, 0.17, "b", "Steady density")
    place = left
    for n, name in ((small, "10,000"), (usual, "100,000"), (large, "3 million people")):
        figure.add_artist(
            Line2D(
                [(place + 0.03) / WIDTH],
                [1 - 0.355 / (top + tall + 0.42)],
                marker="D",
                ms=3.4,
                color=shades[n],
                lw=0,
            )
        )
        write(figure, place + 0.1, 0.38, name, fontsize=6.8)
        place += 0.56 if n == small else 0.6
    figure.add_artist(
        Line2D(
            [(place + 0.62) / WIDTH] * 2,
            [1 - 0.31 / (top + tall + 0.42), 1 - 0.4 / (top + tall + 0.42)],
            color=INK,
            lw=1.3,
        )
    )
    write(figure, place + 0.67, 0.38, "median", fontsize=6.8)
    key = left + wide + 0.2
    figure.add_artist(
        Line2D(
            [key / WIDTH] * 2,
            [1 - 0.31 / (top + tall + 0.42), 1 - 0.4 / (top + tall + 0.42)],
            color=THREE,
            lw=1.3,
        )
    )
    write(figure, key + 0.05, 0.38, "flat density", fontsize=6.8)
    save(figure, "limits")


# --- Figures 11 and 12: hidden states, and predictions from tracks ----------------------


def draw_hidden(data) -> None:
    """Taxis that drive or stand, and how many counts one crowd needs."""
    states = load("states")
    figure = plt.figure(figsize=(WIDTH, 2.3))
    top, tall = 0.42, 1.46
    axis = inches(figure, 0.02, top, tall, tall)
    for one, moves in zip(data["taxis_paths"], data["taxis_drives"], strict=True):
        axis.plot(*one.T, color="#8fb4db", lw=0.9, zorder=2)
        for low, high in runs(~moves):
            length = high - low
            axis.scatter(
                *one[low], s=4 + 1.4 * length, fc="white", ec=INK, lw=0.8, zorder=3
            )
        axis.scatter(
            *one[-1], s=9, color="#2a4f8c", lw=0.4, edgecolor="white", zorder=3.5
        )
    hall(axis)
    heading(figure, 0.02, 0.17, "a", "Counters see taxis,")
    write(figure, 0.17, 0.3, "not whether they drive", fontsize=8)
    write(
        figure,
        0.02,
        top + tall + 0.14,
        "\u25cb stops, larger if longer",
        fontsize=6.8,
        color=MUTED,
    )

    x = 2.2
    shades = {0.0: "#a9bdd6", 0.1: "#4c80ba", 0.3: "#131f47"}
    axis = inches(figure, x, top, 1.98, tall)
    for k, (extra, color) in enumerate(shades.items()):
        some = pick(states, extra=extra, share=0.5, wait=0, people=3_000_000)
        middle = []
        for j, name in enumerate(("two", "three", "four")):
            values = np.array([r[name] for r in some])
            at = j + (k - 1) * 0.16
            axis.scatter(
                at + np.linspace(-0.05, 0.05, len(values)),
                values,
                s=6,
                color=color,
                alpha=0.45,
                lw=0,
                zorder=3,
            )
            middle.append((at, np.median(values)))
        axis.plot(*zip(*middle, strict=True), color=color, lw=1.4, zorder=2.5)
        for at, value in middle:
            axis.scatter(at, value, s=24, marker="_", color=INK, lw=1.5, zorder=5)
        axis.text(
            -0.42,
            middle[0][1] * (1.0 if k else 1.32),
            f"{extra:.0%}",
            ha="center",
            va="center",
            fontsize=6.8,
        )
    pace_axis(axis, 0.064, 6.5)
    limit_band(axis, 0.064, 0.08, "limit of the search", 0.62)
    axis.set_xticks(range(3), ["two", "three", "four"])
    axis.tick_params(axis="x", length=0)
    axis.set(xlim=(-0.62, 2.4), xlabel="counts of one crowd of 3 million")
    axis.text(-0.55, 1.55, "extra taxis:", ha="left", va="center", color=MUTED, **NOTE)
    axis.grid(axis="x", visible=False)
    heading(figure, x - 0.4, 0.17, "b", "A hidden state costs one more count")

    x = 4.86
    axis = inches(figure, x, top, WIDTH - x - 0.06, tall)
    still = {"extra": 0.0, "people": 2000}
    start = np.array([r["four"] for r in pick(states, share=0.5, wait=0, **still)])
    groups = [(50.0, start, MUTED)]
    for wait, color in ((0, "#8fb4db"), (2, "#1b3a70")):
        line = [(50.0, np.median(start))]
        for share in (0.75, 1.0):
            some = pick(states, share=share, wait=wait, **still)
            at = 100 * share + (-1.1 if wait == 0 else 1.1)
            groups.append((at, np.array([r["four"] for r in some]), color))
            line.append((at, np.median(groups[-1][1])))
        axis.plot(*zip(*line, strict=True), color=color, lw=1.4, zorder=2.5)
    for at, values, color in groups:
        axis.scatter(
            at + np.linspace(-0.7, 0.7, len(values)),
            values,
            s=6,
            color=color,
            alpha=0.45,
            lw=0,
            zorder=3,
        )
        axis.scatter(
            at, np.median(values), s=24, marker="_", color=INK, lw=1.5, zorder=5
        )
    axis.text(45.2, 0.925, "balance", ha="left", va="center", **NOTE)
    pace_axis(axis, 0.68, 2.05, label=False)
    axis.set_yticks([0.75, 1, 1.25, 1.5, 2], ["0.75", "1", "1.25", "1.5", "2"])
    axis.set_xticks([50, 75, 100], ["50%", "75%", "100%"])
    axis.set(xlim=(44, 106), xlabel="taxis driving at the start")
    axis.text(76, 1.62, "counted at once", ha="center", va="center", **NOTE)
    axis.text(88, 0.8, "2 time units later", ha="center", va="center", **NOTE)
    axis.grid(axis="x", visible=False)
    heading(figure, x - 0.4, 0.17, "c", "The states must be mixed")
    save(figure, "hidden")


def runs(flags: np.ndarray) -> list[tuple[int, int]]:
    """First and last place of every unbroken run of true values."""
    padded = np.concatenate([[False], flags, [False]]).astype(int)
    change = np.diff(padded)
    return list(
        zip(np.flatnonzero(change == 1), np.flatnonzero(change == -1) - 1, strict=True)
    )


def draw_tracks(data) -> None:
    """What anonymous fits return, against two predictions from separate tracks."""
    rows = load("tracks")
    figure = plt.figure(figsize=(WIDTH, 2.3))
    top, tall = 0.42, 1.46
    axis = inches(figure, 0.02, top, tall, tall)
    spots = [
        (5 + 3 * np.cos(2 * np.pi * h / 12), 5 + 3 * np.sin(2 * np.pi * h / 12))
        for h in range(12)
    ]
    for hour, spot in enumerate(spots):
        axis.add_patch(
            plt.Circle(
                spot, 1.0, fc="#dbe7f4", ec="#4c80ba", lw=0.9, zorder=2, alpha=0.75
            )
        )
        near = -0.55 if hour in (3, 9) else 0.0
        axis.text(
            spot[0] + near,
            spot[1],
            f"{hour + 1}",
            ha="center",
            va="center",
            zorder=6,
            **NOTE,
        )
    hall(axis)
    heading(figure, 0.02, 0.17, "a", "Extra taxis gather")
    write(figure, 0.17, 0.3, "in a zone that moves", fontsize=8)
    write(
        figure,
        0.02,
        top + tall + 0.14,
        "number: hour of the day",
        fontsize=6.8,
        color=MUTED,
    )
    whole, mixed = "#1b3a70", "#8b909b"
    names = (
        {0.0: (0.172, 0.113), 0.1: (0.2, 0.143), 0.3: (0.238, 0.183), 1.0: (0.45, 0.4)},
        {
            0.0: (0.17, 0.112),
            0.1: (0.243, 0.136),
            0.3: (0.283, 0.2),
            1.0: (0.342, 0.45),
        },
    )
    for k, (x, title) in enumerate(
        ((2.3, "Second law: right"), (4.5, "Rule fitted to the tracks: wrong"))
    ):
        axis = inches(figure, x, top, 1.92, tall)
        axis.plot([0.1, 0.62], [0.1, 0.62], color=INK, lw=1.0, ls=(0, (4, 2)), zorder=2)
        for extra in sorted({r["extra"] for r in rows}):
            some, pair = pick(rows, extra=extra), []
            for kind, color, mark in (("whole", whole, "o"), ("mixed", mixed, "^")):
                found = np.array([r[f"{kind}_found"] for r in some])
                expected = np.median(
                    [r[f"{kind}_predicted" if k == 0 else "tracks"] for r in some]
                )
                pair.append((expected, np.median(found)))
                axis.scatter(
                    np.full(len(found), expected)
                    + np.linspace(-0.006, 0.006, len(found)),
                    found,
                    s=9,
                    color=color,
                    marker=mark,
                    alpha=0.7,
                    lw=0,
                    zorder=4,
                )
            axis.plot(*zip(*pair, strict=True), color="#4c80ba", lw=0.9, zorder=3)
            axis.text(
                *names[k][extra], f"{extra:.0%}", ha="center", va="center", **NOTE
            )
        axis.set(
            xlim=(0.1, 0.62),
            ylim=(0.1, 0.62),
            xlabel="diffusivity expected from tracks",
        )
        axis.set_xticks([0.2, 0.4, 0.6])
        axis.set_yticks([0.2, 0.4, 0.6], ["0.2", "0.4", "0.6"] if k == 0 else [])
        if k == 0:
            axis.set_ylabel("fit to anonymous counts")
            axis.scatter([0.13], [0.585], s=12, color=whole, marker="o", lw=0)
            axis.scatter([0.13], [0.535], s=12, color=mixed, marker="^", lw=0)
            axis.text(0.15, 0.585, "crowds of one hour each", va="center", **NOTE)
            axis.text(0.15, 0.535, "mixed over all hours", va="center", **NOTE)
        heading(figure, x - (0.4 if k == 0 else 0.05), 0.17, "bc"[k], title)
    save(figure, "tracks")


def draw_all() -> None:
    """Draw every figure."""
    data = np.load(STUDY / "illustration.npz")
    draw_overview(data)
    draw_mechanism(data)
    draw_identify(data)
    draw_contrast(data)
    draw_trap()
    draw_growth()
    draw_sweep()
    draw_zones()
    draw_density(data)
    draw_limits()
    draw_hidden(data)
    draw_tracks(data)


if __name__ == "__main__":
    draw_all()
