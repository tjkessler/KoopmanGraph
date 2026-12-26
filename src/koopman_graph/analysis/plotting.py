"""Plots of forecasts, Koopman spectra, and dispersion relations.

Plotting needs Matplotlib (``pip install matplotlib``). Without it the functions raise
``ImportError`` when called.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import numpy as np
from torch import Tensor

from koopman_graph.spectrum_types import KoopmanSpectrum

if TYPE_CHECKING:
    from collections.abc import Sequence

    from matplotlib.axes import Axes
    from matplotlib.collections import PathCollection

    from koopman_graph.data import GraphSnapshotSequence

SpectrumLimits = Literal["unit_disk", "data"]

_MATPLOTLIB_IMPORT_ERROR = (
    "Matplotlib is required for plots. "
    "Install with: pip install matplotlib  (or pip install 'koopman-graph[dev]')"
)

_MIN_DATA_HALF_SPAN = 1e-3
_DEFAULT_UNIT_DISK_PAD = 0.15
_DEFAULT_DATA_PAD = 0.05


def _require_pyplot():  # noqa: ANN202 — returns pyplot module
    """Import ``matplotlib.pyplot`` or explain how to install it.

    Returns
    -------
    module
        The ``matplotlib.pyplot`` module.

    Raises
    ------
    ImportError
        If Matplotlib is not installed.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - exercised when mpl missing
        raise ImportError(_MATPLOTLIB_IMPORT_ERROR) from exc
    return plt


def _as_complex_eigenvalues(
    spectrum: KoopmanSpectrum | Tensor | np.ndarray | Sequence[complex],
) -> np.ndarray:
    """Convert a spectrum or array of eigenvalues to a 1-D complex array.

    Parameters
    ----------
    spectrum : KoopmanSpectrum or complex array-like
        Spectrum object or eigenvalues.

    Returns
    -------
    ndarray
        Complex eigenvalues with shape ``(n,)``.
    """
    if isinstance(spectrum, KoopmanSpectrum):
        values = spectrum.eigenvalues.detach().cpu().numpy()
    elif isinstance(spectrum, Tensor):
        values = spectrum.detach().cpu().numpy()
    else:
        values = np.asarray(spectrum)

    flat = np.asarray(values, dtype=np.complex128).reshape(-1)
    return flat


def _unit_disk_limits(*, pad: float) -> tuple[float, float, float, float]:
    """Return axis limits that frame the unit disk.

    Parameters
    ----------
    pad : float
        Padding beyond the unit circle as a fraction of radius 1.

    Returns
    -------
    tuple of float
        Axis limits ``(xmin, xmax, ymin, ymax)``.
    """
    extent = 1.0 + pad
    return (-extent, extent, -extent, extent)


def _data_limits(
    real: np.ndarray,
    imag: np.ndarray,
    *,
    pad: float,
) -> tuple[float, float, float, float]:
    """Return equal-aspect axis limits that frame the eigenvalues.

    Parameters
    ----------
    real, imag : ndarray
        Real and imaginary parts of the eigenvalues.
    pad : float
        Margin as a fraction of half the larger extent.

    Returns
    -------
    tuple of float
        Axis limits ``(xmin, xmax, ymin, ymax)``. Empty inputs use the unit-disk frame,
        and identical points get a small minimum extent.
    """
    if real.size == 0:
        return _unit_disk_limits(pad=_DEFAULT_UNIT_DISK_PAD)

    x_min = float(np.min(real))
    x_max = float(np.max(real))
    y_min = float(np.min(imag))
    y_max = float(np.max(imag))

    x_span = x_max - x_min
    y_span = y_max - y_min
    half_span = 0.5 * max(x_span, y_span, 0.0)
    # Identical eigenvalues need a minimum extent.
    half_span = max(half_span, _MIN_DATA_HALF_SPAN)
    half_span = half_span * (1.0 + max(pad, 0.0))

    x_center = 0.5 * (x_min + x_max)
    y_center = 0.5 * (y_min + y_max)
    return (
        x_center - half_span,
        x_center + half_span,
        y_center - half_span,
        y_center + half_span,
    )


def plot_spectrum(
    spectrum: KoopmanSpectrum | Tensor | np.ndarray | Sequence[complex],
    *,
    ax: Axes | None = None,
    limits: SpectrumLimits = "unit_disk",
    pad: float | None = None,
    show_unit_circle: bool = True,
    cmap: str = "viridis",
    point_size: float = 45.0,
    annotate_untrustworthy: bool = False,
    residual_tolerance: float = 1e-2,
) -> PathCollection:
    """Plot discrete-time Koopman eigenvalues in the complex plane.

    Points inside the unit circle decay, points on it persist, and points outside grow.

    Parameters
    ----------
    spectrum : KoopmanSpectrum or complex array-like
        Discrete-time eigenvalues, colored by magnitude :math:`|\\lambda|`.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on. ``None`` creates a square figure.
    limits : {"unit_disk", "data"}, optional
        ``"unit_disk"`` (default) shows the full unit circle. ``"data"`` zooms to the
        eigenvalues. Both keep equal aspect.
    pad : float, optional
        Margin as a fraction of half the framed extent. Default is ``0.15`` for
        ``"unit_disk"`` (limits ``[-1.15, 1.15]``) and ``0.05`` for ``"data"``.
    show_unit_circle : bool, optional
        Draw the unit circle. Default is ``True``.
    cmap : str, optional
        Matplotlib colormap for ``|λ|``. Default is ``"viridis"``.
    point_size : float, optional
        Scatter marker size. Default is ``45``.
    annotate_untrustworthy : bool, optional
        Mark modes whose stored residual exceeds ``residual_tolerance``. Has an effect
        only when ``spectrum`` is a :class:`~koopman_graph.KoopmanSpectrum` with
        ``residuals``. Default is ``False``.
    residual_tolerance : float, optional
        Largest residual of a mode that is not marked. Default is ``1e-2``.

    Returns
    -------
    matplotlib.collections.PathCollection
        Scatter points, which you can pass to ``fig.colorbar``.

    Raises
    ------
    ImportError
        If Matplotlib is not installed.
    ValueError
        If ``limits`` is not ``"unit_disk"`` or ``"data"``, ``pad`` is
        negative, or ``residual_tolerance`` is not positive.
    """
    plt = _require_pyplot()

    if limits not in ("unit_disk", "data"):
        msg = f'limits must be "unit_disk" or "data", got {limits!r}'
        raise ValueError(msg)

    if pad is None:
        pad = _DEFAULT_UNIT_DISK_PAD if limits == "unit_disk" else _DEFAULT_DATA_PAD
    if pad < 0:
        msg = f"pad must be non-negative, got {pad}"
        raise ValueError(msg)
    if residual_tolerance <= 0:
        msg = f"residual_tolerance must be positive, got {residual_tolerance}"
        raise ValueError(msg)

    eigenvalues = _as_complex_eigenvalues(spectrum)
    real = eigenvalues.real
    imag = eigenvalues.imag
    if isinstance(spectrum, KoopmanSpectrum):
        magnitudes = spectrum.magnitudes.detach().cpu().numpy().reshape(-1)
        if magnitudes.shape != eigenvalues.shape:
            magnitudes = np.abs(eigenvalues)
    else:
        magnitudes = np.abs(eigenvalues)

    if ax is None:
        _, ax = plt.subplots(figsize=(5.5, 5.5))

    if show_unit_circle:
        theta = np.linspace(0.0, 2.0 * np.pi, 256)
        ax.plot(
            np.cos(theta),
            np.sin(theta),
            color="0.6",
            linewidth=1.5,
            zorder=1,
            label="unit circle",
        )

    scatter = ax.scatter(
        real,
        imag,
        c=magnitudes if magnitudes.size else None,
        cmap=cmap if magnitudes.size else None,
        s=point_size,
        zorder=3,
    )

    if (
        annotate_untrustworthy
        and isinstance(spectrum, KoopmanSpectrum)
        and spectrum.residuals is not None
        and eigenvalues.size
    ):
        residuals = spectrum.residuals.detach().cpu().numpy().reshape(-1)
        untrustworthy = residuals > residual_tolerance
        if np.any(untrustworthy):
            ax.scatter(
                real[untrustworthy],
                imag[untrustworthy],
                marker="x",
                c="0.25",
                s=point_size * 1.4,
                linewidths=1.5,
                zorder=4,
                label="untrustworthy",
            )

    ax.axhline(0.0, color="0.85", linewidth=0.8, zorder=0)
    ax.axvline(0.0, color="0.85", linewidth=0.8, zorder=0)
    ax.set_xlabel(r"Re($\lambda$)")
    ax.set_ylabel(r"Im($\lambda$)")
    ax.set_aspect("equal", adjustable="box")

    if limits == "unit_disk":
        xmin, xmax, ymin, ymax = _unit_disk_limits(pad=pad)
    else:
        xmin, xmax, ymin, ymax = _data_limits(real, imag, pad=pad)
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)

    return scatter


def plot_dispersion(relation, ax=None):
    """Plot growth rate against graph wavenumber.

    Parameters
    ----------
    relation : DispersionRelation
        Result of :func:`~koopman_graph.analysis.graph_dispersion`.
    ax : matplotlib.axes.Axes or None, optional
        Axes to draw on. ``None`` creates a figure.

    Returns
    -------
    matplotlib.axes.Axes
        Axes with one point per graph mode, at its largest growth rate.
    """
    plt = _require_pyplot()
    if ax is None:
        _, ax = plt.subplots()
    ax.scatter(
        relation.wavenumbers.detach().cpu().numpy(),
        relation.growth_rates.detach().cpu().numpy(),
        s=24,
    )
    ax.set_xlabel("graph-Fourier wavenumber")
    ax.set_ylabel("temporal growth rate")
    return ax


def _node_positions(nodes: Sequence[int | str], labels: list[object]) -> list[int]:
    """Return the positions of nodes that are given by name or position.

    Parameters
    ----------
    nodes : sequence of int or str
        The nodes. A single one also works.
    labels : list
        Names of all nodes.

    Returns
    -------
    list of int
        The positions.

    Raises
    ------
    ValueError
        If a node does not exist.
    """
    if isinstance(nodes, str) or not hasattr(nodes, "__iter__"):
        nodes = [nodes]  # type: ignore[list-item]
    numbers_are_names = any(isinstance(label, (int, np.integer)) for label in labels)
    found = []
    for node in nodes:
        if node in labels:
            found.append(labels.index(node))
        elif (
            isinstance(node, (int, np.integer))
            and not numbers_are_names
            and 0 <= node < len(labels)
        ):
            found.append(int(node))
        else:
            msg = f"there is no node {node!r}; the first names are {labels[:5]}"
            raise ValueError(msg)
    return found


def plot_forecast(
    model: object,
    sequence: GraphSnapshotSequence,
    *,
    steps: int,
    start: int | None = None,
    nodes: Sequence[int | str] | None = None,
    channel: int = 0,
    name: str | None = None,
    ax: Axes | None = None,
) -> Axes:
    """Plot a forecast over the measured values, node by node.

    Use a recording that the model was not fitted to. The title compares the error over
    all nodes with that of repeating the last value.

    Parameters
    ----------
    model : object
        Any fitted model with ``predict``.
    sequence : GraphSnapshotSequence
        Recording. Its control inputs and changing graphs are given to the model.
    steps : int
        Number of steps to forecast.
    start : int or None, optional
        Position of the snapshot from which the forecast starts. Default is the last one
        that leaves room for ``steps`` measured values.
    nodes : sequence of int or str, or None, optional
        Nodes to draw, by position or by their name in ``entity_ids``. If names are
        numbers, use the names. Default is the three nodes whose values vary most during
        the forecast.
    channel : int, optional
        Position of the channel. Default is ``0``.
    name : str or None, optional
        Label of the vertical axis.
    ax : matplotlib.axes.Axes or None, optional
        Axes to draw on. ``None`` creates a figure.

    Returns
    -------
    matplotlib.axes.Axes
        Axes with measured values as solid and forecasts as dashed lines.

    Raises
    ------
    ImportError
        If Matplotlib is not installed.
    ValueError
        If ``steps`` or ``start`` does not fit the recording, or a node does not exist.

    Warns
    -----
    UserWarning
        If a model of rates of change meets unevenly spaced snapshots. The forecast then
        has equal steps, so the curves and the error do not belong together. Use
        ``predict_at`` for such a recording.
    """
    from koopman_graph.data import resolve_sequence
    from koopman_graph.data.scaling import stack_loss_masks
    from koopman_graph.data.validation import warn_about_ignored_times
    from koopman_graph.metrics import _model_lookback, _predict_origin

    plt = _require_pyplot()
    sequence = resolve_sequence(sequence)
    last = len(sequence) - 1 - steps
    start = last if start is None else start
    if steps < 1 or not 0 <= start <= last:
        msg = (
            f"a forecast of {steps} steps from snapshot {start} does not fit into "
            f"{len(sequence)} snapshots"
        )
        raise ValueError(msg)
    if getattr(model, "is_continuous", False):
        warn_about_ignored_times(sequence, float(model.time_step), "plot_forecast")
    forecast = _predict_origin(
        model,
        sequence,
        start,
        steps=steps,
        lookback=_model_lookback(model, None),
        topology_policy="auto",
    )[..., channel].numpy()
    values = np.stack([snapshot.x[:, channel].cpu().numpy() for snapshot in sequence])
    values = values.astype(np.float64)
    known = values[start].copy()
    mask = stack_loss_masks(sequence)
    if mask is not None:
        values[~mask.cpu().numpy().astype(bool)] = np.nan
    future = values[start + 1 : start + 1 + steps]
    error = np.sqrt(np.nanmean((forecast - future) ** 2))
    repeated = np.sqrt(np.nanmean((known - future) ** 2))
    labels = list(sequence.entity_ids or range(sequence.num_nodes))
    if nodes is None:
        spread = np.nan_to_num(np.nanstd(np.where(np.isnan(future), known, future), 0))
        chosen = sorted(np.argsort(-spread, kind="stable")[:3].tolist())
    else:
        chosen = _node_positions(nodes, labels)
    if ax is None:
        _, ax = plt.subplots(figsize=(8.0, 3.6))
    shown = max(0, start - steps)
    times = np.arange(len(values))
    for position, node in enumerate(chosen):
        color = f"C{position}"
        ax.plot(
            times[shown : start + steps + 1],
            values[shown : start + steps + 1, node],
            color=color,
            linewidth=1.6,
            label=f"{labels[node]}",
        )
        ax.plot(
            times[start : start + steps + 1],
            np.concatenate([known[node : node + 1], forecast[:, node]]),
            color=color,
            linestyle="--",
            linewidth=1.6,
        )
    ax.axvline(start, color="0.6", linewidth=1.0)
    ax.set_xlabel("snapshot")
    ax.set_ylabel(name or f"channel {channel}")
    ax.set_title(
        f"solid: measured, dashed: forecast. RMSE {error:.3g}, "
        f"last value repeated {repeated:.3g}",
        fontsize="medium",
        loc="left",
    )
    ax.legend(title="node", frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    return ax
