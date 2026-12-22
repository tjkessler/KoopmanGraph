"""Statistics that compare long trajectories when single values cannot match.

Forecasts of a chaotic system lose the exact path after a while but can still have the
right behavior. These functions compare spectra and distributions, and estimate the
largest Lyapunov exponent. :func:`compute_long_horizon_report` runs them together.

Inputs have time on the first axis, for example ``(T, N, F)``, unless ``dim`` says
otherwise. Values that are not finite raise a ``ValueError``.

References
----------
Welch, P. D. (1967). The use of fast Fourier transform for the estimation of power
spectra: a method based on time averaging over short, modified periodograms. *IEEE
Transactions on Audio and Electroacoustics*, 15(2), 70–73.
https://doi.org/10.1109/TAU.1967.1161901 (``Welch1967``)

Rosenstein, M. T., Collins, J. J., & De Luca, C. J. (1993). A practical method for
calculating largest Lyapunov exponents from small data sets. *Physica D: Nonlinear
Phenomena*, 65(1–2), 117–134. https://doi.org/10.1016/0167-2789(93)90009-P
(``Rosenstein1993Lyapunov``)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor

_EPS = 1e-12
WindowName = Literal["hann"]


def _require_finite(name: str, tensor: Tensor) -> None:
    """Raise an error if a tensor has values that are not finite.

    Parameters
    ----------
    name : str
        Name used in the error message.
    tensor : Tensor
        Tensor to check.

    Raises
    ------
    ValueError
        If ``tensor`` has values that are not finite.
    """
    if not torch.isfinite(tensor).all():
        msg = f"{name} must be finite (no NaN/Inf)"
        raise ValueError(msg)


def _move_time_first(series: Tensor, dim: int) -> Tensor:
    """Move time to the first axis and flatten the others.

    Parameters
    ----------
    series : Tensor
        The series.
    dim : int
        Axis of time.

    Returns
    -------
    Tensor
        Array with shape ``(T, num_channels)``.

    Raises
    ------
    ValueError
        If ``series`` is a single number, or ``dim`` is not one of its dimensions.
    """
    if series.ndim < 1:
        msg = f"series must have at least 1 dimension, got shape {tuple(series.shape)}"
        raise ValueError(msg)
    time_dim = dim if dim >= 0 else series.ndim + dim
    if time_dim < 0 or time_dim >= series.ndim:
        msg = f"dim={dim} is out of range for series shape {tuple(series.shape)}"
        raise ValueError(msg)
    moved = series.transpose(0, time_dim).contiguous()
    time_len = moved.shape[0]
    return moved.reshape(time_len, -1)


def _hann_window(length: int, *, dtype: torch.dtype, device: torch.device) -> Tensor:
    """Return a periodic Hann window.

    Parameters
    ----------
    length : int
        Number of samples, at least 2.
    dtype : torch.dtype
        Data type of the window.
    device : torch.device
        Device of the window.

    Returns
    -------
    Tensor
        Window with shape ``(L,)``.

    Raises
    ------
    ValueError
        If ``length`` is below 2.
    """
    if length < 2:
        msg = f"segment_length must be >= 2, got {length}"
        raise ValueError(msg)
    n = torch.arange(length, dtype=dtype, device=device)
    return 0.5 - 0.5 * torch.cos(2.0 * torch.pi * n / length)


def power_spectral_density(
    series: Tensor,
    *,
    dim: int = 0,
    segment_length: int | None = None,
    overlap: float = 0.5,
    window: WindowName = "hann",
) -> Tensor:
    """Estimate the power spectrum of a series with Welch's method.

    The series is cut into overlapping segments. Their spectra, computed with a Hann
    window, are averaged. Every channel is treated separately.

    Parameters
    ----------
    series : Tensor
        The series, for example with shape ``(T,)``, ``(T, N)``, or ``(T, N, F)``.
    dim : int, optional
        Axis of time. Default is ``0``.
    segment_length : int or None, optional
        Number of samples per segment. Default is 256, or ``T`` for shorter series. More
        samples resolve frequencies better but leave more noise.
    overlap : float, optional
        Share by which segments overlap, in ``[0, 1)``. Default is ``0.5``.
    window : {"hann"}, optional
        Shape of the window. ``"hann"`` is the only one.

    Returns
    -------
    Tensor
        Power per frequency and channel, with shape ``(segment_length // 2 + 1,
        num_channels)``. Row ``k`` belongs to frequency ``k / segment_length`` in cycles
        per sample.

    Raises
    ------
    ValueError
        If an argument is out of range or the series is not finite.

    Notes
    -----
    The spectrum is one-sided: positive and negative frequencies are added.

    References
    ----------
    Welch (1967), IEEE Trans. Audio Electroacoust. 15(2):70–73.
    https://doi.org/10.1109/TAU.1967.1161901 (``Welch1967``)
    """
    _require_finite("series", series)
    if window != "hann":
        msg = f'window must be "hann", got {window!r}'
        raise ValueError(msg)
    if not 0.0 <= overlap < 1.0:
        msg = f"overlap must be in [0, 1), got {overlap}"
        raise ValueError(msg)

    flat = _move_time_first(series, dim)
    time_len, num_channels = flat.shape
    if time_len < 2:
        msg = f"series time length must be >= 2, got {time_len}"
        raise ValueError(msg)

    seg_len = min(256, time_len) if segment_length is None else int(segment_length)
    if seg_len < 2:
        msg = f"segment_length must be >= 2, got {seg_len}"
        raise ValueError(msg)
    if seg_len > time_len:
        msg = f"segment_length ({seg_len}) cannot exceed time length ({time_len})"
        raise ValueError(msg)

    hop = max(1, int(round(seg_len * (1.0 - overlap))))
    starts = list(range(0, time_len - seg_len + 1, hop))
    if not starts:
        starts = [0]

    win = _hann_window(seg_len, dtype=flat.dtype, device=flat.device)
    window_power = torch.sum(win * win)
    # One-sided spectrum per sample. The first and last frequency are not doubled.
    scale = 2.0 / (window_power * 1.0)

    accum = torch.zeros(
        seg_len // 2 + 1,
        num_channels,
        dtype=flat.dtype,
        device=flat.device,
    )
    for start in starts:
        segment = flat[start : start + seg_len] * win.unsqueeze(1)
        spectrum = torch.fft.rfft(segment, dim=0)
        periodogram = (spectrum.real.square() + spectrum.imag.square()) * scale
        periodogram[0].mul_(0.5)
        if seg_len % 2 == 0:
            periodogram[-1].mul_(0.5)
        accum = accum + periodogram
    return accum / len(starts)


def spectral_distance(
    prediction: Tensor,
    target: Tensor,
    *,
    dim: int = 0,
    eps: float = _EPS,
    segment_length: int | None = None,
    overlap: float = 0.5,
) -> Tensor:
    """Compare the power spectra of two series.

    The distance is the mean absolute difference of the logarithms,

    .. math::

        \\frac{1}{F C}\\sum_{f,c}
        \\bigl|\\log_{10}(P_{f,c}+\\varepsilon)
        - \\log_{10}(Q_{f,c}+\\varepsilon)\\bigr|

    over ``F`` frequencies and ``C`` channels. The logarithm keeps the strongest
    frequencies from dominating. A value of 1 means that the spectra differ by a factor
    of ten on average.

    Parameters
    ----------
    prediction : Tensor
        Predicted series.
    target : Tensor
        Observed series with the same shape.
    dim : int, optional
        Axis of time. Default is ``0``.
    eps : float, optional
        Added before the logarithm, positive. Default is ``1e-12``.
    segment_length : int or None, optional
        Number of samples per segment; see :func:`power_spectral_density`.
    overlap : float, optional
        Share by which segments overlap; see :func:`power_spectral_density`.

    Returns
    -------
    Tensor
        The distance, zero for equal spectra.

    Raises
    ------
    ValueError
        If shapes differ, ``eps <= 0``, a value is not finite, or ``dim``,
        ``segment_length``, or ``overlap`` does not fit the series.
    """
    if prediction.shape != target.shape:
        msg = (
            "prediction and target must have the same shape, got "
            f"{tuple(prediction.shape)} vs {tuple(target.shape)}"
        )
        raise ValueError(msg)
    if eps <= 0:
        msg = f"eps must be positive, got {eps}"
        raise ValueError(msg)
    pred_psd = power_spectral_density(
        prediction,
        dim=dim,
        segment_length=segment_length,
        overlap=overlap,
    )
    target_psd = power_spectral_density(
        target,
        dim=dim,
        segment_length=segment_length,
        overlap=overlap,
    )
    log_pred = torch.log10(pred_psd + eps)
    log_target = torch.log10(target_psd + eps)
    return torch.mean(torch.abs(log_pred - log_target))


def invariant_measure_distance(
    prediction: Tensor,
    target: Tensor,
    *,
    dim: int = 0,
    per_node: bool = False,
) -> Tensor:
    """Compare the distributions of values of two series.

    The distance is the Wasserstein-1 distance of the values, ignoring their order in
    time:

    .. math::

        W_1(\\mu,\\nu) = \\frac{1}{n}\\sum_{i=1}^{n}
        \\lvert x_{(i)} - y_{(i)}\\rvert

    with the sorted values of each channel. It is in the units of the data.

    Parameters
    ----------
    prediction : Tensor
        Predicted series.
    target : Tensor
        Observed series with the same shape.
    dim : int, optional
        Axis of time. Default is ``0``.
    per_node : bool, optional
        Return one distance per channel instead of their mean. Default is ``False``.

    Returns
    -------
    Tensor
        The distance, or one per channel with shape ``(num_channels,)``.

    Raises
    ------
    ValueError
        If shapes differ or a value is not finite.
    """
    if prediction.shape != target.shape:
        msg = (
            "prediction and target must have the same shape, got "
            f"{tuple(prediction.shape)} vs {tuple(target.shape)}"
        )
        raise ValueError(msg)
    _require_finite("prediction", prediction)
    _require_finite("target", target)

    pred = _move_time_first(prediction, dim)
    tgt = _move_time_first(target, dim)
    pred_sorted, _ = torch.sort(pred, dim=0)
    tgt_sorted, _ = torch.sort(tgt, dim=0)
    per_channel = torch.mean(torch.abs(pred_sorted - tgt_sorted), dim=0)
    if per_node:
        return per_channel
    return torch.mean(per_channel)


def _delay_embedding(series_1d: Tensor, embedding_dim: int, delay: int) -> Tensor:
    """Stack delayed copies of a series.

    Parameters
    ----------
    series_1d : Tensor
        Series with shape ``(T,)``.
    embedding_dim : int
        Number of copies, at least 2.
    delay : int
        Delay between copies in samples.

    Returns
    -------
    Tensor
        Array with shape ``(T - (m - 1) * delay, m)`` for ``m`` copies.

    Raises
    ------
    ValueError
        If ``series_1d`` is too short for two vectors with this ``embedding_dim`` and
        ``delay``.
    """
    time_len = int(series_1d.numel())
    n_vectors = time_len - (embedding_dim - 1) * delay
    if n_vectors < 2:
        msg = (
            "series too short for delay embedding with "
            f"embedding_dim={embedding_dim}, delay={delay} "
            f"(length={time_len})"
        )
        raise ValueError(msg)
    return torch.stack(
        [series_1d[i * delay : i * delay + n_vectors] for i in range(embedding_dim)],
        dim=1,
    )


def _rosenstein_delay_theiler(
    series_1d: Tensor,
    *,
    embedding_dim: int,
    trajectory_len: int,
    min_neighbors: int,
    delay: int | None,
    theiler: int | None,
) -> tuple[int, int]:
    """Choose the delay and the minimum time between neighbors.

    Parameters
    ----------
    series_1d : Tensor
        Series with shape ``(T,)``.
    embedding_dim : int
        Number of delayed copies.
    trajectory_len : int
        Number of steps over which neighbors are followed.
    min_neighbors : int
        Smallest number of delay vectors that must remain.
    delay : int or None
        Delay to use, or ``None`` to choose it from the autocorrelation.
    theiler : int or None
        Minimum time to use, or ``None`` for the mean period.

    Returns
    -------
    tuple of int
        ``(delay, theiler)`` in samples.

    Raises
    ------
    ValueError
        If ``delay`` is given and below 1.
    """
    n = int(series_1d.numel())
    # Without subtracting the mean, the autocorrelation stays high at every lag and
    # leaks into the padded spectrum.
    series_1d = series_1d - series_1d.mean()
    max_tsep_factor = 0.25
    # One length for both the autocorrelation and the mean period.
    n_fft = n * 2 - 1
    spectrum = torch.fft.rfft(series_1d, n=n_fft)
    if theiler is None:
        freqs = torch.fft.rfftfreq(n_fft, d=1.0, device=series_1d.device)
        psd = spectrum.real.square() + spectrum.imag.square()
        power = psd[1:].sum()
        if power <= 0:
            theiler = 1
        else:
            mean_freq = float((freqs[1:] * psd[1:]).sum() / power)
            theiler = int(math.ceil(1.0 / mean_freq)) if mean_freq > 0 else 1
        theiler = max(1, min(theiler, int(max_tsep_factor * n)))
    else:
        theiler = max(1, int(theiler))

    if delay is None:
        # Autocorrelation from the spectrum. The delay is where it drops to 1 - 1/e.
        acorr = torch.fft.irfft(spectrum * torch.conj(spectrum), n=n_fft)
        acorr = torch.roll(acorr, shifts=n - 1)
        threshold = acorr[n - 1] * (1.0 - 1.0 / math.e)

        def _neighbors_remaining(lag: int) -> int:
            """Return how many delay vectors remain for a delay.

            Parameters
            ----------
            lag : int
                Delay in samples.

            Returns
            -------
            int
                Number of vectors that can be followed.
            """
            min_len = (embedding_dim - 1) * lag + trajectory_len + theiler * 2
            return max(0, n - min_len)

        delay = 1
        for lag in range(1, n):
            delay = lag
            if acorr[n - 1 + lag] < threshold or acorr[n - 1 - lag] < threshold:
                break
            if _neighbors_remaining(lag) < min_neighbors:
                break
    else:
        delay = int(delay)
        if delay < 1:
            msg = f"delay must be >= 1, got {delay}"
            raise ValueError(msg)
    return delay, theiler


def largest_lyapunov_exponent(
    series: Tensor,
    *,
    dim: int = 0,
    delay: int | None = None,
    embedding_dim: int = 10,
    fit_range: tuple[int, int] | None = None,
    dt: float = 1.0,
    theiler: int | None = None,
    trajectory_len: int = 20,
    fit_offset: int = 0,
    channel: int = 0,
    min_neighbors: int = 20,
) -> Tensor:
    """Estimate the largest Lyapunov exponent, the rate at which paths separate.

    A positive value indicates chaos. The method of Rosenstein et al. (1993) finds, for
    each point of the path, a close point at another time, and fits a line to the
    logarithm of their growing distance.

    Parameters
    ----------
    series : Tensor
        The series. With several channels, only ``channel`` is used.
    dim : int, optional
        Axis of time. Default is ``0``.
    delay : int or None, optional
        Delay in samples between the coordinates of a point. ``None`` (default) uses the
        lag at which the autocorrelation drops to ``1 - 1/e``.
    embedding_dim : int, optional
        Number of delayed coordinates. Default is ``10``.
    fit_range : tuple of int or None, optional
        First and last step of the line fit. ``None`` uses the steps from ``fit_offset``
        on. Choose the part where the curve is straight.
    dt : float, optional
        Time between samples. The exponent is per unit of it. Default is ``1.0``.
    theiler : int or None, optional
        Neighbors must be more than this many samples apart in time. ``None`` (default)
        uses the mean period, at most a quarter of the series.
    trajectory_len : int, optional
        Number of steps over which neighbors are followed. Default is ``20``. Extended
        if ``fit_range`` needs more.
    fit_offset : int, optional
        Steps to skip at the start if ``fit_range`` is ``None``. Default is ``0``.
    channel : int, optional
        Channel to use. Default is ``0``.
    min_neighbors : int, optional
        Smallest number of points required when the delay is chosen automatically.
        Default is ``20``.

    Returns
    -------
    Tensor
        The exponent, per unit time.

    Raises
    ------
    ValueError
        If an argument is invalid, a value is not finite, or too few neighbors remain
        for the fit.

    Notes
    -----
    The result depends on the delay, the number of coordinates, and the range of the
    fit. Vary them before you trust it. The cost grows with the square of the length of
    the series.

    References
    ----------
    Rosenstein, Collins & De Luca (1993), Physica D 65(1–2):117–134.
    https://doi.org/10.1016/0167-2789(93)90009-P (``Rosenstein1993Lyapunov``)
    """
    _require_finite("series", series)
    if embedding_dim < 2:
        msg = f"embedding_dim must be >= 2, got {embedding_dim}"
        raise ValueError(msg)
    if dt <= 0:
        msg = f"dt must be positive, got {dt}"
        raise ValueError(msg)
    if trajectory_len < 2:
        msg = f"trajectory_len must be >= 2, got {trajectory_len}"
        raise ValueError(msg)
    if fit_offset < 0:
        msg = f"fit_offset must be >= 0, got {fit_offset}"
        raise ValueError(msg)

    flat = _move_time_first(series, dim)
    if channel < 0 or channel >= flat.shape[1]:
        msg = (
            f"channel={channel} is out of range for series with "
            f"{flat.shape[1]} channel(s)"
        )
        raise ValueError(msg)
    series_1d = flat[:, channel].contiguous()

    if fit_range is not None:
        i_start, i_end = int(fit_range[0]), int(fit_range[1])
        if i_start < 0 or i_end < i_start:
            msg = f"fit_range must satisfy 0 <= i_start <= i_end, got {fit_range}"
            raise ValueError(msg)
        trajectory_len = max(trajectory_len, i_end + 1)

    delay_v, theiler_v = _rosenstein_delay_theiler(
        series_1d,
        embedding_dim=embedding_dim,
        trajectory_len=trajectory_len,
        min_neighbors=min_neighbors,
        delay=delay,
        theiler=theiler,
    )
    orbit = _delay_embedding(series_1d, embedding_dim, delay_v)
    n_orbit = orbit.shape[0]
    ntraj = n_orbit - trajectory_len + 1
    if ntraj <= theiler_v * 2 + 2:
        msg = (
            "series too short for Rosenstein search with "
            f"delay={delay_v}, theiler={theiler_v}, "
            f"trajectory_len={trajectory_len}, embedding_dim={embedding_dim}"
        )
        raise ValueError(msg)

    # Nearest neighbor of each point, at least ``theiler`` samples away in time.
    dists = torch.cdist(orbit[:ntraj], orbit[:ntraj])
    for i in range(ntraj):
        lo = max(0, i - theiler_v)
        hi = min(ntraj, i + theiler_v + 1)
        dists[i, lo:hi] = float("inf")
    if not torch.isfinite(dists).any(dim=1).all():
        msg = "Theiler window leaves no valid neighbor for at least one orbit vector"
        raise ValueError(msg)
    neighbor_index = torch.argmin(dists, dim=1)

    div_traj = torch.empty(trajectory_len, dtype=orbit.dtype, device=orbit.device)
    base = torch.arange(ntraj, device=orbit.device)
    for step in range(trajectory_len):
        delta = orbit[base + step] - orbit[neighbor_index + step]
        dist = torch.linalg.vector_norm(delta, dim=1)
        positive = dist > 0
        if not bool(positive.any()):
            div_traj[step] = float("-inf")
        else:
            div_traj[step] = torch.log(dist[positive]).mean()

    steps = torch.arange(trajectory_len, dtype=orbit.dtype, device=orbit.device)
    finite = torch.isfinite(div_traj)
    steps = steps[finite]
    curve = div_traj[finite]
    if fit_range is not None:
        i_start, i_end = int(fit_range[0]), int(fit_range[1])
        mask = (steps >= i_start) & (steps <= i_end)
        steps = steps[mask]
        curve = curve[mask]
    else:
        steps = steps[fit_offset:]
        curve = curve[fit_offset:]
    if steps.numel() < 2:
        msg = "not enough finite divergence points to fit a Lyapunov slope"
        raise ValueError(msg)

    steps_c = steps - steps.mean()
    curve_c = curve - curve.mean()
    denom = torch.sum(steps_c * steps_c)
    if float(denom.item()) <= 0:
        msg = "degenerate fit window for Lyapunov slope"
        raise ValueError(msg)
    slope_per_sample = torch.sum(steps_c * curve_c) / denom
    return slope_per_sample / dt


@dataclass(frozen=True)
class LongHorizonReport:
    """Comparison of two long trajectories.

    Attributes
    ----------
    spectral_distance : float
        Mean difference of the logarithms of the power spectra.
    invariant_measure_distance : float
        Mean Wasserstein-1 distance of the values, in the units of the data.
    largest_lyapunov_exponent : float or None
        Exponent of the observed series, or ``None`` if not requested.
    num_steps : int
        Number of samples compared.
    """

    spectral_distance: float
    invariant_measure_distance: float
    largest_lyapunov_exponent: float | None
    num_steps: int


def compute_long_horizon_report(
    prediction: Tensor,
    target: Tensor,
    *,
    dim: int = 0,
    eps: float = _EPS,
    lyapunov: bool = False,
    lyapunov_kwargs: dict[str, object] | None = None,
) -> LongHorizonReport:
    """Compare the long-term behavior of a forecast with observations.

    Parameters
    ----------
    prediction : Tensor
        Predicted series.
    target : Tensor
        Observed series with the same shape.
    dim : int, optional
        Axis of time. Default is ``0``.
    eps : float, optional
        Added to the power before the logarithm in :func:`spectral_distance`.
    lyapunov : bool, optional
        Also estimate the largest Lyapunov exponent of ``target``. Slow for long series.
        Default is ``False``.
    lyapunov_kwargs : dict or None, optional
        Arguments for :func:`largest_lyapunov_exponent`.

    Returns
    -------
    LongHorizonReport
        The comparison.

    Raises
    ------
    ValueError
        If ``prediction`` and ``target`` have different shapes or fewer than two
        samples, a value is not finite, or the series is too short for the Lyapunov
        exponent.
    """
    if prediction.shape != target.shape:
        msg = (
            "prediction and target must have the same shape, got "
            f"{tuple(prediction.shape)} vs {tuple(target.shape)}"
        )
        raise ValueError(msg)
    time_dim = dim if dim >= 0 else prediction.ndim + dim
    num_steps = int(prediction.shape[time_dim])
    spec = float(spectral_distance(prediction, target, dim=dim, eps=eps).detach().cpu())
    w1 = float(invariant_measure_distance(prediction, target, dim=dim).detach().cpu())
    lle: float | None = None
    if lyapunov:
        kwargs = dict(lyapunov_kwargs or {})
        kwargs.setdefault("dim", dim)
        lle = float(largest_lyapunov_exponent(target, **kwargs).detach().cpu())
    return LongHorizonReport(
        spectral_distance=spec,
        invariant_measure_distance=w1,
        largest_lyapunov_exponent=lle,
        num_steps=num_steps,
    )


__all__ = [
    "LongHorizonReport",
    "compute_long_horizon_report",
    "invariant_measure_distance",
    "largest_lyapunov_exponent",
    "power_spectral_density",
    "spectral_distance",
]
