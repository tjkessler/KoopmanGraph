"""Track how a sequence of spectra approaches an instability.

:func:`~koopman_graph.analysis.monitor_critical_transition` takes spectra fitted on
successive time windows and follows two quantities. The gap between the closest pair of
eigenvalues

.. math::

    \\gamma_t = \\min_{i\\neq j}\\lvert\\lambda_i(t)-\\lambda_j(t)\\rvert

closes when two modes merge. The stability margin :math:`1-\\rho(K_t)` (or
:math:`-\\max\\operatorname{Re}\\mu` for generators) closes when the slowest mode
approaches the stability boundary, which is called critical slowing down. A single
eigenvalue can reach the unit circle while the gap stays open, so read both.

The report also flags spectra whose eigenvector condition number :math:`\\kappa(V)` is
so large that modes are nearly linearly dependent. All three are heuristics: a closing
margin or gap is a reason to look closer, and no threshold is supplied that predicts a
transition.

See Also
--------
:class:`~koopman_graph.spectrum_types.SpectralDiagnostics`
    Eigenvector condition number behind the near-defectivity flag.
:func:`~koopman_graph.analysis.resolvent_norm_grid`
    How far small perturbations can move the eigenvalues of one operator.

References
----------
Ghosh, R. (2025). Neural Koopman forecasting for critical transitions in infrastructure
networks. *Intelligent Systems with Applications*, 27, 200575.
https://doi.org/10.1016/j.iswa.2025.200575 (``Ghosh2025``; a related forecasting method,
not used here.)
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from koopman_graph.spectrum_types import (
    CONDITION_WARN,
    KoopmanSpectrum,
    _column_normalized_condition,
)

# An eigenvalue this close to 1 at all times comes from a constant observable.
_CONSTANT_ATOL = 1e-6


@dataclass(frozen=True)
class CriticalityReport:
    """Spectral gap, stability margin, and their closure rates over time.

    Attributes
    ----------
    spectral_gap : Tensor
        Smallest distance between two eigenvalues, :math:`\\gamma_t`, with shape
        ``(T,)``. It has the units of the eigenvalues: none for discrete ``K``, inverse
        time for generator spectra.
    gap_closure_rate : Tensor
        Windowed :math:`(\\gamma_{t-w+1}-\\gamma_t)/(\\tau_t- \\tau_{t-w+1})` with shape
        ``(T - window + 1,)``. Positive values mean the gap shrank. Units are eigenvalue
        units per unit of ``sample_times``, or per step when ``sample_times`` is
        omitted.
    near_defective : Tensor
        Boolean mask with shape ``(T,)``. ``True`` when
        :math:`\\kappa(V)` is non-finite or exceeds ``CONDITION_WARN``.
    max_gap_closure_rate : float
        Maximum of ``gap_closure_rate``.
    stability_margin : Tensor or None
        Distance of the slowest mode to the stability boundary with shape ``(T,)``:
        :math:`1-\\rho(K_t)` for discrete spectra and
        :math:`-\\max_i\\operatorname{Re}\\mu_i(t)` for generator spectra. It tends to 0
        under critical slowing down and is negative for unstable spectra. ``None`` when
        a report is built without it.
    margin_closure_rate : Tensor or None
        Closure rate of ``stability_margin``, aligned with ``gap_closure_rate``.
        Positive values mean the slowest mode moves toward the boundary.
    max_margin_closure_rate : float or None
        Maximum of ``margin_closure_rate``.
    """

    spectral_gap: Tensor
    gap_closure_rate: Tensor
    near_defective: Tensor
    max_gap_closure_rate: float
    stability_margin: Tensor | None = None
    margin_closure_rate: Tensor | None = None
    max_margin_closure_rate: float | None = None

    def __post_init__(self) -> None:
        """Validate shapes, signs, and finiteness of the fields.

        Raises
        ------
        ValueError
            If tensors are empty or misaligned, the gap is negative, or
            ``max_gap_closure_rate`` is NaN.
        """
        gap = self.spectral_gap
        rate = self.gap_closure_rate
        flags = self.near_defective
        if gap.ndim != 1 or int(gap.numel()) == 0:
            raise ValueError("spectral_gap must be a nonempty 1-D tensor")
        n_times = int(gap.numel())
        if flags.ndim != 1 or int(flags.numel()) != n_times:
            msg = (
                "near_defective must have shape (T,), "
                f"got {tuple(flags.shape)} for T={n_times}"
            )
            raise ValueError(msg)
        if flags.dtype != torch.bool:
            raise ValueError("near_defective must be a boolean tensor")
        if rate.ndim != 1 or int(rate.numel()) == 0 or int(rate.numel()) > n_times:
            msg = (
                "gap_closure_rate must be a nonempty 1-D tensor with "
                f"length <= T={n_times}, got {tuple(rate.shape)}"
            )
            raise ValueError(msg)
        if bool((gap < 0).any().item()):
            raise ValueError("spectral_gap must be non-negative")
        if math.isnan(self.max_gap_closure_rate):
            raise ValueError("max_gap_closure_rate must not be NaN")
        margin = self.stability_margin
        if margin is not None and tuple(margin.shape) != (n_times,):
            msg = (
                "stability_margin must have shape (T,), "
                f"got {tuple(margin.shape)} for T={n_times}"
            )
            raise ValueError(msg)
        margin_rate = self.margin_closure_rate
        if margin_rate is not None and tuple(margin_rate.shape) != tuple(rate.shape):
            msg = (
                "margin_closure_rate must match gap_closure_rate, "
                f"got {tuple(margin_rate.shape)} vs {tuple(rate.shape)}"
            )
            raise ValueError(msg)


def _pairwise_spectral_gap(eigenvalues: Tensor) -> float:
    """Return :math:`\\min_{i\\neq j}|\\lambda_i-\\lambda_j|`.

    Parameters
    ----------
    eigenvalues : Tensor
        1-D eigenvalues, real or complex, length ``n >= 2``.

    Returns
    -------
    float
        Non-negative gap in the same units as ``eigenvalues``.

    Raises
    ------
    ValueError
        If there are fewer than two eigenvalues or any value is
        non-finite.
    """
    values = eigenvalues.reshape(-1)
    n_modes = int(values.numel())
    if n_modes < 2:
        msg = (
            f"spectral gap requires at least two eigenvalues, got latent_dim={n_modes}"
        )
        raise ValueError(msg)
    if values.is_complex():
        finite = torch.isfinite(values.real) & torch.isfinite(values.imag)
    else:
        finite = torch.isfinite(values)
    if not bool(finite.all().item()):
        raise ValueError("eigenvalues must be finite")
    delta = values.unsqueeze(0) - values.unsqueeze(1)
    distance = delta.abs()
    eye = torch.eye(n_modes, dtype=torch.bool, device=values.device)
    off_diagonal = distance.masked_fill(eye, math.inf)
    gap = off_diagonal.min()
    return float(gap.item())


def _stability_margin(spectrum: KoopmanSpectrum) -> float:
    """Return the signed distance of the slowest mode to the stability boundary.

    Parameters
    ----------
    spectrum : KoopmanSpectrum
        Discrete or generator spectrum.

    Returns
    -------
    float
        ``1 - max|λ|`` (discrete) or ``-max Re μ`` (generator).
    """
    if spectrum.is_generator:
        return -float(spectrum.eigenvalues.real.max().item())
    return 1.0 - float(spectrum.eigenvalues.abs().max().item())


def _resolve_sample_times(
    n_times: int,
    sample_times: Tensor | Sequence[float] | None,
) -> Tensor:
    """Return strictly increasing sample times of length ``n_times``.

    Parameters
    ----------
    n_times : int
        Number of spectra ``T``.
    sample_times : Tensor or sequence of float or None
        Caller times, or ``None`` for ``0, 1, ..., T-1``.

    Returns
    -------
    Tensor
        1-D float64 times with shape ``(T,)``.

    Raises
    ------
    ValueError
        If the length differs from ``T``, any time is non-finite, or
        the sequence is not strictly increasing.
    """
    if sample_times is None:
        return torch.arange(n_times, dtype=torch.float64)
    times = torch.as_tensor(sample_times, dtype=torch.float64).reshape(-1)
    if int(times.numel()) != n_times:
        msg = f"sample_times must have length T={n_times}, got {int(times.numel())}"
        raise ValueError(msg)
    if not bool(torch.isfinite(times).all().item()):
        raise ValueError("sample_times must be finite")
    if n_times >= 2 and bool((times[1:] - times[:-1] <= 0).any().item()):
        raise ValueError("sample_times must be strictly increasing")
    return times


def _near_defective_flag(spectrum: KoopmanSpectrum) -> bool:
    """Return whether the eigenvectors are nearly linearly dependent.

    Parameters
    ----------
    spectrum : KoopmanSpectrum
        Spectrum whose eigenbasis is tested.

    Returns
    -------
    bool
        ``True`` when :math:`\\kappa(V)` is non-finite or exceeds
        ``CONDITION_WARN``.
    """
    if spectrum.diagnostics is not None:
        kappa = spectrum.diagnostics.eigenvector_condition
    else:
        kappa = _column_normalized_condition(spectrum.eigenvectors)
    return (not math.isfinite(kappa)) or kappa > CONDITION_WARN


def monitor_critical_transition(
    spectra: Sequence[KoopmanSpectrum],
    *,
    window: int,
    sample_times: Tensor | Sequence[float] | None = None,
) -> CriticalityReport:
    """Measure how fast a sequence of spectra approaches an instability.

    The gap :math:`\\gamma_t` is the smallest distance between any two eigenvalues of
    spectrum ``t``. Over a window of ``w`` spectra its closure rate is

    .. math::

        s_t = \\frac{\\gamma_{t-w+1} - \\gamma_t}{\\tau_t - \\tau_{t-w+1}}

    so a positive rate means the gap shrank. The same rate is computed for the stability
    margin :math:`1-\\rho(K_t)`, which closes when a single mode approaches the unit
    circle while the gap stays open. Both are heuristics. Compare them with the values
    from a period of normal operation.

    A constant observable has the eigenvalue 1 at all times and hides the margin. Fit
    :class:`~koopman_graph.baselines.GraphDMDBaseline` with ``dictionary="linear"``.

    Parameters
    ----------
    spectra : sequence of KoopmanSpectrum
        Spectra in time order, length ``T``. Every spectrum must have the same
        ``latent_dim >= 2``.
    window : int
        Number of spectra per window, ``2 <= window <= T``.
    sample_times : Tensor or sequence of float or None, optional
        Strictly increasing times of the spectra, length ``T``, in your time unit.
        ``None`` (default) uses ``0, 1, ..., T-1``.

    Returns
    -------
    CriticalityReport
        Gap and stability margin over time, their closure rates and maxima, and
        near-defectivity flags.

    Raises
    ------
    ValueError
        If ``spectra`` is empty, ``latent_dim`` differs or is below 2, ``window`` is
        invalid, eigenvalues are non-finite, or ``sample_times`` is not strictly
        increasing with length ``T``.

    Warns
    -----
    UserWarning
        If every spectrum has an eigenvalue equal to 1.
    """
    n_times = len(spectra)
    if n_times == 0:
        raise ValueError("spectra must be a nonempty sequence")
    if isinstance(window, bool) or not isinstance(window, int) or window < 2:
        msg = f"window must be an int >= 2, got {window!r}"
        raise ValueError(msg)
    if window > n_times:
        msg = f"window must be <= len(spectra) ({n_times}), got {window}"
        raise ValueError(msg)

    latent_dim = int(spectra[0].eigenvalues.numel())
    gaps: list[float] = []
    flags: list[bool] = []
    margins: list[float] = []
    for index, spectrum in enumerate(spectra):
        width = int(spectrum.eigenvalues.numel())
        if width != latent_dim:
            msg = (
                "all spectra must share latent_dim="
                f"{latent_dim}, got {width} at index {index}"
            )
            raise ValueError(msg)
        gaps.append(_pairwise_spectral_gap(spectrum.eigenvalues))
        flags.append(_near_defective_flag(spectrum))
        margins.append(_stability_margin(spectrum))

    if all(
        float((spectrum.eigenvalues.detach() - 1.0).abs().min()) < _CONSTANT_ATOL
        for spectrum in spectra
    ):
        warnings.warn(
            "Every spectrum has an eigenvalue equal to 1, as a constant or conserved "
            "observable gives it. It hides the stability margin. Fit without the "
            "constant, for example GraphDMDBaseline(dictionary='linear').",
            UserWarning,
            stacklevel=2,
        )

    times = _resolve_sample_times(n_times, sample_times)
    gap_tensor = torch.tensor(gaps, dtype=torch.float64)
    margin_tensor = torch.tensor(margins, dtype=torch.float64)
    n_windows = n_times - window + 1
    delta_tau = times[window - 1 :] - times[:n_windows]
    rates = (gap_tensor[:n_windows] - gap_tensor[window - 1 :]) / delta_tau
    margin_rates = (margin_tensor[:n_windows] - margin_tensor[window - 1 :]) / delta_tau
    max_rate = float(rates.max().item())
    return CriticalityReport(
        spectral_gap=gap_tensor,
        gap_closure_rate=rates,
        near_defective=torch.tensor(flags, dtype=torch.bool),
        max_gap_closure_rate=max_rate,
        stability_margin=margin_tensor,
        margin_closure_rate=margin_rates,
        max_margin_closure_rate=float(margin_rates.max().item()),
    )
