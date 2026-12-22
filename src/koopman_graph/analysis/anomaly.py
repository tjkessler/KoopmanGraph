"""Detect anomalies by comparing Koopman spectra with reference spectra."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import torch

from koopman_graph.analysis.similarity import (
    SpectrumDistanceMethod,
    koopman_std,
    spectrum_distance,
)
from koopman_graph.spectrum_types import KoopmanSpectrum

if TYPE_CHECKING:
    from collections.abc import Sequence

AnomalyThresholdMethod = Literal["percentile", "mean_std"]


@dataclass(frozen=True)
class AnomalyDetectionResult:
    """Distance of a spectrum from the references, and whether it is anomalous.

    Attributes
    ----------
    is_anomaly : bool
        ``True`` when ``distance`` is larger than the threshold.
    distance : float
        Mean spectral distance from the tested spectrum to the references.
    reference_mean_distance : float
        Mean distance between pairs of references, for comparison with ``distance``.
        ``0.0`` with a single reference.
    """

    is_anomaly: bool
    distance: float
    reference_mean_distance: float


def calibrate_anomaly_threshold(
    reference_spectra: Sequence[KoopmanSpectrum],
    method: AnomalyThresholdMethod = "percentile",
    *,
    distance_method: SpectrumDistanceMethod = "wasserstein",
    num_modes: int | None = None,
    q: float = 95.0,
    k: float = 2.0,
) -> float:
    """Set an anomaly threshold from the distances among reference spectra.

    Computes the distance between every pair of references and returns a high percentile
    or the mean plus ``k`` standard deviations. Pass the result to
    :func:`detect_anomaly`.

    The threshold reflects only the spread among the references. That spread depends on
    the number of references, the metric, and the trajectory length, so check the
    threshold on held-out normal data before relying on it.

    Parameters
    ----------
    reference_spectra : sequence of KoopmanSpectrum
        At least two spectra of normal operation, for example from separate time
        windows.
    method : {"percentile", "mean_std"}, optional
        ``"percentile"`` (default) returns the ``q``-th percentile of the pairwise
        distances. ``"mean_std"`` returns ``mean + k * std`` with the population
        standard deviation.
    distance_method : {"wasserstein", "magnitude", "subspace_angle"}, optional
        Spectral distance, see :func:`~koopman_graph.analysis.spectrum_distance`.
        Default is ``"wasserstein"``.
    num_modes : int or None, optional
        Number of leading modes compared by ``"subspace_angle"``. ``None`` (default)
        uses half of them.
    q : float, optional
        Percentile in ``[0, 100]`` for ``"percentile"``. Default is ``95``.
    k : float, optional
        Number of standard deviations for ``"mean_std"``, non-negative. Default is
        ``2``.

    Returns
    -------
    float
        Threshold in the units of :func:`~koopman_graph.analysis.spectrum_distance`.

    Raises
    ------
    ValueError
        If there are fewer than two references, ``method`` or ``distance_method`` is
        unknown, ``q`` or ``k`` is out of range, or two spectra cannot be compared, such
        as a discrete one and a generator spectrum.
    """
    if len(reference_spectra) < 2:
        raise ValueError("reference_spectra must contain at least two spectra")

    matrix = koopman_std(reference_spectra, distance_method, num_modes=num_modes)
    mask = torch.triu(torch.ones_like(matrix, dtype=torch.bool), diagonal=1)
    pairwise = matrix[mask]

    if method == "percentile":
        if not 0.0 <= q <= 100.0:
            msg = f"q must be in [0, 100], got {q}"
            raise ValueError(msg)
        return torch.quantile(pairwise, q / 100.0).item()

    if method == "mean_std":
        if k < 0.0:
            msg = f"k must be >= 0, got {k}"
            raise ValueError(msg)
        mean = pairwise.mean()
        if pairwise.numel() > 1:
            std = pairwise.std(unbiased=False)
        else:
            std = mean.new_zeros(())
        return (mean + k * std).item()

    msg = f"method must be 'percentile' or 'mean_std', got {method!r}"
    raise ValueError(msg)


def detect_anomaly(
    reference_spectra: Sequence[KoopmanSpectrum],
    test_spectrum: KoopmanSpectrum,
    threshold: float,
    method: SpectrumDistanceMethod = "wasserstein",
    *,
    num_modes: int | None = None,
) -> AnomalyDetectionResult:
    """Flag a spectrum that lies far from a set of reference spectra.

    Get ``threshold`` from normal data with :func:`calibrate_anomaly_threshold`, or
    supply an operating limit of your own.

    Parameters
    ----------
    reference_spectra : sequence of KoopmanSpectrum
        Spectra of normal operation or of known regimes.
    test_spectrum : KoopmanSpectrum
        Spectrum to test.
    threshold : float
        Maximum acceptable mean distance from ``test_spectrum`` to the
        references. Distances above this value are flagged as anomalies.
    method : {"wasserstein", "magnitude", "subspace_angle"}, optional
        Distance definition. Default is ``"wasserstein"``.
    num_modes : int or None, optional
        Number of leading modes compared by ``"subspace_angle"``. ``None`` (default)
        uses half of them.

    Returns
    -------
    AnomalyDetectionResult
        ``is_anomaly`` is ``True`` when the mean reference distance exceeds
        ``threshold``.

    Raises
    ------
    ValueError
        If ``reference_spectra`` is empty, ``threshold`` is negative, ``method`` is
        unknown, or two spectra cannot be compared, such as a discrete one and a
        generator spectrum.
    """
    if not reference_spectra:
        raise ValueError("reference_spectra must be non-empty")
    if threshold < 0.0:
        msg = f"threshold must be >= 0, got {threshold}"
        raise ValueError(msg)

    test_distances = [
        spectrum_distance(test_spectrum, reference, method, num_modes=num_modes)
        for reference in reference_spectra
    ]
    distance = torch.stack(test_distances).mean().item()

    if len(reference_spectra) == 1:
        reference_mean_distance = 0.0
    else:
        reference_matrix = koopman_std(reference_spectra, method, num_modes=num_modes)
        pair_mask = torch.triu(
            torch.ones_like(reference_matrix, dtype=torch.bool),
            diagonal=1,
        )
        reference_mean_distance = reference_matrix[pair_mask].mean().item()

    return AnomalyDetectionResult(
        is_anomaly=distance > threshold,
        distance=distance,
        reference_mean_distance=reference_mean_distance,
    )
