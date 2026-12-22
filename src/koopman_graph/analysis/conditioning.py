"""Conditioning and sampling diagnostics of a computed spectrum.

See :class:`~koopman_graph.analysis.SpectralDiagnostics` and
:func:`~koopman_graph.analysis.compute_spectral_diagnostics`. ``CONDITION_WARN`` is the
eigenvector condition number above which ``mode_amplitudes`` warns.
:class:`~koopman_graph.analysis.DefectiveSpectrumError` is raised when the eigenvector
matrix is singular.
"""

from __future__ import annotations

from koopman_graph.spectrum_types import (
    CONDITION_WARN,
    DefectiveSpectrumError,
    SpectralDiagnostics,
    compute_spectral_diagnostics,
)

__all__ = [
    "CONDITION_WARN",
    "DefectiveSpectrumError",
    "SpectralDiagnostics",
    "compute_spectral_diagnostics",
]
