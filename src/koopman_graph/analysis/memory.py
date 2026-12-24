"""Test forecast residuals for memory, and a latent map with memory.

A Koopman operator predicts the next state from the current one. If the one-step
residuals are correlated in time, the state is missing information about the past.
:func:`~koopman_graph.analysis.markov_closure_report` tests for this with the Ljung-Box
statistic (``Ljung1978Box``) or its multivariate form (``Hosking1980Portmanteau``).

:class:`~koopman_graph.analysis.FiniteMemoryKoopman` adds explicit memory terms,

.. math::

    z_{t+1} = z_t \\Omega^{\\top} + \\sum_{s=1}^{M} z_{t-s} K_s^{\\top}.

The usual remedy for memory in the residuals is delay embedding: see ``n_delays`` in
:class:`~koopman_graph.model.GraphKoopmanModel`, and
:class:`~koopman_graph.baselines.HAVOKBaseline` (``Brunton2017HAVOK``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor, nn

from koopman_graph import _linalg

WhitenessStatistic = Literal["innovations", "energy"]

DEFAULT_MAX_LAG = 10
DEFAULT_ALPHA = 0.05
DEFAULT_MEMORY_ORDER = 1
LAG_UNIT = "timestep"

__all__ = [
    "DEFAULT_ALPHA",
    "DEFAULT_MAX_LAG",
    "DEFAULT_MEMORY_ORDER",
    "FiniteMemoryKoopman",
    "LAG_UNIT",
    "MarkovClosureReport",
    "markov_closure_report",
]


@dataclass(frozen=True)
class MarkovClosureReport:
    """Result of a whiteness test on forecast residuals.

    Attributes
    ----------
    autocorrelation : Tensor
        Sample autocorrelation at lags ``1, …, max_lag``, shape ``(max_lag,)``. For
        vector residuals this is :math:`\\sum_t\\langle
        e_t,e_{t-k}\\rangle/\\sum_t\\|e_t\\|^2`.
    ljung_box_statistic : float
        Test statistic :math:`Q`.
    ljung_box_pvalue : float
        Probability of a larger :math:`Q` for white residuals, from a :math:`\\chi^2`
        distribution with ``n_channels**2 * (max_lag - n_fit_parameters)`` degrees of
        freedom.
    max_abs_autocorrelation : float
        Largest absolute autocorrelation over those lags.
    max_lag : int
        Highest lag included in :math:`Q`.
    n_timesteps : int
        Number of residuals in the series.
    n_fit_parameters : int
        Number of autoregressive lags already fitted, subtracted from the degrees of
        freedom.
    alpha : float
        Significance level in ``(0, 1)``.
    white : bool
        ``True`` when ``ljung_box_pvalue >= alpha``: the test found no memory at this
        level.
    lag_unit : str
        Always ``"timestep"``. Lags count steps of the residual series.
    n_channels : int
        Number of principal residual channels in :math:`Q`.
    """

    autocorrelation: Tensor
    ljung_box_statistic: float
    ljung_box_pvalue: float
    max_abs_autocorrelation: float
    max_lag: int
    n_timesteps: int
    n_fit_parameters: int
    alpha: float
    white: bool
    lag_unit: str = LAG_UNIT
    n_channels: int = 1

    def __post_init__(self) -> None:
        """Validate shapes, ranges, and the lag unit.

        Raises
        ------
        ValueError
            If shapes, ranges, or the lag unit are inconsistent.
        """
        acf = self.autocorrelation
        if acf.ndim != 1 or int(acf.numel()) != int(self.max_lag):
            msg = (
                "autocorrelation must have shape (max_lag,), "
                f"got {tuple(acf.shape)} for max_lag={self.max_lag}"
            )
            raise ValueError(msg)
        if int(self.max_lag) < 1:
            raise ValueError(f"max_lag must be >= 1, got {self.max_lag}")
        if int(self.n_timesteps) <= int(self.max_lag):
            msg = (
                "n_timesteps must exceed max_lag, "
                f"got n={self.n_timesteps} and max_lag={self.max_lag}"
            )
            raise ValueError(msg)
        if int(self.n_fit_parameters) < 0:
            msg = f"n_fit_parameters must be >= 0, got {self.n_fit_parameters}"
            raise ValueError(msg)
        degrees = int(self.max_lag) - int(self.n_fit_parameters)
        if degrees < 1:
            msg = (
                "max_lag - n_fit_parameters must be >= 1, "
                f"got {self.max_lag} - {self.n_fit_parameters}"
            )
            raise ValueError(msg)
        if not 0.0 < float(self.alpha) < 1.0:
            raise ValueError(f"alpha must lie in (0, 1), got {self.alpha!r}")
        if self.lag_unit != LAG_UNIT:
            msg = f"lag_unit must be {LAG_UNIT!r}, got {self.lag_unit!r}"
            raise ValueError(msg)
        if not math.isfinite(self.ljung_box_statistic):
            raise ValueError("ljung_box_statistic must be finite")
        if not (0.0 <= float(self.ljung_box_pvalue) <= 1.0):
            msg = f"ljung_box_pvalue must lie in [0, 1], got {self.ljung_box_pvalue!r}"
            raise ValueError(msg)
        if not math.isfinite(self.max_abs_autocorrelation):
            raise ValueError("max_abs_autocorrelation must be finite")


def _innovation_channels(
    innovations: Tensor,
    statistic: WhitenessStatistic,
) -> Tensor:
    """Validate residuals and flatten them to ``(T, channels)``.

    Parameters
    ----------
    innovations : Tensor
        Finite real residuals with time on the first axis and any trailing shape.
    statistic : {"innovations", "energy"}
        ``"energy"`` replaces each residual vector by its Euclidean norm.

    Returns
    -------
    Tensor
        Centered float64 series with shape ``(T, channels)``.

    Raises
    ------
    TypeError
        If ``innovations`` is not a tensor.
    ValueError
        If the series is empty, complex, non-finite, or constant.
    """
    if not isinstance(innovations, Tensor):
        msg = f"innovations must be a Tensor, got {type(innovations).__name__}"
        raise TypeError(msg)
    if innovations.is_complex():
        raise ValueError("innovations must be real")
    if not innovations.is_floating_point():
        raise ValueError("innovations must be a floating-point tensor")
    if int(innovations.ndim) < 1 or int(innovations.numel()) == 0:
        raise ValueError("innovations must be a nonempty time series")
    if not bool(torch.isfinite(innovations).all().item()):
        raise ValueError("innovations must be finite")
    series = innovations.detach().cpu().to(dtype=torch.float64)
    series = series.reshape(int(series.shape[0]), -1)
    if statistic == "energy" and int(innovations.ndim) > 1:
        series = series.norm(dim=-1, keepdim=True)
    centered = series - series.mean(dim=0)
    energy = float(centered.square().sum().item())
    if not math.isfinite(energy) or energy <= 0.0:
        raise ValueError("innovations must have positive residual energy")
    return centered


def _whitened_channels(centered: Tensor) -> Tensor:
    """Return principal channels scaled to unit variance.

    At most ``T // 4`` leading channels are kept. With more, the lagged covariances have
    more entries than the series can support and the chi-square reference distribution
    fails.

    Parameters
    ----------
    centered : Tensor
        Centered series with shape ``(T, channels)``.

    Returns
    -------
    Tensor
        Orthogonal channels with unit variance, shape ``(T, kept)``.
    """
    n_timesteps = int(centered.shape[0])
    basis, singular_values, _ = _linalg.svd(centered)
    cutoff = (
        max(centered.shape)
        * torch.finfo(centered.dtype).eps
        * float(singular_values[0].item())
    )
    rank = int((singular_values > cutoff).sum().item())
    kept = max(1, min(rank, n_timesteps // 4))
    return basis[:, :kept] * math.sqrt(n_timesteps)


def _resolve_max_lag(n_timesteps: int, max_lag: int | None) -> int:
    """Choose the largest lag, leaving enough residuals for the test.

    Parameters
    ----------
    n_timesteps : int
        Number of residuals ``T``.
    max_lag : int or None
        Requested lag, or ``None`` for ``min(10, (T - 1) // 5)``.

    Returns
    -------
    int
        Accepted ``max_lag >= 1``.

    Raises
    ------
    ValueError
        If the series is too short or ``max_lag`` is invalid.
    """
    if max_lag is None:
        resolved = min(DEFAULT_MAX_LAG, (int(n_timesteps) - 1) // 5)
    else:
        if isinstance(max_lag, bool) or not isinstance(max_lag, int):
            raise ValueError(f"max_lag must be a positive int, got {max_lag!r}")
        resolved = int(max_lag)
    if resolved < 1:
        msg = (
            "need enough timesteps for at least one lag "
            f"(n={n_timesteps}, max_lag={max_lag!r})"
        )
        raise ValueError(msg)
    if int(n_timesteps) <= resolved:
        msg = (
            "n_timesteps must exceed max_lag, "
            f"got n={n_timesteps} and max_lag={resolved}"
        )
        raise ValueError(msg)
    return resolved


def markov_closure_report(
    innovations: Tensor,
    *,
    max_lag: int | None = None,
    alpha: float = DEFAULT_ALPHA,
    n_fit_parameters: int = 0,
    statistic: WhitenessStatistic = "innovations",
) -> MarkovClosureReport:
    """Test whether one-step forecast residuals still contain memory.

    Memory that a one-step linear map misses shows up as linear correlation between
    residual vectors at different times. Trailing axes are flattened and the lagged
    covariance matrices are tested jointly, so coupling between channels counts.

    ``white=False`` means that past states carry information the model does not use: add
    delays or a larger latent state. ``white=True`` means that this test found none in
    this series, which short series make more likely.

    Parameters
    ----------
    innovations : Tensor
        Finite real residuals, for example observed minus one-step predicted latents,
        with time on the first axis.
    max_lag : int or None, optional
        Highest lag in steps. Default is ``min(10, (T - 1) // 5)``.
    alpha : float, optional
        Significance level in ``(0, 1)``. Default is ``0.05``.
    n_fit_parameters : int, optional
        Number of autoregressive lags fitted to produce the residuals, subtracted from
        the degrees of freedom. Default is ``0``.
    statistic : {"innovations", "energy"}, optional
        ``"innovations"`` (default) tests the residual vectors. ``"energy"`` tests the
        scalar :math:`\\|e_t\\|_2` instead: it detects periods of large residuals but is
        nearly blind to linear memory. The two agree for one-dimensional input.

    Returns
    -------
    MarkovClosureReport
        Autocorrelation, :math:`Q`, :math:`p`-value, and ``white``.

    Raises
    ------
    TypeError
        If ``innovations`` is not a tensor.
    ValueError
        If the series is empty, non-finite, or constant, or ``max_lag``, ``alpha``, or
        ``n_fit_parameters`` is invalid.
    ImportError
        If SciPy is not installed.

    Notes
    -----
    For one channel :math:`Q = n(n+2)\\sum_{k=1}^{h}\\rho_k^2/(n-k)` is
    compared to :math:`\\chi^2(h-p)` (``Ljung1978Box``). For ``m`` whitened
    principal channels with lagged covariances :math:`C_k`,
    :math:`Q = n^2\\sum_{k=1}^{h}\\|C_k\\|_F^2/(n-k)` is compared to
    :math:`\\chi^2(m^2(h-p))` (``Hosking1980Portmanteau``). At most ``T // 4`` channels
    are used.

    Memory in reduced models is the subject of the Mori-Zwanzig formalism
    (``Lin2021MoriZwanzig``), which estimates memory kernels. This test only detects
    memory.

    References
    ----------
    Hosking, J. R. M. (1980). The multivariate portmanteau statistic.
    *Journal of the American Statistical Association* 75:602–608.
    doi:10.1080/01621459.1980.10477520 (``Hosking1980Portmanteau``).
    Ljung, G. M. and Box, G. E. P. (1978). On a measure of lack of fit
    in time series models. *Biometrika* 65:297–303.
    doi:10.1093/biomet/65.2.297 (``Ljung1978Box``).
    Lin, Y. T., Tian, Y., Anghel, M. and Livescu, D. (2021).
    Data-driven learning for the Mori–Zwanzig formalism: a
    generalization of the Koopman learning framework. *SIAM Journal on
    Applied Dynamical Systems* 20:2558–2601. doi:10.1137/21M1401759
    (``Lin2021MoriZwanzig``).
    """
    if statistic not in ("innovations", "energy"):
        msg = f"statistic must be 'innovations' or 'energy', got {statistic!r}"
        raise ValueError(msg)
    centered = _innovation_channels(innovations, statistic)
    n_timesteps = int(centered.shape[0])
    resolved_lag = _resolve_max_lag(n_timesteps, max_lag)
    if isinstance(n_fit_parameters, bool) or not isinstance(n_fit_parameters, int):
        msg = f"n_fit_parameters must be a non-negative int, got {n_fit_parameters!r}"
        raise ValueError(msg)
    if int(n_fit_parameters) < 0:
        msg = f"n_fit_parameters must be >= 0, got {n_fit_parameters}"
        raise ValueError(msg)
    degrees = resolved_lag - int(n_fit_parameters)
    if degrees < 1:
        msg = (
            "max_lag - n_fit_parameters must be >= 1, "
            f"got {resolved_lag} - {n_fit_parameters}"
        )
        raise ValueError(msg)
    if not 0.0 < float(alpha) < 1.0:
        raise ValueError(f"alpha must lie in (0, 1), got {alpha!r}")
    lags = range(1, resolved_lag + 1)
    autocorrelation = torch.stack(
        [(centered[lag:] * centered[:-lag]).sum() for lag in lags]
    ) / (centered.square().sum())
    channels = _whitened_channels(centered)
    n_channels = int(channels.shape[1])
    lag_terms = [
        float((channels[lag:].T @ channels[:-lag]).square().sum().item())
        / (float(n_timesteps) - lag)
        for lag in lags
    ]
    # Channels have squared norm n, which cancels the n^2 prefactor. A single
    # channel keeps the Ljung-Box factor n(n + 2).
    correction = (n_timesteps + 2.0) / n_timesteps if n_channels == 1 else 1.0
    statistic_value = correction * sum(lag_terms)
    try:
        from scipy.stats import chi2
    except ImportError as exc:
        msg = (
            "markov_closure_report requires SciPy. "
            "Install with: pip install scipy  or  pip install "
            "'koopman-graph[dev]' or 'koopman-graph[mpc]'"
        )
        raise ImportError(msg) from exc
    pvalue = float(chi2.sf(statistic_value, n_channels**2 * degrees))
    max_abs = float(autocorrelation.abs().max().item())
    return MarkovClosureReport(
        autocorrelation=autocorrelation,
        ljung_box_statistic=statistic_value,
        ljung_box_pvalue=pvalue,
        max_abs_autocorrelation=max_abs,
        max_lag=resolved_lag,
        n_timesteps=n_timesteps,
        n_fit_parameters=int(n_fit_parameters),
        alpha=float(alpha),
        white=pvalue >= float(alpha),
        lag_unit=LAG_UNIT,
        n_channels=n_channels,
    )


class FiniteMemoryKoopman(nn.Module):
    """Linear latent map with memory of the last few states.

    Applies :math:`z_{t+1}=z_t\\Omega^{\\top}+\\sum_{s=1}^{M} z_{t-s}K_s^{\\top}` to row
    vectors. ``omega`` starts at :math:`\\tfrac12 I` and ``kernels`` at zero, so the map
    has no memory until you train or set the kernels. Use it as a building block in your
    own training loop. Inside :class:`~koopman_graph.model.GraphKoopmanModel`, use
    ``n_delays`` instead.

    Parameters
    ----------
    latent_dim : int
        Latent width :math:`d`.
    memory_order : int, optional
        Number of past states :math:`M \\ge 1`. Default is ``1``.

    Notes
    -----
    ``omega`` has shape ``(d, d)`` and ``kernels`` has shape ``(M, d, d)``. Choose ``M``
    by comparing rollout errors on held-out data. Related work estimates the kernels
    with the Mori-Zwanzig formalism (``Lin2021MoriZwanzig``) or uses delays with an
    external forcing term (``Brunton2017HAVOK``).

    References
    ----------
    Lin, Y. T., Tian, Y., Anghel, M. and Livescu, D. (2021).
    Data-driven learning for the Mori–Zwanzig formalism: a
    generalization of the Koopman learning framework. *SIAM Journal on
    Applied Dynamical Systems* 20:2558–2601. doi:10.1137/21M1401759
    (``Lin2021MoriZwanzig``).
    Brunton, S. L., Brunton, B. W., Proctor, J. L., Kaiser, E. and
    Kutz, J. N. (2017). Chaos as an intermittently forced linear
    system. *Nature Communications* 8:19. doi:10.1038/s41467-017-00030-8
    (``Brunton2017HAVOK``).
    """

    def __init__(
        self,
        latent_dim: int,
        memory_order: int = DEFAULT_MEMORY_ORDER,
    ) -> None:
        """Create ``omega`` and the memory kernels.

        Parameters
        ----------
        latent_dim : int
            Latent width :math:`d`.
        memory_order : int, optional
            Number of past states :math:`M \\ge 1`. Default is ``1``.

        Raises
        ------
        ValueError
            If ``latent_dim`` or ``memory_order`` is invalid.
        """
        super().__init__()
        if isinstance(latent_dim, bool) or not isinstance(latent_dim, int):
            raise ValueError(f"latent_dim must be a positive int, got {latent_dim!r}")
        if int(latent_dim) < 1:
            raise ValueError(f"latent_dim must be >= 1, got {latent_dim}")
        if isinstance(memory_order, bool) or not isinstance(memory_order, int):
            msg = f"memory_order must be a positive int, got {memory_order!r}"
            raise ValueError(msg)
        if int(memory_order) < 1:
            raise ValueError(f"memory_order must be >= 1, got {memory_order}")
        width = int(latent_dim)
        order = int(memory_order)
        self.latent_dim = width
        self.memory_order = order
        self.omega = nn.Parameter(0.5 * torch.eye(width))
        self.kernels = nn.Parameter(torch.zeros(order, width, width))

    def advance(self, z: Tensor, history: Tensor) -> Tensor:
        """Advance the latent state by one step.

        Parameters
        ----------
        z : Tensor
            Current latent state ``z_t`` with last axis ``latent_dim``.
        history : Tensor
            Past latent states with shape ``(memory_order, *z.shape)``, most recent
            first: ``history[s - 1]`` is :math:`z_{t-s}`.

        Returns
        -------
        Tensor
            Next latent state, same shape as ``z``.

        Raises
        ------
        ValueError
            If a shape does not match ``latent_dim`` and ``memory_order``.
        """
        if z.shape[-1] != self.latent_dim:
            msg = (
                "z trailing dimension must equal latent_dim "
                f"{self.latent_dim}, got {tuple(z.shape)}"
            )
            raise ValueError(msg)
        expected = (self.memory_order, *z.shape)
        if tuple(history.shape) != expected:
            msg = (
                "history must have shape "
                f"(memory_order, *z.shape)={expected}, got {tuple(history.shape)}"
            )
            raise ValueError(msg)
        markov = z @ self.omega.transpose(-1, -2)
        memory = torch.einsum("m...d,med->...e", history, self.kernels)
        return markov + memory

    def forward(self, z: Tensor, history: Tensor) -> Tensor:
        """Advance the latent state by one step, as :meth:`advance` does.

        Parameters
        ----------
        z : Tensor
            Current latent state.
        history : Tensor
            Past latent states with shape ``(memory_order, *z.shape)``.

        Returns
        -------
        Tensor
            Next latent state.
        """
        return self.advance(z, history)
