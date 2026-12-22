"""Proper scoring rules for probabilistic forecasts.

A proper score is best, on average, when the forecast distribution is the true one, so
it rewards calibration and sharpness together. Coverage alone can be met by wide
intervals. Lower is better for every score here.
"""

from __future__ import annotations

import math
from typing import Literal

import torch
from torch import Tensor

ScoreReduction = Literal["mean", "sum", "none"]
_VARIANCE_FLOOR = 1e-12

__all__ = [
    "energy_score",
    "gaussian_crps",
    "gaussian_nll",
]


def _reduce(values: Tensor, reduction: ScoreReduction) -> Tensor:
    """Average or sum a tensor of scores.

    Parameters
    ----------
    values : Tensor
        One score per value.
    reduction : {"mean", "sum", "none"}
        How to combine the scores.

    Returns
    -------
    Tensor
        Scalar, or ``values`` for ``"none"``.

    Raises
    ------
    ValueError
        If ``reduction`` is unknown.
    """
    if reduction == "none":
        return values
    if reduction == "sum":
        return values.sum()
    if reduction == "mean":
        return values.mean()
    msg = f"reduction must be 'mean', 'sum', or 'none', got {reduction!r}"
    raise ValueError(msg)


def _positive_variance(variance: Tensor) -> Tensor:
    """Check that variances are positive and keep them away from zero.

    Parameters
    ----------
    variance : Tensor
        Predictive variances.

    Returns
    -------
    Tensor
        Variances with a small lower limit.

    Raises
    ------
    ValueError
        If any variance is not finite or not positive.
    """
    if not bool(torch.all(torch.isfinite(variance))):
        msg = "variance must be finite"
        raise ValueError(msg)
    if bool(torch.any(variance <= 0.0)):
        msg = "variance must be strictly positive"
        raise ValueError(msg)
    return torch.clamp(variance, min=_VARIANCE_FLOOR)


def gaussian_nll(
    observation: Tensor,
    mean: Tensor,
    variance: Tensor,
    *,
    reduction: ScoreReduction = "mean",
) -> Tensor:
    """Compute the negative log-likelihood of a Gaussian forecast.

    The value for each entry is :math:`\\frac{1}{2}\\bigl(\\log(2\\pi\\sigma^2) +
    (y-\\mu)^2/\\sigma^2\\bigr)`. A few large errors with small predicted variance
    dominate this score. :func:`gaussian_crps` is less sensitive to them.

    Parameters
    ----------
    observation, mean : Tensor
        Observed values and predicted means, in the same unit and of broadcastable
        shape.
    variance : Tensor
        Predicted variances, in the squared unit. Must be positive and finite.
    reduction : {"mean", "sum", "none"}, optional
        How to combine the scores of all entries. Default is ``"mean"``.

    Returns
    -------
    Tensor
        Negative log-likelihood in nats, scalar unless ``reduction="none"``.
    """
    sigma2 = _positive_variance(variance)
    residual = observation - mean
    nll = 0.5 * (torch.log(2.0 * math.pi * sigma2) + (residual * residual) / sigma2)
    return _reduce(nll, reduction)


def gaussian_crps(
    observation: Tensor,
    mean: Tensor,
    variance: Tensor,
    *,
    reduction: ScoreReduction = "mean",
) -> Tensor:
    """Compute the continuous ranked probability score of a Gaussian forecast.

    For :math:`Z\\sim\\mathcal{N}(\\mu,\\sigma^2)` and :math:`z=(y-\\mu)/\\sigma`,
    :math:`\\mathrm{CRPS}=\\sigma\\bigl(z(2\\Phi(z)-1)+2\\varphi(z)-1/\\sqrt{\\pi}\\bigr)`.
    The score has the unit of the data and becomes the absolute error as :math:`\\sigma`
    goes to zero, so it can be compared with the error of a point forecast.

    Parameters
    ----------
    observation, mean : Tensor
        Observed values and predicted means, in the same unit and of broadcastable
        shape.
    variance : Tensor
        Predicted variances, in the squared unit. Must be positive and finite.
    reduction : {"mean", "sum", "none"}, optional
        How to combine the scores of all entries. Default is ``"mean"``.

    Returns
    -------
    Tensor
        Score in the unit of the observations, scalar unless ``reduction="none"``.
    """
    sigma2 = _positive_variance(variance)
    sigma = torch.sqrt(sigma2)
    z = (observation - mean) / sigma
    cdf = 0.5 * (1.0 + torch.erf(z / math.sqrt(2.0)))
    pdf = torch.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    crps = sigma * (z * (2.0 * cdf - 1.0) + 2.0 * pdf - 1.0 / math.sqrt(math.pi))
    return _reduce(crps, reduction)


def energy_score(
    observation: Tensor,
    samples: Tensor,
    *,
    reduction: ScoreReduction = "mean",
) -> Tensor:
    """Compute the energy score of a set of forecast samples.

    The score is :math:`\\mathbb{E}\\|y-x\\| - \\tfrac{1}{2}\\mathbb{E}\\|x-x'\\|`,
    where :math:`x` and :math:`x'` are independent samples of the forecast. It extends
    the CRPS to vectors, so it also rewards correct correlation between the ``d``
    components. Distinct pairs of samples are used for the second term, which makes the
    estimate unbiased.

    Parameters
    ----------
    observation : Tensor
        Observed vectors with shape ``(..., d)``.
    samples : Tensor
        Forecast samples with shape ``(S, ..., d)`` and ``S >= 2``.
    reduction : {"mean", "sum", "none"}, optional
        How to combine the scores of all vectors. Default is ``"mean"``.

    Returns
    -------
    Tensor
        Score in the unit of the observations, scalar unless ``reduction="none"``.

    Raises
    ------
    ValueError
        If there are fewer than two samples or the shapes do not match.
    """
    if samples.ndim < 2:
        msg = "samples must have shape (S, ..., d) with S >= 2"
        raise ValueError(msg)
    ensemble = samples.shape[0]
    if ensemble < 2:
        msg = f"energy_score requires at least 2 samples, got {ensemble}"
        raise ValueError(msg)
    if observation.shape != samples.shape[1:]:
        msg = (
            "observation shape must match samples[1:], "
            f"got {tuple(observation.shape)} vs {tuple(samples.shape[1:])}"
        )
        raise ValueError(msg)
    residual = samples - observation.unsqueeze(0)
    term_obs = torch.linalg.vector_norm(residual, dim=-1).mean(dim=0)
    delta = samples.unsqueeze(1) - samples.unsqueeze(0)
    pairwise = torch.linalg.vector_norm(delta, dim=-1)
    off_diag = 1.0 - torch.eye(ensemble, dtype=pairwise.dtype, device=pairwise.device)
    while off_diag.ndim < pairwise.ndim:
        off_diag = off_diag.unsqueeze(-1)
    term_pair = (pairwise * off_diag).sum(dim=(0, 1)) / float(ensemble * (ensemble - 1))
    score = term_obs - 0.5 * term_pair
    return _reduce(score, reduction)
