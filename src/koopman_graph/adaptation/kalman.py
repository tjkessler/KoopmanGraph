"""Linear Kalman filter and smoother, and the types of their results."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class FilterResult:
    """Estimated latent states with their uncertainty.

    Attributes
    ----------
    latents : Tensor
        Filtered or smoothed means with shape ``(num_timesteps, num_nodes,
        latent_dim)``.
    covariances : Tensor
        Covariances with shape ``(num_timesteps, num_nodes * latent_dim, num_nodes *
        latent_dim)``, in the order of ``latents.reshape(num_timesteps, -1)``.
    """

    latents: Tensor
    covariances: Tensor


@dataclass(frozen=True)
class SmootherMoments:
    """Smoothed states with the covariance between consecutive times.

    These moments are what an expectation-maximization step needs to fit a linear model
    to noisy data.

    Attributes
    ----------
    latents : Tensor
        Smoothed means with shape ``(num_timesteps, num_nodes, latent_dim)``.
    covariances : Tensor
        Smoothed covariances with shape ``(T, D, D)`` and ``D = num_nodes *
        latent_dim``.
    cross_covariances : Tensor
        ``Cov(x_{t+1}, x_t | all data)`` with shape ``(T - 1, D, D)``.
    """

    latents: Tensor
    covariances: Tensor
    cross_covariances: Tensor


def reference_kalman_filter(
    *,
    transition: Tensor,
    process_cov: Tensor,
    observation: Tensor,
    observation_cov: Tensor,
    measurements: Tensor,
    x0: Tensor,
    p0: Tensor,
    control_bias: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Run a linear Kalman filter over a sequence of measurements.

    The model is ``x_{t+1} = A x_t + b_t + w``, ``y_t = H x_t + v`` with column vectors.

    Parameters
    ----------
    transition : Tensor
        Transition matrix ``A`` with shape ``(D, D)``.
    process_cov : Tensor
        Covariance ``Q`` of the process noise ``w`` with shape ``(D, D)``.
    observation : Tensor
        Observation matrix ``H`` with shape ``(M, D)``.
    observation_cov : Tensor
        Covariance ``R`` of the measurement noise ``v`` with shape ``(M, M)``.
    measurements : Tensor
        Measurements ``y`` with shape ``(T, M)``.
    x0 : Tensor
        Mean before the first measurement with shape ``(D,)``.
    p0 : Tensor
        Covariance before the first measurement with shape ``(D, D)``.
    control_bias : Tensor or None, optional
        Offset ``b`` of each step with shape ``(T-1, D)``.

    Returns
    -------
    tuple of Tensor
        Filtered means, filtered covariances, predicted means, and predicted
        covariances, with time on the first axis.
    """
    t_steps = measurements.shape[0]
    dim = x0.shape[0]
    means = torch.empty(t_steps, dim, dtype=x0.dtype, device=x0.device)
    covs = torch.empty(t_steps, dim, dim, dtype=x0.dtype, device=x0.device)
    pred_means = torch.empty(t_steps, dim, dtype=x0.dtype, device=x0.device)
    pred_covs = torch.empty(t_steps, dim, dim, dtype=x0.dtype, device=x0.device)

    x_prev = x0
    p_prev = p0
    eye = torch.eye(dim, dtype=x0.dtype, device=x0.device)
    for t in range(t_steps):
        if t == 0:
            x_pred = x_prev
            p_pred = p_prev
        else:
            bias = (
                torch.zeros(dim, dtype=x0.dtype, device=x0.device)
                if control_bias is None
                else control_bias[t - 1]
            )
            x_pred = transition @ x_prev + bias
            p_pred = transition @ p_prev @ transition.T + process_cov
        pred_means[t] = x_pred
        pred_covs[t] = p_pred

        innov_cov = observation @ p_pred @ observation.T + observation_cov
        gain = torch.linalg.solve(innov_cov, observation @ p_pred).T
        innov = measurements[t] - observation @ x_pred
        x_filt = x_pred + gain @ innov
        p_filt = (eye - gain @ observation) @ p_pred
        # Rounding makes the covariance slightly asymmetric.
        p_filt = 0.5 * (p_filt + p_filt.T)
        means[t] = x_filt
        covs[t] = p_filt
        x_prev = x_filt
        p_prev = p_filt
    return means, covs, pred_means, pred_covs


def rts_smooth(
    *,
    transition: Tensor,
    filtered_means: Tensor,
    filtered_covs: Tensor,
    pred_means: Tensor,
    pred_covs: Tensor,
) -> tuple[Tensor, Tensor]:
    """Smooth filtered estimates with later data (Rauch-Tung-Striebel).

    Parameters
    ----------
    transition : Tensor
        Transition matrix with shape ``(D, D)``, equal for all steps.
    filtered_means : Tensor
        Filtered means with shape ``(T, D)``.
    filtered_covs : Tensor
        Filtered covariances with shape ``(T, D, D)``.
    pred_means : Tensor
        Means predicted one step ahead with shape ``(T, D)``.
    pred_covs : Tensor
        Covariances predicted one step ahead with shape ``(T, D, D)``.

    Returns
    -------
    tuple of Tensor
        Smoothed means with shape ``(T, D)`` and covariances with shape ``(T, D, D)``.
    """
    t_steps = filtered_means.shape[0]
    means = filtered_means.clone()
    covs = filtered_covs.clone()
    for t in range(t_steps - 2, -1, -1):
        # G = P_t F^T (P_{t+1}^-)^{-1}
        gain = torch.linalg.solve(pred_covs[t + 1], transition @ filtered_covs[t].T).T
        means[t] = filtered_means[t] + gain @ (means[t + 1] - pred_means[t + 1])
        covs[t] = filtered_covs[t] + gain @ (covs[t + 1] - pred_covs[t + 1]) @ gain.T
        covs[t] = 0.5 * (covs[t] + covs[t].T)
    return means, covs
