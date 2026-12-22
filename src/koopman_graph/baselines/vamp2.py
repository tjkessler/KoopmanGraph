"""VAMP-2 score: how well features capture slow dynamics.

Computes the empirical mean-free VAMP-2 score

.. math::

    \\hat{R}_2 = \\bigl\\|
        C_{00}^{-1/2} C_{01} C_{11}^{-1/2}
    \\bigr\\|_F^2

on time-lagged feature matrices. Larger is better. The score needs no graph, and can be
used on its own or as a training term on flattened latent states.

References
----------
Wu, H. & Noé, F. Variational approach for learning Markov processes from
time series data. *J. Nonlinear Sci.* 30, 23–66 (2020).
https://doi.org/10.1007/s00332-019-09567-y (``Wu2020VAMP``)
Mardt, A., Pasquali, L., Wu, H. & Noé, F. VAMPnets for deep learning of
molecular kinetics. *Nat. Commun.* 9, 5 (2018).
https://doi.org/10.1038/s41467-017-02388-1 (``Mardt2018VAMPnets``)
"""

from __future__ import annotations

import torch
from torch import Tensor


def _standardize_columns(centered: Tensor) -> Tensor:
    """Scale centered columns to unit variance; constant columns become zero.

    The VAMP-2 score is invariant to invertible linear feature transforms, so
    this changes nothing in exact arithmetic. It makes the ridge a relative
    one, which keeps the numerical score invariant to feature units too.

    Parameters
    ----------
    centered : Tensor
        Column-mean-centered features ``(n_samples, n_features)``.

    Returns
    -------
    Tensor
        Standardized features with the same shape.
    """
    variance = centered.square().mean(dim=0)
    peak = variance.detach().max()
    rounding = (10.0 * torch.finfo(centered.dtype).eps) ** 2
    active = variance.detach() > rounding * peak
    scale = torch.where(active, variance, torch.ones_like(variance)).sqrt()
    return torch.where(active, centered / scale, torch.zeros_like(centered))


def _symmetric_inverse_sqrt(matrix: Tensor, *, epsilon: float) -> Tensor:
    """Return a symmetric inverse square-root with ridge regularization.

    Parameters
    ----------
    matrix : Tensor
        Symmetric PSD candidate ``(f, f)``.
    epsilon : float
        Ridge added to the diagonal before eigendecomposition.

    Returns
    -------
    Tensor
        ``matrix^{-1/2}`` with shape ``(f, f)``.
    """
    dim = matrix.shape[0]
    ridge = matrix + epsilon * torch.eye(dim, dtype=matrix.dtype, device=matrix.device)
    eigenvalues, eigenvectors = torch.linalg.eigh(ridge)
    inv_sqrt = eigenvalues.clamp_min(epsilon).rsqrt()
    return (eigenvectors * inv_sqrt.unsqueeze(0)) @ eigenvectors.mT


def vamp2_score(
    x: Tensor,
    y: Tensor,
    *,
    epsilon: float = 1e-6,
) -> Tensor:
    """Return the VAMP-2 score of two feature matrices one lag apart.

    Feature matrices are column-mean-centered and scaled to unit variance.
    Covariances use the ``1/n`` normalization common in VAMPnet
    implementations: ``C00 = (X^T X) / n``, ``C01 = (X^T Y) / n``,
    ``C11 = (Y^T Y) / n``. The scaling leaves the exact score unchanged and
    makes ``epsilon`` relative, so rescaling a feature does not change the
    result.

    Parameters
    ----------
    x : Tensor
        Instantaneous features with shape ``(n_samples, n_features)``.
    y : Tensor
        Time-lagged features with the same shape as ``x``.
    epsilon : float, optional
        Ridge on the unit-diagonal ``C00`` / ``C11`` and eigenvalue floor for
        the inverse square-root (dimensionless). Default ``1e-6``.

    Returns
    -------
    Tensor
        Scalar VAMP-2 score (standard Frobenius norm squared).

    Raises
    ------
    ValueError
        If shapes are incompatible, ``n_samples < 2``, or ``epsilon <= 0``.
    """
    if epsilon <= 0.0:
        msg = f"epsilon must be positive, got {epsilon}"
        raise ValueError(msg)
    if x.ndim != 2 or y.ndim != 2:
        msg = (
            f"x and y must be 2D (n_samples, n_features), "
            f"got shapes {tuple(x.shape)} and {tuple(y.shape)}"
        )
        raise ValueError(msg)
    if x.shape != y.shape:
        msg = f"x and y must share shape, got {tuple(x.shape)} and {tuple(y.shape)}"
        raise ValueError(msg)
    n_samples, n_features = x.shape
    if n_samples < 2:
        msg = f"need at least 2 lag samples for VAMP-2, got {n_samples}"
        raise ValueError(msg)
    if n_features < 1:
        msg = "n_features must be positive"
        raise ValueError(msg)

    # Covariances square the condition number, and in single precision nearly
    # collinear features can score above their number.
    dtype, device = x.dtype, x.device
    if device.type == "mps":  # Apple GPUs have no double precision
        x, y = x.cpu(), y.cpu()
    x, y = x.double(), y.double()
    x_centered = _standardize_columns(x - x.mean(dim=0, keepdim=True))
    y_centered = _standardize_columns(y - y.mean(dim=0, keepdim=True))
    scale = 1.0 / float(n_samples)
    c00 = scale * (x_centered.mT @ x_centered)
    c01 = scale * (x_centered.mT @ y_centered)
    c11 = scale * (y_centered.mT @ y_centered)
    c00_inv_sqrt = _symmetric_inverse_sqrt(c00, epsilon=epsilon)
    c11_inv_sqrt = _symmetric_inverse_sqrt(c11, epsilon=epsilon)
    koopman = c00_inv_sqrt @ c01 @ c11_inv_sqrt
    return torch.sum(koopman * koopman).to(dtype=dtype, device=device)


def vamp2_loss(
    x: Tensor,
    y: Tensor,
    *,
    epsilon: float = 1e-6,
) -> Tensor:
    """Return the negative VAMP-2 score, to be minimized.

    Parameters
    ----------
    x : Tensor
        Instantaneous features ``(n_samples, n_features)``.
    y : Tensor
        Time-lagged features with the same shape as ``x``.
    epsilon : float, optional
        Ridge forwarded to :func:`vamp2_score`. Default ``1e-6``.

    Returns
    -------
    Tensor
        Scalar training loss ``-R̂₂``.
    """
    return -vamp2_score(x, y, epsilon=epsilon)
