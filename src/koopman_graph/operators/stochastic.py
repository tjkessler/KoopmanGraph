"""Learned process noise for discrete operators (``dynamics_mode="stochastic"``).

Each step becomes ``z_next = K z + noise``. The noise is Gaussian and independent across
nodes and latent dimensions, with one learned standard deviation per latent dimension.
``operator.advance`` adds it; ``operator.forward`` returns the mean.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from contextlib import contextmanager

import torch
from torch import Tensor, nn


def softplus_inverse(value: float) -> float:
    """Return ``x`` such that ``softplus(x)`` equals ``value``.

    Parameters
    ----------
    value : float
        Positive number.

    Returns
    -------
    float
        Argument of ``softplus``.

    Raises
    ------
    ValueError
        If ``value`` is not positive.
    """
    if value <= 0.0:
        msg = f"softplus_inverse requires a positive value, got {value}"
        raise ValueError(msg)
    # This form of log(exp(y) - 1) does not overflow.
    return float(value + math.log(-math.expm1(-value)))


def attach_process_noise(
    module: nn.Module,
    *,
    latent_dim: int,
    init_std: float = 1e-3,
) -> nn.Module:
    """Attach learned process noise to an operator.

    :class:`~koopman_graph.KoopmanOperator`,
    :class:`~koopman_graph.GraphKoopmanOperator`, and
    :class:`~koopman_graph.operators.HeteroGraphKoopmanOperator` then add noise in
    ``advance``. Other operators ignore it. :class:`~koopman_graph.GraphKoopmanModel`
    does this for ``dynamics_mode="stochastic"``.

    Parameters
    ----------
    module : nn.Module
        Discrete Koopman operator, changed in place.
    latent_dim : int
        Width of the latent state.
    init_std : float, optional
        Initial standard deviation of the noise. Default is ``1e-3``.

    Returns
    -------
    nn.Module
        The same ``module``.

    Raises
    ------
    ValueError
        If ``latent_dim < 1`` or ``init_std <= 0``.
    """
    if latent_dim < 1:
        msg = f"latent_dim must be positive, got {latent_dim}"
        raise ValueError(msg)
    if init_std <= 0.0:
        msg = f"init_std must be positive, got {init_std}"
        raise ValueError(msg)

    log_std = softplus_inverse(init_std)
    module.process_log_std = nn.Parameter(torch.full((latent_dim,), log_std))
    module.process_noise_scale = 1.0
    module.stochastic = True
    return module


def process_noise_std(module: nn.Module) -> Tensor:
    """Return the standard deviation of the noise in each latent dimension.

    Parameters
    ----------
    module : nn.Module
        Operator with process noise attached.

    Returns
    -------
    Tensor
        Positive values with shape ``(latent_dim,)``.

    Raises
    ------
    AttributeError
        If the operator has no process noise.
    """
    log_std = getattr(module, "process_log_std", None)
    if log_std is None:
        msg = f"{type(module).__name__} has no process_log_std parameter"
        raise AttributeError(msg)
    return torch.nn.functional.softplus(log_std)


def apply_process_noise(
    z: Tensor,
    module: nn.Module,
    *,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Add a random draw of the process noise to latent states.

    Parameters
    ----------
    z : Tensor
        Latent states after the linear step, with last dimension ``latent_dim``.
    module : nn.Module
        Operator with process noise attached. Its ``process_noise_scale`` multiplies the
        noise.
    generator : torch.Generator or None, optional
        Random generator for reproducible draws.

    Returns
    -------
    Tensor
        Noisy latent states with the shape of ``z``. If ``process_noise_scale`` is
        ``0``, ``z`` itself.

    Raises
    ------
    ValueError
        If the last dimension of ``z`` differs from the number of noise scales of
        ``module``.
    AttributeError
        If the operator has no process noise.
    """
    scale = float(getattr(module, "process_noise_scale", 1.0))
    if scale == 0.0:
        return z
    std = process_noise_std(module).to(device=z.device, dtype=z.dtype)
    if z.shape[-1] != std.numel():
        msg = (
            "process_log_std width must match latent trailing dimension; "
            f"got std={tuple(std.shape)} vs z={tuple(z.shape)}"
        )
        raise ValueError(msg)
    eps = torch.randn(z.shape, dtype=z.dtype, device=z.device, generator=generator)
    return z + scale * eps * std


def maybe_apply_process_noise(
    z: Tensor,
    module: nn.Module,
    *,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Add process noise if the operator has any.

    Parameters
    ----------
    z : Tensor
        Latent states after the linear step.
    module : nn.Module
        Operator with or without process noise.
    generator : torch.Generator or None, optional
        Random generator for reproducible draws.

    Returns
    -------
    Tensor
        Latent states, with noise added when ``module`` is stochastic.
    """
    if not getattr(module, "stochastic", False):
        return z
    return apply_process_noise(z, module, generator=generator)


@contextmanager
def suspend_process_noise(module: nn.Module) -> Iterator[None]:
    """Make ``module.advance`` return the mean of the next state inside this context.

    Without it, ``advance`` of a stochastic operator returns a random draw. Filters and
    moment propagation need the mean ``E[z_{t+1} | z_t]``. Operators without process
    noise are unaffected.

    Parameters
    ----------
    module : nn.Module
        Koopman operator, stochastic or not.

    Yields
    ------
    None
        Control returns with ``process_noise_scale`` set to zero; the
        previous scale is restored on exit.
    """
    if not getattr(module, "stochastic", False):
        yield
        return
    previous = getattr(module, "process_noise_scale", 1.0)
    module.process_noise_scale = 0.0
    try:
        yield
    finally:
        module.process_noise_scale = previous


def process_noise_nll(
    residual: Tensor,
    module: nn.Module,
    *,
    mask: Tensor | None = None,
    detach_residual: bool = True,
) -> Tensor:
    """Return the Gaussian negative log-likelihood of one-step latent residuals.

    This term determines the noise scale: at the optimum ``σ_i² = E[residual_i²]``. A
    mean-squared error on noisy draws cannot do that, because it is smallest for zero
    noise.

    Parameters
    ----------
    residual : Tensor
        ``z_{t+1} - E[z_{t+1} | z_t]`` with trailing width ``latent_dim``.
        Form the mean under :func:`suspend_process_noise`.
    module : nn.Module
        Operator with ``process_log_std`` attached.
    mask : Tensor or None, optional
        Boolean row mask matching ``residual.shape[:-1]``.
    detach_residual : bool, optional
        When ``True`` (default) the term trains only the noise scale. With
        a trainable encoder the attached form is unbounded below, because
        shrinking the latents shrinks the residual.

    Returns
    -------
    Tensor
        Mean NLL in nats per latent entry. Its gradient is rescaled; see the
        notes.

    Raises
    ------
    ValueError
        If the trailing width does not match, or ``mask`` selects no rows.

    Notes
    -----
    The value is the exact NLL. The gradient of each entry is multiplied by
    the current ``σ²``, held constant (β-NLL with ``β = 1``; Seitzer et al.,
    ICLR 2022, arXiv:2203.09168). With one scale per latent dimension the
    optimum does not change. Without the factor, the gradient grows like ``1/σ³`` for
    small ``σ``, which stalls adaptive optimizers when the scale starts far too small,
    as it does by default.
    """
    std = process_noise_std(module).to(device=residual.device, dtype=residual.dtype)
    if residual.shape[-1] != std.numel():
        msg = (
            "process_log_std width must match residual trailing dimension; "
            f"got std={tuple(std.shape)} vs residual={tuple(residual.shape)}"
        )
        raise ValueError(msg)
    values = residual.detach() if detach_residual else residual
    if mask is not None:
        values = values[mask.to(device=values.device, dtype=torch.bool)]
        if values.numel() == 0:
            msg = "process_noise_nll mask selects no rows"
            raise ValueError(msg)
    # Floor the scale so an exactly noise-free fit stays finite.
    scale = std.clamp_min(torch.finfo(std.dtype).eps ** 0.5)
    standardized = values / scale
    entries = (
        0.5 * standardized.square() + torch.log(scale) + 0.5 * math.log(2.0 * math.pi)
    )
    rescaled = scale.detach().square() * entries
    return (entries.detach() + rescaled - rescaled.detach()).mean()


def diagonal_process_covariance(log_std: Tensor, num_nodes: int) -> Tensor:
    """Return the noise covariance ``I_N ⊗ diag(σ²)`` of the whole network.

    The states are stacked node by node, as in
    :func:`~koopman_graph.uq.dense_nodewise_transition`.

    Parameters
    ----------
    log_std : Tensor
        Parameter ``process_log_std`` with shape ``(d,)``. ``σ`` is its ``softplus``.
    num_nodes : int
        Number of nodes ``N``.

    Returns
    -------
    Tensor
        Covariance with shape ``(N·d, N·d)``.

    Raises
    ------
    ValueError
        If ``num_nodes < 1`` or ``log_std`` is not a vector.
    """
    if num_nodes < 1:
        msg = f"num_nodes must be positive, got {num_nodes}"
        raise ValueError(msg)
    if log_std.ndim != 1:
        msg = f"log_std must be 1-D with shape (d,), got {tuple(log_std.shape)}"
        raise ValueError(msg)
    sigma = torch.nn.functional.softplus(log_std)
    diag = (sigma * sigma).repeat(num_nodes)
    return torch.diag(diag)
