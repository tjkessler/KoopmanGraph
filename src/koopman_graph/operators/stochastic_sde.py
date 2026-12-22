"""A linear stochastic differential equation in latent space, stepped in time.

For noise that is added after each step of a discrete model, use
``dynamics_mode="stochastic"`` instead.
"""

from __future__ import annotations

import math
from typing import Literal

import torch
from torch import Tensor, nn

StepKind = Literal["euler_maruyama", "yosida"]
DEFAULT_DIFFUSION_RANK = 1
DEFAULT_STEP_KIND: StepKind = "euler_maruyama"
_DIFFUSION_INIT = 0.1

__all__ = [
    "DEFAULT_DIFFUSION_RANK",
    "DEFAULT_STEP_KIND",
    "DriftDiffusionKoopman",
]


def _require_positive_interval(delta_t: float | Tensor) -> float:
    """Check the length of an interval and return it as a number.

    Parameters
    ----------
    delta_t : float or Tensor
        Length of the interval, the same for all rows.

    Returns
    -------
    float
        Length of the interval.

    Raises
    ------
    ValueError
        If ``delta_t`` is empty, holds different values, or is negative or not finite.
    """
    values = torch.as_tensor(delta_t).reshape(-1)
    if values.numel() == 0 or not bool(torch.all(values == values[0])):
        msg = (
            "delta_t must hold one interval shared by every row, got "
            f"{delta_t!r}; per-node intervals are not supported"
        )
        raise ValueError(msg)
    value = float(values[0].item())
    if not math.isfinite(value) or value < 0.0:
        msg = f"delta_t must be a finite non-negative interval, got {delta_t!r}"
        raise ValueError(msg)
    return value


class DriftDiffusionKoopman(nn.Module):
    """Linear drift with diffusion, :math:`dz = Lz\\,dt + F\\,dW`, stepped in time.

    ``forward`` returns the mean of the next state. ``advance`` draws one random step,
    with independent noise for every node and batch entry. The noise covariance per unit
    time is :math:`F F^{\\top}`.

    States are rows. ``"euler_maruyama"`` steps the mean with :math:`z + \\Delta t\\, z
    L^{\\top}`, which is accurate for small :math:`\\Delta t` only. ``"yosida"`` uses
    the implicit step :math:`z (I - \\Delta t L^{\\top})^{-1}`, which stays bounded for
    stable :math:`L` at any :math:`\\Delta t`. Both are first-order approximations of
    :math:`e^{\\Delta t L}`.

    :class:`~koopman_graph.GraphKoopmanModel` does not build this operator. Set the
    matrices with :meth:`set_drift` and :meth:`set_diffusion`, or train the module
    yourself.

    Parameters
    ----------
    latent_dim : int
        Latent width :math:`d`.
    diffusion_rank : int, optional
        Number of columns of :math:`F`. Default is ``1``.
    step_kind : {"euler_maruyama", "yosida"}, optional
        How a step is computed. Default is ``"euler_maruyama"``.

    Notes
    -----
    :math:`L` has units of inverse time and :math:`F` units of latent state per square
    root of time, in the time unit of ``delta_t``.

    References
    ----------
    Xu, Y., Shao, K., Ishikawa, I., Hashimoto, Y., Logothetis, N. and
    Shen, Z. (2025). A data-driven framework for Koopman semigroup
    estimation in stochastic dynamical systems. *Chaos* 35:103123.
    doi:10.1063/5.0283640 (``Xu2025StochasticSemigroup``).
    Zhou, J., Meng, Y. and Liu, J. (2025). Koopman spectral analysis
    and system identification for stochastic dynamical systems via
    Yosida approximation of generators. arXiv:2504.13912
    (``Zhou2025Yosida``).
    """

    def __init__(
        self,
        latent_dim: int,
        *,
        diffusion_rank: int = DEFAULT_DIFFUSION_RANK,
        step_kind: StepKind = DEFAULT_STEP_KIND,
    ) -> None:
        """Create the drift ``L = -I`` and a small diffusion matrix ``F``.

        Parameters
        ----------
        latent_dim : int
            Width of the latent state.
        diffusion_rank : int, optional
            Number of columns of :math:`F`. Default is ``1``.
        step_kind : {"euler_maruyama", "yosida"}, optional
            How a step is computed.

        Raises
        ------
        ValueError
            If ``latent_dim`` is not a positive integer, ``diffusion_rank`` is not an
            integer from 1 to ``latent_dim``, or ``step_kind`` is unknown.
        """
        super().__init__()
        if type(latent_dim) is not int or latent_dim < 1:
            msg = f"latent_dim must be a positive int, got {latent_dim!r}"
            raise ValueError(msg)
        if type(diffusion_rank) is not int or not 1 <= diffusion_rank <= latent_dim:
            msg = (
                "diffusion_rank must be an int in "
                f"[1, {latent_dim}], got {diffusion_rank!r}"
            )
            raise ValueError(msg)
        if step_kind not in {"euler_maruyama", "yosida"}:
            msg = f"step_kind must be 'euler_maruyama' or 'yosida', got {step_kind!r}"
            raise ValueError(msg)
        self.latent_dim = latent_dim
        self.diffusion_rank = diffusion_rank
        self.step_kind: StepKind = step_kind
        self.L = nn.Parameter(-torch.eye(latent_dim))
        factor = torch.zeros(latent_dim, diffusion_rank)
        for index in range(diffusion_rank):
            factor[index, index] = _DIFFUSION_INIT
        self.diffusion = nn.Parameter(factor)

    def set_drift(self, drift: Tensor) -> None:
        """Overwrite the drift matrix :math:`L`.

        Parameters
        ----------
        drift : Tensor
            Matrix with shape ``(d, d)``, in units of inverse time.

        Raises
        ------
        ValueError
            If the shape is not ``(latent_dim, latent_dim)``.
        """
        if drift.shape != (self.latent_dim, self.latent_dim):
            msg = (
                "drift must have shape "
                f"({self.latent_dim}, {self.latent_dim}), got {tuple(drift.shape)}"
            )
            raise ValueError(msg)
        with torch.no_grad():
            self.L.copy_(drift.to(dtype=self.L.dtype, device=self.L.device))

    def set_diffusion(self, factor: Tensor) -> None:
        """Overwrite the diffusion matrix :math:`F`.

        Parameters
        ----------
        factor : Tensor
            Matrix with shape ``(d, diffusion_rank)``, in latent units per square root
            of time.

        Raises
        ------
        ValueError
            If the shape is not ``(latent_dim, diffusion_rank)``.
        """
        expected = (self.latent_dim, self.diffusion_rank)
        if factor.shape != expected:
            msg = (
                "diffusion factor must have shape "
                f"{expected}, got {tuple(factor.shape)}"
            )
            raise ValueError(msg)
        with torch.no_grad():
            self.diffusion.copy_(
                factor.to(dtype=self.diffusion.dtype, device=self.diffusion.device)
            )

    def diffusion_covariance(self) -> Tensor:
        """Return the noise covariance per unit time, :math:`F F^{\\top}`.

        Returns
        -------
        Tensor
            Matrix with shape ``(d, d)``.
        """
        return self.diffusion @ self.diffusion.transpose(-1, -2)

    def mean_advance(self, z: Tensor, delta_t: float | Tensor) -> Tensor:
        """Return the mean of the next state.

        Parameters
        ----------
        z : Tensor
            Latent states with last dimension ``latent_dim``.
        delta_t : float or Tensor
            Length of the interval, the same for all rows. ``0`` returns ``z``.

        Returns
        -------
        Tensor
            Mean state after ``delta_t``, with the shape of ``z``.

        Raises
        ------
        ValueError
            If the last dimension of ``z`` is wrong, or ``delta_t`` is negative, not
            finite, or not the same for all rows.
        """
        self._check_latent(z)
        interval = _require_positive_interval(delta_t)
        if interval == 0.0:
            return z
        if self.step_kind == "euler_maruyama":
            return z + interval * (z @ self.L.transpose(-1, -2))
        eye = torch.eye(self.latent_dim, dtype=z.dtype, device=z.device)
        left = eye - interval * self.L
        rows = z.unsqueeze(0) if z.ndim == 1 else z
        solved = torch.linalg.solve(left, rows.transpose(-1, -2)).transpose(-1, -2)
        return solved.reshape(z.shape)

    def advance(
        self,
        z: Tensor,
        delta_t: float | Tensor | None = None,
        *,
        control: Tensor | None = None,
        edge_index: Tensor | None = None,
        edge_weight: Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """Draw one random step.

        Parameters
        ----------
        z : Tensor
            Latent states with last dimension ``latent_dim``.
        delta_t : float, Tensor, or None
            Length of the interval. Required.
        control : Tensor or None, optional
            Must be ``None``; this operator takes no control.
        edge_index, edge_weight : Tensor or None, optional
            Ignored; this operator has no neighbor coupling.
        generator : torch.Generator or None, optional
            Random generator for reproducible draws.

        Returns
        -------
        Tensor
            Random draw of the next state, with the shape of ``z``.

        Raises
        ------
        ValueError
            If ``control`` is set, the last dimension of ``z`` is wrong, or ``delta_t``
            is missing, negative, not finite, or not the same for all rows.
        """
        del edge_index, edge_weight
        if control is not None:
            msg = "DriftDiffusionKoopman is uncontrolled; pass control=None"
            raise ValueError(msg)
        if delta_t is None:
            msg = "DriftDiffusionKoopman.advance requires delta_t"
            raise ValueError(msg)
        mean = self.mean_advance(z, delta_t)
        interval = _require_positive_interval(delta_t)
        if interval == 0.0:
            return mean
        noise_shape = (*z.shape[:-1], self.diffusion_rank)
        xi = torch.randn(
            noise_shape,
            dtype=z.dtype,
            device=z.device,
            generator=generator,
        )
        return mean + math.sqrt(interval) * (xi @ self.diffusion.transpose(-1, -2))

    def forward(self, z: Tensor, delta_t: float | Tensor) -> Tensor:
        """Return the mean of the next state, the same as :meth:`mean_advance`.

        Parameters
        ----------
        z : Tensor
            Latent states with last dimension ``latent_dim``.
        delta_t : float or Tensor
            Length of the interval.

        Returns
        -------
        Tensor
            Mean state after ``delta_t``.
        """
        return self.mean_advance(z, delta_t)

    def _check_latent(self, z: Tensor) -> None:
        """Raise an error if the last dimension of ``z`` is not ``latent_dim``.

        Parameters
        ----------
        z : Tensor
            Latent states to check.

        Raises
        ------
        ValueError
            If the last dimension is wrong.
        """
        if z.shape[-1] != self.latent_dim:
            msg = (
                "z trailing dimension must equal latent_dim "
                f"{self.latent_dim}, got {tuple(z.shape)}"
            )
            raise ValueError(msg)
