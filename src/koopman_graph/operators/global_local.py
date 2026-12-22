"""A fixed operator with a correction that depends on recent history.

Select it with ``koopman="global_local"``. The idea follows the Koopman Neural
Forecaster (Wang et al.), which separates global from local dynamics.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor, nn

from koopman_graph.operators.contract import (
    InitMode,
    Parameterization,
    StabilityCertificate,
)
from koopman_graph.operators.control import ControlMode
from koopman_graph.operators.discrete import KoopmanOperator
from koopman_graph.operators.discrete_propagation import advance_step
from koopman_graph.spectrum_types import KoopmanSpectrum, compute_spectrum

DEFAULT_LOCAL_WINDOW = 4
DEFAULT_LOCAL_RANK = 2
DEFAULT_LOCAL_HIDDEN_DIMS: tuple[int, ...] = (32,)


def normalize_local_hidden_dims(
    hidden_dims: Sequence[int] | None,
) -> tuple[int, ...]:
    """Check the hidden widths of the correction network and return them as a tuple.

    Parameters
    ----------
    hidden_dims : sequence of int or None
        Width of each hidden layer. ``None`` selects ``(32,)``.

    Returns
    -------
    tuple of int
        Positive widths, at least one.

    Raises
    ------
    ValueError
        If there are no widths or one is not positive.
    """
    dims = (
        DEFAULT_LOCAL_HIDDEN_DIMS
        if hidden_dims is None
        else tuple(int(width) for width in hidden_dims)
    )
    if not dims:
        msg = "local_hidden_dims must be non-empty"
        raise ValueError(msg)
    if any(width < 1 for width in dims):
        msg = f"local_hidden_dims must be positive integers, got {dims}"
        raise ValueError(msg)
    return dims


def pad_latent_window(z: Tensor, window: int) -> Tensor:
    """Build a history window by repeating the current state.

    Parameters
    ----------
    z : Tensor
        Current latent state with shape ``(..., latent_dim)``.
    window : int
        Number of steps in the window.

    Returns
    -------
    Tensor
        Stacked window with shape ``(window, ..., latent_dim)``.
    """
    return z.unsqueeze(0).expand(window, *z.shape).contiguous()


def stack_latent_window(
    history: Sequence[Tensor],
    *,
    window: int,
    current: Tensor,
) -> Tensor:
    """Stack past states and the current state into a history window.

    The current state comes last. A history that is too short is padded with its oldest
    state.

    Parameters
    ----------
    history : sequence of Tensor
        Past latent states, oldest first, each with the shape of ``current``.
    window : int
        Number of steps in the window.
    current : Tensor
        Latent state before the step.

    Returns
    -------
    Tensor
        Window with shape ``(window, ..., latent_dim)``.
    """
    frames = list(history) + [current]
    if len(frames) < window:
        pad = [frames[0]] * (window - len(frames))
        frames = pad + frames
    else:
        frames = frames[-window:]
    return torch.stack(frames, dim=0)


class GlobalLocalKoopmanOperator(nn.Module):
    """One fixed matrix plus a low-rank correction computed from recent history.

    Use it for non-stationary series. The step is::

        z_next = z @ (K_g + K_l(history)).T

    ``K_l = U V^T`` has rank ``local_rank``. A small network computes it from the last
    ``local_window`` latent states. Controls enter as in
    :class:`~koopman_graph.KoopmanOperator`.

    :attr:`matrix`, :meth:`spectrum`, :meth:`bound_metric`, and
    :meth:`stability_certificate` describe ``K_g`` only. They do not bound the full
    step, because the correction changes with the state.

    Attributes
    ----------
    latent_dim : int
        Width of the latent state.
    control_dim : int
        Number of control inputs. ``0`` means no control.
    parameterization : Parameterization
        Parameterization of ``K_g``.
    local_window : int
        Number of latent states in the history.
    local_rank : int
        Rank of the correction.
    local_hidden_dims : tuple of int
        Hidden widths of the correction network.
    max_spectral_radius : float
        Limit on the spectral radius of ``K_g``. The default parameterization
        ``"dense"`` ignores it.
    """

    _LOCAL_SCALE_MAX = 1.0

    def __init__(
        self,
        latent_dim: int,
        *,
        init_mode: InitMode = "identity_noise",
        init_scale: float = 1e-2,
        parameterization: Parameterization = "dense",
        max_spectral_radius: float = 1.0,
        control_dim: int = 0,
        control_mode: ControlMode = "additive",
        bilinear_rank: int | None = None,
        local_window: int = DEFAULT_LOCAL_WINDOW,
        local_rank: int = DEFAULT_LOCAL_RANK,
        local_hidden_dims: Sequence[int] | None = None,
    ) -> None:
        """Create ``K_g`` and the network of the correction.

        Parameters
        ----------
        latent_dim : int
            Width of the latent state.
        init_mode : {"identity", "identity_noise", "xavier"}, optional
            How ``K_g`` starts.
        init_scale : float, optional
            Noise scale for ``"identity_noise"``.
        parameterization : Parameterization, optional
            Parameterization of ``K_g``. Default is ``"dense"``.
        max_spectral_radius : float, optional
            Limit on the spectral radius of ``K_g``. The default parameterization
            ``"dense"`` ignores it.
        control_dim : int, optional
            Number of control inputs. Default is ``0``.
        control_mode : {"additive", "bilinear"}, optional
            How controls enter the step.
        bilinear_rank : int or None, optional
            Rank of the bilinear matrices, or ``None`` for full matrices.
        local_window : int, optional
            Number of latent states in the history. Default is ``4``.
        local_rank : int, optional
            Rank of the correction. Default is ``2``.
        local_hidden_dims : sequence of int or None, optional
            Hidden widths of the correction network. Default is ``(32,)``.

        Raises
        ------
        ValueError
            If the window, the rank, a hidden width, or an option of ``K_g`` is invalid.
        """
        super().__init__()
        if local_window < 1:
            msg = f"local_window must be positive, got {local_window}"
            raise ValueError(msg)
        if local_rank < 1:
            msg = f"local_rank must be positive, got {local_rank}"
            raise ValueError(msg)
        if parameterization == "auxiliary_spectral":
            msg = (
                "parameterization='auxiliary_spectral' is continuous-only; "
                "GlobalLocalKoopmanOperator is discrete-only"
            )
            raise ValueError(msg)

        self.latent_dim = latent_dim
        self.init_mode = init_mode
        self.init_scale = init_scale
        self.parameterization = parameterization
        self.max_spectral_radius = max_spectral_radius
        self.control_dim = control_dim
        self.control_mode = control_mode
        self.bilinear_rank = bilinear_rank
        self.local_window = int(local_window)
        self.local_rank = int(local_rank)
        self.local_hidden_dims = normalize_local_hidden_dims(local_hidden_dims)

        self._global = KoopmanOperator(
            latent_dim,
            init_mode=init_mode,
            init_scale=init_scale,
            parameterization=parameterization,
            max_spectral_radius=max_spectral_radius,
            control_dim=control_dim,
            control_mode=control_mode,
            bilinear_rank=bilinear_rank,
        )
        self._local_net = self._build_local_mlp()
        # A gate keeps the correction small at the start. Zero U and V would do the same
        # but
        # leave no gradient. The gate never exceeds ``_LOCAL_SCALE_MAX``.
        self._local_logit = nn.Parameter(torch.tensor(-4.0))
        self.reset_local_parameters()

    def _build_local_mlp(self) -> nn.Sequential:
        """Build the network that maps a history window to ``U`` and ``V``.

        Returns
        -------
        nn.Sequential
            Network with ``local_window * latent_dim`` inputs and
            ``2 * latent_dim * local_rank`` outputs.
        """
        in_dim = self.local_window * self.latent_dim
        out_dim = 2 * self.latent_dim * self.local_rank
        layers: list[nn.Module] = []
        width_in = in_dim
        for width in self.local_hidden_dims:
            layers.append(nn.Linear(width_in, width))
            layers.append(nn.Tanh())
            width_in = width
        layers.append(nn.Linear(width_in, out_dim))
        return nn.Sequential(*layers)

    def reset_local_parameters(self) -> None:
        """Reinitialize the correction so that it starts small."""
        for module in self._local_net.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight, gain=0.05)
                nn.init.zeros_(module.bias)
        with torch.no_grad():
            self._local_logit.fill_(-4.0)

    def reset_parameters(self) -> None:
        """Reinitialize ``K_g``, the control matrices, and the correction."""
        self._global.reset_parameters()
        if self.control_dim > 0:
            self._global.reset_control_parameters()
        self.reset_local_parameters()

    @property
    def matrix(self) -> Tensor:
        """Fixed matrix ``K_g``, without the correction.

        Returns
        -------
        Tensor
            Matrix with shape ``(latent_dim, latent_dim)``.
        """
        return self._global.matrix

    @property
    def K(self) -> Tensor:
        """Fixed matrix ``K_g``, the same as :attr:`matrix`.

        Returns
        -------
        Tensor
            Matrix with shape ``(latent_dim, latent_dim)``.
        """
        return self.matrix

    @property
    def B(self) -> Tensor | None:
        """Control matrix ``B``, or ``None`` without control.

        Returns
        -------
        Tensor or None
            Matrix with shape ``(control_dim, latent_dim)``.
        """
        if self.control_dim <= 0:
            return None
        return self._global.B

    def bound_metric(self) -> Tensor:
        """Return an upper bound on the spectral radius of ``K_g``.

        Returns
        -------
        Tensor
            Scalar bound, without the correction.
        """
        return self._global.bound_metric()

    def spectral_radius(self) -> Tensor:
        """Return the spectral radius of ``K_g``.

        Returns
        -------
        Tensor
            Scalar ``max |λ(K_g)|``.
        """
        return self._global.spectral_radius()

    def stability_certificate(self) -> StabilityCertificate | None:
        """Return the stability margin of ``K_g``, if it is guaranteed.

        Returns
        -------
        StabilityCertificate or None
            Certificate for ``K_g`` alone, or ``None``.
        """
        return self._global.stability_certificate()

    def spectrum(self, *, time_step: float = 1.0) -> KoopmanSpectrum:
        """Return the eigenvalues and modes of ``K_g``.

        Parameters
        ----------
        time_step : float, optional
            Time between snapshots. Default is ``1.0``.

        Returns
        -------
        KoopmanSpectrum
            Eigenvalues and modes of ``K_g``, largest magnitude first.

        Notes
        -----
        The matrix of a step also contains the correction. Use :meth:`effective_matrix`
        for the matrix at a given history.
        """
        return compute_spectrum(self.matrix, time_step=time_step)

    def local_correction(self, latent_window: Tensor) -> Tensor:
        """Return the correction for a history window.

        Parameters
        ----------
        latent_window : Tensor
            Latent states with shape ``(local_window, ..., latent_dim)``, oldest first.

        Returns
        -------
        Tensor
            Matrices with shape ``(..., latent_dim, latent_dim)``.

        Raises
        ------
        ValueError
            If the window has the wrong length or width.
        """
        if latent_window.ndim < 2:
            msg = (
                "latent_window must have shape (window, ..., latent_dim), "
                f"got {tuple(latent_window.shape)}"
            )
            raise ValueError(msg)
        if latent_window.shape[0] != self.local_window:
            msg = (
                f"latent_window length must be {self.local_window}, "
                f"got {latent_window.shape[0]}"
            )
            raise ValueError(msg)
        if latent_window.shape[-1] != self.latent_dim:
            msg = (
                f"latent_window trailing dim must be {self.latent_dim}, "
                f"got {latent_window.shape[-1]}"
            )
            raise ValueError(msg)

        # (w, *batch, d) -> (*batch, w, d) -> (*batch, w*d)
        batch_shape = latent_window.shape[1:-1]
        permuted = latent_window.movedim(0, -2)
        features = permuted.reshape(*batch_shape, self.local_window * self.latent_dim)
        raw = self._local_net(features)
        d = self.latent_dim
        r = self.local_rank
        u = raw[..., : d * r].reshape(*batch_shape, d, r)
        v = raw[..., d * r :].reshape(*batch_shape, d, r)
        scale = self._LOCAL_SCALE_MAX * torch.sigmoid(self._local_logit)
        return scale * (u @ v.transpose(-1, -2))

    def effective_matrix(self, latent_window: Tensor) -> Tensor:
        """Return the matrix of a step, ``K_g`` plus the correction.

        Parameters
        ----------
        latent_window : Tensor
            Latent states with shape ``(local_window, ..., latent_dim)``, oldest first.

        Returns
        -------
        Tensor
            Matrices with shape ``(..., latent_dim, latent_dim)``, without the control
            terms.
        """
        return self.matrix + self.local_correction(latent_window)

    def resolve_latent_window(
        self,
        z: Tensor,
        latent_window: Tensor | None,
    ) -> Tensor:
        """Check a history window, or build one from the current state.

        Parameters
        ----------
        z : Tensor
            Current latent state with shape ``(..., latent_dim)``.
        latent_window : Tensor or None
            Window with shape ``(local_window, ..., latent_dim)``. ``None`` repeats
            ``z``.

        Returns
        -------
        Tensor
            Window with shape ``(local_window, ..., latent_dim)``.

        Raises
        ------
        ValueError
            If ``latent_window`` does not hold ``local_window`` states with the shape of
            ``z``.
        """
        if latent_window is None:
            return pad_latent_window(z, self.local_window)
        if latent_window.shape[1:] != z.shape:
            msg = (
                "latent_window batch/feature shape must match z; "
                f"got window {tuple(latent_window.shape)} vs z {tuple(z.shape)}"
            )
            raise ValueError(msg)
        if latent_window.shape[0] != self.local_window:
            msg = (
                f"latent_window length must be {self.local_window}, "
                f"got {latent_window.shape[0]}"
            )
            raise ValueError(msg)
        return latent_window

    def forward(
        self,
        z: Tensor,
        control: Tensor | None = None,
        *,
        latent_window: Tensor | None = None,
    ) -> Tensor:
        """Advance latent states by one step.

        Parameters
        ----------
        z : Tensor
            Latent states with shape ``(..., latent_dim)``.
        control : Tensor or None, optional
            Control for this step. Required when ``control_dim > 0``.
        latent_window : Tensor or None, optional
            Latent states with shape ``(local_window, ..., latent_dim)``, oldest first,
            ending with ``z``. ``None`` repeats ``z``.

        Returns
        -------
        Tensor
            Next latent states with the shape of ``z``.

        Raises
        ------
        ValueError
            If the last dimension of ``z`` is not ``latent_dim``, ``control`` is missing
            or has the wrong shape, or ``latent_window`` does not fit ``z``.
        """
        window = self.resolve_latent_window(z, latent_window)
        k_ell = self.local_correction(window)
        coupling = (
            self._global.bilinear_matrices()
            if self.control_mode == "bilinear"
            else None
        )
        # K_g and control first, then the correction ``z @ K_l.T``.
        z_next = advance_step(
            z,
            control,
            matrix=self.matrix,
            control_matrix=getattr(self._global, "B", None)
            if self.control_dim > 0
            else None,
            control_dim=self.control_dim,
            control_mode=self.control_mode,
            latent_dim=self.latent_dim,
            coupling=coupling,
        )
        local_delta = (z.unsqueeze(-2) @ k_ell.transpose(-1, -2)).squeeze(-2)
        return z_next + local_delta

    def advance(
        self,
        z: Tensor,
        delta_t: float | Tensor | None = None,
        *,
        control: Tensor | None = None,
        edge_index: Tensor | None = None,
        edge_weight: Tensor | None = None,
        latent_window: Tensor | None = None,
    ) -> Tensor:
        """Advance latent states by one step, the same as calling the operator.

        Parameters
        ----------
        z : Tensor
            Latent states with shape ``(..., latent_dim)``.
        delta_t : float, Tensor, or None, optional
            Ignored in discrete time.
        control : Tensor or None, optional
            Control for this step. Required when ``control_dim > 0``.
        edge_index : Tensor or None, optional
            Ignored; this operator has no neighbor coupling.
        edge_weight : Tensor or None, optional
            Ignored.
        latent_window : Tensor or None, optional
            Latent states with shape ``(local_window, ..., latent_dim)``, oldest first.
            ``None`` repeats ``z``.

        Returns
        -------
        Tensor
            Next latent states with the shape of ``z``.
        """
        _ = delta_t, edge_index, edge_weight
        return self.forward(z, control=control, latent_window=latent_window)

    def inverse_advance(
        self,
        z: Tensor,
        delta_t: float | Tensor | None = None,
        *,
        control: Tensor | None = None,
        inverse_matrix: Tensor | None = None,
        edge_index: Tensor | None = None,
        edge_weight: Tensor | None = None,
        latent_window: Tensor | None = None,
    ) -> Tensor:
        """Recover the previous latent state approximately, with ``K_g`` only.

        The correction of the forward step depends on states that are unknown here, so
        it is left out. The error grows with the size of the correction.

        Parameters
        ----------
        z : Tensor
            Latent states after the forward step.
        latent_window : Tensor or None, optional
            Ignored.
        delta_t : float, Tensor, or None, optional
            Ignored in discrete time.
        control : Tensor or None, optional
            Control applied during the forward step.
        inverse_matrix : Tensor or None, optional
            Must be ``None``.
        edge_index : Tensor or None, optional
            Ignored; this operator has no neighbor coupling.
        edge_weight : Tensor or None, optional
            Ignored.

        Returns
        -------
        Tensor
            Approximate previous latent states with the shape of ``z``.

        Raises
        ------
        ValueError
            If ``inverse_matrix`` is given.
        """
        _ = delta_t, edge_index, edge_weight, latent_window
        if inverse_matrix is not None:
            msg = (
                "inverse_matrix is not supported for GlobalLocalKoopmanOperator "
                "(state-dependent local correction); inverse_advance uses the "
                "global backbone K_g only"
            )
            raise ValueError(msg)
        return self._global.inverse_advance(z, control=control, inverse_matrix=None)
