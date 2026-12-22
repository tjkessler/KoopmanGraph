"""An operator that switches between several matrices.

Select it with ``koopman="switched"``. Use it for systems with distinct regimes, such as
day and night traffic. If a measured parameter changes the dynamics smoothly, use
:class:`~koopman_graph.operators.ParametricKoopmanOperator` instead. Background on
Koopman operators of time-varying systems: ``Macesic2018Nonautonomous``.
"""

from __future__ import annotations

from typing import Any, Literal

import torch
from torch import Tensor, nn

from koopman_graph.operators.contract import (
    InitMode,
    Parameterization,
    StabilityCertificate,
)
from koopman_graph.operators.control import ControlMode
from koopman_graph.operators.discrete import KoopmanOperator
from koopman_graph.operators.joint_stability import common_norm_bound

SwitchGating = Literal["latent", "latched"]

DEFAULT_NUM_MODES = 2
_GATED = -1


class SwitchedKoopmanOperator(nn.Module):
    """Several matrices ``K_1, …, K_M``, one of which acts at each step.

    The matrix of a step is chosen in this order: the ``phase_index`` argument, the mode
    set by :meth:`set_mode`, or, by default, the largest output of a linear gate applied
    to the node-averaged latent state. :func:`~koopman_graph.data.diurnal_phase_index`
    computes ``phase_index`` from the time of day.

    Parameters
    ----------
    latent_dim : int
        Width of the latent state.
    num_modes : int, optional
        Number of matrices. Default is ``2``.
    init_mode, init_scale, parameterization, max_spectral_radius
        Passed to every :class:`~koopman_graph.KoopmanOperator`.
    control_dim : int, optional
        Number of control inputs.
    control_mode : {"additive", "bilinear"}, optional
        How controls enter the step.
    bilinear_rank : int or None, optional
        Rank of the bilinear matrices, or ``None`` for full matrices.
    gating : {"latent", "latched"}, optional
        How a step without ``phase_index`` picks its mode. ``"latent"`` (default) uses
        the gate. ``"latched"`` keeps one mode, starting with mode 0, as after
        ``set_mode(0)``.

    Notes
    -----
    With the gate, each step uses exactly one matrix. In training, only that matrix
    receives a gradient, and the gate receives the gradient of a softmax. A mode that is
    never selected is never trained, although the gate can still move toward it.
    Training can stop at a poor partition, so compare several seeds.

    The gate averages over all rows it is given and picks one mode for all of them.
    Advance unrelated graphs or time steps separately.

    The fixed mode is saved with the model. State dicts without it load with mode 0
    fixed.
    """

    def __init__(
        self,
        latent_dim: int,
        num_modes: int = DEFAULT_NUM_MODES,
        *,
        init_mode: InitMode = "identity_noise",
        init_scale: float = 1e-2,
        parameterization: Parameterization = "dense",
        max_spectral_radius: float = 0.99,
        control_dim: int = 0,
        control_mode: ControlMode = "additive",
        bilinear_rank: int | None = None,
        gating: SwitchGating = "latent",
    ) -> None:
        """Create the matrices and the gate.

        Parameters
        ----------
        latent_dim : int
            Width of the latent state.
        num_modes : int, optional
            Number of matrices. Default is ``2``.
        init_mode : InitMode, optional
            How each matrix starts.
        init_scale : float, optional
            Noise scale of the initialization.
        parameterization : Parameterization, optional
            Parameterization of each matrix.
        max_spectral_radius : float, optional
            Limit on the spectral radius of each matrix. Default is ``0.99``.
        control_dim : int, optional
            Number of control inputs.
        control_mode : {"additive", "bilinear"}, optional
            How controls enter the step.
        bilinear_rank : int or None, optional
            Rank of the bilinear matrices, or ``None`` for full matrices.
        gating : {"latent", "latched"}, optional
            How a step without ``phase_index`` picks its mode.

        Raises
        ------
        ValueError
            If ``num_modes`` is below 1, or ``gating`` is unknown.
        """
        super().__init__()
        if num_modes < 1:
            msg = f"num_modes must be positive, got {num_modes}"
            raise ValueError(msg)
        if gating not in {"latent", "latched"}:
            msg = f"gating must be 'latent' or 'latched', got {gating!r}"
            raise ValueError(msg)
        self.latent_dim = latent_dim
        self.num_modes = int(num_modes)
        self.control_dim = control_dim
        self.control_mode = control_mode
        self.parameterization = parameterization
        self.init_mode = init_mode
        self.init_scale = init_scale
        self.max_spectral_radius = max_spectral_radius
        self.bilinear_rank = bilinear_rank
        self.register_buffer(
            "latched_mode",
            torch.tensor(_GATED if gating == "latent" else 0, dtype=torch.long),
        )
        self.modes = nn.ModuleList(
            [
                KoopmanOperator(
                    latent_dim,
                    init_mode=init_mode,
                    init_scale=init_scale,
                    parameterization=parameterization,
                    max_spectral_radius=max_spectral_radius,
                    control_dim=control_dim,
                    control_mode=control_mode,
                    bilinear_rank=bilinear_rank,
                )
                for _ in range(self.num_modes)
            ]
        )
        self.gate = nn.Linear(latent_dim, self.num_modes)

    @property
    def gating(self) -> SwitchGating:
        """How steps without a ``phase_index`` pick their mode.

        Returns
        -------
        {"latent", "latched"}
            ``"latched"`` after :meth:`set_mode`, ``"latent"`` after
            :meth:`release_mode` or by default.
        """
        return "latent" if int(self.latched_mode) == _GATED else "latched"

    @property
    def mode_index(self) -> int:
        """Fixed mode, or ``0`` when the gate is active.

        Returns
        -------
        int
            Mode whose matrix :attr:`matrix` returns.
        """
        return max(int(self.latched_mode), 0)

    @mode_index.setter
    def mode_index(self, value: int) -> None:
        """Fix the mode, the same as :meth:`set_mode`.

        Parameters
        ----------
        value : int
            Index in ``[0, num_modes)``.
        """
        self.set_mode(value)

    def set_mode(self, mode_index: int) -> None:
        """Use one mode for every step until :meth:`release_mode` is called.

        Parameters
        ----------
        mode_index : int
            Index in ``[0, num_modes)``.

        Raises
        ------
        ValueError
            If ``mode_index`` is negative or not below ``num_modes``.
        """
        if not 0 <= int(mode_index) < self.num_modes:
            msg = f"mode_index must be in [0, {self.num_modes}), got {mode_index}"
            raise ValueError(msg)
        self.latched_mode.fill_(int(mode_index))

    def release_mode(self) -> None:
        """Let the gate choose the mode again."""
        self.latched_mode.fill_(_GATED)

    def _load_from_state_dict(
        self,
        state_dict: dict[str, Any],
        prefix: str,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        """Load parameters, fixing mode 0 when the state dict does not store a mode.

        Parameters
        ----------
        state_dict : dict
            Mutable copy of the state being loaded.
        prefix : str
            Key prefix of this module.
        *args, **kwargs
            Forwarded to :class:`torch.nn.Module`.
        """
        key = f"{prefix}latched_mode"
        if f"{prefix}gate.weight" in state_dict and key not in state_dict:
            state_dict[key] = torch.zeros((), dtype=torch.long)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def _active(self) -> KoopmanOperator:
        """Return the operator of :attr:`mode_index`.

        Returns
        -------
        KoopmanOperator
            Operator of that mode.
        """
        return self.modes[self.mode_index]  # type: ignore[return-value]

    def _mode_for(self, phase_index: int | None, z: Tensor) -> KoopmanOperator:
        """Return the operator that acts in a step.

        Parameters
        ----------
        phase_index : int or None
            Mode to use. ``None`` uses the fixed mode, or the gate if no mode is fixed.
        z : Tensor
            Latent states, read by the gate.

        Returns
        -------
        KoopmanOperator
            Operator of the chosen mode.

        Raises
        ------
        ValueError
            If ``phase_index`` is outside ``[0, num_modes)``.
        """
        if phase_index is None:
            if self.gating == "latched":
                return self._active()
            return self.modes[self.infer_mode(z)]  # type: ignore[return-value]
        index = int(phase_index)
        if not 0 <= index < self.num_modes:
            msg = f"phase_index must be in [0, {self.num_modes}), got {phase_index}"
            raise ValueError(msg)
        return self.modes[index]  # type: ignore[return-value]

    def infer_mode(self, z: Tensor) -> int:
        """Return the mode the gate picks for these latent states.

        Parameters
        ----------
        z : Tensor
            Latent states with last dimension ``latent_dim``. The average over all rows
            is used.

        Returns
        -------
        int
            Mode in ``[0, num_modes)``.
        """
        pooled = z.reshape(-1, self.latent_dim).mean(dim=0)
        return int(torch.argmax(self.gate(pooled)).item())

    @property
    def matrix(self) -> Tensor:
        """Matrix of mode :attr:`mode_index`.

        Returns
        -------
        Tensor
            Matrix with shape ``(latent_dim, latent_dim)``. When the gate is active this
            is mode 0, which is not the matrix of every step.
        """
        return self._active().matrix

    def bound_metric(self) -> Tensor:
        """Return a bound on the growth rate under any switching sequence.

        Returns
        -------
        Tensor
            Scalar bound from a norm shared by all modes
            (:func:`~koopman_graph.operators.joint_stability.common_norm_bound`). With
            one mode, the bound of that mode.

        Notes
        -----
        Stable modes are not enough: alternating between two modes with spectral radius
        0.9 can diverge. A bound above one proves neither stability nor instability.
        """
        if self.num_modes == 1:
            return self._active().bound_metric()
        return common_norm_bound([mode.matrix for mode in self.modes])

    def stability_certificate(self) -> StabilityCertificate | None:
        """Return a certificate for any switching sequence, if the bound gives one.

        Returns
        -------
        StabilityCertificate or None
            Margin ``1 - bound_metric()`` when it is positive, otherwise ``None``. With
            one mode, the certificate of that mode.

        Notes
        -----
        ``None`` means that stability was not proved. For the certificate of a single
        mode, call ``modes[i].stability_certificate()``.
        """
        if self.num_modes == 1:
            return self._active().stability_certificate()
        margin = 1.0 - self.bound_metric()
        if float(margin.detach()) <= 0.0:
            return None
        return StabilityCertificate(margin=margin)

    def advance(
        self,
        z: Tensor,
        delta_t: float | Tensor | None = None,
        *,
        control: Tensor | None = None,
        edge_index: Tensor | None = None,
        edge_weight: Tensor | None = None,
        phase_index: int | None = None,
    ) -> Tensor:
        """Advance latent states by one step with the mode of this step.

        Parameters
        ----------
        z : Tensor
            Latent states with last dimension ``latent_dim``.
        delta_t : float, Tensor, or None, optional
            Ignored in discrete time.
        control : Tensor or None, optional
            Control for this step. Required when ``control_dim > 0``.
        edge_index : Tensor or None, optional
            Ignored; this operator has no neighbor coupling.
        edge_weight : Tensor or None, optional
            Ignored.
        phase_index : int or None, optional
            Mode for this step only.

        Returns
        -------
        Tensor
            Next latent states with the shape of ``z``.
        """
        del delta_t, edge_index, edge_weight
        gated = phase_index is None and self.gating == "latent"
        if gated and self.num_modes > 1 and torch.is_grad_enabled():
            return self._straight_through_advance(z, control)
        return self._mode_for(phase_index, z).advance(z, control=control)

    def _straight_through_advance(self, z: Tensor, control: Tensor | None) -> Tensor:
        """Advance with the selected mode and give the gate a softmax gradient.

        Parameters
        ----------
        z : Tensor
            Latent states.
        control : Tensor or None
            Control for this step.

        Returns
        -------
        Tensor
            Next latent states, equal to those of the selected mode.
        """
        pooled = z.reshape(-1, self.latent_dim).mean(dim=0)
        logits = self.gate(pooled)
        soft = torch.softmax(logits, dim=-1)
        hard = torch.zeros_like(soft)
        hard[torch.argmax(logits)] = 1.0
        weights = hard + (soft - soft.detach())
        advanced = torch.stack(
            [mode.advance(z, control=control) for mode in self.modes], dim=0
        )
        return torch.einsum("m,m...->...", weights, advanced)

    def inverse_advance(
        self,
        z: Tensor,
        delta_t: float | Tensor | None = None,
        *,
        control: Tensor | None = None,
        inverse_matrix: Tensor | None = None,
        edge_index: Tensor | None = None,
        edge_weight: Tensor | None = None,
        phase_index: int | None = None,
    ) -> Tensor:
        """Recover the previous latent state with the mode of this step.

        When the gate is active, it is applied to ``z``, because the state before the
        step is unknown. The inverse is exact only if both states fall in the same mode.
        Pass ``phase_index`` when you know the mode.

        Parameters
        ----------
        z : Tensor
            Latent states after the forward step.
        delta_t : float, Tensor, or None, optional
            Ignored in discrete time.
        control : Tensor or None, optional
            Control applied during the forward step.
        inverse_matrix : Tensor or None, optional
            Precomputed inverse of the matrix of that mode.
        edge_index : Tensor or None, optional
            Ignored.
        edge_weight : Tensor or None, optional
            Ignored.
        phase_index : int or None, optional
            Mode for this step only.

        Returns
        -------
        Tensor
            Previous latent states.
        """
        del delta_t, edge_index, edge_weight
        return self._mode_for(phase_index, z).inverse_advance(
            z, control=control, inverse_matrix=inverse_matrix
        )

    def forward(
        self,
        z: Tensor,
        control: Tensor | None = None,
        *,
        phase_index: int | None = None,
    ) -> Tensor:
        """Advance latent states by one step, the same as :meth:`advance`.

        Parameters
        ----------
        z : Tensor
            Latent states with last dimension ``latent_dim``.
        control : Tensor or None, optional
            Control for this step. Required when ``control_dim > 0``.
        phase_index : int or None, optional
            Mode for this step only.

        Returns
        -------
        Tensor
            Next latent states with the shape of ``z``.
        """
        return self.advance(z, control=control, phase_index=phase_index)
