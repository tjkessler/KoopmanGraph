"""An operator that blends several matrices, weighted by the state.

Select it with ``koopman="mixture"``. To switch between matrices instead of blending
them, use :class:`~koopman_graph.operators.SwitchedKoopmanOperator`. If a measured
parameter sets the dynamics, use
:class:`~koopman_graph.operators.ParametricKoopmanOperator`.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from koopman_graph.operators.contract import InitMode, Parameterization
from koopman_graph.operators.control import ControlMode
from koopman_graph.operators.discrete import KoopmanOperator
from koopman_graph.operators.discrete_propagation import advance_step
from koopman_graph.operators.global_local import DEFAULT_LOCAL_WINDOW
from koopman_graph.operators.joint_stability import common_norm_bound
from koopman_graph.operators.switched import DEFAULT_NUM_MODES


class MixtureKoopmanOperator(nn.Module):
    """Weighted average of several matrices, with weights that depend on the state.

    A linear layer and a softmax turn the node-averaged latent state into weights ``w``,
    and the step uses ``K = sum_i w_i K_i`` for all nodes. The gate averages over all
    rows it is given, so advance unrelated graphs or time steps separately.

    Parameters
    ----------
    latent_dim : int
        Width of the latent state.
    num_modes : int, optional
        Number of matrices. Default is ``2``.
    local_window : int, optional
        Stored with the model but not used in the step.

    Notes
    -----
    ``parameterization`` and ``max_spectral_radius`` limit each matrix, not the average,
    which can be unstable even when every ``K_i`` is stable. :meth:`bound_metric` holds
    for every average.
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
        local_window: int = DEFAULT_LOCAL_WINDOW,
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
            Limit on the spectral radius of each matrix. The default parameterization
            ``"dense"`` ignores it. Default is ``0.99``.
        control_dim : int, optional
            Number of control inputs. Control enters through the first matrix's ``B``,
            and ``N``, for all weights.
        control_mode : {"additive", "bilinear"}, optional
            How controls enter the step.
        bilinear_rank : int or None, optional
            Rank of the bilinear matrices, or ``None`` for full matrices.
        local_window : int, optional
            Stored with the model but not used in the step.

        Raises
        ------
        ValueError
            If ``num_modes`` is below 1 or an option of the matrices is invalid.
        """
        super().__init__()
        if num_modes < 1:
            msg = f"num_modes must be positive, got {num_modes}"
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
        self.local_window = int(local_window)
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

    def mixture_weights(self, z: Tensor) -> Tensor:
        """Return the weight of each matrix at the given latent states.

        Parameters
        ----------
        z : Tensor
            Latent states with shape ``(..., latent_dim)``. The average over all rows is
            used.

        Returns
        -------
        Tensor
            Weights with shape ``(num_modes,)`` that sum to one.
        """
        pooled = z.reshape(-1, self.latent_dim).mean(dim=0)
        return torch.softmax(self.gate(pooled), dim=-1)

    @property
    def matrix(self) -> Tensor:
        """Average of all matrices with equal weights.

        Returns
        -------
        Tensor
            Matrix with shape ``(latent_dim, latent_dim)``. For the matrix of a step use
            :meth:`effective_matrix`.
        """
        stacked = torch.stack([mode.matrix for mode in self.modes], dim=0)
        weights = torch.full(
            (self.num_modes,),
            1.0 / self.num_modes,
            dtype=stacked.dtype,
            device=stacked.device,
        )
        return torch.einsum("m,mij->ij", weights, stacked)

    def bound_metric(self) -> Tensor:
        """Return a bound on the spectral radius for any weights.

        Returns
        -------
        Tensor
            Scalar bound from a norm shared by all matrices
            (:func:`~koopman_graph.operators.joint_stability.common_norm_bound`). With
            one matrix, the bound of that matrix.

        Notes
        -----
        Stable matrices are not enough: two matrices with spectral radius 0.9 can
        average to one above 1. A bound above one proves neither stability nor
        instability.
        """
        if self.num_modes == 1:
            return self.modes[0].bound_metric()
        return common_norm_bound([mode.matrix for mode in self.modes])

    def effective_matrix(self, z: Tensor) -> Tensor:
        """Return the matrix used at the given latent states.

        Parameters
        ----------
        z : Tensor
            Latent states that set the weights.

        Returns
        -------
        Tensor
            Matrix with shape ``(latent_dim, latent_dim)``.
        """
        weights = self.mixture_weights(z)
        stacked = torch.stack([mode.matrix for mode in self.modes], dim=0)
        return torch.einsum("m,mij->ij", weights, stacked)

    def advance(
        self,
        z: Tensor,
        delta_t: float | Tensor | None = None,
        *,
        control: Tensor | None = None,
        edge_index: Tensor | None = None,
        edge_weight: Tensor | None = None,
    ) -> Tensor:
        """Advance latent states by one step.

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

        Returns
        -------
        Tensor
            Next latent states with the shape of ``z``.
        """
        del delta_t, edge_index, edge_weight
        matrix = self.effective_matrix(z)
        active = self.modes[0]
        coupling = (
            active.bilinear_matrices() if self.control_mode == "bilinear" else None
        )
        return advance_step(
            z,
            control,
            matrix=matrix,
            control_matrix=getattr(active, "B", None) if self.control_dim > 0 else None,
            control_dim=self.control_dim,
            control_mode=self.control_mode,
            latent_dim=self.latent_dim,
            coupling=coupling,
        )

    def inverse_advance(
        self,
        z: Tensor,
        delta_t: float | Tensor | None = None,
        *,
        control: Tensor | None = None,
        inverse_matrix: Tensor | None = None,
        edge_index: Tensor | None = None,
        edge_weight: Tensor | None = None,
    ) -> Tensor:
        """Recover the previous latent state, for one matrix only.

        With several matrices the weights of the step depend on the previous state,
        which is unknown, so this raises an error.

        Parameters
        ----------
        z : Tensor
            Latent states after the forward step.
        delta_t : float, Tensor, or None, optional
            Ignored in discrete time.
        control : Tensor or None, optional
            Control applied during the forward step.
        inverse_matrix : Tensor or None, optional
            Precomputed inverse of the matrix.
        edge_index : Tensor or None, optional
            Ignored; this operator has no neighbor coupling.
        edge_weight : Tensor or None, optional
            Ignored.

        Returns
        -------
        Tensor
            Previous latent states.

        Raises
        ------
        ValueError
            If ``num_modes`` is above one.
        """
        del delta_t, edge_index, edge_weight
        if self.num_modes > 1:
            msg = (
                "MixtureKoopmanOperator with num_modes > 1 has no inverse step: its "
                "weights depend on the previous state, which is unknown. Train it "
                "without a backward loss"
            )
            raise ValueError(msg)
        return self.modes[0].inverse_advance(
            z, control=control, inverse_matrix=inverse_matrix
        )

    def forward(self, z: Tensor, control: Tensor | None = None) -> Tensor:
        """Advance latent states by one step, the same as :meth:`advance`.

        Parameters
        ----------
        z : Tensor
            Latent states with last dimension ``latent_dim``.
        control : Tensor or None, optional
            Control for this step. Required when ``control_dim > 0``.

        Returns
        -------
        Tensor
            Next latent states with the shape of ``z``.
        """
        return self.advance(z, control=control)
