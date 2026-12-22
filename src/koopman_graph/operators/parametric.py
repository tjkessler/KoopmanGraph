"""An operator that depends on a known parameter, :math:`K(\\mu)`.

Select it with ``koopman="parametric"`` and give the parameter of every snapshot in
:attr:`~koopman_graph.data.GraphSnapshotSequence.parameter_trajectory`.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor, nn

from koopman_graph.operators.contract import InitMode, Parameterization
from koopman_graph.operators.control import ControlMode
from koopman_graph.operators.discrete import KoopmanOperator
from koopman_graph.operators.discrete_propagation import (
    advance_step,
    dense_inverse_or_pinv,
    inverse_step,
)
from koopman_graph.operators.joint_stability import common_norm_bound
from koopman_graph.operators.switched import DEFAULT_NUM_MODES

WeightKind = Literal["rbf", "simplex"]
DEFAULT_PARAMETER_DIM = 1
DEFAULT_WEIGHT_KIND: WeightKind = "rbf"
LENGTHSCALE_FLOOR = 1e-6
_RIDGE_FLOOR = 0.0

#: Parameterizations whose convex combinations keep their constraint.
INTERPOLANT_SAFE_PARAMETERIZATIONS: frozenset[str] = frozenset(
    {"dense", "row_stochastic", "doubly_stochastic"}
)

__all__ = [
    "DEFAULT_PARAMETER_DIM",
    "DEFAULT_WEIGHT_KIND",
    "INTERPOLANT_SAFE_PARAMETERIZATIONS",
    "LeaveOneRegimeOutReport",
    "ParametricKoopmanOperator",
    "WeightKind",
    "leave_one_regime_out",
]


def _reject_interpolant_parameterization(parameterization: str) -> None:
    """Raise an error for constraints that averaging matrices would break.

    Parameters
    ----------
    parameterization : str
        Parameterization of the matrices.

    Raises
    ------
    ValueError
        If averages do not keep the constraint.
    """
    if parameterization in INTERPOLANT_SAFE_PARAMETERIZATIONS:
        return
    msg = (
        "parametric interpolant refuses parameterization="
        f"{parameterization!r}: a convex combination of mode matrices "
        "does not preserve that constraint. Use 'dense', "
        "'row_stochastic', or 'doubly_stochastic'"
    )
    raise ValueError(msg)


def _ridge_edmd(z: Tensor, z_next: Tensor, *, ridge: float) -> Tensor:
    """Fit ``K`` by ridge regression.

    Parameters
    ----------
    z : Tensor
        Latent states with shape ``(n, d)``.
    z_next : Tensor
        Next latent states with the same shape.
    ridge : float
        Ridge penalty, not negative.

    Returns
    -------
    Tensor
        Matrix with shape ``(d, d)``.

    Raises
    ------
    ValueError
        If shapes disagree or ``ridge`` is negative.
    """
    if z.ndim != 2 or z_next.ndim != 2:
        msg = (
            "ridge EDMD requires 2-D latents (n, d), "
            f"got z={tuple(z.shape)} z_next={tuple(z_next.shape)}"
        )
        raise ValueError(msg)
    if z.shape != z_next.shape:
        msg = (
            "z and z_next must share shape (n, d), "
            f"got z={tuple(z.shape)} z_next={tuple(z_next.shape)}"
        )
        raise ValueError(msg)
    if ridge < _RIDGE_FLOOR:
        msg = f"ridge must be >= 0, got {ridge}"
        raise ValueError(msg)
    n_pairs, dim = z.shape
    if n_pairs < 1:
        msg = "ridge EDMD requires at least one pair"
        raise ValueError(msg)
    gram = z.T @ z
    if ridge > 0.0:
        gram = gram + ridge * torch.eye(dim, dtype=z.dtype, device=z.device)
    k_t = torch.linalg.solve(gram, z.T @ z_next)
    return k_t.T


def _one_step_mse(z: Tensor, z_next: Tensor, matrix: Tensor) -> Tensor:
    """Return the mean squared error of ``z @ K.T`` against the next states.

    Parameters
    ----------
    z, z_next : Tensor
        Latent states and next latent states with shape ``(n, d)``.
    matrix : Tensor
        Matrix ``K`` with shape ``(d, d)``.

    Returns
    -------
    Tensor
        Scalar.
    """
    residual = z_next - z @ matrix.T
    return residual.square().mean()


class ParametricKoopmanOperator(nn.Module):
    """Operator interpolated in a parameter, :math:`K(\\mu)=\\sum_j w_j(\\mu) K_j`.

    Use it when a measured quantity, such as temperature or load, changes the dynamics.
    The weights are non-negative and sum to one. ``weight_kind="rbf"`` compares
    :math:`\\mu` with one learned anchor per matrix, so nearby parameters give similar
    operators. ``weight_kind="simplex"`` uses the softmax of a linear function of
    :math:`\\mu`.

    Parameters
    ----------
    latent_dim : int
        Width of the latent state.
    num_modes : int, optional
        Number of matrices. Default is ``2``.
    parameter_dim : int, optional
        Number of parameters in :math:`\\mu`. Default is ``1``.
    weight_kind : {"rbf", "simplex"}, optional
        How the weights depend on :math:`\\mu`. Default is ``"rbf"``.
    init_mode, init_scale, parameterization, max_spectral_radius
        Passed to every :class:`~koopman_graph.KoopmanOperator`. ``parameterization``
        must be ``"dense"``, ``"row_stochastic"``, or ``"doubly_stochastic"``, because
        averages of matrices do not keep the constraint of the others.
    control_dim : int, optional
        Number of control inputs. Control enters through the first matrix's ``B``, and
        ``N``, for all :math:`\\mu`.
    control_mode : {"additive", "bilinear"}, optional
        How controls enter the step.
    bilinear_rank : int or None, optional
        Rank of the bilinear matrices, or ``None`` for full matrices.

    Raises
    ------
    ValueError
        If ``num_modes`` or ``parameter_dim`` is less than ``1``, or ``weight_kind`` or
        ``parameterization`` is not allowed.

    Notes
    -----
    The anchors start between 0 and 1 along the first parameter and at 0 along the
    others, and the length scale starts near 0.7. Scale :math:`\\mu` to this range, or
    call :meth:`set_anchors` and :meth:`set_lengthscale`.

    To study the spectrum, use the eigenvalues of :meth:`effective_matrix` at a fixed
    :math:`\\mu`. When :math:`\\mu` changes over time, no single spectrum describes the
    dynamics (``Macesic2018Nonautonomous``). :attr:`matrix` is the average with equal
    weights.

    :func:`~koopman_graph.export.export_inference_module` does not support this
    operator.

    References
    ----------
    Maćešić, S., Črnjarić-Žic, N. and Mezić, I. (2018). Koopman operator
    family spectrum for nonautonomous systems. *SIAM Journal on Applied
    Dynamical Systems* 17:2478–2515. doi:10.1137/17M1133610
    (``Macesic2018Nonautonomous``).
    """

    def __init__(
        self,
        latent_dim: int,
        num_modes: int = DEFAULT_NUM_MODES,
        *,
        parameter_dim: int = DEFAULT_PARAMETER_DIM,
        weight_kind: WeightKind = DEFAULT_WEIGHT_KIND,
        init_mode: InitMode = "identity_noise",
        init_scale: float = 1e-2,
        parameterization: Parameterization = "dense",
        max_spectral_radius: float = 0.99,
        control_dim: int = 0,
        control_mode: ControlMode = "additive",
        bilinear_rank: int | None = None,
    ) -> None:
        """Create the matrices and the parameters of the weights.

        Parameters
        ----------
        latent_dim : int
            Width of the latent state.
        num_modes : int, optional
            Number of matrices. Default is ``2``.
        parameter_dim : int, optional
            Number of parameters in :math:`\\mu`. Default is ``1``.
        weight_kind : {"rbf", "simplex"}, optional
            How the weights depend on :math:`\\mu`. Default is ``"rbf"``.
        init_mode : InitMode, optional
            How each matrix starts.
        init_scale : float, optional
            Noise scale of the initialization.
        parameterization : Parameterization, optional
            ``"dense"``, ``"row_stochastic"``, or ``"doubly_stochastic"``.
        max_spectral_radius : float, optional
            Limit on the spectral radius. The allowed parameterizations do not enforce
            it.
        control_dim : int, optional
            Number of control inputs.
        control_mode : {"additive", "bilinear"}, optional
            How controls enter the step.
        bilinear_rank : int or None, optional
            Rank of the bilinear matrices, or ``None`` for full matrices.

        Raises
        ------
        ValueError
            If ``num_modes`` or ``parameter_dim`` is below 1, or ``weight_kind`` is
            unknown.
        """
        super().__init__()
        if num_modes < 1:
            msg = f"num_modes must be positive, got {num_modes}"
            raise ValueError(msg)
        if parameter_dim < 1:
            msg = f"parameter_dim must be >= 1, got {parameter_dim}"
            raise ValueError(msg)
        if weight_kind not in {"rbf", "simplex"}:
            msg = f"weight_kind must be 'rbf' or 'simplex', got {weight_kind!r}"
            raise ValueError(msg)
        _reject_interpolant_parameterization(parameterization)
        self.latent_dim = latent_dim
        self.num_modes = int(num_modes)
        self.parameter_dim = int(parameter_dim)
        self.weight_kind: WeightKind = weight_kind
        self.control_dim = control_dim
        self.control_mode = control_mode
        self.parameterization = parameterization
        self.init_mode = init_mode
        self.init_scale = init_scale
        self.max_spectral_radius = max_spectral_radius
        self.bilinear_rank = bilinear_rank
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
        anchors = torch.zeros(self.num_modes, self.parameter_dim)
        if self.num_modes > 1:
            anchors[:, 0] = torch.linspace(0.0, 1.0, self.num_modes)
        self.anchors = nn.Parameter(anchors)
        self._raw_lengthscale = nn.Parameter(torch.zeros(()))
        self.gate = nn.Linear(self.parameter_dim, self.num_modes)
        self._stored_parameters: Tensor | None = None

    @property
    def lengthscale(self) -> Tensor:
        """Width of the RBF weights, in units of :math:`\\mu`.

        Returns
        -------
        Tensor
            Positive scalar.
        """
        return torch.nn.functional.softplus(self._raw_lengthscale) + LENGTHSCALE_FLOOR

    def set_lengthscale(self, value: float | Tensor) -> None:
        """Set the width of the RBF weights.

        Parameters
        ----------
        value : float or Tensor
            Positive number, in units of :math:`\\mu`. The weights are proportional to
            ``exp(-(distance / value)²)``.

        Raises
        ------
        ValueError
            If ``value`` is not finite or not above ``1e-6``.
        """
        scale = float(value)
        if not math.isfinite(scale) or scale <= 0.0:
            msg = f"lengthscale must be a positive finite float, got {value!r}"
            raise ValueError(msg)
        # Inverse softplus: log(exp(y) - 1) with y = scale - floor.
        shifted = scale - LENGTHSCALE_FLOOR
        if shifted <= 0.0:
            msg = (
                "lengthscale must exceed "
                f"{LENGTHSCALE_FLOOR:g} after the positivity floor, got {scale}"
            )
            raise ValueError(msg)
        # This form of log(exp(y) - 1) does not overflow.
        inverse = shifted + math.log(-math.expm1(-shifted))
        with torch.no_grad():
            self._raw_lengthscale.fill_(inverse)

    def set_anchors(self, anchors: Tensor) -> None:
        """Set the parameter value that belongs to each matrix.

        Parameters
        ----------
        anchors : Tensor
            Anchors with shape ``(num_modes, parameter_dim)``.

        Raises
        ------
        ValueError
            If the shape is wrong or a value is not finite.
        """
        if anchors.shape != (self.num_modes, self.parameter_dim):
            msg = (
                "anchors must have shape "
                f"({self.num_modes}, {self.parameter_dim}), "
                f"got {tuple(anchors.shape)}"
            )
            raise ValueError(msg)
        if anchors.is_floating_point() and not torch.all(torch.isfinite(anchors)):
            msg = "anchors must be finite"
            raise ValueError(msg)
        with torch.no_grad():
            self.anchors.copy_(anchors.to(dtype=self.anchors.dtype))

    def set_parameters(self, parameters: Tensor) -> None:
        """Set the :math:`\\mu` used when a call does not give one.

        It is not saved with the model.

        Parameters
        ----------
        parameters : Tensor
            Parameter with shape ``(parameter_dim,)``.

        Raises
        ------
        ValueError
            If the shape is wrong or a value is not finite.
        """
        resolved = self._resolve_parameters(parameters)
        self._stored_parameters = resolved.detach()

    def _resolve_parameters(self, parameters: Tensor | None) -> Tensor:
        """Check :math:`\\mu`, or return the stored value.

        Parameters
        ----------
        parameters : Tensor or None
            Parameter, or ``None`` for the value of :meth:`set_parameters`.

        Returns
        -------
        Tensor
            Parameter with shape ``(parameter_dim,)``.

        Raises
        ------
        ValueError
            If no value is stored, the shape is wrong, or a value is not finite.
        """
        if parameters is None:
            stored = self._stored_parameters
            if stored is None:
                msg = (
                    "ParametricKoopmanOperator.advance requires parameters "
                    "with shape (parameter_dim,) or a prior set_parameters "
                    "call; got None"
                )
                raise ValueError(msg)
            return stored
        if parameters.ndim != 1 or int(parameters.shape[0]) != self.parameter_dim:
            msg = (
                "parameters must have shape "
                f"({self.parameter_dim},), got {tuple(parameters.shape)}"
            )
            raise ValueError(msg)
        finite = torch.isfinite(parameters)
        if parameters.is_floating_point() and not bool(torch.all(finite)):
            msg = "parameters must be finite"
            raise ValueError(msg)
        return parameters.to(device=self.anchors.device, dtype=self.anchors.dtype)

    def interpolation_weights(self, parameters: Tensor | None = None) -> Tensor:
        """Return the weight of each matrix at :math:`\\mu`.

        Parameters
        ----------
        parameters : Tensor or None, optional
            Parameter with shape ``(parameter_dim,)``. Defaults to the value of
            :meth:`set_parameters`.

        Returns
        -------
        Tensor
            Weights with shape ``(num_modes,)`` that sum to one.

        Raises
        ------
        ValueError
            If no parameter is given or stored, or it has the wrong shape or a value
            that is not finite.
        """
        mu = self._resolve_parameters(parameters)
        if self.weight_kind == "simplex":
            return torch.softmax(self.gate(mu), dim=-1)
        dist_sq = torch.sum((self.anchors - mu) ** 2, dim=-1)
        scale = self.lengthscale * self.lengthscale
        logits = -dist_sq / scale
        return torch.softmax(logits, dim=-1)

    @property
    def matrix(self) -> Tensor:
        """Average of all matrices with equal weights.

        Returns
        -------
        Tensor
            Matrix with shape ``(latent_dim, latent_dim)``. For :math:`K(\\mu)` use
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
        """Return a bound on the spectral radius for any :math:`\\mu`.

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

    def effective_matrix(self, parameters: Tensor | None = None) -> Tensor:
        """Return :math:`K(\\mu)`.

        Parameters
        ----------
        parameters : Tensor or None, optional
            Parameter with shape ``(parameter_dim,)``. Defaults to the value of
            :meth:`set_parameters`.

        Returns
        -------
        Tensor
            Matrix with shape ``(latent_dim, latent_dim)``.

        Raises
        ------
        ValueError
            If no parameter is given or stored, or it has the wrong shape or a value
            that is not finite.
        """
        weights = self.interpolation_weights(parameters)
        stacked = torch.stack([mode.matrix for mode in self.modes], dim=0)
        return torch.einsum("m,mij->ij", weights, stacked)

    def _controlled_step(
        self,
        z: Tensor,
        *,
        matrix: Tensor,
        control: Tensor | None,
    ) -> Tensor:
        """Take a step with a given matrix and the first operator's control terms.

        Parameters
        ----------
        z : Tensor
            Latent states.
        matrix : Tensor
            Matrix of the step.
        control : Tensor or None
            Control for this step.

        Returns
        -------
        Tensor
            Next latent states.
        """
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

    def advance(
        self,
        z: Tensor,
        delta_t: float | Tensor | None = None,
        *,
        control: Tensor | None = None,
        parameters: Tensor | None = None,
        edge_index: Tensor | None = None,
        edge_weight: Tensor | None = None,
    ) -> Tensor:
        """Advance latent states by one step with :math:`K(\\mu)`.

        Parameters
        ----------
        z : Tensor
            Latent states with last dimension ``latent_dim``.
        delta_t : float, Tensor, or None, optional
            Ignored in discrete time.
        control : Tensor or None, optional
            Control for this step. Required when ``control_dim > 0``.
        parameters : Tensor or None, optional
            Parameter with shape ``(parameter_dim,)``. Defaults to the value of
            :meth:`set_parameters`.
        edge_index : Tensor or None, optional
            Ignored; this operator has no neighbor coupling.
        edge_weight : Tensor or None, optional
            Ignored.

        Returns
        -------
        Tensor
            Next latent states with the shape of ``z``.

        Raises
        ------
        ValueError
            If the parameter or ``control`` is missing, or a shape is wrong.
        """
        del delta_t, edge_index, edge_weight
        matrix = self.effective_matrix(parameters)
        return self._controlled_step(z, matrix=matrix, control=control)

    def inverse_advance(
        self,
        z: Tensor,
        delta_t: float | Tensor | None = None,
        *,
        control: Tensor | None = None,
        inverse_matrix: Tensor | None = None,
        parameters: Tensor | None = None,
        edge_index: Tensor | None = None,
        edge_weight: Tensor | None = None,
    ) -> Tensor:
        """Recover the previous latent state with the inverse of :math:`K(\\mu)`.

        Parameters
        ----------
        z : Tensor
            Latent states after the forward step.
        delta_t : float, Tensor, or None, optional
            Ignored in discrete time.
        control : Tensor or None, optional
            Control applied during the forward step.
        inverse_matrix : Tensor or None, optional
            Precomputed inverse of :math:`K(\\mu)`. Ignored with bilinear control, whose
            matrix also depends on ``control``.
        parameters : Tensor or None, optional
            Parameter of the step. Defaults to the value of :meth:`set_parameters`.
        edge_index : Tensor or None, optional
            Ignored; this operator has no neighbor coupling.
        edge_weight : Tensor or None, optional
            Ignored.

        Returns
        -------
        Tensor
            Previous latent states.
        """
        del delta_t, edge_index, edge_weight
        active = self.modes[0]
        bilinear = self.control_mode == "bilinear"
        matrix = active.matrix
        if bilinear or inverse_matrix is None:
            matrix = self.effective_matrix(parameters)
        if inverse_matrix is None and not bilinear:
            inverse_matrix = dense_inverse_or_pinv(matrix)
        return inverse_step(
            z,
            control=control,
            matrix=matrix,
            control_matrix=active.B if self.control_dim > 0 else None,
            control_dim=self.control_dim,
            control_mode=self.control_mode,
            latent_dim=self.latent_dim,
            coupling=active.bilinear_matrices() if bilinear else None,
            inverse_matrix=inverse_matrix,
        )

    def forward(
        self,
        z: Tensor,
        control: Tensor | None = None,
        *,
        parameters: Tensor | None = None,
    ) -> Tensor:
        """Advance latent states by one step, the same as :meth:`advance`.

        Parameters
        ----------
        z : Tensor
            Latent states with last dimension ``latent_dim``.
        control : Tensor or None, optional
            Control for this step. Required when ``control_dim > 0``.
        parameters : Tensor or None, optional
            Parameter with shape ``(parameter_dim,)``. Defaults to the value of
            :meth:`set_parameters`.

        Returns
        -------
        Tensor
            Next latent states with the shape of ``z``.
        """
        return self.advance(z, control=control, parameters=parameters)


@dataclass(frozen=True, eq=False)
class LeaveOneRegimeOutReport:
    """Error at an unseen parameter: interpolated operator against one fixed operator.

    Attributes
    ----------
    held_out_mu : Tensor
        Parameter that was held out, with shape ``(parameter_dim,)``.
    interpolant_mse : float
        One-step mean squared error of the interpolated operator.
    pooled_lti_mse : float
        One-step mean squared error of a single operator fitted to all training data.
    n_train_pairs : int
        Number of training pairs.
    n_holdout_pairs : int
        Number of held-out pairs.
    ridge : float
        Ridge penalty of the least-squares fits.
    """

    held_out_mu: Tensor
    interpolant_mse: float
    pooled_lti_mse: float
    n_train_pairs: int
    n_holdout_pairs: int
    ridge: float


def leave_one_regime_out(
    regimes: Sequence[tuple[Tensor, Tensor, Tensor]],
    *,
    hold_out: int,
    ridge: float = 1e-4,
) -> LeaveOneRegimeOutReport:
    """Test whether interpolating in :math:`\\mu` helps at an unseen parameter.

    Fits one matrix per training regime by ridge regression, interpolates them at the
    held-out :math:`\\mu` with RBF weights, and compares the one-step error with that of
    one matrix fitted to all training data. The RBF width is the median distance between
    the training parameters.

    Parameters
    ----------
    regimes : sequence of tuple of Tensor
        One ``(mu, z, z_next)`` per regime, with shapes ``(parameter_dim,)``,
        ``(n, d)``, and ``(n, d)``. At least two.
    hold_out : int
        Index of the regime to hold out.
    ridge : float, optional
        Ridge penalty. Default is ``1e-4``.

    Returns
    -------
    LeaveOneRegimeOutReport
        Both errors and the numbers of pairs.

    Raises
    ------
    ValueError
        If there are fewer than two regimes, ``hold_out`` is out of range, shapes do not
        match, or a training regime is empty.
    """
    n_regimes = len(regimes)
    if n_regimes < 2:
        msg = f"leave_one_regime_out requires at least 2 regimes, got {n_regimes}"
        raise ValueError(msg)
    if not 0 <= int(hold_out) < n_regimes:
        msg = f"hold_out must be in [0, {n_regimes}), got {hold_out}"
        raise ValueError(msg)
    hold = int(hold_out)
    mu_h, z_h, z_next_h = regimes[hold]
    if mu_h.ndim != 1 or int(mu_h.shape[0]) < 1:
        msg = (
            "held-out mu must have shape (d_mu,) with d_mu >= 1, "
            f"got {tuple(mu_h.shape)}"
        )
        raise ValueError(msg)
    parameter_dim = int(mu_h.shape[0])
    train_mus: list[Tensor] = []
    train_maps: list[Tensor] = []
    train_z: list[Tensor] = []
    train_z_next: list[Tensor] = []
    latent_dim: int | None = None
    for index, (mu, z, z_next) in enumerate(regimes):
        if index == hold:
            continue
        if mu.shape != mu_h.shape:
            msg = (
                f"regime {index} mu shape {tuple(mu.shape)} must match "
                f"held-out {tuple(mu_h.shape)}"
            )
            raise ValueError(msg)
        k_j = _ridge_edmd(z, z_next, ridge=ridge)
        if latent_dim is None:
            latent_dim = int(k_j.shape[0])
        train_mus.append(mu)
        train_maps.append(k_j)
        train_z.append(z)
        train_z_next.append(z_next)
    if latent_dim is None:
        msg = "leave_one_regime_out requires at least one train regime"
        raise ValueError(msg)
    interpolant = ParametricKoopmanOperator(
        latent_dim,
        num_modes=len(train_maps),
        parameter_dim=parameter_dim,
        weight_kind="rbf",
        parameterization="dense",
        init_mode="identity",
        control_dim=0,
    )
    interpolant.to(dtype=train_maps[0].dtype, device=train_maps[0].device)
    interpolant.set_anchors(torch.stack(train_mus, dim=0))
    pairwise = torch.cdist(interpolant.anchors, interpolant.anchors)
    off = pairwise[pairwise > 0]
    if off.numel() > 0:
        interpolant.set_lengthscale(float(off.median().item()))
    for mode, matrix in zip(interpolant.modes, train_maps, strict=True):
        mode.set_dense_matrix(matrix)
    k_hold = interpolant.effective_matrix(mu_h)
    interpolant_mse = float(_one_step_mse(z_h, z_next_h, k_hold).item())
    pooled = _ridge_edmd(
        torch.cat(train_z, dim=0),
        torch.cat(train_z_next, dim=0),
        ridge=ridge,
    )
    pooled_mse = float(_one_step_mse(z_h, z_next_h, pooled).item())
    n_train = int(sum(int(block.shape[0]) for block in train_z))
    return LeaveOneRegimeOutReport(
        held_out_mu=mu_h.detach().clone(),
        interpolant_mse=interpolant_mse,
        pooled_lti_mse=pooled_mse,
        n_train_pairs=n_train,
        n_holdout_pairs=int(z_h.shape[0]),
        ridge=float(ridge),
    )
