"""Update a Koopman operator with every new observation (recursive least squares)."""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import torch
from torch import Tensor

from koopman_graph import _linalg
from koopman_graph.graph_utils import KoopmanPropagator
from koopman_graph.operators import (
    ContinuousKoopmanOperator,
    GlobalLocalKoopmanOperator,
    KoopmanOperator,
    matrix_log,
    van_loan_factors,
    van_loan_generator_from_discrete,
)
from koopman_graph.protocols import DynamicsMode
from koopman_graph.spectrum_types import DefectiveSpectrumError

#: Discrete step matrix or continuous generator.
AdaptationMode = DynamicsMode

#: Largest relative error of exp(log K) when an estimate is moved to another
#: time step. A larger error means that K has no usable principal logarithm.
_TRANSPORT_RTOL = 1e-3


@dataclass(frozen=True)
class AdaptationStepResult:
    """How much one update changed the operator.

    Attributes
    ----------
    operator_change_norm : Tensor
        Frobenius norm of the change in the operator matrix.
    """

    operator_change_norm: Tensor


class RecursiveKoopmanAdapter:
    """Update a per-node Koopman operator from a stream of latent states.

    Use it when the system drifts after training. Every new transition refines a
    least-squares fit of the model::

        z_{t+1} = z_t @ K.T + u_t @ B

    in which older data count less and less. Create the adapter from a trained model
    with :meth:`from_operator`, call :meth:`update` with encoded snapshots, and write
    the result back with :meth:`apply_to`.

    The forgetting factor ``λ`` is applied once per snapshot, whatever the number of
    nodes, so the fit remembers about ``1 / (1 - λ)`` snapshots. It is applied only in
    directions of the latent space that recent data still excite. A system that has
    settled therefore does not erase what was learned, but a change that shows only
    through weak excitation is tracked late.

    For continuous models the adapter fits the step matrix ``K(Δt)`` and converts it to
    a generator, ``L = logm(K(Δt)) / Δt``, or to ``(L, B)`` by inverting the
    block-matrix exponential of Van Loan when there is a control input. When ``Δt``
    changes, the estimate is first converted to the new time step. This needs a
    principal matrix logarithm. If there is none (large ``Δt``, or eigenvalues on the
    negative real axis), a ``RuntimeWarning`` is raised and the old matrix is reused,
    which biases the result.

    Only per-node discrete and continuous operators with ``parameterization="dense"``
    are supported. A control may be one vector for all nodes or one row per node.

    Notes
    -----
    While data excite every direction, the estimate equals the least-squares solution
    with weight ``λ`` per snapshot. In a direction where recent information (weight
    ``λ²``) falls below ``information_floor`` times the stored information, ``λ`` is not
    applied. The covariance ``P`` is also limited to its initial value. This is a form
    of directional forgetting, related to the method of Lai and Bernstein (2024).

    References
    ----------
    Lai, B. and Bernstein, D. S. (2024). SIFt-RLS: Subspace of information
    forgetting recursive least squares. arXiv:2404.10844.

    Attributes
    ----------
    latent_dim : int
        Number of latent coordinates.
    control_dim : int
        Number of control inputs, zero without control.
    mode : str
        ``"discrete"`` or ``"continuous"``.
    forgetting_factor : float
        Forgetting factor ``λ`` in ``(0, 1]``, applied once per snapshot.
    regularization : float
        Initial covariance of the estimate and upper bound on it.
    information_floor : float
        Ratio of recent to stored information below which forgetting pauses in a
        direction.
    """

    def __init__(
        self,
        latent_dim: int,
        *,
        control_dim: int = 0,
        mode: AdaptationMode = "discrete",
        forgetting_factor: float = 0.99,
        regularization: float = 1e3,
        initial_k: Tensor | None = None,
        initial_b: Tensor | None = None,
        initial_l: Tensor | None = None,
        information_floor: float = 0.1,
        delta_t: float = 1.0,
    ) -> None:
        """Set up the estimate and its covariance.

        Parameters
        ----------
        latent_dim : int
            Number of latent coordinates.
        control_dim : int, optional
            Number of control inputs. Default is ``0``.
        mode : {"discrete", "continuous"}, optional
            Whether to update a step matrix or a generator. Default is ``"discrete"``.
        forgetting_factor : float, optional
            Forgetting factor ``λ`` in ``(0, 1]``, applied once per snapshot. Smaller
            values follow changes faster and are more sensitive to noise. Default is
            ``0.99``.
        regularization : float, optional
            Initial covariance ``P`` of the estimate, and its upper bound. A larger
            value gives less weight to the starting operator. Default is ``1e3``.
        initial_k : Tensor or None, optional
            Starting step matrix with shape ``(latent_dim, latent_dim)``.
        initial_b : Tensor or None, optional
            Starting control matrix with shape ``(control_dim, latent_dim)``. Required
            in discrete mode with control inputs.
        initial_l : Tensor or None, optional
            Starting generator with shape ``(latent_dim, latent_dim)`` for continuous
            mode.
        information_floor : float, optional
            Ratio of recent to stored information in ``[0, 0.5)`` below which forgetting
            pauses in a direction. Under steady excitation the ratio is ``1 / (1 + λ)``,
            at least 0.5. ``0`` never pauses. Default is ``0.1``.
        delta_t : float, optional
            Time step at which a starting generator is expressed until the first update
            supplies one. Default is ``1.0``.

        Raises
        ------
        ValueError
            If an argument is out of range.
        """
        if latent_dim < 1:
            msg = f"latent_dim must be positive, got {latent_dim}"
            raise ValueError(msg)
        if control_dim < 0:
            msg = f"control_dim must be non-negative, got {control_dim}"
            raise ValueError(msg)
        if not 0.0 < forgetting_factor <= 1.0:
            msg = f"forgetting_factor must be in (0, 1], got {forgetting_factor}"
            raise ValueError(msg)
        if regularization <= 0.0:
            msg = f"regularization must be positive, got {regularization}"
            raise ValueError(msg)
        if not 0.0 <= information_floor < 0.5:
            msg = f"information_floor must be in [0, 0.5), got {information_floor}"
            raise ValueError(msg)
        if delta_t <= 0.0:
            msg = f"delta_t must be positive, got {delta_t}"
            raise ValueError(msg)

        self.latent_dim = latent_dim
        self.control_dim = control_dim
        self.mode = mode
        self.forgetting_factor = forgetting_factor
        self.regularization = regularization
        self.information_floor = float(information_floor)
        self._reference_delta_t = float(delta_t)
        # Exact starting generator, used to reach the first observed time step without
        # a matrix logarithm. Cleared by the first update.
        self._seed_generator: tuple[Tensor, Tensor | None] | None = None
        self._dtype = torch.get_default_dtype()

        regressor_dim = latent_dim + control_dim
        self._weights = torch.zeros(regressor_dim, latent_dim, dtype=torch.float64)
        # Square root F with P = F F^T, which keeps P positive semidefinite.
        self._covariance_factor = (
            torch.eye(regressor_dim, dtype=torch.float64) * regularization**0.5
        )
        self._recent_information = torch.zeros(
            regressor_dim, regressor_dim, dtype=torch.float64
        )

        if mode == "discrete":
            if initial_k is None:
                initial_k = torch.eye(latent_dim)
            self._set_from_discrete(initial_k, initial_b)
        else:
            if initial_l is None:
                initial_l = torch.zeros(latent_dim, latent_dim)
            if initial_b is None and control_dim > 0:
                initial_b = torch.zeros(control_dim, latent_dim)
            self._set_from_generator(initial_l, initial_b, delta_t=float(delta_t))

    @property
    def covariance(self) -> Tensor:
        """Covariance ``P`` of the estimate, the inverse of the stored information.

        Returns
        -------
        Tensor
            Symmetric positive semidefinite matrix with ``latent_dim + control_dim``
            rows.
        """
        factor = self._covariance_factor
        return (factor @ factor.T).to(dtype=self._dtype)

    @classmethod
    def from_operator(
        cls,
        koopman: KoopmanPropagator,
        *,
        mode: AdaptationMode,
        forgetting_factor: float = 0.99,
        regularization: float = 1e3,
        delta_t: float = 1.0,
    ) -> RecursiveKoopmanAdapter:
        """Create an adapter that starts from an existing operator.

        Parameters
        ----------
        koopman : KoopmanOperator or ContinuousKoopmanOperator
            Operator with ``parameterization="dense"``.
        mode : {"discrete", "continuous"}
            Whether to update a step matrix or a generator.
        forgetting_factor : float, optional
            Forgetting factor ``λ``. Default is ``0.99``.
        regularization : float, optional
            Initial covariance of the estimate. Default is ``1e3``.
        delta_t : float, optional
            Time step for continuous operators. Pass ``model.time_step``. Default is
            ``1.0``.

        Returns
        -------
        RecursiveKoopmanAdapter
            Adapter whose estimate equals ``koopman``.

        Raises
        ------
        ValueError
            If ``koopman`` is not dense.
        TypeError
            If ``koopman`` is not a per-node discrete or continuous operator.
        """
        cls._validate_dense_parameterization(koopman)
        if isinstance(koopman, GlobalLocalKoopmanOperator):
            msg = (
                "RecursiveKoopmanAdapter does not support "
                "GlobalLocalKoopmanOperator (state-dependent local "
                "correction). Use RLS on a dense per-node or continuous "
                "operator, or keep global/local offline."
            )
            raise TypeError(msg)
        if isinstance(koopman, KoopmanOperator):
            initial_k = koopman.K.detach().cpu()
            initial_b = koopman.B.detach().cpu() if koopman.control_dim > 0 else None
            return cls(
                koopman.latent_dim,
                control_dim=koopman.control_dim,
                mode="discrete",
                forgetting_factor=forgetting_factor,
                regularization=regularization,
                initial_k=initial_k,
                initial_b=initial_b,
            )
        if isinstance(koopman, ContinuousKoopmanOperator):
            initial_l = koopman.L.detach().cpu()
            initial_b = koopman.B.detach().cpu() if koopman.control_dim > 0 else None
            return cls(
                koopman.latent_dim,
                control_dim=koopman.control_dim,
                mode="continuous",
                forgetting_factor=forgetting_factor,
                regularization=regularization,
                initial_l=initial_l,
                initial_b=initial_b,
                delta_t=delta_t,
            )
        msg = (
            "Online adaptation supports the built-in per-node operators "
            "(KoopmanOperator and ContinuousKoopmanOperator) only, got "
            f"{type(koopman).__name__}. Use koopman='pernode'."
        )
        raise TypeError(msg)

    @staticmethod
    def _validate_dense_parameterization(koopman: KoopmanPropagator) -> None:
        """Raise ``ValueError`` unless an operator is dense.

        Parameters
        ----------
        koopman : KoopmanOperator or ContinuousKoopmanOperator
            Operator to check.

        Raises
        ------
        ValueError
            If the parameterization of ``koopman`` is not ``"dense"``.
        """
        if koopman.parameterization != "dense":
            msg = (
                "Online adaptation requires dense Koopman parameterization; "
                f"got {koopman.parameterization!r}. Train with "
                "koopman_parameterization='dense' before enabling adaptation."
            )
            raise ValueError(msg)

    def _set_from_discrete(
        self,
        k_matrix: Tensor,
        b_matrix: Tensor | None,
    ) -> None:
        """Start from a step matrix and optional control matrix.

        Parameters
        ----------
        k_matrix : Tensor
            Step matrix with shape ``(latent_dim, latent_dim)``.
        b_matrix : Tensor or None
            Control matrix with shape ``(control_dim, latent_dim)``.

        Raises
        ------
        ValueError
            If ``control_dim > 0`` but ``b_matrix`` is ``None``.
        """
        k_matrix = k_matrix.detach().cpu()
        self._dtype = k_matrix.dtype
        self._weights[: self.latent_dim] = k_matrix.T.to(self._weights)
        if self.control_dim > 0:
            if b_matrix is None:
                msg = "initial_b is required when control_dim > 0"
                raise ValueError(msg)
            self._weights[self.latent_dim :] = b_matrix.detach().cpu().to(self._weights)

    def _set_from_generator(
        self,
        generator: Tensor,
        b_matrix: Tensor | None,
        *,
        delta_t: float = 1.0,
    ) -> None:
        """Start from a generator and optional control matrix.

        Parameters
        ----------
        generator : Tensor
            Generator with shape ``(latent_dim, latent_dim)``.
        b_matrix : Tensor or None
            Control matrix of the generator with shape ``(control_dim, latent_dim)``.
        delta_t : float, optional
            Time step at which the generator is converted to a step matrix. Default is
            ``1.0``.
        """
        dtype = generator.dtype
        generator = generator.detach().cpu().to(dtype=torch.float64)
        control = None
        if self.control_dim > 0 and b_matrix is not None:
            control = b_matrix.detach().cpu().to(dtype=torch.float64)
        propagator, discrete_control = self._discretize(generator, control, delta_t)
        self._reference_delta_t = delta_t
        self._seed_generator = (generator, control)
        self._set_from_discrete(propagator, discrete_control)
        self._dtype = dtype

    @staticmethod
    def _discretize(
        generator: Tensor,
        control: Tensor | None,
        delta_t: float,
    ) -> tuple[Tensor, Tensor | None]:
        """Convert a generator and its control matrix to one time step.

        Parameters
        ----------
        generator : Tensor
            Generator ``L`` with shape ``(latent_dim, latent_dim)``.
        control : Tensor or None
            Control matrix of the generator, or ``None``.
        delta_t : float
            Time step ``Δt``.

        Returns
        -------
        tuple[Tensor, Tensor or None]
            ``exp(L Δt)`` and the matching control matrix.
        """
        if control is None:
            return _linalg.matrix_exp(generator * delta_t), None
        phi11, phi12 = van_loan_factors(generator, control, delta_t)
        return phi11, phi12.T

    def _move_reference_interval(self, delta_t: float) -> None:
        """Convert the estimate to another time step.

        Parameters
        ----------
        delta_t : float
            Time step of the next transition.
        """
        previous = self._reference_delta_t
        self._reference_delta_t = delta_t
        if abs(delta_t - previous) <= 1e-9 * max(delta_t, previous):
            return
        k_old = self._weights[: self.latent_dim].T
        b_old = self._weights[self.latent_dim :] if self.control_dim > 0 else None
        seeded = self._seed_generator is not None
        if self._seed_generator is not None:
            generator, control = self._seed_generator
        else:
            try:
                if b_old is None:
                    generator, control = matrix_log(k_old) / previous, None
                else:
                    generator, control = van_loan_generator_from_discrete(
                        k_old, b_old, previous
                    )
            except DefectiveSpectrumError:
                self._warn_transport_failed(previous, delta_t)
                return
            k_back, _ = self._discretize(generator, control, previous)
            mismatch = torch.linalg.norm(k_back - k_old)
            if not bool(mismatch <= _TRANSPORT_RTOL * torch.linalg.norm(k_old)):
                self._warn_transport_failed(previous, delta_t)
                return
        k_new, b_new = self._discretize(generator, control, delta_t)
        self._weights[: self.latent_dim] = k_new.T
        if b_new is not None:
            self._weights[self.latent_dim :] = b_new
        if seeded:
            # No data yet: the initial covariance refers to the first time step.
            return
        # dK(Δt) ≈ Δt dL, so the weight covariance scales with Δt².
        ratio = delta_t / previous
        self._covariance_factor = self._covariance_factor * ratio
        self._recent_information = self._recent_information / ratio**2
        self._cap_covariance()

    @staticmethod
    def _warn_transport_failed(previous: float, delta_t: float) -> None:
        """Warn that the estimate could not be converted to a new time step.

        Parameters
        ----------
        previous : float
            Time step of the stored estimate.
        delta_t : float
            Time step of the new transition.
        """
        msg = (
            "RLS estimate has no usable principal matrix logarithm, so it "
            f"cannot be moved from delta_t={previous:g} to {delta_t:g}; the "
            "stored propagator is reused at the new interval and the result "
            "is biased. Use one interval, or shorter intervals."
        )
        warnings.warn(msg, RuntimeWarning, stacklevel=4)

    @property
    def discrete_matrix(self) -> Tensor:
        """Current estimate of the step matrix ``K``.

        Returns
        -------
        Tensor
            Matrix with shape ``(latent_dim, latent_dim)``.
        """
        return self._weights[: self.latent_dim].T.to(dtype=self._dtype)

    @property
    def control_matrix(self) -> Tensor | None:
        """Current estimate of the discrete control matrix ``B``.

        Returns
        -------
        Tensor or None
            Matrix with shape ``(control_dim, latent_dim)``, or ``None`` without
            control.
        """
        if self.control_dim == 0:
            return None
        return self._weights[self.latent_dim :].to(dtype=self._dtype)

    @property
    def generator_matrix(self) -> Tensor:
        """Current estimate of the generator ``L`` in continuous mode.

        Returns
        -------
        Tensor
            Matrix with shape ``(latent_dim, latent_dim)``.
        """
        generator, _ = self._continuous_parameters()
        return generator

    @property
    def generator_control_matrix(self) -> Tensor | None:
        """Current estimate of the generator's control matrix in continuous mode.

        Returns
        -------
        Tensor or None
            Matrix with shape ``(control_dim, latent_dim)``, or ``None`` without
            control.
        """
        if self.control_dim == 0:
            return None
        _, control = self._continuous_parameters()
        return control

    def _continuous_parameters(self) -> tuple[Tensor, Tensor | None]:
        """Convert the current estimate to a generator and control matrix.

        Returns
        -------
        tuple[Tensor, Tensor or None]
            Generator ``L`` and control matrix ``B``.
        """
        discrete = self._weights[: self.latent_dim].T
        if self.control_dim == 0:
            generator = matrix_log(discrete) / self._reference_delta_t
            return generator.to(dtype=self._dtype), None
        generator, control = van_loan_generator_from_discrete(
            discrete,
            self._weights[self.latent_dim :],
            self._reference_delta_t,
        )
        return generator.to(dtype=self._dtype), control.to(dtype=self._dtype)

    def update(
        self,
        z_t: Tensor,
        z_tp1: Tensor,
        *,
        control: Tensor | None = None,
        delta_t: float | Tensor | None = None,
    ) -> AdaptationStepResult:
        """Refine the estimate with one transition.

        All nodes are used together and forgetting is applied once. The order of the
        nodes does not matter.

        Parameters
        ----------
        z_t : Tensor
            Latent state before the step, with shape ``(latent_dim,)`` or ``(num_nodes,
            latent_dim)``.
        z_tp1 : Tensor
            Latent state after the step, with the same shape.
        control : Tensor or None, optional
            Control of the step. Required when ``control_dim > 0``.
        delta_t : float or Tensor or None, optional
            Time between the two states. Required in continuous mode, ignored in
            discrete mode.

        Returns
        -------
        AdaptationStepResult
            Size of the change in the operator.

        Raises
        ------
        ValueError
            If a shape is wrong, a control is missing, or ``delta_t`` is missing in
            continuous mode.

        Notes
        -----
        In continuous mode the estimate is first converted to ``delta_t``. Call
        :meth:`apply_to` to write it into an operator.
        """
        if self.mode == "continuous" and delta_t is None:
            msg = "delta_t is required for continuous-mode adaptation"
            raise ValueError(msg)

        z_rows = self._as_rows(z_t)
        y_rows = self._as_rows(z_tp1)
        if z_rows.shape != y_rows.shape:
            msg = (
                f"z_t and z_tp1 must have matching shapes after flattening, "
                f"got {tuple(z_rows.shape)} and {tuple(y_rows.shape)}"
            )
            raise ValueError(msg)

        control_row = self._resolve_control_row(control, batch_rows=z_rows.shape[0])

        if self.mode == "continuous":
            assert delta_t is not None
            delta = float(torch.as_tensor(delta_t).item())
            if delta <= 0.0:
                msg = f"delta_t must be positive, got {delta}"
                raise ValueError(msg)
            self._move_reference_interval(delta)
        self._seed_generator = None

        previous_matrix = self.discrete_matrix.clone()
        self._block_update(self._build_regressor(z_rows, control_row), y_rows)
        change = torch.linalg.norm(self.discrete_matrix - previous_matrix)
        return AdaptationStepResult(operator_change_norm=change)

    def apply_to(self, koopman: KoopmanPropagator) -> None:
        """Write the current estimate into an operator.

        Parameters
        ----------
        koopman : KoopmanOperator or ContinuousKoopmanOperator
            Dense operator to change, in place.

        Raises
        ------
        ValueError
            If ``koopman`` is not dense.
        TypeError
            If ``koopman`` is not a per-node discrete or continuous operator.

        Notes
        -----
        For a continuous operator, the generator and control matrix are chosen so that
        its :meth:`~koopman_graph.operators.ContinuousKoopmanOperator.advance`
        reproduces the fitted step.
        """
        self._validate_dense_parameterization(koopman)
        if isinstance(koopman, GlobalLocalKoopmanOperator):
            msg = (
                "RecursiveKoopmanAdapter does not support "
                "GlobalLocalKoopmanOperator (state-dependent local "
                "correction). Use RLS on a dense per-node or continuous "
                "operator, or keep global/local offline."
            )
            raise TypeError(msg)
        if isinstance(koopman, KoopmanOperator):
            control = self.control_matrix
            koopman.set_dense_matrix(
                self.discrete_matrix,
                control_matrix=control,
            )
            return

        if isinstance(koopman, ContinuousKoopmanOperator):
            generator, control = self._continuous_parameters()
            koopman.set_dense_matrix(generator, control_matrix=control)
            return

        msg = (
            "Online adaptation supports the built-in per-node operators "
            "(KoopmanOperator and ContinuousKoopmanOperator) only, got "
            f"{type(koopman).__name__}. Use koopman='pernode'."
        )
        raise TypeError(msg)

    def _as_rows(self, z: Tensor) -> Tensor:
        """Reshape latent states to one row per node.

        Parameters
        ----------
        z : Tensor
            States with shape ``(latent_dim,)`` or ``(num_nodes, latent_dim)``.

        Returns
        -------
        Tensor
            States with shape ``(num_rows, latent_dim)``.

        Raises
        ------
        ValueError
            If ``z`` has an invalid shape.
        """
        if z.ndim == 1:
            if z.shape[0] != self.latent_dim:
                msg = (
                    f"Expected latent vector of length {self.latent_dim}, "
                    f"got {tuple(z.shape)}"
                )
                raise ValueError(msg)
            return z.unsqueeze(0)
        if z.ndim == 2:
            if z.shape[1] != self.latent_dim:
                msg = (
                    f"Expected trailing latent dimension {self.latent_dim}, "
                    f"got {tuple(z.shape)}"
                )
                raise ValueError(msg)
            return z
        msg = (
            "latent tensors must have shape (latent_dim,) or "
            f"(num_nodes, latent_dim), got {tuple(z.shape)}"
        )
        raise ValueError(msg)

    def _resolve_control_row(
        self,
        control: Tensor | None,
        *,
        batch_rows: int,
    ) -> Tensor | None:
        """Check the control input of a step.

        Parameters
        ----------
        control : Tensor or None
            One vector for all nodes, or one row per node.
        batch_rows : int
            Number of nodes in the step.

        Returns
        -------
        Tensor or None
            Control vector or matrix, or ``None`` without control.

        Raises
        ------
        ValueError
            If a control is missing, unexpected, or has the wrong shape.
        """
        if self.control_dim == 0:
            if control is not None:
                msg = "control input provided to an uncontrolled adapter"
                raise ValueError(msg)
            return None
        if control is None:
            msg = "control input is required when control_dim > 0"
            raise ValueError(msg)

        if control.ndim == 1:
            if control.shape[0] != self.control_dim:
                msg = (
                    f"Expected global control shape ({self.control_dim},), "
                    f"got {tuple(control.shape)}"
                )
                raise ValueError(msg)
            return control

        if control.ndim == 2:
            if control.shape[1] != self.control_dim:
                msg = (
                    f"Expected per-node control shape (num_nodes, {self.control_dim}), "
                    f"got {tuple(control.shape)}"
                )
                raise ValueError(msg)
            if control.shape[0] == 1 and batch_rows > 1:
                return control.squeeze(0)
            if control.shape[0] != batch_rows:
                msg = (
                    f"Per-node control rows ({control.shape[0]}) must match "
                    f"latent rows ({batch_rows})"
                )
                raise ValueError(msg)
            return control

        msg = (
            "control input must have shape (control_dim,) or "
            f"(num_nodes, control_dim), got {tuple(control.shape)}"
        )
        raise ValueError(msg)

    def _build_regressor(
        self,
        z_rows: Tensor,
        control_row: Tensor | None,
    ) -> Tensor:
        """Join latent states and controls to regressors ``[z, u]``.

        Parameters
        ----------
        z_rows : Tensor
            Latent rows with shape ``(num_rows, latent_dim)``.
        control_row : Tensor or None
            Control with shape ``(control_dim,)`` or
            ``(num_rows, control_dim)``.

        Returns
        -------
        Tensor
            Regressors with shape ``(num_rows, latent_dim + control_dim)``.
        """
        if self.control_dim == 0:
            return z_rows
        assert control_row is not None
        controls = control_row.to(device=z_rows.device, dtype=z_rows.dtype)
        if controls.ndim == 1:
            controls = controls.unsqueeze(0).expand(z_rows.shape[0], -1)
        return torch.cat([z_rows, controls], dim=1)

    def _block_update(self, phi: Tensor, target: Tensor) -> None:
        """Add one snapshot to the estimate, using square roots of ``P``.

        Coordinates are chosen so that the stored information is the identity.
        Directions ``V_q`` that are still excited are discounted to ``λ``, and the
        snapshot is added: ``I - (1 - λ) V_q V_qᵀ + Fᵀ Φᵀ Φ F``.

        Parameters
        ----------
        phi : Tensor
            Regressors with shape ``(num_rows, latent_dim + control_dim)``.
        target : Tensor
            Latent states after the step with shape ``(num_rows, latent_dim)``.
        """
        phi = phi.detach().cpu().to(dtype=torch.float64)
        target = target.detach().cpu().to(dtype=torch.float64)
        factor = self._covariance_factor
        forgetting = self.forgetting_factor
        self._recent_information = (
            forgetting**2 * self._recent_information + phi.T @ phi
        )
        ratios, basis = _linalg.eigh(factor.T @ self._recent_information @ factor)
        keep = torch.where(
            ratios > self.information_floor,
            torch.full_like(ratios, forgetting),
            torch.ones_like(ratios),
        )
        # QR of the stacked square roots avoids squaring the condition number.
        stacked = torch.cat([keep.sqrt().unsqueeze(1) * basis.T, phi @ factor], dim=0)
        triangular = torch.linalg.qr(stacked, mode="r").R
        self._covariance_factor = torch.linalg.solve_triangular(
            triangular, factor, upper=True, left=False
        )
        self._cap_covariance()
        updated = self._covariance_factor
        residual = target - phi @ self._weights
        self._weights = self._weights + updated @ (updated.T @ (phi.T @ residual))

    def _cap_covariance(self) -> None:
        """Limit the eigenvalues of ``P`` to :attr:`regularization`."""
        left, singular, _ = torch.linalg.svd(self._covariance_factor)
        cap = self.regularization**0.5
        if bool(singular.max() > cap):
            self._covariance_factor = left * singular.clamp(max=cap)
