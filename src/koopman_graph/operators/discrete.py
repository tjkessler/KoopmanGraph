"""The per-node Koopman operator in discrete time."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from koopman_graph import _linalg
from koopman_graph.operators._cache import MatrixCache
from koopman_graph.operators.contract import (
    InitMode,
    Parameterization,
    StabilityCertificate,
    build_stability_certificate,
    strict_diagonal_values,
)
from koopman_graph.operators.control import (
    ControlMode,
    allocate_bilinear_parameters,
    bilinear_coupling_tensor,
    effective_bilinear_matrix,
    map_control_term,
    reset_bilinear_parameters,
    validate_control_mode,
    write_dense_operator_parameters,
)
from koopman_graph.operators.discrete_parameterizations import (
    assemble_dissipative_matrix,
    assemble_doubly_stochastic_matrix,
    assemble_lyapunov_matrix,
    assemble_odo_matrix,
    assemble_row_stochastic_matrix,
    assemble_schur_matrix,
    assemble_symplectic_matrix,
    dissipative_generator,
    identity_diag_raw,
    identity_strict_diag_raw,
    lyapunov_certificate_matrix,
    lyapunov_diagonal,
    odo_diagonal,
    odo_orthogonal_factors,
    reset_dense_matrix,
    reset_dissipative_matrix,
    reset_logit_matrix,
    reset_lyapunov_matrix,
    reset_odo_matrix,
    reset_schur_matrix,
    reset_symplectic_matrix,
    schur_triangular,
)
from koopman_graph.operators.discrete_propagation import (
    advance_step,
    dense_inverse_or_pinv,
    inverse_matrix_for_parameterization,
)
from koopman_graph.operators.discrete_propagation import (
    inverse_step as propagate_inverse_step,
)
from koopman_graph.operators.stable import (
    StableGraphFactors,
    assemble_stable_matrix,
    metric_factor,
    reset_stable_parameters,
    stable_bound,
)

__all__ = [
    "KoopmanOperator",
    "identity_diag_raw",
    "identity_strict_diag_raw",
]


class KoopmanOperator(nn.Module):
    """One matrix ``K`` that advances the latent state of every node by one step.

    Without controls::

        z_next = z @ K.T

    With ``control_dim > 0``, inputs ``u`` enter through a matrix ``B``. The default is
    ``control_mode="additive"``::

        z_next = z @ K.T + u @ B

    With ``control_mode="bilinear"`` controls also multiply the state::

        z_next = z @ K.T + u @ B + sum_i u[..., i] * (z @ N_i.T)

    ``K`` has shape ``(latent_dim, latent_dim)`` and ``B`` has shape
    ``(control_dim, latent_dim)``. Each ``N_i`` is a full matrix, or ``P_i Q_i^T``
    when ``bilinear_rank`` is set. A control of shape ``(control_dim,)`` acts on all
    nodes; shape ``(num_nodes, control_dim)`` gives each node its own. ``z`` may have
    leading batch dimensions.

    ``parameterization`` selects how ``K`` is built from its parameters:

    - ``"dense"``: any matrix, with no stability guarantee. Add
      :class:`~koopman_graph.losses.EigenvalueRegularizationLoss` to discourage growing
      modes.
    - ``"stable"``: recommended when forecasts must stay bounded. ``K = r T^{-1} C T``
      with a contraction ``C`` covers every matrix whose spectral radius is below the
      limit ``r``, so damped oscillations are possible. It also bounds transients:
      ``‖K^k‖ ≤ cond(T) r^k``.
    - ``"odo"``: ``K = O_1 D O_2^T`` with orthogonal ``O_1`` and ``O_2`` and a bounded
      diagonal ``D``. The largest singular value, and with it the spectral radius, is at
      most ``max_spectral_radius``.
    - ``"schur"``: ``K = Q T Q^T`` with ``Q`` orthogonal and ``T`` upper triangular.
      Real eigenvalues only.
    - ``"dissipative"``: ``K = exp(-S)`` with ``S`` symmetric and its eigenvalues at
      least ``1e-3``. Every mode decays without oscillation. ``max_spectral_radius`` has
      no effect.
    - ``"lyapunov"``: ``K = Q diag(d) Q^T``, symmetric, with a Lyapunov matrix
      ``P = Q diag(p) Q^T``. Real eigenvalues only. ``K`` does not depend on
      ``p``, so training leaves ``p`` as it is.
    - ``"row_stochastic"``: non-negative, rows sum to one. Each new coordinate is a
      weighted average of the old ones.
    - ``"doubly_stochastic"``: non-negative, rows and columns sum to one. Preserves the
      sum of the latent coordinates.
    - ``"symplectic"``: preserves the symplectic form, as in Hamiltonian dynamics. Needs
      an even ``latent_dim``.

    ``"schur"``, ``"dissipative"``, and ``"lyapunov"`` cannot represent oscillation.
    Fitting a rotation with them leaves a large error however long you train. Use
    ``"stable"`` unless you know that every mode decays monotonically.

    Attributes
    ----------
    latent_dim : int
        Width of the latent state.
    control_dim : int
        Number of control inputs. ``0`` means no control.
    control_mode : {"additive", "bilinear"}
        How controls enter the step.
    bilinear_rank : int or None
        Rank of ``N_i = P_i Q_i^T``, or ``None`` for full matrices.
    init_mode : str
        How ``K`` is initialized.
    init_scale : float
        Noise scale of the initialization.
    parameterization : str
        How ``K`` is built from its parameters.
    max_spectral_radius : float
        Limit on the magnitude of the eigenvalues.

    Examples
    --------
    >>> import torch
    >>> from koopman_graph import KoopmanOperator
    >>> operator = KoopmanOperator(latent_dim=4, init_mode="identity")
    >>> z = torch.randn(3, 4)
    >>> torch.equal(operator.advance(z), z @ operator.K.T)
    True
    """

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
    ) -> None:
        """Create the parameters of ``K`` and of the control terms.

        Parameters
        ----------
        latent_dim : int
            Width of the latent state, which is the size of ``K``.
        init_mode : {"identity", "identity_noise", "xavier"}, optional
            How ``K`` starts. Default is ``"identity_noise"``.
        init_scale : float, optional
            Noise scale. With ``"identity_noise"``, a dense ``K`` starts at a small
            random rotation ``exp(S)`` with ``S`` skew-symmetric, so no mode starts out
            growing. ``"dissipative"`` starts near ``0.62 I`` instead. Default is
            ``1e-2``.
        parameterization : str, optional
            One of ``"dense"``, ``"stable"``, ``"odo"``, ``"schur"``, ``"dissipative"``,
            ``"lyapunov"``, ``"row_stochastic"``, ``"doubly_stochastic"``, or
            ``"symplectic"``, described above. Default is ``"dense"``.
        max_spectral_radius : float, optional
            Limit on the magnitude of the eigenvalues. ``"stable"``, ``"schur"``, and
            ``"lyapunov"`` need a value in ``(0, 1]`` and stay ``1e-4`` below it.
            ``"dissipative"`` accepts the same range and does not use the value.
            ``"odo"`` also accepts values above ``1``. The other parameterizations
            ignore it. Default is ``1.0``.
        control_dim : int, optional
            Number of control inputs. ``0``, the default, means no control.
        control_mode : {"additive", "bilinear"}, optional
            How controls enter the step. Default is ``"additive"``.
        bilinear_rank : int or None, optional
            Rank of the factors of ``N_i``. ``None``, the default, stores full matrices.

        Raises
        ------
        ValueError
            If ``latent_dim < 1``, ``init_scale < 0``, ``control_dim < 0``,
            ``max_spectral_radius`` is outside the allowed range, the control settings
            are inconsistent, ``latent_dim`` is odd with ``"symplectic"``, or
            ``parameterization`` is unknown. ``"auxiliary_spectral"`` exists only in
            continuous time.
        """
        super().__init__()
        if latent_dim < 1:
            msg = f"latent_dim must be positive, got {latent_dim}"
            raise ValueError(msg)
        if init_scale < 0:
            msg = f"init_scale must be non-negative, got {init_scale}"
            raise ValueError(msg)
        if max_spectral_radius <= 0:
            msg = f"max_spectral_radius must be positive, got {max_spectral_radius}"
            raise ValueError(msg)
        if (
            parameterization in {"schur", "dissipative", "lyapunov", "stable"}
            and max_spectral_radius > 1.0
        ):
            msg = (
                "structural parameterizations require max_spectral_radius <= 1 "
                f"for unit-disk certificates, got {max_spectral_radius}"
            )
            raise ValueError(msg)
        if control_dim < 0:
            msg = f"control_dim must be non-negative, got {control_dim}"
            raise ValueError(msg)
        if parameterization == "auxiliary_spectral":
            msg = (
                "parameterization='auxiliary_spectral' is continuous-only; "
                "use ContinuousKoopmanOperator (dynamics_mode='continuous')"
            )
            raise ValueError(msg)
        if parameterization == "symplectic" and latent_dim % 2 != 0:
            msg = (
                "parameterization='symplectic' requires even latent_dim, "
                f"got {latent_dim}"
            )
            raise ValueError(msg)
        validate_control_mode(
            control_dim=control_dim,
            control_mode=control_mode,
            bilinear_rank=bilinear_rank,
            latent_dim=latent_dim,
        )

        self.latent_dim = latent_dim
        self.init_mode = init_mode
        self.init_scale = init_scale
        self.parameterization = parameterization
        self.max_spectral_radius = max_spectral_radius
        self.control_dim = control_dim
        self.control_mode = control_mode
        self.bilinear_rank = bilinear_rank

        if parameterization == "dense":
            self.register_parameter(
                "K",
                nn.Parameter(torch.empty(latent_dim, latent_dim)),
            )
        elif parameterization == "odo":
            self.cayley_O1 = nn.Parameter(torch.zeros(latent_dim, latent_dim))
            self.cayley_O2 = nn.Parameter(torch.zeros(latent_dim, latent_dim))
            self.diag_raw = nn.Parameter(torch.zeros(latent_dim))
        elif parameterization == "schur":
            self.cayley_Q = nn.Parameter(torch.zeros(latent_dim, latent_dim))
            self.schur_diag_raw = nn.Parameter(torch.zeros(latent_dim))
            self.schur_off_raw = nn.Parameter(torch.zeros(latent_dim, latent_dim))
        elif parameterization == "dissipative":
            self.dissipative_L = nn.Parameter(torch.zeros(latent_dim, latent_dim))
        elif parameterization == "lyapunov":
            self.cayley_Q = nn.Parameter(torch.zeros(latent_dim, latent_dim))
            self.lyap_diag_raw = nn.Parameter(torch.zeros(latent_dim))
            self.lyap_p_raw = nn.Parameter(torch.zeros(latent_dim))
        elif parameterization in {"row_stochastic", "doubly_stochastic"}:
            self.logit_raw = nn.Parameter(torch.zeros(latent_dim, latent_dim))
        elif parameterization == "symplectic":
            self.symplectic_raw = nn.Parameter(torch.zeros(latent_dim, latent_dim))
        elif parameterization == "stable":
            self.stable_skew = nn.Parameter(torch.zeros(2 * latent_dim, 2 * latent_dim))
            self.stable_metric_raw = nn.Parameter(torch.zeros(latent_dim, latent_dim))
        else:
            msg = f"Unknown parameterization: {parameterization!r}"
            raise ValueError(msg)

        # Set by :meth:`link_stable_factor` when this is a factor of a networked
        # operator.
        self._stable_source: StableGraphFactors | None = None
        self._stable_index = 0
        self.reset_parameters()
        # Reuses the assembled K while its parameters are unchanged. Not in
        # ``state_dict``.
        self._assembled_k_cache = MatrixCache()

        if control_dim > 0:
            self.B = nn.Parameter(torch.empty(control_dim, latent_dim))
            if control_mode == "bilinear":
                allocate_bilinear_parameters(
                    self,
                    control_dim=control_dim,
                    latent_dim=latent_dim,
                    bilinear_rank=bilinear_rank,
                )
            self.reset_control_parameters()

    def link_stable_factor(self, source: StableGraphFactors, index: int) -> None:
        """Read ``K`` from a bank of jointly stable factors instead of own parameters.

        Networked operators use this so that the self and neighbor matrices are stable
        together. The bank owns the parameters.

        Parameters
        ----------
        source : StableGraphFactors
            Bank of jointly parameterized factors.
        index : int
            Position of this factor in the bank.
        """
        del self.stable_skew
        del self.stable_metric_raw
        # Plain attribute: registering the bank here would duplicate its keys.
        object.__setattr__(self, "_stable_source", source)
        self._stable_index = index

    def reset_control_parameters(self) -> None:
        """Reset the control matrix ``B`` and the bilinear matrices to zero."""
        if self.control_dim <= 0:
            return
        nn.init.zeros_(self.B)
        if self.control_mode == "bilinear":
            reset_bilinear_parameters(self)

    def bilinear_matrices(self) -> Tensor:
        """Return the bilinear matrices ``N`` with shape ``(control_dim, d, d)``.

        Returns
        -------
        Tensor
            Stack of ``N_i``, multiplied out when they are stored as low-rank factors.

        Raises
        ------
        ValueError
            If ``control_mode`` is not ``"bilinear"``.
        """
        if self.control_mode != "bilinear":
            msg = "bilinear_matrices requires control_mode='bilinear'"
            raise ValueError(msg)
        return bilinear_coupling_tensor(self)

    def effective_state_matrix(self, control: Tensor) -> Tensor:
        """Return ``K + sum_i u_i N_i`` for a control that acts on all nodes.

        Parameters
        ----------
        control : Tensor
            Control with shape ``(control_dim,)``.

        Returns
        -------
        Tensor
            Matrix with shape ``(latent_dim, latent_dim)``.
        """
        if self.control_mode != "bilinear":
            return self.K
        return effective_bilinear_matrix(self.K, control, self.bilinear_matrices())

    def control_term(self, u: Tensor, *, num_nodes: int | None = None) -> Tensor:
        """Return the additive control term ``u @ B``.

        Parameters
        ----------
        u : Tensor
            Control with shape ``(control_dim,)`` for all nodes, or
            ``(num_nodes, control_dim)`` per node.
        num_nodes : int or None, optional
            Number of nodes, used to check a per-node ``u``.

        Returns
        -------
        Tensor
            Offset with shape ``(latent_dim,)`` or ``(num_nodes, latent_dim)``.

        Raises
        ------
        ValueError
            If ``control_dim`` is zero or ``u`` has the wrong shape.
        """
        return map_control_term(
            u,
            getattr(self, "B", None),
            control_dim=self.control_dim,
            num_nodes=num_nodes,
        )

    def _structural_assembly_factors(self) -> tuple[Tensor, ...]:
        """Return the parameters from which ``K`` is assembled.

        Returns
        -------
        tuple of Tensor
            Empty for ``"dense"``.
        """
        if self.parameterization == "odo":
            return (self.cayley_O1, self.cayley_O2, self.diag_raw)
        if self.parameterization == "schur":
            return (self.cayley_Q, self.schur_diag_raw, self.schur_off_raw)
        if self.parameterization == "dissipative":
            return (self.dissipative_L,)
        if self.parameterization == "lyapunov":
            return (self.cayley_Q, self.lyap_diag_raw, self.lyap_p_raw)
        if self.parameterization in {"row_stochastic", "doubly_stochastic"}:
            return (self.logit_raw,)
        if self.parameterization == "symplectic":
            return (self.symplectic_raw,)
        if self.parameterization == "stable":
            return (self.stable_skew, self.stable_metric_raw)
        return ()

    def clear_assembled_cache(self) -> None:
        """Forget the assembled matrix so the next read builds a fresh graph.

        Loss evaluations call this first. Reusing a matrix whose graph was
        already freed by ``backward`` would fail under gradient accumulation.
        """
        self._assembled_k_cache.clear()

    @property
    def K(self) -> Tensor:
        """Koopman matrix ``K`` with shape ``(latent_dim, latent_dim)``.

        For ``parameterization="dense"`` this is the parameter itself. Otherwise it is
        assembled from the parameters and reused until they change.

        Returns
        -------
        Tensor
            Current matrix ``K``.

        Raises
        ------
        AttributeError
            If the parameter was removed from the module.
        """
        if self.parameterization == "dense":
            dense_k = self._parameters.get("K")
            if dense_k is None:
                raise AttributeError("K")
            return dense_k
        if self._stable_source is not None:
            return self._stable_source.matrices()[self._stable_index]
        factors = self._structural_assembly_factors()
        options = (self.parameterization, float(self.max_spectral_radius))
        cached = self._assembled_k_cache.get(factors, options)
        if cached is not None:
            return cached
        assembled = self._assemble_matrix()
        return self._assembled_k_cache.put(assembled, factors, options)

    @property
    def matrix(self) -> Tensor:
        """Koopman matrix, the same as :attr:`K`.

        Returns
        -------
        Tensor
            Current matrix ``K``.
        """
        return self.K

    def set_dense_matrix(
        self,
        matrix: Tensor,
        *,
        control_matrix: Tensor | None = None,
        bilinear_matrices: Tensor | None = None,
    ) -> None:
        """Overwrite ``K``, and the control matrices if there are any.

        Parameters
        ----------
        matrix : Tensor
            New ``K`` with shape ``(latent_dim, latent_dim)``.
        control_matrix : Tensor or None, optional
            New ``B`` with shape ``(control_dim, latent_dim)``. Required when
            ``control_dim > 0``.
        bilinear_matrices : Tensor or None, optional
            New ``N`` with shape ``(control_dim, latent_dim, latent_dim)``. Required
            when ``control_mode="bilinear"`` and ``bilinear_rank`` is ``None``.

        Raises
        ------
        ValueError
            If ``parameterization`` is not ``"dense"`` or a shape is wrong.
        AttributeError
            If the parameter was removed from the module.
        """
        if self.parameterization != "dense":
            msg = (
                "set_dense_matrix requires parameterization='dense', "
                f"got {self.parameterization!r}"
            )
            raise ValueError(msg)

        dense_k = self._parameters.get("K")
        if dense_k is None:
            raise AttributeError("K")
        write_dense_operator_parameters(
            dense_k,
            matrix,
            control_dim=self.control_dim,
            latent_dim=self.latent_dim,
            control_mode=self.control_mode,
            bilinear_rank=self.bilinear_rank,
            control_parameter=self.B if self.control_dim > 0 else None,
            bilinear_parameter=(
                self.N
                if (
                    self.control_dim > 0
                    and self.control_mode == "bilinear"
                    and self.bilinear_rank is None
                )
                else None
            ),
            control_matrix=control_matrix,
            bilinear_matrices=bilinear_matrices,
            matrix_label="matrix",
        )

    def reset_parameters(self) -> None:
        """Reinitialize the parameters of ``K`` according to ``init_mode``."""
        resetters = {
            "dense": self._reset_dense_parameters,
            "odo": self._reset_odo_parameters,
            "schur": self._reset_schur_parameters,
            "dissipative": self._reset_dissipative_parameters,
            "lyapunov": self._reset_lyapunov_parameters,
            "row_stochastic": self._reset_logit_parameters,
            "doubly_stochastic": self._reset_logit_parameters,
            "symplectic": self._reset_symplectic_parameters,
            "stable": self._reset_stable_parameters,
        }
        resetters[self.parameterization]()

    def _reset_stable_parameters(self) -> None:
        """Reinitialize the ``"stable"`` parameters if this operator owns them."""
        if self._stable_source is not None:
            return
        reset_stable_parameters(
            self.stable_skew,
            self.stable_metric_raw,
            init_mode=self.init_mode,
            init_scale=self.init_scale,
        )

    def _assemble_stable_matrix(self) -> Tensor:
        """Assemble ``K = r T^{-1} C T`` from the ``"stable"`` parameters.

        Returns
        -------
        Tensor
            Matrix with shape ``(latent_dim, latent_dim)``.
        """
        return assemble_stable_matrix(
            self.stable_skew, self.stable_metric_raw, self.max_spectral_radius
        )

    def _reset_dense_parameters(self) -> None:
        """Reinitialize a dense ``K``."""
        reset_dense_matrix(
            self._parameters["K"],
            init_mode=self.init_mode,
            init_scale=self.init_scale,
        )

    def _reset_odo_parameters(self) -> None:
        """Reinitialize the ``"odo"`` parameters."""
        reset_odo_matrix(
            self.cayley_O1,
            self.cayley_O2,
            self.diag_raw,
            init_mode=self.init_mode,
            init_scale=self.init_scale,
            max_spectral_radius=self.max_spectral_radius,
        )

    def _reset_schur_parameters(self) -> None:
        """Reinitialize the ``"schur"`` parameters."""
        reset_schur_matrix(
            self.cayley_Q,
            self.schur_diag_raw,
            self.schur_off_raw,
            init_mode=self.init_mode,
            init_scale=self.init_scale,
            max_spectral_radius=self.max_spectral_radius,
        )

    def _reset_dissipative_parameters(self) -> None:
        """Reinitialize the ``"dissipative"`` parameters."""
        reset_dissipative_matrix(
            self.dissipative_L,
            init_mode=self.init_mode,
            init_scale=self.init_scale,
        )

    def _reset_lyapunov_parameters(self) -> None:
        """Reinitialize the ``"lyapunov"`` parameters."""
        reset_lyapunov_matrix(
            self.cayley_Q,
            self.lyap_diag_raw,
            self.lyap_p_raw,
            init_mode=self.init_mode,
            init_scale=self.init_scale,
            max_spectral_radius=self.max_spectral_radius,
        )

    def _reset_logit_parameters(self) -> None:
        """Reinitialize the logits of a stochastic matrix."""
        reset_logit_matrix(
            self.logit_raw,
            init_mode=self.init_mode,
            init_scale=self.init_scale,
        )

    def _reset_symplectic_parameters(self) -> None:
        """Reinitialize the ``"symplectic"`` parameters."""
        reset_symplectic_matrix(
            self.symplectic_raw,
            init_mode=self.init_mode,
            init_scale=self.init_scale,
        )

    def _assemble_row_stochastic_matrix(self) -> Tensor:
        """Assemble a matrix whose rows sum to one.

        Returns
        -------
        Tensor
            Matrix with shape ``(latent_dim, latent_dim)``.
        """
        return assemble_row_stochastic_matrix(self.logit_raw)

    def _assemble_doubly_stochastic_matrix(self) -> Tensor:
        """Assemble a matrix whose rows and columns sum to one.

        Returns
        -------
        Tensor
            Matrix with shape ``(latent_dim, latent_dim)``.
        """
        return assemble_doubly_stochastic_matrix(self.logit_raw)

    def _assemble_symplectic_matrix(self) -> Tensor:
        """Assemble a symplectic matrix.

        Returns
        -------
        Tensor
            Matrix with shape ``(latent_dim, latent_dim)``.
        """
        return assemble_symplectic_matrix(self.symplectic_raw)

    def _odo_orthogonal_factors(self) -> tuple[Tensor, Tensor]:
        """Build the orthogonal factors ``O_1`` and ``O_2`` of ``"odo"``.

        Returns
        -------
        tuple of Tensor
            Matrices with shape ``(latent_dim, latent_dim)``.
        """
        return odo_orthogonal_factors(self.cayley_O1, self.cayley_O2)

    def _odo_diagonal(self) -> Tensor:
        """Build the diagonal factor ``D`` of ``"odo"``.

        Returns
        -------
        Tensor
            Diagonal matrix with shape ``(latent_dim, latent_dim)``.
        """
        return odo_diagonal(self.diag_raw, self.max_spectral_radius)

    def _assemble_odo_matrix(self) -> Tensor:
        """Assemble ``K = O_1 D O_2^T``.

        Returns
        -------
        Tensor
            Matrix with shape ``(latent_dim, latent_dim)``.
        """
        return assemble_odo_matrix(
            self.cayley_O1,
            self.cayley_O2,
            self.diag_raw,
            self.max_spectral_radius,
        )

    def _schur_triangular(self) -> Tensor:
        """Build the upper-triangular factor ``T`` of ``"schur"``.

        Returns
        -------
        Tensor
            Matrix with shape ``(latent_dim, latent_dim)``.
        """
        return schur_triangular(
            self.schur_diag_raw,
            self.schur_off_raw,
            self.max_spectral_radius,
        )

    def _assemble_schur_matrix(self) -> Tensor:
        """Assemble ``K = Q T Q^T`` with upper-triangular ``T``.

        Returns
        -------
        Tensor
            Matrix with shape ``(latent_dim, latent_dim)``.
        """
        return assemble_schur_matrix(
            self.cayley_Q,
            self.schur_diag_raw,
            self.schur_off_raw,
            self.max_spectral_radius,
        )

    def _dissipative_generator(self) -> Tensor:
        """Build the positive-definite matrix ``S`` of ``K = exp(-S)``.

        Returns
        -------
        Tensor
            Matrix with shape ``(latent_dim, latent_dim)``.
        """
        return dissipative_generator(self.dissipative_L, self.latent_dim)

    def _assemble_dissipative_matrix(self) -> Tensor:
        """Assemble ``K = exp(-S)``.

        Returns
        -------
        Tensor
            Matrix with shape ``(latent_dim, latent_dim)``.
        """
        return assemble_dissipative_matrix(self.dissipative_L, self.latent_dim)

    def _lyapunov_diagonal(self) -> Tensor:
        """Return the eigenvalues ``d`` of ``"lyapunov"``.

        Returns
        -------
        Tensor
            Vector with shape ``(latent_dim,)``.
        """
        return lyapunov_diagonal(self.lyap_diag_raw, self.max_spectral_radius)

    def _lyapunov_matrix(self) -> Tensor:
        """Return the Lyapunov matrix ``P = Q diag(p) Q^T``.

        Returns
        -------
        Tensor
            Matrix with shape ``(latent_dim, latent_dim)``.
        """
        return lyapunov_certificate_matrix(self.cayley_Q, self.lyap_p_raw)

    def _assemble_lyapunov_matrix(self) -> Tensor:
        """Assemble ``K = Q diag(d) Q^T``.

        Returns
        -------
        Tensor
            Matrix with shape ``(latent_dim, latent_dim)``.
        """
        return assemble_lyapunov_matrix(
            self.cayley_Q,
            self.lyap_diag_raw,
            self.max_spectral_radius,
        )

    def _assemble_matrix(self) -> Tensor:
        """Assemble ``K`` for any parameterization except ``"dense"``.

        Returns
        -------
        Tensor
            Matrix with shape ``(latent_dim, latent_dim)``.
        """
        assemblers = {
            "odo": self._assemble_odo_matrix,
            "schur": self._assemble_schur_matrix,
            "dissipative": self._assemble_dissipative_matrix,
            "lyapunov": self._assemble_lyapunov_matrix,
            "row_stochastic": self._assemble_row_stochastic_matrix,
            "doubly_stochastic": self._assemble_doubly_stochastic_matrix,
            "symplectic": self._assemble_symplectic_matrix,
            "stable": self._assemble_stable_matrix,
        }
        return assemblers[self.parameterization]()

    def bound_metric(self) -> Tensor:
        """Return an upper bound on the spectral radius of ``K``.

        For ``"stable"``, ``"odo"``, ``"schur"``, ``"dissipative"``, and ``"lyapunov"``
        the bound comes from the parameters, without the eigenvalues of ``K``. For
        ``"odo"`` it is the largest singular value and can lie well above the spectral
        radius. For the other parameterizations it is :meth:`spectral_radius`.

        Returns
        -------
        Tensor
            Scalar bound.
        """
        if self.parameterization == "odo":
            return torch.tanh(self.diag_raw).abs().max() * self.max_spectral_radius
        if self.parameterization in {"schur", "lyapunov"}:
            raw = (
                self.schur_diag_raw
                if self.parameterization == "schur"
                else self.lyap_diag_raw
            )
            return strict_diagonal_values(raw, self.max_spectral_radius).abs().max()
        if self.parameterization == "dissipative":
            generator = self._dissipative_generator()
            min_eval = _linalg.eigvalsh(generator).min()
            return torch.exp(-min_eval)
        if self.parameterization == "stable" and self._stable_source is None:
            return stable_bound(
                self.stable_skew, self.stable_metric_raw, self.max_spectral_radius
            )
        return self.spectral_radius()

    def spectral_radius(self) -> Tensor:
        """Return the spectral radius ``max |λ_i(K)|``.

        Computes all eigenvalues of ``K``. :meth:`bound_metric` gives an upper bound for
        less.

        Returns
        -------
        Tensor
            Scalar.
        """
        eigenvalues = _linalg.eigvals(self.K)
        return eigenvalues.abs().max()

    def stability_certificate(self) -> StabilityCertificate | None:
        """Return the stability margin guaranteed by the parameterization, if any.

        The margin is ``1 - bound_metric()``. ``"stable"`` and ``"lyapunov"`` also
        return a matrix ``P`` for which ``K^T P K - P`` is negative definite.
        ``"schur"`` and ``"dissipative"`` report the margin only. The other
        parameterizations return ``None``.

        Returns
        -------
        StabilityCertificate or None
            Certificate, or ``None`` when the parameterization does not guarantee
            stability.
        """
        if self.parameterization == "lyapunov":
            radius = self.bound_metric()
            return build_stability_certificate(
                torch.as_tensor(1.0 - radius),
                lyapunov_matrix=self._lyapunov_matrix(),
            )
        if self.parameterization in {"schur", "dissipative"}:
            radius = self.bound_metric()
            return build_stability_certificate(torch.as_tensor(1.0 - radius))
        if self.parameterization == "stable" and self._stable_source is None:
            factor = metric_factor(self.stable_metric_raw)
            return build_stability_certificate(
                torch.as_tensor(1.0 - self.bound_metric()),
                lyapunov_matrix=factor.T @ factor,
            )
        return None

    def forward(self, z: Tensor, control: Tensor | None = None) -> Tensor:
        """Advance latent states by one step.

        See the class description for the equations.

        Parameters
        ----------
        z : Tensor
            Latent states with shape ``(..., latent_dim)``.
        control : Tensor or None, optional
            Control for this step, with shape ``(control_dim,)`` or
            ``(num_nodes, control_dim)``. Required when ``control_dim > 0``.

        Returns
        -------
        Tensor
            Next latent states with the shape of ``z``.

        Raises
        ------
        ValueError
            If the last dimension of ``z`` is not ``latent_dim``, or ``control`` is
            missing or has the wrong shape.
        """
        coupling = self.bilinear_matrices() if self.control_mode == "bilinear" else None
        return advance_step(
            z,
            control,
            matrix=self.K,
            control_matrix=getattr(self, "B", None) if self.control_dim > 0 else None,
            control_dim=self.control_dim,
            control_mode=self.control_mode,
            latent_dim=self.latent_dim,
            coupling=coupling,
        )

    def inverse_step(
        self,
        z: Tensor,
        *,
        control: Tensor | None = None,
        inverse_matrix: Tensor | None = None,
    ) -> Tensor:
        """Recover the previous latent state.

        Subtracts the additive control term and applies ``K^{-1}``. With bilinear
        control it inverts ``K + sum_i u_i N_i`` instead, separately for each node when
        the control is per node. A singular ``"dense"`` or bilinear matrix falls back to
        the pseudo-inverse.

        Parameters
        ----------
        z : Tensor
            Latent states at time ``t+1`` with shape ``(..., latent_dim)``.
        control : Tensor or None, optional
            Control applied during the forward step. Required when ``control_dim > 0``.
        inverse_matrix : Tensor or None, optional
            Precomputed ``K^{-1}``. Ignored with bilinear control and for ``"odo"``,
            ``"schur"``, ``"dissipative"``, and ``"lyapunov"``, which invert their own
            factors.

        Returns
        -------
        Tensor
            Latent states at time ``t``, with the shape of ``z``.
        """
        coupling = self.bilinear_matrices() if self.control_mode == "bilinear" else None
        use_bilinear = self.control_dim > 0 and self.control_mode == "bilinear"
        inverse_k = (
            None
            if use_bilinear
            else self._inverse_matrix(inverse_matrix=inverse_matrix)
        )
        return propagate_inverse_step(
            z,
            control=control,
            matrix=self.K,
            control_matrix=getattr(self, "B", None) if self.control_dim > 0 else None,
            control_dim=self.control_dim,
            control_mode=self.control_mode,
            latent_dim=self.latent_dim,
            coupling=coupling,
            inverse_matrix=inverse_k,
        )

    def advance(
        self,
        z: Tensor,
        delta_t: float | Tensor | None = None,
        *,
        control: Tensor | None = None,
        edge_index: Tensor | None = None,
        edge_weight: Tensor | None = None,
    ) -> Tensor:
        """Advance latent states by one step, with process noise if it is attached.

        Same as calling the operator, with the arguments of
        :class:`~koopman_graph.operators.KoopmanOperatorContract`.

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

        Returns
        -------
        Tensor
            Next latent states with the shape of ``z``.
        """
        from koopman_graph.operators.stochastic import maybe_apply_process_noise

        _ = delta_t, edge_index, edge_weight
        return maybe_apply_process_noise(self.forward(z, control=control), self)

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
        """Recover the previous latent state, the same as :meth:`inverse_step`.

        Parameters
        ----------
        z : Tensor
            Latent states at time ``t+1``.
        delta_t : float, Tensor, or None, optional
            Ignored in discrete time.
        control : Tensor or None, optional
            Control applied during the forward step.
        inverse_matrix : Tensor or None, optional
            Precomputed ``K^{-1}``.
        edge_index : Tensor or None, optional
            Ignored; this operator has no neighbor coupling.
        edge_weight : Tensor or None, optional
            Ignored.

        Returns
        -------
        Tensor
            Latent states at time ``t``.
        """
        _ = delta_t, edge_index, edge_weight
        return self.inverse_step(
            z,
            control=control,
            inverse_matrix=inverse_matrix,
        )

    def _inverse_matrix(self, *, inverse_matrix: Tensor | None = None) -> Tensor:
        """Return ``K^{-1}`` for any parameterization.

        Parameters
        ----------
        inverse_matrix : Tensor or None, optional
            Precomputed inverse, used when the parameterization has no inverse of its
            own.

        Returns
        -------
        Tensor
            Matrix with shape ``(latent_dim, latent_dim)``.

        Raises
        ------
        ValueError
            If the parameterization is unknown.
        """
        if self.parameterization == "dense":
            return inverse_matrix_for_parameterization(
                self.parameterization,
                dense_matrix=self.K,
                inverse_matrix=inverse_matrix,
            )
        if self.parameterization == "odo":
            o1, o2 = self._odo_orthogonal_factors()
            return inverse_matrix_for_parameterization(
                self.parameterization,
                odo_left=o1,
                odo_right=o2,
                odo_diagonal=self._odo_diagonal(),
            )
        if self.parameterization == "schur":
            return inverse_matrix_for_parameterization(
                self.parameterization,
                schur_cayley_q=self.cayley_Q,
                schur_triangular=self._schur_triangular(),
            )
        if self.parameterization == "dissipative":
            return inverse_matrix_for_parameterization(
                self.parameterization,
                dissipative_generator=self._dissipative_generator(),
            )
        if self.parameterization == "lyapunov":
            return inverse_matrix_for_parameterization(
                self.parameterization,
                lyapunov_cayley_q=self.cayley_Q,
                lyapunov_diagonal=self._lyapunov_diagonal(),
            )
        if self.parameterization in {
            "row_stochastic",
            "doubly_stochastic",
            "symplectic",
            "stable",
        }:
            return inverse_matrix_for_parameterization(
                "dense",
                dense_matrix=self.K,
                inverse_matrix=inverse_matrix,
            )
        msg = f"Unknown parameterization: {self.parameterization!r}"
        raise ValueError(msg)

    def dense_inverse_matrix(self) -> Tensor:
        """Return ``K^{-1}``, or the pseudo-inverse when ``K`` is singular.

        Compute it once when many steps are inverted with the same ``K``.

        Returns
        -------
        Tensor
            Matrix with shape ``(latent_dim, latent_dim)``.

        Raises
        ------
        ValueError
            If ``parameterization`` is not ``"dense"``.
        """
        if self.parameterization != "dense":
            msg = "dense_inverse_matrix is only available for dense parameterization"
            raise ValueError(msg)
        return dense_inverse_or_pinv(self.K)
