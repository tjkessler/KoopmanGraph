"""The per-node Koopman operator in continuous time."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor, nn

from koopman_graph import _linalg
from koopman_graph.operators._cache import MatrixCache
from koopman_graph.operators.auxiliary_spectral import (
    DEFAULT_AUXILIARY_HIDDEN_DIMS,
    AuxiliarySpectralNetwork,
    normalize_auxiliary_hidden_dims,
    reset_auxiliary_network,
)
from koopman_graph.operators.continuous_parameterizations import (
    assemble_dissipative_generator,
    assemble_lyapunov_generator,
    assemble_odo_generator,
    assemble_schur_generator,
    continuous_bound_metric,
    continuous_stability_certificate,
    lyapunov_certificate_matrix,
    lyapunov_diagonal,
    max_real_part_of_generator,
    negative_strict_diagonal_values,
    reset_dense_generator,
    reset_dissipative_generator,
    reset_lyapunov_generator,
    reset_odo_generator,
    reset_schur_generator,
)
from koopman_graph.operators.continuous_propagation import (
    advance_interval,
    inverse_advance_interval,
)
from koopman_graph.operators.continuous_van_loan import (
    VAN_LOAN_WRITEBACK_ATOL,
    matrix_log,
    van_loan_factors,
    van_loan_generator_from_discrete,
)
from koopman_graph.operators.contract import (
    InitMode,
    Parameterization,
    StabilityCertificate,
    build_stability_certificate,
)
from koopman_graph.operators.control import (
    ControlMode,
    allocate_bilinear_parameters,
    bilinear_coupling_tensor,
    map_control_term,
    reset_bilinear_parameters,
    validate_control_mode,
    write_dense_operator_parameters,
)
from koopman_graph.operators.stable import (
    StableGraphGenerators,
    assemble_stable_generator,
    metric_factor,
    reset_stable_generator,
    stable_generator_bound,
)

# The continuous operators accept a subset of the same names.
GeneratorParameterization = Parameterization

__all__ = [
    "VAN_LOAN_WRITEBACK_ATOL",
    "ContinuousKoopmanOperator",
    "GeneratorParameterization",
    "matrix_log",
    "negative_strict_diagonal_values",
    "van_loan_factors",
    "van_loan_generator_from_discrete",
]


class ContinuousKoopmanOperator(nn.Module):
    """One generator ``L`` that advances every node over any interval of time.

    The latent state follows ``dz/dt = L z``. Over an interval ``Δt``::

        z(t + Δt) = z(t) @ expm(L Δt).T

    Use it for irregular sampling, or when you want growth rates per unit of time.
    States are rows, as in :class:`~koopman_graph.KoopmanOperator`.

    Controls are constant over the interval. ``control_mode="additive"`` gives
    ``dz/dt = L z + B^T u``. ``control_mode="bilinear"`` replaces ``L`` by
    ``L + sum_i u_i N_i``. Both are integrated exactly with one matrix exponential.

    ``parameterization`` selects how ``L`` is built from its parameters:

    - ``"dense"``: any matrix, with no stability guarantee. Add
      :class:`~koopman_graph.losses.EigenvalueRegularizationLoss` to discourage growing
      modes.
    - ``"stable"``: recommended when forecasts must stay bounded. ``L = (J - R) Q`` with
      ``J`` skew-symmetric and ``R`` and ``Q`` positive definite. Covers every matrix
      whose eigenvalues have negative real part, so damped oscillations are possible.
    - ``"odo"``: ``L = O_1 D O_2^T`` with orthogonal ``O_1`` and ``O_2`` and a negative
      diagonal ``D``. This does not guarantee stability: ``L`` can still have growing
      modes.
    - ``"schur"``: ``L = Q T Q^T`` with ``Q`` orthogonal and ``T`` upper triangular.
      Real negative eigenvalues only.
    - ``"dissipative"``: ``L = -S`` with ``S`` symmetric positive definite. Real
      negative eigenvalues only.
    - ``"lyapunov"``: ``L = Q diag(d) Q^T``, symmetric, with a Lyapunov matrix
      ``P = Q diag(p) Q^T``. Real negative eigenvalues only. ``L`` does not depend on
      ``p``, so training leaves ``p`` as it is.
    - ``"auxiliary_spectral"``: ``L`` depends on the state. A network maps ``z`` to the
      eigenvalues of ``L(z)`` (Lusch et al., 2018). Use it when frequencies change with
      amplitude. There is no single matrix, so call :meth:`generator_at` and
      :meth:`instantaneous_spectrum`. No stability bound exists.

    ``"schur"``, ``"dissipative"``, and ``"lyapunov"`` cannot represent oscillation. Use
    ``"stable"`` unless you know that every mode decays monotonically.

    Attributes
    ----------
    latent_dim : int
        Width of the latent state.
    control_dim : int
        Number of control inputs. ``0`` means no control.
    control_mode : {"additive", "bilinear"}
        How controls enter the dynamics.
    bilinear_rank : int or None
        Rank of ``N_i = P_i Q_i^T``, or ``None`` for full matrices.
    init_mode : str
        How ``L`` is initialized.
    init_scale : float
        Noise scale of the initialization.
    parameterization : str
        How ``L`` is built from its parameters.
    max_real_eigenvalue : float
        Largest decay rate of ``"odo"``, ``"schur"``, and ``"lyapunov"``.
    auxiliary_hidden_dims : tuple of int
        Hidden widths of the ``"auxiliary_spectral"`` network, otherwise empty.

    Examples
    --------
    Two steps of 0.5 equal one step of 1.0, so snapshots may be unevenly spaced:

    >>> import torch
    >>> from koopman_graph import ContinuousKoopmanOperator
    >>> operator = ContinuousKoopmanOperator(latent_dim=4)
    >>> z = torch.randn(3, 4)
    >>> halfway = operator.advance(z, 0.5)
    >>> torch.allclose(
    ...     operator.advance(halfway, 0.5), operator.advance(z, 1.0), atol=1e-5
    ... )
    True
    """

    def __init__(
        self,
        latent_dim: int,
        *,
        init_mode: InitMode = "identity_noise",
        init_scale: float = 1e-2,
        parameterization: Parameterization = "dense",
        max_real_eigenvalue: float = 1.0,
        control_dim: int = 0,
        control_mode: ControlMode = "additive",
        bilinear_rank: int | None = None,
        auxiliary_hidden_dims: Sequence[int] | None = None,
    ) -> None:
        """Create the parameters of ``L`` and of the control terms.

        Parameters
        ----------
        latent_dim : int
            Width of the latent state, which is the size of ``L``.
        init_mode : {"identity", "identity_noise", "xavier"}, optional
            How ``L`` starts. Default is ``"identity_noise"``.
        init_scale : float, optional
            Noise scale. With ``"identity_noise"``, a dense ``L`` starts skew-symmetric,
            so no mode starts out growing. Default is ``1e-2``.
        parameterization : str, optional
            One of ``"dense"``, ``"stable"``, ``"odo"``, ``"schur"``, ``"dissipative"``,
            ``"lyapunov"``, or ``"auxiliary_spectral"``, described above. Default is
            ``"dense"``.
        max_real_eigenvalue : float, optional
            Largest decay rate, per unit of time: the diagonal entries of ``"odo"``,
            ``"schur"``, and ``"lyapunov"`` lie in ``(-max_real_eigenvalue, 0)``. Raise
            it if modes decay faster. The other parameterizations ignore it. Default is
            ``1.0``.
        control_dim : int, optional
            Number of control inputs. ``0``, the default, means no control.
        control_mode : {"additive", "bilinear"}, optional
            How controls enter the dynamics. Default is ``"additive"``.
        bilinear_rank : int or None, optional
            Rank of the factors of ``N_i``. ``None``, the default, stores full matrices.
        auxiliary_hidden_dims : sequence of int or None, optional
            Hidden widths of the ``"auxiliary_spectral"`` network. Default is
            ``(64, 64)``. Setting it with another parameterization is an error.

        Raises
        ------
        ValueError
            If ``latent_dim`` is below 1, ``init_scale`` or ``control_dim`` is negative,
            ``max_real_eigenvalue`` is not positive, ``parameterization`` is unknown, or
            ``auxiliary_hidden_dims`` is given for another parameterization than
            ``"auxiliary_spectral"``.
        """
        super().__init__()
        if latent_dim < 1:
            msg = f"latent_dim must be positive, got {latent_dim}"
            raise ValueError(msg)
        if init_scale < 0:
            msg = f"init_scale must be non-negative, got {init_scale}"
            raise ValueError(msg)
        if max_real_eigenvalue <= 0:
            msg = f"max_real_eigenvalue must be positive, got {max_real_eigenvalue}"
            raise ValueError(msg)
        if control_dim < 0:
            msg = f"control_dim must be non-negative, got {control_dim}"
            raise ValueError(msg)
        validate_control_mode(
            control_dim=control_dim,
            control_mode=control_mode,
            bilinear_rank=bilinear_rank,
            latent_dim=latent_dim,
        )
        if (
            parameterization != "auxiliary_spectral"
            and auxiliary_hidden_dims is not None
            and tuple(auxiliary_hidden_dims) != DEFAULT_AUXILIARY_HIDDEN_DIMS
        ):
            msg = (
                "auxiliary_hidden_dims is only valid with "
                "parameterization='auxiliary_spectral'"
            )
            raise ValueError(msg)

        self.latent_dim = latent_dim
        self.init_mode = init_mode
        self.init_scale = init_scale
        self.parameterization = parameterization
        self.max_real_eigenvalue = max_real_eigenvalue
        self.control_dim = control_dim
        self.control_mode = control_mode
        self.bilinear_rank = bilinear_rank
        self.auxiliary_hidden_dims: tuple[int, ...] = ()

        if parameterization == "dense":
            self.register_parameter(
                "L", nn.Parameter(torch.empty(latent_dim, latent_dim))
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
        elif parameterization == "stable":
            self.stable_skew = nn.Parameter(torch.zeros(latent_dim, latent_dim))
            self.stable_dissipation = nn.Parameter(torch.zeros(latent_dim, latent_dim))
            self.stable_metric_raw = nn.Parameter(torch.zeros(latent_dim, latent_dim))
        elif parameterization == "auxiliary_spectral":
            dims = normalize_auxiliary_hidden_dims(auxiliary_hidden_dims)
            self.auxiliary_hidden_dims = dims
            self.auxiliary_net = AuxiliarySpectralNetwork(
                latent_dim,
                hidden_dims=dims,
            )
        else:
            msg = f"Unknown parameterization: {parameterization!r}"
            raise ValueError(msg)

        # Set by :meth:`link_stable_factor` when this is a factor of a networked
        # operator.
        self._stable_source: StableGraphGenerators | None = None
        self._stable_index = 0
        self.reset_parameters()
        # Reuses the assembled L while its parameters are unchanged. Not in
        # ``state_dict``.
        self._assembled_l_cache = MatrixCache()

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

    def link_stable_factor(self, source: StableGraphGenerators, index: int) -> None:
        """Read ``L`` from a bank of jointly stable generators.

        Networked operators use this so that the self and neighbor generators are stable
        together. The bank owns the parameters.

        Parameters
        ----------
        source : StableGraphGenerators
            Bank of jointly parameterized generators.
        index : int
            Position of this factor in the bank.
        """
        del self.stable_skew
        del self.stable_dissipation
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
            If the operator does not use bilinear control.
        """
        if self.control_mode != "bilinear":
            msg = "bilinear_matrices requires control_mode='bilinear'"
            raise ValueError(msg)
        return bilinear_coupling_tensor(self)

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
            Rate of change with shape ``(latent_dim,)`` or ``(num_nodes, latent_dim)``.
        """
        return map_control_term(
            u,
            getattr(self, "B", None),
            control_dim=self.control_dim,
            num_nodes=num_nodes,
        )

    def _structural_assembly_factors(self) -> tuple[Tensor, ...]:
        """Return the parameters from which ``L`` is assembled.

        Returns
        -------
        tuple of Tensor
            Empty for ``"dense"`` and ``"auxiliary_spectral"``.
        """
        if self.parameterization == "odo":
            return (self.cayley_O1, self.cayley_O2, self.diag_raw)
        if self.parameterization == "schur":
            return (self.cayley_Q, self.schur_diag_raw, self.schur_off_raw)
        if self.parameterization == "dissipative":
            return (self.dissipative_L,)
        if self.parameterization == "lyapunov":
            return (self.cayley_Q, self.lyap_diag_raw, self.lyap_p_raw)
        if self.parameterization == "stable":
            return (
                self.stable_skew,
                self.stable_dissipation,
                self.stable_metric_raw,
            )
        return ()

    def clear_assembled_cache(self) -> None:
        """Forget the assembled matrix so the next read builds a fresh graph.

        Loss evaluations call this first. Reusing a matrix whose graph was
        already freed by ``backward`` would fail under gradient accumulation.
        """
        self._assembled_l_cache.clear()

    @property
    def L(self) -> Tensor:
        """Generator ``L`` with shape ``(latent_dim, latent_dim)``.

        For ``parameterization="dense"`` this is the parameter itself. Otherwise it is
        assembled from the parameters and reused until they change.

        Returns
        -------
        Tensor
            Current matrix ``L``.

        Raises
        ------
        ValueError
            If ``parameterization="auxiliary_spectral"``. Use :meth:`generator_at`
            instead.
        AttributeError
            If the parameter was removed from the module.
        """
        if self.parameterization == "auxiliary_spectral":
            msg = (
                "ContinuousKoopmanOperator.L is unavailable for "
                "parameterization='auxiliary_spectral'; use generator_at(z) "
                "for the state-dependent generator"
            )
            raise ValueError(msg)
        if self.parameterization == "dense":
            dense_l = self._parameters.get("L")
            if dense_l is None:
                raise AttributeError("L")
            return dense_l
        if self._stable_source is not None:
            return self._stable_source.matrices()[self._stable_index]
        factors = self._structural_assembly_factors()
        options = (self.parameterization, float(self.max_real_eigenvalue))
        cached = self._assembled_l_cache.get(factors, options)
        if cached is not None:
            return cached
        assembled = self._assemble_generator()
        return self._assembled_l_cache.put(assembled, factors, options)

    @property
    def matrix(self) -> Tensor:
        """Generator, the same as :attr:`L`.

        Returns
        -------
        Tensor
            Current matrix ``L``.

        Raises
        ------
        ValueError
            If ``parameterization="auxiliary_spectral"``.
        """
        return self.L

    def generator_at(self, z: Tensor) -> Tensor:
        """Return the generator ``L(z)`` at given latent states.

        Except for ``"auxiliary_spectral"``, this is :attr:`L` repeated for every state.

        Parameters
        ----------
        z : Tensor
            Latent states with shape ``(..., latent_dim)``.

        Returns
        -------
        Tensor
            Matrices with shape ``(..., latent_dim, latent_dim)``.

        Raises
        ------
        ValueError
            If the last dimension of ``z`` is not ``latent_dim``.
        """
        if z.shape[-1] != self.latent_dim:
            msg = (
                f"Expected trailing dimension {self.latent_dim}, "
                f"got shape {tuple(z.shape)}"
            )
            raise ValueError(msg)
        if self.parameterization == "auxiliary_spectral":
            return self.auxiliary_net.generator_at(z)
        generator = self.L
        if z.ndim == 1:
            return generator
        leading = z.shape[:-1]
        return generator.expand(*leading, self.latent_dim, self.latent_dim)

    def instantaneous_spectrum(self, z: Tensor) -> Tensor:
        """Return the eigenvalues of ``L(z)`` at given latent states.

        Parameters
        ----------
        z : Tensor
            Latent states with shape ``(..., latent_dim)``.

        Returns
        -------
        Tensor
            Complex eigenvalues with shape ``(..., latent_dim)``, unsorted.
        """
        generator = self.generator_at(z)
        if generator.ndim == 2:
            return _linalg.eigvals(generator)
        flat = generator.reshape(-1, self.latent_dim, self.latent_dim)
        values = _linalg.eigvals(flat)
        return values.reshape(*z.shape[:-1], self.latent_dim)

    def transition_matrix(self, delta_t: float | Tensor) -> Tensor:
        """Return ``K(Δt) = expm(L Δt)``, the matrix of one discrete step.

        Parameters
        ----------
        delta_t : float or Tensor
            Length of the interval.

        Returns
        -------
        Tensor
            Matrix with shape ``(latent_dim, latent_dim)``.

        Raises
        ------
        ValueError
            If ``parameterization="auxiliary_spectral"``, because ``L`` depends on the
            state. Use :meth:`advance` instead.
        """
        if self.parameterization == "auxiliary_spectral":
            msg = (
                "transition_matrix requires a fixed generator; for "
                "auxiliary_spectral use advance(...) or "
                "_linalg.matrix_exp(generator_at(z) * delta_t)"
            )
            raise ValueError(msg)
        delta = torch.as_tensor(delta_t, dtype=self.L.dtype, device=self.L.device)
        return _linalg.matrix_exp(self.L * delta)

    def advance(
        self,
        z: Tensor,
        delta_t: float | Tensor | None = None,
        *,
        control: Tensor | None = None,
        edge_index: Tensor | None = None,
        edge_weight: Tensor | None = None,
    ) -> Tensor:
        """Advance latent states over an interval.

        Parameters
        ----------
        z : Tensor
            Latent states with shape ``(..., latent_dim)``.
        delta_t : float, Tensor, or None
            Length of the interval, required. ``0`` returns ``z``; ``control`` must then
            be ``None``.
        control : Tensor or None, optional
            Control, constant over the interval. Required when ``control_dim > 0``.
        edge_index : Tensor or None, optional
            Ignored; this operator has no neighbor coupling.
        edge_weight : Tensor or None, optional
            Ignored.

        Returns
        -------
        Tensor
            Latent states after ``delta_t``, with the shape of ``z``.

        Raises
        ------
        ValueError
            If ``delta_t`` is ``None``, the last dimension of ``z`` is not
            ``latent_dim``, or ``control`` is missing or has the wrong shape.
        """
        _ = edge_index, edge_weight
        generator = (
            self.generator_at(z)
            if self.parameterization == "auxiliary_spectral"
            else self.L
            if delta_t is not None
            else z
        )
        coupling = self.bilinear_matrices() if self.control_mode == "bilinear" else None
        return advance_interval(
            z,
            delta_t,
            control,
            latent_dim=self.latent_dim,
            control_dim=self.control_dim,
            control_mode=self.control_mode,
            parameterization=self.parameterization,
            generator=generator,
            control_matrix=self.B if self.control_dim > 0 else None,
            coupling=coupling,
        )

    def set_dense_matrix(
        self,
        matrix: Tensor,
        *,
        control_matrix: Tensor | None = None,
        bilinear_matrices: Tensor | None = None,
    ) -> None:
        """Overwrite ``L``, and the control matrices if there are any.

        Parameters
        ----------
        matrix : Tensor
            New ``L`` with shape ``(latent_dim, latent_dim)``.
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

        dense_l = self._parameters.get("L")
        if dense_l is None:
            raise AttributeError("L")
        write_dense_operator_parameters(
            dense_l,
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
            matrix_label="generator",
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
        """Recover the latent state at the start of an interval.

        Exact for a fixed ``L``. With ``"auxiliary_spectral"`` it is approximate,
        because it uses ``L`` at the end of the interval.

        Parameters
        ----------
        z : Tensor
            Latent states at the end of the interval.
        delta_t : float, Tensor, or None
            Length of the interval, required.
        control : Tensor or None, optional
            Control applied during the interval. Required when ``control_dim > 0``.
        inverse_matrix : Tensor or None, optional
            Ignored in continuous time.
        edge_index : Tensor or None, optional
            Ignored; this operator has no neighbor coupling.
        edge_weight : Tensor or None, optional
            Ignored.

        Returns
        -------
        Tensor
            Latent states at the start of the interval.

        Raises
        ------
        ValueError
            If ``delta_t`` is ``None``, or ``control`` is missing.
        """
        _ = inverse_matrix, edge_index, edge_weight
        generator = (
            self.generator_at(z)
            if self.parameterization == "auxiliary_spectral"
            else self.L
            if delta_t is not None
            else z
        )
        coupling = self.bilinear_matrices() if self.control_mode == "bilinear" else None
        return inverse_advance_interval(
            z,
            delta_t,
            control,
            latent_dim=self.latent_dim,
            control_dim=self.control_dim,
            control_mode=self.control_mode,
            parameterization=self.parameterization,
            generator=generator,
            control_matrix=self.B if self.control_dim > 0 else None,
            coupling=coupling,
        )

    def forward(
        self,
        z: Tensor,
        control: Tensor | None = None,
        *,
        delta_t: float | Tensor = 1.0,
    ) -> Tensor:
        """Advance latent states over an interval, the same as :meth:`advance`.

        Parameters
        ----------
        z : Tensor
            Latent states with shape ``(..., latent_dim)``.
        control : Tensor or None, optional
            Control, constant over the interval. Required when ``control_dim > 0``.
        delta_t : float or Tensor, optional
            Length of the interval. Default is ``1.0``.

        Returns
        -------
        Tensor
            Latent states after ``delta_t``, with the shape of ``z``.
        """
        return self.advance(z, delta_t, control=control)

    def reset_parameters(self) -> None:
        """Reinitialize the parameters of ``L`` according to ``init_mode``."""
        resetters = {
            "dense": self._reset_dense_parameters,
            "odo": self._reset_odo_parameters,
            "schur": self._reset_schur_parameters,
            "dissipative": self._reset_dissipative_parameters,
            "lyapunov": self._reset_lyapunov_parameters,
            "auxiliary_spectral": self._reset_auxiliary_parameters,
            "stable": self._reset_stable_parameters,
        }
        resetters[self.parameterization]()

    def _reset_stable_parameters(self) -> None:
        """Reinitialize the ``"stable"`` parameters if this operator owns them."""
        if self._stable_source is not None:
            return
        reset_stable_generator(
            self.stable_skew,
            self.stable_dissipation,
            self.stable_metric_raw,
            init_mode=self.init_mode,
            init_scale=self.init_scale,
        )

    def _assemble_stable_generator(self) -> Tensor:
        """Assemble ``L = (J - R) Q``.

        Returns
        -------
        Tensor
            Matrix with shape ``(latent_dim, latent_dim)``.
        """
        return assemble_stable_generator(
            self.stable_skew, self.stable_dissipation, self.stable_metric_raw
        )

    def _reset_auxiliary_parameters(self) -> None:
        """Reinitialize the network of ``"auxiliary_spectral"``."""
        reset_auxiliary_network(
            self.auxiliary_net,
            init_mode=self.init_mode,
            init_scale=self.init_scale,
        )

    def _reset_dense_parameters(self) -> None:
        """Reinitialize a dense ``L``."""
        reset_dense_generator(
            self._parameters["L"],
            init_mode=self.init_mode,
            init_scale=self.init_scale,
        )

    def _reset_odo_parameters(self) -> None:
        """Reinitialize the ``"odo"`` parameters."""
        reset_odo_generator(
            self.cayley_O1,
            self.cayley_O2,
            self.diag_raw,
            init_mode=self.init_mode,
            init_scale=self.init_scale,
            max_real_eigenvalue=self.max_real_eigenvalue,
        )

    def _reset_schur_parameters(self) -> None:
        """Reinitialize the ``"schur"`` parameters."""
        reset_schur_generator(
            self.cayley_Q,
            self.schur_diag_raw,
            self.schur_off_raw,
            init_mode=self.init_mode,
            init_scale=self.init_scale,
            max_real_eigenvalue=self.max_real_eigenvalue,
        )

    def _reset_dissipative_parameters(self) -> None:
        """Reinitialize the ``"dissipative"`` parameters."""
        reset_dissipative_generator(
            self.dissipative_L,
            init_mode=self.init_mode,
            init_scale=self.init_scale,
        )

    def _reset_lyapunov_parameters(self) -> None:
        """Reinitialize the ``"lyapunov"`` parameters."""
        reset_lyapunov_generator(
            self.cayley_Q,
            self.lyap_diag_raw,
            self.lyap_p_raw,
            init_mode=self.init_mode,
            init_scale=self.init_scale,
            max_real_eigenvalue=self.max_real_eigenvalue,
        )

    def _assemble_odo_generator(self) -> Tensor:
        """Assemble ``L = O_1 D O_2^T``.

        Returns
        -------
        Tensor
            Matrix with shape ``(latent_dim, latent_dim)``.
        """
        return assemble_odo_generator(
            self.cayley_O1,
            self.cayley_O2,
            self.diag_raw,
            self.max_real_eigenvalue,
        )

    def _assemble_schur_generator(self) -> Tensor:
        """Assemble ``L = Q T Q^T`` with upper-triangular ``T``.

        Returns
        -------
        Tensor
            Matrix with shape ``(latent_dim, latent_dim)``.
        """
        return assemble_schur_generator(
            self.cayley_Q,
            self.schur_diag_raw,
            self.schur_off_raw,
            self.max_real_eigenvalue,
        )

    def _dissipative_generator(self) -> Tensor:
        """Assemble ``L = -S`` with positive-definite ``S``.

        Returns
        -------
        Tensor
            Matrix with shape ``(latent_dim, latent_dim)``.
        """
        return assemble_dissipative_generator(self.dissipative_L, self.latent_dim)

    def _lyapunov_diagonal(self) -> Tensor:
        """Return the eigenvalues ``d`` of ``"lyapunov"``.

        Returns
        -------
        Tensor
            Vector with shape ``(latent_dim,)``.
        """
        return lyapunov_diagonal(self.lyap_diag_raw, self.max_real_eigenvalue)

    def _lyapunov_matrix(self) -> Tensor:
        """Return the Lyapunov matrix ``P = Q diag(p) Q^T``.

        Returns
        -------
        Tensor
            Matrix with shape ``(latent_dim, latent_dim)``.
        """
        return lyapunov_certificate_matrix(self.cayley_Q, self.lyap_p_raw)

    def _assemble_lyapunov_generator(self) -> Tensor:
        """Assemble ``L = Q diag(d) Q^T``.

        Returns
        -------
        Tensor
            Matrix with shape ``(latent_dim, latent_dim)``.
        """
        return assemble_lyapunov_generator(
            self.cayley_Q,
            self.lyap_diag_raw,
            self.max_real_eigenvalue,
        )

    def _assemble_generator(self) -> Tensor:
        """Assemble ``L`` from the parameters of a fixed generator.

        Returns
        -------
        Tensor
            Matrix with shape ``(latent_dim, latent_dim)``.
        """
        assemblers = {
            "odo": self._assemble_odo_generator,
            "schur": self._assemble_schur_generator,
            "dissipative": self._dissipative_generator,
            "lyapunov": self._assemble_lyapunov_generator,
            "stable": self._assemble_stable_generator,
        }
        return assemblers[self.parameterization]()

    def bound_metric(self) -> Tensor:
        """Return an inexpensive bound on the largest real part of the eigenvalues.

        For ``"stable"``, ``"schur"``, ``"dissipative"``, and ``"lyapunov"`` this is an
        upper bound computed without the eigenvalues of ``L``. For ``"dense"`` it is
        :meth:`max_real_part`. For ``"odo"`` it is the largest entry of ``D``, which
        does not bound the eigenvalues; use :meth:`max_real_part` there.

        Returns
        -------
        Tensor
            Scalar, negative when stability is guaranteed.

        Raises
        ------
        ValueError
            If ``parameterization="auxiliary_spectral"``.
        """
        if self.parameterization == "stable":
            if self._stable_source is not None:
                return self.max_real_part()
            return stable_generator_bound(
                self.stable_skew, self.stable_dissipation, self.stable_metric_raw
            )
        return continuous_bound_metric(
            self.parameterization,
            max_real_eigenvalue=self.max_real_eigenvalue,
            diag_raw=getattr(self, "diag_raw", None),
            schur_diag_raw=getattr(self, "schur_diag_raw", None),
            lyap_diag_raw=getattr(self, "lyap_diag_raw", None),
            dissipative_generator=(
                self._dissipative_generator()
                if self.parameterization == "dissipative"
                else None
            ),
            assembled_generator=(self.L if self.parameterization == "dense" else None),
        )

    def max_real_part(self) -> Tensor:
        """Return the largest real part of the eigenvalues of ``L``.

        A positive value means that a mode grows, at this rate per unit of time.

        Returns
        -------
        Tensor
            Scalar ``max Re λ_i(L)``.

        Raises
        ------
        ValueError
            If ``parameterization="auxiliary_spectral"``.
        """
        if self.parameterization == "auxiliary_spectral":
            msg = (
                "max_real_part is unavailable for parameterization="
                "'auxiliary_spectral'; use instantaneous_spectrum(z).real.max()"
            )
            raise ValueError(msg)
        return max_real_part_of_generator(self.L)

    def stability_certificate(self) -> StabilityCertificate | None:
        """Return the stability margin guaranteed by the parameterization, if any.

        The margin is ``-bound_metric()``, a lower bound on the slowest decay rate.
        ``"stable"`` and ``"lyapunov"`` also return a matrix ``P`` for which
        ``L^T P + P L`` is negative definite. ``"schur"`` and ``"dissipative"`` report
        the margin only.

        Returns
        -------
        StabilityCertificate or None
            Certificate, or ``None`` when the parameterization does not guarantee
            stability.
        """
        if self.parameterization == "stable":
            if self._stable_source is not None:
                return None
            factor = metric_factor(self.stable_metric_raw)
            return build_stability_certificate(
                -self.bound_metric(), lyapunov_matrix=factor.T @ factor
            )
        return continuous_stability_certificate(
            self.parameterization,
            bound_metric=(
                self.bound_metric()
                if self.parameterization in {"schur", "dissipative"}
                else None
            ),
            lyapunov_diagonal=(
                self._lyapunov_diagonal()
                if self.parameterization == "lyapunov"
                else None
            ),
            lyapunov_matrix=(
                self._lyapunov_matrix() if self.parameterization == "lyapunov" else None
            ),
        )
