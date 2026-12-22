"""A generator whose eigenvalues depend on the state (``"auxiliary_spectral"``).

A network maps the latent state ``z`` to eigenvalues, which fill a block-diagonal
generator ``L(z)`` as in Lusch et al. (2018). ``L(z)`` is held constant during each
step.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import torch
from torch import Tensor, nn

from koopman_graph import _linalg
from koopman_graph.operators.continuous_van_loan import van_loan_factors
from koopman_graph.operators.contract import InitMode
from koopman_graph.operators.control import (
    ControlMode,
    broadcast_control_term,
    effective_bilinear_matrix,
)

DEFAULT_AUXILIARY_HIDDEN_DIMS: tuple[int, ...] = (64, 64)

# Step with a fixed generator: ``(z, delta_t, control, *, generator) -> z'``.
VanLoanAdvanceFn = Callable[..., Tensor]


def normalize_auxiliary_hidden_dims(
    hidden_dims: Sequence[int] | None,
) -> tuple[int, ...]:
    """Check the hidden widths of the network and return them as a tuple.

    Parameters
    ----------
    hidden_dims : sequence of int or None
        Width of each hidden layer. ``None`` selects ``(64, 64)``.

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
        DEFAULT_AUXILIARY_HIDDEN_DIMS
        if hidden_dims is None
        else tuple(int(width) for width in hidden_dims)
    )
    if not dims:
        msg = "auxiliary_hidden_dims must be non-empty"
        raise ValueError(msg)
    if any(width < 1 for width in dims):
        msg = f"auxiliary_hidden_dims must be positive integers, got {dims}"
        raise ValueError(msg)
    return dims


def spectral_output_dim(latent_dim: int) -> int:
    """Return the number of network outputs for a latent width.

    Each pair of latent dimensions needs a decay rate and a frequency. An odd remaining
    dimension needs one real eigenvalue.

    Parameters
    ----------
    latent_dim : int
        Width of the latent state.

    Returns
    -------
    int
        ``2 * (latent_dim // 2) + latent_dim % 2``.
    """
    n_pairs = latent_dim // 2
    n_real = latent_dim % 2
    return 2 * n_pairs + n_real


def assemble_block_diagonal_generator(
    mu: Tensor,
    omega: Tensor,
    real_eig: Tensor | None,
) -> Tensor:
    """Assemble a block-diagonal generator from eigenvalues.

    Each pair of eigenvalues ``μ ± iω`` becomes a block::

        [[μ, -ω],
         [ω,  μ]]

    A real eigenvalue fills the remaining dimension when the latent width is odd.

    Parameters
    ----------
    mu : Tensor
        Real parts ``μ`` with shape ``(..., n_pairs)``.
    omega : Tensor
        Angular frequencies ``ω`` with shape ``(..., n_pairs)``.
    real_eig : Tensor or None
        Real eigenvalue with shape ``(..., 1)`` for an odd latent width, otherwise
        ``None``.

    Returns
    -------
    Tensor
        Generators with shape ``(..., latent_dim, latent_dim)``.

    Raises
    ------
    ValueError
        If the shapes do not match.
    """
    if mu.shape != omega.shape:
        msg = (
            f"mu and omega must share shape, got mu={tuple(mu.shape)} "
            f"omega={tuple(omega.shape)}"
        )
        raise ValueError(msg)
    n_pairs = mu.shape[-1]
    leading = mu.shape[:-1]
    latent_dim = 2 * n_pairs + (0 if real_eig is None else 1)
    batch = math.prod(leading)
    flat_mu = mu.reshape(batch, n_pairs)
    flat_omega = omega.reshape(batch, n_pairs)
    generator = mu.new_zeros(batch, latent_dim, latent_dim)

    for pair in range(n_pairs):
        i0 = 2 * pair
        i1 = i0 + 1
        generator[:, i0, i0] = flat_mu[:, pair]
        generator[:, i0, i1] = -flat_omega[:, pair]
        generator[:, i1, i0] = flat_omega[:, pair]
        generator[:, i1, i1] = flat_mu[:, pair]

    if real_eig is not None:
        if real_eig.shape[-1] != 1:
            msg = (
                "real_eig trailing dimension must be 1, "
                f"got shape {tuple(real_eig.shape)}"
            )
            raise ValueError(msg)
        if real_eig.shape[:-1] != leading:
            msg = (
                "real_eig leading shape must match mu/omega, "
                f"got {tuple(real_eig.shape[:-1])} vs {tuple(leading)}"
            )
            raise ValueError(msg)
        generator[:, -1, -1] = real_eig.reshape(batch)

    return generator.reshape(*leading, latent_dim, latent_dim)


def split_auxiliary_spectrum(
    raw: Tensor,
    *,
    latent_dim: int,
) -> tuple[Tensor, Tensor, Tensor | None]:
    """Split the network output into real parts, frequencies, and the real eigenvalue.

    Parameters
    ----------
    raw : Tensor
        Network output with last dimension ``spectral_output_dim(latent_dim)``.
    latent_dim : int
        Width of the latent state.

    Returns
    -------
    tuple[Tensor, Tensor, Tensor or None]
        ``μ``, ``ω`` before the positivity map, and the real eigenvalue or ``None``.

    Raises
    ------
    ValueError
        If the last dimension does not match ``latent_dim``.
    """
    expected = spectral_output_dim(latent_dim)
    if raw.shape[-1] != expected:
        msg = (
            f"Expected auxiliary output dim {expected} for latent_dim={latent_dim}, "
            f"got {raw.shape[-1]}"
        )
        raise ValueError(msg)
    n_pairs = latent_dim // 2
    mu = raw[..., :n_pairs]
    omega = raw[..., n_pairs : 2 * n_pairs]
    real_eig = None
    if latent_dim % 2 == 1:
        real_eig = raw[..., 2 * n_pairs : 2 * n_pairs + 1]
    return mu, omega, real_eig


class AuxiliarySpectralNetwork(nn.Module):
    """Network that maps a latent state to the eigenvalues of ``L(z)``.

    Used by :class:`~koopman_graph.ContinuousKoopmanOperator` with
    ``parameterization="auxiliary_spectral"``. Real parts may have either sign, so
    nothing prevents growing modes.

    Parameters
    ----------
    latent_dim : int
        Width of the latent state.
    hidden_dims : sequence of int or None, optional
        Hidden widths. Default is ``(64, 64)``.
    """

    def __init__(
        self,
        latent_dim: int,
        hidden_dims: Sequence[int] | None = None,
    ) -> None:
        """Build the network.

        Parameters
        ----------
        latent_dim : int
            Width of the latent state.
        hidden_dims : sequence of int or None, optional
            Hidden widths. Default is ``(64, 64)``.

        Raises
        ------
        ValueError
            If ``latent_dim`` or a hidden width is below 1, or ``hidden_dims`` is empty.
        """
        super().__init__()
        if latent_dim < 1:
            msg = f"latent_dim must be positive, got {latent_dim}"
            raise ValueError(msg)
        self.latent_dim = latent_dim
        self.hidden_dims = normalize_auxiliary_hidden_dims(hidden_dims)
        out_dim = spectral_output_dim(latent_dim)
        layers: list[nn.Module] = []
        in_dim = latent_dim
        for width in self.hidden_dims:
            layers.append(nn.Linear(in_dim, width))
            layers.append(nn.Tanh())
            in_dim = width
        layers.append(nn.Linear(in_dim, out_dim))
        self.net = nn.Sequential(*layers)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Start with slightly damped oscillations that do not depend on the state."""
        for module in self.net.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
        # Zero final weights give a constant spectrum. The biases below set its value.
        final = self.net[-1]
        assert isinstance(final, nn.Linear)
        with torch.no_grad():
            final.weight.zero_()
            n_pairs = self.latent_dim // 2
            if n_pairs > 0:
                final.bias[:n_pairs].fill_(-0.05)
                # softplus(0) + 1e-3 gives ω ≈ 0.694
                final.bias[n_pairs : 2 * n_pairs].zero_()
            if self.latent_dim % 2 == 1:
                final.bias[-1].fill_(-0.05)

    def forward(self, z: Tensor) -> tuple[Tensor, Tensor, Tensor | None]:
        """Return the eigenvalue parameters ``(μ, ω, real_eig)`` at given latent states.

        Frequencies pass through ``softplus`` and are always positive.

        Parameters
        ----------
        z : Tensor
            Latent states with shape ``(..., latent_dim)``.

        Returns
        -------
        tuple[Tensor, Tensor, Tensor or None]
            Real parts, angular frequencies, and the real eigenvalue or ``None``, as
            :func:`assemble_block_diagonal_generator` expects them.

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
        mu, omega_raw, real_eig = split_auxiliary_spectrum(
            self.net(z),
            latent_dim=self.latent_dim,
        )
        omega = torch.nn.functional.softplus(omega_raw) + 1e-3
        return mu, omega, real_eig

    def generator_at(self, z: Tensor) -> Tensor:
        """Return the generator ``L(z)`` at given latent states.

        Parameters
        ----------
        z : Tensor
            Latent states with shape ``(..., latent_dim)``.

        Returns
        -------
        Tensor
            Matrices with shape ``(..., latent_dim, latent_dim)``.
        """
        mu, omega, real_eig = self.forward(z)
        return assemble_block_diagonal_generator(mu, omega, real_eig)


def apply_batched_transition(z: Tensor, transition: Tensor) -> Tensor:
    """Return ``z @ K.T`` for one matrix or one matrix per state.

    Parameters
    ----------
    z : Tensor
        Latent states with shape ``(..., d)``.
    transition : Tensor
        ``K`` with shape ``(d, d)`` or ``(..., d, d)``.

    Returns
    -------
    Tensor
        Next latent states with the shape of ``z``.
    """
    if transition.ndim == 2:
        return z @ transition.T
    return torch.matmul(z.unsqueeze(-2), transition.transpose(-1, -2)).squeeze(-2)


def advance_uncontrolled(
    z: Tensor,
    generator: Tensor,
    delta_t: Tensor,
) -> Tensor:
    """Advance latent states without control, holding ``L(z)`` constant.

    Parameters
    ----------
    z : Tensor
        Latent states with shape ``(..., d)``.
    generator : Tensor
        ``L(z)`` with shape ``(..., d, d)``.
    delta_t : Tensor
        Length of the interval.

    Returns
    -------
    Tensor
        Latent states after ``delta_t``.
    """
    transition = _linalg.matrix_exp(generator * delta_t)
    return apply_batched_transition(z, transition)


def advance_controlled(
    z: Tensor,
    delta_t: Tensor,
    control: Tensor,
    *,
    generator: Tensor,
    control_mode: ControlMode,
    latent_dim: int,
    coupling: Tensor | None,
    advance_van_loan: VanLoanAdvanceFn,
) -> Tensor:
    """Advance latent states with control, holding ``L(z)`` constant.

    Parameters
    ----------
    z : Tensor
        Latent states with shape ``(..., d)``.
    delta_t : Tensor
        Length of the interval.
    control : Tensor
        Control with shape ``(control_dim,)`` for all nodes, or
        ``(num_nodes, control_dim)`` per node.
    generator : Tensor
        ``L(z)`` with shape ``(..., d, d)``.
    control_mode : {"additive", "bilinear"}
        How controls enter the dynamics.
    latent_dim : int
        Width of the latent state.
    coupling : Tensor or None
        Bilinear matrices ``N``, required when ``control_mode="bilinear"``.
    advance_van_loan : callable
        Step with a fixed generator, called as ``(z, delta_t, control, *, generator)``.

    Returns
    -------
    Tensor
        Latent states after ``delta_t``.

    Raises
    ------
    ValueError
        If ``control`` is not one- or two-dimensional, if inputs per node do not match
        the nodes of ``z``, or if ``coupling`` is missing for bilinear control.
    """
    if control.ndim == 2 and z.ndim > 2:
        return torch.stack(
            [
                advance_controlled(
                    states,
                    delta_t,
                    control,
                    generator=generators,
                    control_mode=control_mode,
                    latent_dim=latent_dim,
                    coupling=coupling,
                    advance_van_loan=advance_van_loan,
                )
                for states, generators in zip(z, generator, strict=True)
            ]
        )
    if control_mode == "additive":
        if control.ndim == 1:
            if z.ndim == 1:
                return advance_van_loan(z, delta_t, control, generator=generator)
            flat_z = z.reshape(-1, latent_dim)
            flat_l = generator.reshape(-1, latent_dim, latent_dim)
            advanced = torch.empty_like(flat_z)
            for idx in range(flat_z.shape[0]):
                advanced[idx] = advance_van_loan(
                    flat_z[idx],
                    delta_t,
                    control,
                    generator=flat_l[idx],
                )
            return advanced.reshape_as(z)
        if control.ndim == 2:
            if z.ndim < 2 or z.shape[-2] != control.shape[0]:
                msg = (
                    "per-node additive control requires matching node axes, "
                    f"got z={tuple(z.shape)}, u={tuple(control.shape)}"
                )
                raise ValueError(msg)
            advanced = torch.empty_like(z)
            for node_idx in range(control.shape[0]):
                advanced[..., node_idx, :] = advance_van_loan(
                    z[..., node_idx, :],
                    delta_t,
                    control[node_idx],
                    generator=generator[..., node_idx, :, :],
                )
            return advanced
        msg = (
            "control input must have shape (control_dim,) or "
            f"(num_nodes, control_dim), got {tuple(control.shape)}"
        )
        raise ValueError(msg)

    if coupling is None:
        msg = "bilinear coupling tensor is required for bilinear auxiliary advance"
        raise ValueError(msg)

    if control.ndim == 1:
        if z.ndim == 1:
            l_eff = effective_bilinear_matrix(generator, control, coupling)
            return advance_van_loan(z, delta_t, control, generator=l_eff)
        flat_z = z.reshape(-1, latent_dim)
        flat_l = generator.reshape(-1, latent_dim, latent_dim)
        advanced = torch.empty_like(flat_z)
        for idx in range(flat_z.shape[0]):
            l_eff = effective_bilinear_matrix(flat_l[idx], control, coupling)
            advanced[idx] = advance_van_loan(
                flat_z[idx],
                delta_t,
                control,
                generator=l_eff,
            )
        return advanced.reshape_as(z)

    if control.ndim == 2:
        if z.ndim < 2 or z.shape[-2] != control.shape[0]:
            msg = (
                "per-node bilinear control requires z with a matching "
                f"node axis, got z={tuple(z.shape)}, u={tuple(control.shape)}"
            )
            raise ValueError(msg)
        advanced = torch.empty_like(z)
        for node_idx in range(control.shape[0]):
            l_eff = effective_bilinear_matrix(
                generator[..., node_idx, :, :],
                control[node_idx],
                coupling,
            )
            advanced[..., node_idx, :] = advance_van_loan(
                z[..., node_idx, :],
                delta_t,
                control[node_idx],
                generator=l_eff,
            )
        return advanced

    msg = (
        "control input must have shape (control_dim,) or "
        f"(num_nodes, control_dim), got {tuple(control.shape)}"
    )
    raise ValueError(msg)


def _invert_van_loan_step(
    state: Tensor,
    control: Tensor,
    *,
    generator: Tensor,
    control_matrix: Tensor,
    delta_t: Tensor,
    latent_dim: int,
) -> Tensor:
    """Undo a step with control under a fixed generator.

    Parameters
    ----------
    state : Tensor
        Latent states at the end of the interval.
    control : Tensor
        Control applied during the interval.
    generator : Tensor
        Generator of the step.
    control_matrix : Tensor
        Control matrix ``B``.
    delta_t : Tensor
        Length of the interval.
    latent_dim : int
        Width of the latent state.

    Returns
    -------
    Tensor
        Latent states at the start of the interval.
    """
    phi11, phi12 = van_loan_factors(generator, control_matrix, delta_t)
    if control.ndim == 1:
        offset = control @ phi12.T
        if state.ndim > 1:
            offset = broadcast_control_term(state, offset, latent_dim=latent_dim)
        adjusted = state - offset
    else:
        adjusted = state - control @ phi12.T
    try:
        inverse_phi = torch.linalg.inv(phi11)
    except RuntimeError:
        inverse_phi = torch.linalg.pinv(phi11)
    return adjusted @ inverse_phi.T


def inverse_advance_bilinear(
    z: Tensor,
    delta_t: Tensor,
    control: Tensor,
    *,
    generator: Tensor,
    control_matrix: Tensor,
    coupling: Tensor,
    latent_dim: int,
) -> Tensor:
    """Recover the state before a bilinear step, using ``L`` at the later state.

    Parameters
    ----------
    z : Tensor
        Latent states at the end of the interval.
    delta_t : Tensor
        Length of the interval.
    control : Tensor
        Control applied during the interval.
    generator : Tensor
        ``L(z)`` at the end of the interval.
    control_matrix : Tensor
        Control matrix ``B``.
    coupling : Tensor
        Bilinear matrices ``N``.
    latent_dim : int
        Width of the latent state.

    Returns
    -------
    Tensor
        Approximate latent states at the start of the interval.

    Raises
    ------
    ValueError
        If ``control`` is not one- or two-dimensional, or if inputs per node do not
        match the nodes of ``z``.
    """
    if control.ndim == 2 and z.ndim > 2:
        return torch.stack(
            [
                inverse_advance_bilinear(
                    states,
                    delta_t,
                    control,
                    generator=generators,
                    control_matrix=control_matrix,
                    coupling=coupling,
                    latent_dim=latent_dim,
                )
                for states, generators in zip(z, generator, strict=True)
            ]
        )
    if control.ndim == 1:
        if z.ndim == 1:
            l_eff = effective_bilinear_matrix(generator, control, coupling)
            return _invert_van_loan_step(
                z,
                control,
                generator=l_eff,
                control_matrix=control_matrix,
                delta_t=delta_t,
                latent_dim=latent_dim,
            )
        flat_z = z.reshape(-1, latent_dim)
        flat_l = generator.reshape(-1, latent_dim, latent_dim)
        recovered = torch.empty_like(flat_z)
        for idx in range(flat_z.shape[0]):
            l_eff = effective_bilinear_matrix(flat_l[idx], control, coupling)
            recovered[idx] = _invert_van_loan_step(
                flat_z[idx],
                control,
                generator=l_eff,
                control_matrix=control_matrix,
                delta_t=delta_t,
                latent_dim=latent_dim,
            )
        return recovered.reshape_as(z)

    if control.ndim == 2:
        if z.ndim < 2 or z.shape[-2] != control.shape[0]:
            msg = (
                "per-node bilinear inverse requires matching node axes, "
                f"got z={tuple(z.shape)}, u={tuple(control.shape)}"
            )
            raise ValueError(msg)
        recovered = torch.empty_like(z)
        for node_idx in range(control.shape[0]):
            l_eff = effective_bilinear_matrix(
                generator[..., node_idx, :, :],
                control[node_idx],
                coupling,
            )
            recovered[..., node_idx, :] = _invert_van_loan_step(
                z[..., node_idx, :],
                control[node_idx],
                generator=l_eff,
                control_matrix=control_matrix,
                delta_t=delta_t,
                latent_dim=latent_dim,
            )
        return recovered

    msg = (
        "control input must have shape (control_dim,) or "
        f"(num_nodes, control_dim), got {tuple(control.shape)}"
    )
    raise ValueError(msg)


def inverse_advance(
    z: Tensor,
    delta_t: Tensor,
    control: Tensor | None,
    *,
    generator: Tensor,
    control_dim: int,
    control_mode: ControlMode,
    latent_dim: int,
    control_matrix: Tensor | None,
    coupling: Tensor | None,
) -> Tensor:
    """Recover the state before a step approximately.

    The exact inverse needs ``L`` at the start of the interval, which is unknown. This
    uses ``L`` at the end instead, which is accurate when the state changes little.

    Parameters
    ----------
    z : Tensor
        Latent states at the end of the interval.
    delta_t : Tensor
        Length of the interval.
    control : Tensor or None
        Control applied during the interval, or ``None``.
    generator : Tensor
        ``L(z)`` at the end of the interval.
    control_dim : int
        Number of control inputs. ``0`` means no control.
    control_mode : {"additive", "bilinear"}
        How controls enter the dynamics.
    latent_dim : int
        Width of the latent state.
    control_matrix : Tensor or None
        Control matrix ``B``, required when ``control_dim > 0``.
    coupling : Tensor or None
        Bilinear matrices ``N``, required when ``control_mode="bilinear"``.

    Returns
    -------
    Tensor
        Approximate latent states at the start of the interval.

    Raises
    ------
    ValueError
        If ``control`` is not one- or two-dimensional, if inputs per node do not match
        the nodes of ``z``, or if ``coupling`` is missing for bilinear control.
    """
    if control_dim == 0:
        transition = _linalg.matrix_exp(generator * (-delta_t))
        return apply_batched_transition(z, transition)

    assert control is not None
    assert control_matrix is not None
    if control.ndim == 2 and z.ndim > 2:
        return torch.stack(
            [
                inverse_advance(
                    states,
                    delta_t,
                    control,
                    generator=generators,
                    control_dim=control_dim,
                    control_mode=control_mode,
                    latent_dim=latent_dim,
                    control_matrix=control_matrix,
                    coupling=coupling,
                )
                for states, generators in zip(z, generator, strict=True)
            ]
        )
    if control_mode == "bilinear":
        if coupling is None:
            msg = "bilinear coupling tensor is required for bilinear inverse"
            raise ValueError(msg)
        return inverse_advance_bilinear(
            z,
            delta_t,
            control,
            generator=generator,
            control_matrix=control_matrix,
            coupling=coupling,
            latent_dim=latent_dim,
        )

    if control.ndim == 1:
        if z.ndim == 1:
            return _invert_van_loan_step(
                z,
                control,
                generator=generator,
                control_matrix=control_matrix,
                delta_t=delta_t,
                latent_dim=latent_dim,
            )
        flat_z = z.reshape(-1, latent_dim)
        flat_l = generator.reshape(-1, latent_dim, latent_dim)
        recovered = torch.empty_like(flat_z)
        for idx in range(flat_z.shape[0]):
            recovered[idx] = _invert_van_loan_step(
                flat_z[idx],
                control,
                generator=flat_l[idx],
                control_matrix=control_matrix,
                delta_t=delta_t,
                latent_dim=latent_dim,
            )
        return recovered.reshape_as(z)

    if control.ndim == 2:
        if z.ndim < 2 or z.shape[-2] != control.shape[0]:
            msg = (
                "per-node control inverse requires matching node axes, "
                f"got z={tuple(z.shape)}, u={tuple(control.shape)}"
            )
            raise ValueError(msg)
        recovered = torch.empty_like(z)
        for node_idx in range(control.shape[0]):
            recovered[..., node_idx, :] = _invert_van_loan_step(
                z[..., node_idx, :],
                control[node_idx],
                generator=generator[..., node_idx, :, :],
                control_matrix=control_matrix,
                delta_t=delta_t,
                latent_dim=latent_dim,
            )
        return recovered

    msg = (
        "control input must have shape (control_dim,) or "
        f"(num_nodes, control_dim), got {tuple(control.shape)}"
    )
    raise ValueError(msg)


def reset_auxiliary_network(
    network: AuxiliarySpectralNetwork,
    *,
    init_mode: InitMode,
    init_scale: float,
) -> None:
    """Reinitialize the network of an ``"auxiliary_spectral"`` operator.

    Parameters
    ----------
    network : AuxiliarySpectralNetwork
        Network to reset in place.
    init_mode : InitMode
        ``"identity"`` starts at a constant, slightly damped spectrum.
        ``"identity_noise"`` adds noise to the weights. ``"xavier"`` draws all weights
        and sets the biases to zero.
    init_scale : float
        Noise scale for ``"identity_noise"``.

    Raises
    ------
    ValueError
        If ``init_mode`` is unknown.
    """
    network.reset_parameters()
    if init_mode == "identity_noise":
        with torch.no_grad():
            for module in network.modules():
                if isinstance(module, nn.Linear):
                    module.weight.add_(torch.randn_like(module.weight) * init_scale)
    elif init_mode == "xavier":
        for module in network.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
    elif init_mode != "identity":
        msg = f"Unknown init_mode: {init_mode!r}"
        raise ValueError(msg)
