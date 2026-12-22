"""Forward and inverse steps in continuous time."""

from __future__ import annotations

import torch
from torch import Tensor

from koopman_graph import _linalg
from koopman_graph.operators.auxiliary_spectral import (
    advance_controlled as advance_auxiliary_controlled,
)
from koopman_graph.operators.auxiliary_spectral import (
    advance_uncontrolled as advance_auxiliary_uncontrolled,
)
from koopman_graph.operators.auxiliary_spectral import (
    inverse_advance as inverse_advance_auxiliary,
)
from koopman_graph.operators.continuous_van_loan import van_loan_factors
from koopman_graph.operators.contract import Parameterization
from koopman_graph.operators.control import (
    ControlMode,
    broadcast_control_term,
    effective_bilinear_matrix,
    map_control_term,
)


def advance_van_loan(
    z: Tensor,
    delta_t: Tensor,
    control: Tensor,
    *,
    generator: Tensor,
    control_matrix: Tensor,
    latent_dim: int,
) -> Tensor:
    """Advance latent states with control under a fixed generator.

    Parameters
    ----------
    z : Tensor
        Latent states with shape ``(..., latent_dim)``.
    delta_t : Tensor
        Length of the interval.
    control : Tensor
        Control with shape ``(control_dim,)`` for all nodes, or
        ``(num_nodes, control_dim)`` per node.
    generator : Tensor
        Generator ``L`` with shape ``(latent_dim, latent_dim)``.
    control_matrix : Tensor
        Control matrix ``B`` with shape ``(control_dim, latent_dim)``.
    latent_dim : int
        Width of the latent state.

    Returns
    -------
    Tensor
        Latent states after ``delta_t``.

    Raises
    ------
    ValueError
        If ``control`` is not one- or two-dimensional.
    """
    phi11, phi12 = van_loan_factors(generator, control_matrix, delta_t)
    if control.ndim == 1:
        offset = control @ phi12.T
        if z.ndim > 1:
            offset = broadcast_control_term(z, offset, latent_dim=latent_dim)
        return z @ phi11.T + offset
    if control.ndim == 2:
        return z @ phi11.T + control @ phi12.T
    msg = (
        "control input must have shape (control_dim,) or "
        f"(num_nodes, control_dim), got {tuple(control.shape)}"
    )
    raise ValueError(msg)


def advance_controlled_network(
    z: Tensor,
    delta_t: Tensor,
    control: Tensor,
    *,
    generator: Tensor,
    control_matrix: Tensor,
) -> Tensor:
    """Advance all nodes of a network with control, by one matrix exponential.

    Solves ``dz/dt = L_eff z + c`` exactly, where ``c`` stacks ``u @ B`` of every node.
    A negative ``delta_t`` undoes the step.

    Parameters
    ----------
    z : Tensor
        Latent states with shape ``(num_nodes, latent_dim)``.
    delta_t : Tensor
        Length of the interval.
    control : Tensor
        Control with shape ``(control_dim,)`` for all nodes, or
        ``(num_nodes, control_dim)`` per node.
    generator : Tensor
        Generator of the network with shape ``(N·d, N·d)``, including bilinear terms.
    control_matrix : Tensor
        Control matrix ``B`` with shape ``(control_dim, latent_dim)``.

    Returns
    -------
    Tensor
        Latent states after ``delta_t``, with the shape of ``z``.
    """
    rate = map_control_term(
        control,
        control_matrix,
        control_dim=control_matrix.shape[0],
        num_nodes=z.shape[0],
    )
    phi11, phi12 = van_loan_factors(
        generator, rate.expand_as(z).reshape(1, -1), delta_t
    )
    return (z.reshape(1, -1) @ phi11.T + phi12.T).view_as(z)


def advance_uncontrolled_fixed(
    z: Tensor,
    generator: Tensor,
    delta_t: Tensor,
) -> Tensor:
    """Return ``z @ expm(L Δt).T``.

    Parameters
    ----------
    z : Tensor
        Latent states with shape ``(..., latent_dim)``.
    generator : Tensor
        Generator ``L``.
    delta_t : Tensor
        Length of the interval.

    Returns
    -------
    Tensor
        Latent states after ``delta_t``.
    """
    transition = _linalg.matrix_exp(generator * delta_t)
    return z @ transition.T


def advance_controlled(
    z: Tensor,
    delta_t: Tensor,
    control: Tensor,
    *,
    generator: Tensor,
    control_matrix: Tensor,
    control_mode: ControlMode,
    latent_dim: int,
    coupling: Tensor | None,
    parameterization: Parameterization,
) -> Tensor:
    """Advance latent states with control.

    Bilinear control uses the generator ``L + sum_i u_i N_i``, one per node when the
    control is per node. With ``"auxiliary_spectral"``, ``L(z)`` is held constant during
    the step.

    Parameters
    ----------
    z : Tensor
        Latent states with shape ``(..., latent_dim)``.
    delta_t : Tensor
        Length of the interval.
    control : Tensor
        Control, constant over the interval.
    generator : Tensor
        ``L``, or ``L(z)`` for ``"auxiliary_spectral"``.
    control_matrix : Tensor
        Control matrix ``B``.
    control_mode : {"additive", "bilinear"}
        How controls enter the dynamics.
    latent_dim : int
        Width of the latent state.
    coupling : Tensor or None
        Bilinear matrices ``N``, required when ``control_mode="bilinear"``.
    parameterization : Parameterization
        Parameterization of the generator.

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

    def _van_loan_step(
        state: Tensor,
        dt: Tensor,
        u: Tensor,
        *,
        generator: Tensor,
    ) -> Tensor:
        """Advance latent states under one generator.

        Parameters
        ----------
        state : Tensor
            Latent states.
        dt : Tensor
            Length of the interval.
        u : Tensor
            Control, constant over the interval.
        generator : Tensor
            Generator ``L``.

        Returns
        -------
        Tensor
            Latent states after ``dt``.
        """
        return advance_van_loan(
            state,
            dt,
            u,
            generator=generator,
            control_matrix=control_matrix,
            latent_dim=latent_dim,
        )

    if parameterization == "auxiliary_spectral":
        return advance_auxiliary_controlled(
            z,
            delta_t,
            control,
            generator=generator,
            control_mode=control_mode,
            latent_dim=latent_dim,
            coupling=coupling,
            advance_van_loan=_van_loan_step,
        )

    if control_mode == "additive":
        return _van_loan_step(z, delta_t, control, generator=generator)

    if coupling is None:
        msg = "bilinear coupling tensor is required for bilinear advance"
        raise ValueError(msg)

    if control.ndim == 1:
        l_eff = effective_bilinear_matrix(generator, control, coupling)
        return _van_loan_step(z, delta_t, control, generator=l_eff)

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
                generator,
                control[node_idx],
                coupling,
            )
            node_z = z[..., node_idx : node_idx + 1, :]
            node_u = control[node_idx]
            node_next = _van_loan_step(
                node_z,
                delta_t,
                node_u,
                generator=l_eff,
            )
            advanced[..., node_idx : node_idx + 1, :] = node_next
        return advanced

    msg = (
        "control input must have shape (control_dim,) or "
        f"(num_nodes, control_dim), got {tuple(control.shape)}"
    )
    raise ValueError(msg)


def advance_interval(
    z: Tensor,
    delta_t: float | Tensor | None,
    control: Tensor | None,
    *,
    latent_dim: int,
    control_dim: int,
    control_mode: ControlMode,
    parameterization: Parameterization,
    generator: Tensor,
    control_matrix: Tensor | None = None,
    coupling: Tensor | None = None,
) -> Tensor:
    """Advance latent states over an interval, with or without control.

    Parameters
    ----------
    z : Tensor
        Latent states with shape ``(..., latent_dim)``.
    delta_t : float, Tensor, or None
        Length of the interval, required. ``0`` returns ``z``; ``control`` must then be
        ``None``.
    control : Tensor or None
        Control, constant over the interval. Required when ``control_dim > 0``.
    latent_dim : int
        Width of the latent state.
    control_dim : int
        Number of control inputs. ``0`` means no control.
    control_mode : {"additive", "bilinear"}
        How controls enter the dynamics.
    parameterization : Parameterization
        Parameterization of the generator.
    generator : Tensor
        ``L``, or ``L(z)`` for ``"auxiliary_spectral"``.
    control_matrix : Tensor or None, optional
        Control matrix ``B``, required when ``control_dim > 0``.
    coupling : Tensor or None, optional
        Bilinear matrices ``N``, required when ``control_mode="bilinear"``.

    Returns
    -------
    Tensor
        Latent states after ``delta_t``, with the shape of ``z``.

    Raises
    ------
    ValueError
        If ``delta_t`` is ``None``, the last dimension of ``z`` is not ``latent_dim``,
        or ``control`` is missing or has the wrong shape.
    """
    if delta_t is None:
        msg = "delta_t is required for ContinuousKoopmanOperator.advance"
        raise ValueError(msg)
    if z.shape[-1] != latent_dim:
        msg = f"Expected trailing dimension {latent_dim}, got shape {tuple(z.shape)}"
        raise ValueError(msg)

    delta = torch.as_tensor(delta_t, dtype=z.dtype, device=z.device)
    if float(delta) == 0.0:
        if control is not None and control_dim > 0:
            msg = "control input is ignored when delta_t is zero"
            raise ValueError(msg)
        return z

    if control_dim == 0:
        if control is not None:
            msg = "control input provided to an uncontrolled operator"
            raise ValueError(msg)
        if parameterization == "auxiliary_spectral":
            return advance_auxiliary_uncontrolled(z, generator, delta)
        return advance_uncontrolled_fixed(z, generator, delta)

    if control is None:
        msg = "control input is required when control_dim > 0"
        raise ValueError(msg)
    if control_matrix is None:
        msg = "control_matrix is required when control_dim > 0"
        raise ValueError(msg)

    return advance_controlled(
        z,
        delta,
        control,
        generator=generator,
        control_matrix=control_matrix,
        control_mode=control_mode,
        latent_dim=latent_dim,
        coupling=coupling,
        parameterization=parameterization,
    )


def subtract_additive_control_offset(
    z: Tensor,
    delta_t: Tensor,
    control: Tensor,
    *,
    generator: Tensor,
    control_matrix: Tensor,
    latent_dim: int,
) -> Tensor:
    """Subtract the effect of the control from a state.

    Parameters
    ----------
    z : Tensor
        Latent states at the end of the interval.
    delta_t : Tensor
        Length of the interval.
    control : Tensor
        Control applied during the interval.
    generator : Tensor
        Generator ``L``.
    control_matrix : Tensor
        Control matrix ``B``.
    latent_dim : int
        Width of the latent state.

    Returns
    -------
    Tensor
        State that the uncontrolled dynamics would have reached.
    """
    _, phi12 = van_loan_factors(generator, control_matrix, delta_t)
    if control.ndim == 1:
        offset = control @ phi12.T
        if z.ndim > 1:
            offset = broadcast_control_term(z, offset, latent_dim=latent_dim)
        return z - offset
    return z - control @ phi12.T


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
    """Recover the state before a step with bilinear control.

    Parameters
    ----------
    z : Tensor
        Latent states at the end of the interval.
    delta_t : Tensor
        Length of the interval.
    control : Tensor
        Control applied during the interval.
    generator : Tensor
        Generator ``L``, without the bilinear terms.
    control_matrix : Tensor
        Control matrix ``B``.
    coupling : Tensor
        Bilinear matrices ``N``.
    latent_dim : int
        Width of the latent state.

    Returns
    -------
    Tensor
        Latent states at the start of the interval.

    Raises
    ------
    ValueError
        If ``control`` is not one- or two-dimensional, or if inputs per node do not
        match the nodes of ``z``.
    """

    def _invert_one(state: Tensor, u: Tensor, effective: Tensor) -> Tensor:
        """Recover the state before a step under one generator.

        Parameters
        ----------
        state : Tensor
            Latent states at the end of the interval.
        u : Tensor
            Control applied during the interval.
        effective : Tensor
            Generator ``L + sum_i u_i N_i``.

        Returns
        -------
        Tensor
            Latent states at the start of the interval.
        """
        phi11, phi12 = van_loan_factors(effective, control_matrix, delta_t)
        if u.ndim == 1:
            offset = u @ phi12.T
            if state.ndim > 1:
                offset = broadcast_control_term(state, offset, latent_dim=latent_dim)
            adjusted = state - offset
        else:
            adjusted = state - u @ phi12.T
        try:
            inverse_phi = torch.linalg.inv(phi11)
        except RuntimeError:
            inverse_phi = torch.linalg.pinv(phi11)
        return adjusted @ inverse_phi.T

    if control.ndim == 1:
        l_eff = effective_bilinear_matrix(generator, control, coupling)
        return _invert_one(z, control, l_eff)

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
                generator,
                control[node_idx],
                coupling,
            )
            recovered[..., node_idx : node_idx + 1, :] = _invert_one(
                z[..., node_idx : node_idx + 1, :],
                control[node_idx],
                l_eff,
            )
        return recovered

    msg = (
        "control input must have shape (control_dim,) or "
        f"(num_nodes, control_dim), got {tuple(control.shape)}"
    )
    raise ValueError(msg)


def inverse_advance_interval(
    z: Tensor,
    delta_t: float | Tensor | None,
    control: Tensor | None,
    *,
    latent_dim: int,
    control_dim: int,
    control_mode: ControlMode,
    parameterization: Parameterization,
    generator: Tensor,
    control_matrix: Tensor | None = None,
    coupling: Tensor | None = None,
) -> Tensor:
    """Recover the state at the start of an interval, with or without control.

    Parameters
    ----------
    z : Tensor
        Latent states at the end of the interval.
    delta_t : float, Tensor, or None
        Length of the interval, required.
    control : Tensor or None
        Control applied during the interval. Required when ``control_dim > 0``.
    latent_dim : int
        Width of the latent state.
    control_dim : int
        Number of control inputs. ``0`` means no control.
    control_mode : {"additive", "bilinear"}
        How controls enter the dynamics.
    parameterization : Parameterization
        Parameterization of the generator.
    generator : Tensor
        ``L``, or ``L(z)`` for ``"auxiliary_spectral"``.
    control_matrix : Tensor or None, optional
        Control matrix ``B``, required when ``control_dim > 0``.
    coupling : Tensor or None, optional
        Bilinear matrices ``N``, required when ``control_mode="bilinear"``.

    Returns
    -------
    Tensor
        Latent states at the start of the interval.

    Raises
    ------
    ValueError
        If ``delta_t`` is ``None``, or ``control`` is missing.
    """
    if delta_t is None:
        msg = "delta_t is required for ContinuousKoopmanOperator.inverse_advance"
        raise ValueError(msg)
    if control_dim > 0 and control is None:
        msg = "control input is required when control_dim > 0"
        raise ValueError(msg)

    delta = torch.as_tensor(delta_t, dtype=z.dtype, device=z.device)
    if parameterization == "auxiliary_spectral":
        return inverse_advance_auxiliary(
            z,
            delta,
            control,
            generator=generator,
            control_dim=control_dim,
            control_mode=control_mode,
            latent_dim=latent_dim,
            control_matrix=control_matrix,
            coupling=coupling,
        )

    adjusted = z
    if control_dim > 0:
        assert control is not None
        if control_matrix is None:
            msg = "control_matrix is required when control_dim > 0"
            raise ValueError(msg)
        if control_mode == "bilinear":
            if coupling is None:
                msg = "bilinear coupling tensor is required for bilinear inverse"
                raise ValueError(msg)
            return inverse_advance_bilinear(
                z,
                delta,
                control,
                generator=generator,
                control_matrix=control_matrix,
                coupling=coupling,
                latent_dim=latent_dim,
            )

        adjusted = subtract_additive_control_offset(
            z,
            delta,
            control,
            generator=generator,
            control_matrix=control_matrix,
            latent_dim=latent_dim,
        )

    return advance_uncontrolled_fixed(adjusted, generator, -delta)
