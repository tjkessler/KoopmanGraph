"""Additive and bilinear control terms shared by all operators."""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Literal

import torch
from torch import Tensor, nn

from koopman_graph.operators._cache import MatrixCache

ControlMode = Literal["additive", "bilinear"]

_LOW_RANK_INIT_STD = 0.1


def validate_control_mode(
    *,
    control_dim: int,
    control_mode: ControlMode,
    bilinear_rank: int | None,
    latent_dim: int,
) -> None:
    """Check that the control settings of an operator are consistent.

    Parameters
    ----------
    control_dim : int
        Number of control inputs. ``0`` means no control.
    control_mode : {"additive", "bilinear"}
        How controls enter the step.
    bilinear_rank : int or None
        Rank of the bilinear matrices ``N_i``, or ``None`` for full matrices.
    latent_dim : int
        Width of the latent state.

    Raises
    ------
    ValueError
        If the settings contradict each other.
    """
    if control_mode not in {"additive", "bilinear"}:
        msg = f"control_mode must be 'additive' or 'bilinear', got {control_mode!r}"
        raise ValueError(msg)
    if control_mode == "bilinear" and control_dim <= 0:
        msg = "control_mode='bilinear' requires control_dim > 0"
        raise ValueError(msg)
    if control_mode == "additive" and bilinear_rank is not None:
        msg = "bilinear_rank requires control_mode='bilinear'"
        raise ValueError(msg)
    if bilinear_rank is not None:
        if bilinear_rank < 1:
            msg = f"bilinear_rank must be >= 1, got {bilinear_rank}"
            raise ValueError(msg)
        if bilinear_rank > latent_dim:
            msg = (
                f"bilinear_rank ({bilinear_rank}) cannot exceed "
                f"latent_dim ({latent_dim})"
            )
            raise ValueError(msg)


def broadcast_control_term(
    z: Tensor,
    control_term: Tensor,
    *,
    latent_dim: int,
) -> Tensor:
    """Expand a control term shared by all nodes to the shape of ``z``.

    Parameters
    ----------
    z : Tensor
        Latent states with shape ``(..., latent_dim)``.
    control_term : Tensor
        Term with shape ``(latent_dim,)``.
    latent_dim : int
        Width of the latent state.

    Returns
    -------
    Tensor
        Term with the shape of ``z``.
    """
    view_shape = (1,) * (z.ndim - 1) + (latent_dim,)
    return control_term.view(view_shape).expand_as(z)


def map_control_term(
    u: Tensor,
    control_matrix: Tensor | None,
    *,
    control_dim: int,
    num_nodes: int | None = None,
) -> Tensor:
    """Return the additive control term ``u @ B``.

    Parameters
    ----------
    u : Tensor
        Control with shape ``(control_dim,)`` for all nodes, or
        ``(num_nodes, control_dim)`` per node.
    control_matrix : Tensor or None
        Control matrix ``B`` with shape ``(control_dim, latent_dim)``, or ``None``
        without control.
    control_dim : int
        Number of control inputs.
    num_nodes : int or None, optional
        Number of nodes, used to check a per-node ``u``.

    Returns
    -------
    Tensor
        Offset with shape ``(latent_dim,)`` or ``(num_nodes, latent_dim)``.

    Raises
    ------
    ValueError
        If ``control_dim`` is zero, ``control_matrix`` is missing, or ``u`` has the
        wrong shape.
    """
    if control_dim == 0:
        msg = "control_term requires control_dim > 0"
        raise ValueError(msg)
    if control_matrix is None:
        msg = "control_term requires a control matrix B when control_dim > 0"
        raise ValueError(msg)
    if u.ndim == 1:
        if u.shape[0] != control_dim:
            msg = (
                f"Expected global control shape ({control_dim},), got {tuple(u.shape)}"
            )
            raise ValueError(msg)
        return u @ control_matrix
    if u.ndim == 2:
        if u.shape[1] != control_dim:
            msg = (
                f"Expected per-node control shape (num_nodes, {control_dim}), "
                f"got {tuple(u.shape)}"
            )
            raise ValueError(msg)
        if num_nodes is not None and u.shape[0] != num_nodes:
            msg = f"Per-node control has {u.shape[0]} rows, expected {num_nodes}"
            raise ValueError(msg)
        return u @ control_matrix
    msg = (
        "control input must have shape (control_dim,) for global control "
        f"or (num_nodes, control_dim) for per-node control, got {tuple(u.shape)}"
    )
    raise ValueError(msg)


def write_dense_operator_parameters(
    dense_param: Tensor,
    matrix: Tensor,
    *,
    control_dim: int,
    latent_dim: int,
    control_mode: ControlMode,
    bilinear_rank: int | None,
    control_parameter: Tensor | None = None,
    bilinear_parameter: Tensor | None = None,
    control_matrix: Tensor | None = None,
    bilinear_matrices: Tensor | None = None,
    matrix_label: str = "matrix",
) -> None:
    """Overwrite a dense operator, and its control matrices if there are any.

    Parameters
    ----------
    dense_param : Tensor
        Parameter that stores ``K`` or ``L``.
    matrix : Tensor
        New value with shape ``(latent_dim, latent_dim)``.
    control_dim : int
        Number of control inputs. ``0`` means no control.
    latent_dim : int
        Width of the latent state.
    control_mode : {"additive", "bilinear"}
        How controls enter the step.
    bilinear_rank : int or None
        Rank of the bilinear matrices, or ``None`` for full matrices.
    control_parameter : Tensor or None, optional
        Parameter that stores ``B``. Required when ``control_dim > 0``.
    bilinear_parameter : Tensor or None, optional
        Parameter that stores the full matrices ``N``.
    control_matrix : Tensor or None, optional
        New ``B`` with shape ``(control_dim, latent_dim)``. Required when
        ``control_dim > 0``.
    bilinear_matrices : Tensor or None, optional
        New ``N`` with shape ``(control_dim, latent_dim, latent_dim)``. Required when
        ``control_mode="bilinear"`` and ``bilinear_rank`` is ``None``.
    matrix_label : str, optional
        Name of ``matrix`` in error messages. Default is ``"matrix"``.

    Raises
    ------
    ValueError
        If a shape is wrong, a control argument is missing or not applicable, or
        ``control_mode="bilinear"`` is used with a ``bilinear_rank``. Low-rank factors
        cannot be overwritten.
    """
    if matrix.shape != (latent_dim, latent_dim):
        msg = (
            f"Expected {matrix_label} shape ({latent_dim}, {latent_dim}), "
            f"got {tuple(matrix.shape)}"
        )
        raise ValueError(msg)

    # Check everything before the first write, so an error changes nothing.
    writes = [(dense_param, matrix)]
    if control_dim > 0:
        if control_parameter is None:
            msg = "control_parameter is required when control_dim > 0"
            raise ValueError(msg)
        if control_matrix is None:
            msg = "control_matrix is required when control_dim > 0"
            raise ValueError(msg)
        expected = (control_dim, latent_dim)
        if control_matrix.shape != expected:
            msg = (
                f"Expected control_matrix shape {expected}, "
                f"got {tuple(control_matrix.shape)}"
            )
            raise ValueError(msg)
        writes.append((control_parameter, control_matrix))
        if control_mode == "bilinear":
            if bilinear_rank is not None:
                msg = (
                    "set_dense_matrix bilinear_matrices writeback "
                    "requires bilinear_rank=None (full-rank N)"
                )
                raise ValueError(msg)
            if bilinear_matrices is None:
                msg = "bilinear_matrices is required when control_mode='bilinear'"
                raise ValueError(msg)
            if bilinear_parameter is None:
                msg = "bilinear_parameter is required when control_mode='bilinear'"
                raise ValueError(msg)
            expected_n = (control_dim, latent_dim, latent_dim)
            if bilinear_matrices.shape != expected_n:
                msg = (
                    f"Expected bilinear_matrices shape {expected_n}, "
                    f"got {tuple(bilinear_matrices.shape)}"
                )
                raise ValueError(msg)
            writes.append((bilinear_parameter, bilinear_matrices))
        elif bilinear_matrices is not None:
            msg = "bilinear_matrices provided to an additive-control operator"
            raise ValueError(msg)
    elif control_matrix is not None or bilinear_matrices is not None:
        msg = "control_matrix provided to an uncontrolled operator"
        raise ValueError(msg)
    with torch.no_grad():
        for parameter, value in writes:
            parameter.copy_(value.to(device=parameter.device, dtype=parameter.dtype))


def allocate_bilinear_parameters(
    module: nn.Module,
    *,
    control_dim: int,
    latent_dim: int,
    bilinear_rank: int | None,
) -> None:
    """Create the parameters of the bilinear matrices on ``module``.

    Without ``bilinear_rank`` this is ``N`` with shape
    ``(control_dim, latent_dim, latent_dim)``. With it, ``P`` and ``Q`` with shape
    ``(control_dim, latent_dim, bilinear_rank)`` give ``N_i = P_i Q_i^T``. The values
    are not set; call :func:`reset_bilinear_parameters` next.

    Parameters
    ----------
    module : nn.Module
        Operator that will own the parameters.
    control_dim : int
        Number of control inputs.
    latent_dim : int
        Width of the latent state.
    bilinear_rank : int or None
        Rank of the factors, or ``None`` for full matrices.
    """
    if bilinear_rank is None:
        module.register_parameter(
            "N",
            nn.Parameter(torch.empty(control_dim, latent_dim, latent_dim)),
        )
    else:
        module.register_parameter(
            "P",
            nn.Parameter(torch.empty(control_dim, latent_dim, bilinear_rank)),
        )
        module.register_parameter(
            "Q",
            nn.Parameter(torch.empty(control_dim, latent_dim, bilinear_rank)),
        )


def reset_bilinear_parameters(module: nn.Module) -> None:
    """Reset the bilinear parameters of ``module`` so that every ``N_i`` is zero.

    Of the low-rank factors only ``P`` is set to zero. ``Q`` starts small and random,
    because two zero factors would never receive a gradient.

    Parameters
    ----------
    module : nn.Module
        Operator that may own ``N``, or ``P`` and ``Q``.
    """
    bilinear_n = getattr(module, "N", None)
    if isinstance(bilinear_n, nn.Parameter):
        nn.init.zeros_(bilinear_n)
        return
    bilinear_p = getattr(module, "P", None)
    bilinear_q = getattr(module, "Q", None)
    if isinstance(bilinear_p, nn.Parameter) and isinstance(bilinear_q, nn.Parameter):
        nn.init.zeros_(bilinear_p)
        nn.init.normal_(bilinear_q, std=_LOW_RANK_INIT_STD)


def bilinear_coupling_tensor(module: nn.Module) -> Tensor:
    """Return the bilinear matrices ``N`` with shape ``(control_dim, d, d)``.

    Low-rank factors are multiplied out. The product is reused until ``P`` or ``Q``
    changes.

    Parameters
    ----------
    module : nn.Module
        Operator that owns ``N``, or ``P`` and ``Q``.

    Returns
    -------
    Tensor
        Matrices with shape ``(control_dim, latent_dim, latent_dim)``.

    Raises
    ------
    AttributeError
        If ``module`` has no bilinear parameters.
    """
    bilinear_n = getattr(module, "N", None)
    if isinstance(bilinear_n, Tensor):
        return bilinear_n
    bilinear_p = getattr(module, "P", None)
    bilinear_q = getattr(module, "Q", None)
    if isinstance(bilinear_p, Tensor) and isinstance(bilinear_q, Tensor):
        cache = module.__dict__.setdefault("_bilinear_coupling_cache", MatrixCache())
        cached = cache.get((bilinear_p, bilinear_q))
        if cached is not None:
            return cached
        # N_i = P_i @ Q_i.T  →  (D, R) @ (R, D) = (D, D)
        coupling = torch.einsum("cdr,cer->cde", bilinear_p, bilinear_q)
        return cache.put(coupling, (bilinear_p, bilinear_q))
    msg = f"{type(module).__name__} has no bilinear factors (N or P/Q)"
    raise AttributeError(msg)


def bilinear_state_control_term(
    z: Tensor,
    control: Tensor,
    coupling: Tensor,
) -> Tensor:
    """Return the bilinear control term ``sum_i u[..., i] * (z @ N_i.T)``.

    Parameters
    ----------
    z : Tensor
        Latent states with shape ``(..., latent_dim)``.
    control : Tensor
        Control with shape ``(control_dim,)`` for all nodes, or
        ``(num_nodes, control_dim)``, whose rows match the nodes of ``z``.
    coupling : Tensor
        Bilinear matrices ``N`` with shape ``(control_dim, latent_dim, latent_dim)``.

    Returns
    -------
    Tensor
        Term with the shape of ``z``.

    Raises
    ------
    ValueError
        If the shape of ``control`` does not fit ``z``.
    """
    if control.ndim == 1:
        # sum_c u_c * (z @ N_c.T) = einsum('c,...d,ced->...e', u, z, N)
        return torch.einsum("c,...d,ced->...e", control, z, coupling)

    if control.ndim == 2:
        if z.ndim < 2:
            msg = (
                "per-node bilinear control requires z with a node axis, "
                f"got shape {tuple(z.shape)}"
            )
            raise ValueError(msg)
        if control.shape[0] != z.shape[-2]:
            msg = (
                f"Per-node control has {control.shape[0]} rows, expected {z.shape[-2]}"
            )
            raise ValueError(msg)
        # Nodes along the last batch axis of z.
        return torch.einsum("nc,...nd,ced->...ne", control, z, coupling)

    msg = (
        "control input must have shape (control_dim,) for global control "
        f"or (num_nodes, control_dim) for per-node control, got {tuple(control.shape)}"
    )
    raise ValueError(msg)


def effective_bilinear_matrix(
    base: Tensor,
    control: Tensor,
    coupling: Tensor,
) -> Tensor:
    """Return ``base + sum_i u_i N_i`` for a control that acts on all nodes.

    Parameters
    ----------
    base : Tensor
        Matrix ``K`` or ``L`` with shape ``(d, d)``.
    control : Tensor
        Control with shape ``(control_dim,)``.
    coupling : Tensor
        Bilinear matrices with shape ``(control_dim, d, d)``.

    Returns
    -------
    Tensor
        Matrix with shape ``(d, d)``.

    Raises
    ------
    ValueError
        If ``control`` is not a vector.
    """
    if control.ndim != 1:
        msg = (
            "effective_bilinear_matrix requires global control with shape "
            f"(control_dim,), got {tuple(control.shape)}"
        )
        raise ValueError(msg)
    return base + torch.einsum("c,cde->de", control, coupling)


def per_node_effective_bilinear_matrices(
    base: Tensor,
    control: Tensor,
    coupling: Tensor,
) -> Tensor:
    """Return ``base + sum_c u[n, c] N_c`` for every node ``n``.

    Parameters
    ----------
    base : Tensor
        Matrix ``K`` or ``L`` with shape ``(d, d)``.
    control : Tensor
        Control with shape ``(num_nodes, control_dim)``.
    coupling : Tensor
        Bilinear matrices with shape ``(control_dim, d, d)``.

    Returns
    -------
    Tensor
        Matrices with shape ``(num_nodes, d, d)``.

    Raises
    ------
    ValueError
        If ``control`` does not have two dimensions.
    """
    if control.ndim != 2:
        msg = (
            "per_node_effective_bilinear_matrices requires per-node control "
            f"with shape (num_nodes, control_dim), got {tuple(control.shape)}"
        )
        raise ValueError(msg)
    return base + torch.einsum("nc,cde->nde", control, coupling)


def all_or_nothing(method: Callable[..., None]) -> Callable[..., None]:
    """Undo the writes of a method that raises an error halfway.

    Parameters
    ----------
    method : callable
        Method of a module that overwrites its parameters.

    Returns
    -------
    callable
        Method that leaves all parameters as they were if it raises.
    """

    @functools.wraps(method)
    def wrapped(self: nn.Module, *args: object, **kwargs: object) -> None:
        """Call the method, and restore the parameters after an error.

        Parameters
        ----------
        self : nn.Module
            The module.
        *args, **kwargs
            Arguments of the method.
        """
        before = [(p, p.detach().clone()) for p in self.parameters()]
        try:
            method(self, *args, **kwargs)
        except Exception:
            with torch.no_grad():
                for parameter, value in before:
                    parameter.copy_(value)
            raise

    return wrapped
