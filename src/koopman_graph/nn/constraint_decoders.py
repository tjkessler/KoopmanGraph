"""Decoders whose output satisfies a constraint in every forecast.

Each class wraps another decoder and corrects its output.
:class:`~koopman_graph.nn.MassConservingDecoder` fixes the sum over all nodes,
:class:`~koopman_graph.nn.LinearConservingDecoder` enforces linear equations ``C x =
c``, and :class:`~koopman_graph.nn.PositivityDecoder` keeps values positive.
Conservation in the latent space, for example with a symplectic operator
(``Greydanus2019HNN``), does not carry over to the decoded values, which is why the
correction is applied here.

The corrections are differentiable, so a model with such a decoder can be trained with
``fit``. It cannot be saved as a checkpoint. The sum over nodes refers to one graph, so
do not use ``fit(..., batch_graphs=True)``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Literal

import torch
from torch import Tensor, nn

from koopman_graph import _linalg

DEFAULT_CONSERVATION_ATOL = 1e-6
_DECODER_ATTRIBUTES = (
    "latent_dim",
    "hidden_channels",
    "out_channels",
    "num_layers",
    "activation_name",
)

MassMethod = Literal["softmax", "affine"]
PositivityMethod = Literal["softplus", "exp"]

__all__ = [
    "DEFAULT_CONSERVATION_ATOL",
    "LinearConservingDecoder",
    "MassConservingDecoder",
    "MassMethod",
    "PositivityDecoder",
    "PositivityMethod",
    "project_linear_conservation",
]


def _as_channel_index(channels: Sequence[int], *, n_features: int) -> tuple[int, ...]:
    """Check the indices of the constrained features.

    Parameters
    ----------
    channels : sequence of int
        Indices of the features.
    n_features : int
        Number of features per node.

    Returns
    -------
    tuple of int
        The indices.

    Raises
    ------
    ValueError
        If an index is repeated or out of range.
    """
    if len(channels) < 1:
        raise ValueError("channels must be a non-empty sequence of ints")
    resolved: list[int] = []
    seen: set[int] = set()
    for raw in channels:
        if isinstance(raw, bool) or not isinstance(raw, int):
            raise ValueError(f"channel indices must be ints, got {raw!r}")
        if int(raw) < 0 or int(raw) >= int(n_features):
            msg = (
                f"channel {raw} is outside [0, {n_features}), "
                f"got channels={tuple(channels)}"
            )
            raise ValueError(msg)
        if int(raw) in seen:
            raise ValueError(f"channels must be unique, got {tuple(channels)}")
        seen.add(int(raw))
        resolved.append(int(raw))
    return tuple(resolved)


def _require_decoded_table(name: str, value: Tensor) -> None:
    """Raise an error unless decoded features are a finite real matrix.

    Parameters
    ----------
    name : str
        Name used in the error message.
    value : Tensor
        Decoded features ``(N, d)``.

    Raises
    ------
    TypeError
        If ``value`` is not a tensor.
    ValueError
        If the shape or type is wrong, or a value is not finite.
    """
    if not isinstance(value, Tensor):
        raise TypeError(f"{name} must be a Tensor, got {type(value).__name__}")
    if value.is_complex():
        raise ValueError(f"{name} must be real")
    if not value.is_floating_point():
        raise ValueError(f"{name} must be a floating-point tensor")
    if value.ndim != 2 or int(value.shape[0]) < 1 or int(value.shape[1]) < 1:
        raise ValueError(
            f"{name} must have shape (n_nodes, n_features) with both "
            f"axes >= 1, got {tuple(value.shape)}"
        )
    if not bool(torch.isfinite(value).all().item()):
        raise ValueError(f"{name} must be finite")


def _call_inner(
    decoder: nn.Module,
    z: Tensor,
    edge_index: Tensor,
    edge_weight: Tensor | None,
) -> Tensor:
    """Run the wrapped decoder.

    Parameters
    ----------
    decoder : nn.Module
        The wrapped decoder.
    z : Tensor
        Latent coordinates ``(N, latent_dim)``.
    edge_index : Tensor
        Edges ``(2, E)``.
    edge_weight : Tensor or None
        Edge weights.

    Returns
    -------
    Tensor
        Decoded features ``(N, d)``.
    """
    decoded = decoder(z, edge_index, edge_weight)
    _require_decoded_table("decoded", decoded)
    return decoded


def project_linear_conservation(
    values: Tensor,
    constraint: Tensor,
    target: Tensor,
) -> Tensor:
    """Return the closest vector that satisfies :math:`C x = c_0`.

    Parameters
    ----------
    values : Tensor
        Values with shape ``(N,)``.
    constraint : Tensor
        Matrix ``C`` with shape ``(n_eq, N)`` and independent rows.
    target : Tensor
        Right-hand side ``c_0`` with shape ``(n_eq,)``.

    Returns
    -------
    Tensor
        Corrected values with shape ``(N,)``.

    Raises
    ------
    ValueError
        If shapes do not match, a value is not finite, or the rows of ``C`` are linearly
        dependent.
    """
    _require_decoded_table("values", values.unsqueeze(-1))
    if constraint.ndim != 2 or int(constraint.shape[1]) != int(values.shape[0]):
        msg = (
            "constraint must have shape (n_eq, n_nodes), "
            f"got {tuple(constraint.shape)} for n_nodes={int(values.shape[0])}"
        )
        raise ValueError(msg)
    if target.ndim != 1 or int(target.shape[0]) != int(constraint.shape[0]):
        msg = (
            "target must have shape (n_eq,), "
            f"got {tuple(target.shape)} for n_eq={int(constraint.shape[0])}"
        )
        raise ValueError(msg)
    if int(constraint.shape[0]) < 1:
        raise ValueError("constraint must have at least one equation")
    if not bool(torch.isfinite(constraint).all().item()) or not bool(
        torch.isfinite(target).all().item()
    ):
        raise ValueError("constraint and target must be finite")
    working = _linalg.on_solver_device(values).to(dtype=torch.float64)
    matrix = constraint.to(dtype=torch.float64, device=working.device)
    rhs = target.to(dtype=torch.float64, device=working.device)
    residual = matrix @ working - rhs
    # Solve (C C^T) λ = C x − c_0, then x ← x − C^T λ. ``lstsq`` on the wide
    # matrix C depends on the driver: on Linux CPUs it can leave a large
    # residual in later rows while the first equation looks exact.
    gram = matrix @ matrix.T
    try:
        multiplier = torch.linalg.solve(gram, residual)
    except torch.linalg.LinAlgError as exc:
        msg = (
            "constraint must have full row rank so Cx = c0 is a "
            "well-posed affine section, "
            f"got C with shape {tuple(matrix.shape)}"
        )
        raise ValueError(msg) from exc
    delta = matrix.T @ multiplier
    # Two steps, so that no step of the backward pass asks a GPU for float64.
    return (working - delta).to(dtype=values.dtype).to(device=values.device)


class _ConstraintHead(nn.Module):
    """Base class: a wrapped decoder and the features to constrain.

    Parameters
    ----------
    decoder : nn.Module
        The wrapped decoder.
    channels : sequence of int
        Indices of the features to constrain. Checked in the first call.
    """

    def __init__(self, decoder: nn.Module, channels: Sequence[int]) -> None:
        """Store the wrapped decoder and the feature indices.

        Parameters
        ----------
        decoder : nn.Module
            The wrapped decoder.
        channels : sequence of int
            Indices of the features to constrain.

        Raises
        ------
        TypeError
            If ``decoder`` is not an ``nn.Module``.
        ValueError
            If ``channels`` is empty.
        """
        super().__init__()
        if not isinstance(decoder, nn.Module):
            raise TypeError(
                f"decoder must be an nn.Module, got {type(decoder).__name__}"
            )
        if len(channels) < 1:
            raise ValueError("channels must be a non-empty sequence of ints")
        self.decoder = decoder
        self._requested_channels = tuple(channels)
        # GraphKoopmanModel reads the widths of the decoder from these attributes.
        for name in _DECODER_ATTRIBUTES:
            if hasattr(decoder, name):
                setattr(self, name, getattr(decoder, name))

    def _resolved_channels(self, decoded: Tensor) -> tuple[int, ...]:
        """Check the feature indices against decoded features.

        Parameters
        ----------
        decoded : Tensor
            Output ``(N, d)`` of the wrapped decoder.

        Returns
        -------
        tuple of int
            The indices.
        """
        return _as_channel_index(
            self._requested_channels,
            n_features=int(decoded.shape[1]),
        )


class MassConservingDecoder(_ConstraintHead):
    """Decoder that fixes the sum of a feature over all nodes.

    ``"affine"`` adds the same amount to every node. ``"softmax"`` also keeps all values
    positive, but changes them more. Other features are left alone.

    Parameters
    ----------
    decoder : nn.Module
        The wrapped decoder.
    channels : sequence of int
        Indices of the features to constrain.
    mass : float
        The sum, in the unit of the feature.
    method : {"softmax", "affine"}, optional
        How to correct. Default is ``"affine"``.
    """

    def __init__(
        self,
        decoder: nn.Module,
        *,
        channels: Sequence[int],
        mass: float,
        method: MassMethod = "affine",
    ) -> None:
        """Wrap a decoder.

        Parameters
        ----------
        decoder : nn.Module
            The wrapped decoder.
        channels : sequence of int
            Indices of the features to constrain.
        mass : float
            The sum over all nodes.
        method : {"softmax", "affine"}, optional
            How to correct. Default is ``"affine"``.

        Raises
        ------
        ValueError
            If ``mass`` or ``method`` is invalid.
        """
        super().__init__(decoder, channels)
        if not isinstance(mass, int | float) or isinstance(mass, bool):
            raise ValueError(f"mass must be a finite float, got {mass!r}")
        if not torch.isfinite(torch.tensor(float(mass))):
            raise ValueError(f"mass must be finite, got {mass!r}")
        if method not in {"softmax", "affine"}:
            raise ValueError(f"method must be 'softmax' or 'affine', got {method!r}")
        if method == "softmax" and float(mass) <= 0.0:
            raise ValueError(f"softmax mass must be > 0, got {mass}")
        self.mass = float(mass)
        self.method: MassMethod = method

    def project(self, decoded: Tensor) -> Tensor:
        """Correct decoded features.

        Parameters
        ----------
        decoded : Tensor
            Features ``(N, d)``.

        Returns
        -------
        Tensor
            Corrected features with the same shape.
        """
        _require_decoded_table("decoded", decoded)
        channels = self._resolved_channels(decoded)
        out = decoded.clone()
        ones = torch.ones(
            1,
            int(decoded.shape[0]),
            dtype=torch.float64,
        )
        target = torch.tensor([self.mass], dtype=torch.float64)
        for channel in channels:
            column = decoded[:, channel]
            if self.method == "softmax":
                weights = torch.softmax(
                    _linalg.on_solver_device(column).to(dtype=torch.float64), dim=0
                )
                out[:, channel] = (
                    (weights * self.mass)
                    .to(dtype=decoded.dtype)
                    .to(device=decoded.device)
                )
            else:
                out[:, channel] = project_linear_conservation(column, ones, target)
        return out

    def forward(
        self,
        z: Tensor,
        edge_index: Tensor,
        edge_weight: Tensor | None = None,
    ) -> Tensor:
        """Decode and correct.

        Parameters
        ----------
        z : Tensor
            Latent coordinates ``(N, latent_dim)``.
        edge_index : Tensor
            Edges ``(2, E)``.
        edge_weight : Tensor or None, optional
            Edge weights.

        Returns
        -------
        Tensor
            Features ``(N, d)`` that satisfy the constraint.
        """
        return self.project(_call_inner(self.decoder, z, edge_index, edge_weight))


class PositivityDecoder(_ConstraintHead):
    """Decoder that keeps chosen features positive.

    Applies ``softplus`` or ``exp`` to them. Other features are left alone.

    Parameters
    ----------
    decoder : nn.Module
        The wrapped decoder.
    channels : sequence of int
        Indices of the features to constrain.
    method : {"softplus", "exp"}, optional
        Function to apply. Default is ``"softplus"``.
    """

    def __init__(
        self,
        decoder: nn.Module,
        *,
        channels: Sequence[int],
        method: PositivityMethod = "softplus",
    ) -> None:
        """Wrap a decoder.

        Parameters
        ----------
        decoder : nn.Module
            The wrapped decoder.
        channels : sequence of int
            Indices of the features to constrain.
        method : {"softplus", "exp"}, optional
            Function to apply. Default is ``"softplus"``.

        Raises
        ------
        ValueError
            If ``method`` is unknown.
        """
        super().__init__(decoder, channels)
        if method not in {"softplus", "exp"}:
            raise ValueError(f"method must be 'softplus' or 'exp', got {method!r}")
        self.method: PositivityMethod = method

    def project(self, decoded: Tensor) -> Tensor:
        """Apply the function to decoded features.

        Parameters
        ----------
        decoded : Tensor
            Features ``(N, d)``.

        Returns
        -------
        Tensor
            Features with the same shape.
        """
        _require_decoded_table("decoded", decoded)
        channels = self._resolved_channels(decoded)
        out = decoded.clone()
        for channel in channels:
            column = decoded[:, channel]
            if self.method == "exp":
                out[:, channel] = torch.exp(column)
            else:
                out[:, channel] = torch.nn.functional.softplus(column)
        return out

    def forward(
        self,
        z: Tensor,
        edge_index: Tensor,
        edge_weight: Tensor | None = None,
    ) -> Tensor:
        """Decode and apply the function.

        Parameters
        ----------
        z : Tensor
            Latent coordinates ``(N, latent_dim)``.
        edge_index : Tensor
            Edges ``(2, E)``.
        edge_weight : Tensor or None, optional
            Edge weights.

        Returns
        -------
        Tensor
            Features ``(N, d)``, positive where requested.
        """
        return self.project(_call_inner(self.decoder, z, edge_index, edge_weight))


class LinearConservingDecoder(_ConstraintHead):
    """Decoder whose output satisfies :math:`C x = c_0`.

    ``x`` is one feature at all nodes, and the correction is the smallest that satisfies
    the equations. ``C`` has one column per node, so the decoder works only on graphs of
    that size.

    Parameters
    ----------
    decoder : nn.Module
        The wrapped decoder.
    channels : sequence of int
        Indices of the features to constrain, all with the same ``C`` and ``c_0``.
    constraint : Tensor
        Matrix ``C`` with shape ``(n_eq, n_nodes)`` and independent rows.
    target : Tensor
        Right-hand side ``c_0`` with shape ``(n_eq,)``.
    """

    def __init__(
        self,
        decoder: nn.Module,
        *,
        channels: Sequence[int],
        constraint: Tensor,
        target: Tensor,
    ) -> None:
        """Wrap a decoder.

        Parameters
        ----------
        decoder : nn.Module
            The wrapped decoder.
        channels : sequence of int
            Indices of the features to constrain.
        constraint : Tensor
            Matrix ``C`` with shape ``(n_eq, n_nodes)``.
        target : Tensor
            Right-hand side ``c_0`` with shape ``(n_eq,)``.

        Raises
        ------
        TypeError
            If ``constraint`` or ``target`` is not a tensor.
        ValueError
            If the shapes of ``constraint`` and ``target`` are invalid, or if they
            contain values that are not finite.
        """
        super().__init__(decoder, channels)
        if not isinstance(constraint, Tensor) or not isinstance(target, Tensor):
            raise TypeError("constraint and target must be tensors")
        if constraint.ndim != 2 or int(constraint.shape[0]) < 1:
            raise ValueError(
                "constraint must have shape (n_eq, n_nodes) with n_eq >= 1, "
                f"got {tuple(constraint.shape)}"
            )
        if target.ndim != 1 or int(target.shape[0]) != int(constraint.shape[0]):
            raise ValueError(
                "target must have shape (n_eq,), "
                f"got {tuple(target.shape)} for n_eq={int(constraint.shape[0])}"
            )
        if not bool(torch.isfinite(constraint).all().item()) or not bool(
            torch.isfinite(target).all().item()
        ):
            raise ValueError("constraint and target must be finite")
        self.num_nodes = int(constraint.shape[1])
        self.register_buffer("constraint", constraint.detach().to(dtype=torch.float64))
        self.register_buffer("target", target.detach().to(dtype=torch.float64))

    def _apply(self, fn: Callable[..., Tensor], recurse: bool = True) -> nn.Module:
        """Convert the wrapped decoder, and keep the constraint in double precision.

        Apple GPUs have no double precision, and a constraint rounded to single
        precision would no longer be the one that was asked for.

        Parameters
        ----------
        fn : callable
            Conversion that PyTorch applies to every tensor.
        recurse : bool, optional
            Whether to convert the wrapped decoder too. Default is ``True``.

        Returns
        -------
        nn.Module
            This module.
        """
        exact = {name: self._buffers.pop(name) for name in ("constraint", "target")}
        try:
            return super()._apply(fn, recurse)
        finally:
            self._buffers.update(exact)

    def project(self, decoded: Tensor) -> Tensor:
        """Correct decoded features.

        Parameters
        ----------
        decoded : Tensor
            Features ``(N, d)``.

        Returns
        -------
        Tensor
            Corrected features with the same shape.

        Raises
        ------
        ValueError
            If the number of nodes does not match ``C``.
        """
        _require_decoded_table("decoded", decoded)
        if int(decoded.shape[0]) != self.num_nodes:
            msg = (
                "decoded node count must equal constraint columns "
                f"{self.num_nodes}, got {int(decoded.shape[0])}"
            )
            raise ValueError(msg)
        channels = self._resolved_channels(decoded)
        out = decoded.clone()
        for channel in channels:
            out[:, channel] = project_linear_conservation(
                decoded[:, channel],
                self.constraint,
                self.target,
            )
        return out

    def forward(
        self,
        z: Tensor,
        edge_index: Tensor,
        edge_weight: Tensor | None = None,
    ) -> Tensor:
        """Decode and correct.

        Parameters
        ----------
        z : Tensor
            Latent coordinates ``(N, latent_dim)``.
        edge_index : Tensor
            Edges ``(2, E)``.
        edge_weight : Tensor or None, optional
            Edge weights.

        Returns
        -------
        Tensor
            Features ``(N, d)`` that satisfy the constraint.
        """
        return self.project(_call_inner(self.decoder, z, edge_index, edge_weight))
