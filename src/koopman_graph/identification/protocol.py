"""Input and output types of closed-form operator fits."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from torch import Tensor

from koopman_graph.identification.config import IdentificationConfig

__all__ = [
    "IdentificationBackend",
    "LatentPairs",
    "OperatorSnapshot",
]


@dataclass(frozen=True)
class LatentPairs:
    """Pairs of latent states one step apart.

    Both tensors have the same shape, data type, and device. The last axis is the latent
    width :math:`d`, or :math:`N\\cdot d` for flattened networks.

    Attributes
    ----------
    z_t : Tensor
        Latent states at time :math:`t`.
    z_next : Tensor
        Latent states at time :math:`t+1`.
    """

    z_t: Tensor
    z_next: Tensor

    def __post_init__(self) -> None:
        """Check that shape, data type, and device agree.

        Raises
        ------
        TypeError
            If either field is not a ``Tensor``.
        ValueError
            If they differ.
        """
        z_t = self.z_t
        z_next = self.z_next
        if not isinstance(z_t, Tensor) or not isinstance(z_next, Tensor):
            msg = "z_t and z_next must be torch.Tensor"
            raise TypeError(msg)
        if z_t.shape != z_next.shape:
            msg = (
                "z_t and z_next must share shape, "
                f"got {tuple(z_t.shape)} vs {tuple(z_next.shape)}"
            )
            raise ValueError(msg)
        if z_t.dtype != z_next.dtype:
            msg = f"z_t and z_next must share dtype, got {z_t.dtype} vs {z_next.dtype}"
            raise ValueError(msg)
        if z_t.device != z_next.device:
            msg = (
                f"z_t and z_next must share device, got {z_t.device} vs {z_next.device}"
            )
            raise ValueError(msg)


@dataclass(frozen=True)
class OperatorSnapshot:
    """Operator found by a closed-form fit.

    At least one field is set. The tensors are not copied.

    Attributes
    ----------
    matrix : Tensor or None
        Matrix with shape :math:`(n, n)` that advances latent states.
    k_self : Tensor or None
        Matrix with shape :math:`(d, d)` acting on a node's own state.
    k_nbr : Tensor or None
        Matrix with shape :math:`(d, d)` acting on its neighbors.
    """

    matrix: Tensor | None = None
    k_self: Tensor | None = None
    k_nbr: Tensor | None = None

    def __post_init__(self) -> None:
        """Check that at least one field is a tensor.

        Raises
        ------
        TypeError
            If a field is neither a tensor nor ``None``.
        ValueError
            If all fields are ``None``.
        """
        for name, value in (
            ("matrix", self.matrix),
            ("k_self", self.k_self),
            ("k_nbr", self.k_nbr),
        ):
            if value is not None and not isinstance(value, Tensor):
                msg = f"{name} must be a Tensor or None"
                raise TypeError(msg)
        if self.matrix is None and self.k_self is None and self.k_nbr is None:
            msg = "OperatorSnapshot requires matrix, k_self, or k_nbr"
            raise ValueError(msg)


@runtime_checkable
class IdentificationBackend(Protocol):
    """Interface of classes that fit an operator to latent pairs.

    :class:`~koopman_graph.identification.ClosedFormBackend` implements it with the
    solvers of this package.
    """

    def fit_operator(
        self,
        encodings: LatentPairs,
        config: IdentificationConfig,
    ) -> OperatorSnapshot:
        """Fit an operator to latent pairs.

        Parameters
        ----------
        encodings : LatentPairs
            Latent states before and after each step.
        config : IdentificationConfig
            Solver and its options.

        Returns
        -------
        OperatorSnapshot
            The fitted operator.
        """
        ...
