"""Caches for matrices assembled from parameters.

A cached matrix is reused only when the parameters are the same objects with the
same version counters and the same values. Counters alone are not enough: writes
through ``param.data`` and ``vector_to_parameters`` leave them unchanged. Values
alone are not enough either: an optimizer step can round to no change after the
graph behind the cached matrix was freed.

Caches are scratch space. They copy and pickle as empty, so a model can be copied
at any time.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import torch
from torch import Tensor

__all__ = ["BoundedCache", "MatrixCache", "ParameterStamp"]


def is_same_content(left: Tensor, right: Tensor) -> bool:
    """Return whether two tensors agree in dtype, device, shape, and values.

    Parameters
    ----------
    left, right : Tensor
        Tensors to compare.

    Returns
    -------
    bool
        ``True`` for identical contents.
    """
    return (
        left.dtype == right.dtype
        and left.device == right.device
        and torch.equal(left, right)
    )


def _version(tensor: Tensor) -> int | None:
    """Return the in-place version counter, which inference tensors lack.

    Parameters
    ----------
    tensor : Tensor
        Parameter to inspect.

    Returns
    -------
    int or None
        Counter value, or ``None`` for inference tensors.
    """
    return None if tensor.is_inference() else tensor._version


class ParameterStamp:
    """Copy of parameter values that detects any later change.

    Parameters
    ----------
    parameters : iterable of Tensor
        Tensors a result was computed from.
    """

    def __init__(self, parameters: Iterable[Tensor]) -> None:
        """Copy the current values.

        Parameters
        ----------
        parameters : iterable of Tensor
            Tensors a result was computed from.
        """
        self._sources = tuple(parameters)
        self._versions = tuple(_version(item) for item in self._sources)
        self._values = tuple(item.detach().clone() for item in self._sources)

    def matches(self, parameters: Iterable[Tensor]) -> bool:
        """Return whether these are the same tensors with unchanged values.

        Parameters
        ----------
        parameters : iterable of Tensor
            Current tensors, in the same order.

        Returns
        -------
        bool
            ``True`` when a result computed from the stamped tensors is current.
        """
        current = tuple(parameters)
        return len(current) == len(self._sources) and all(
            now is then and _version(now) == version and is_same_content(now, value)
            for now, then, version, value in zip(
                current, self._sources, self._versions, self._values, strict=True
            )
        )


class _Scratch:
    """Object that copies and pickles as a fresh, empty instance."""

    def __deepcopy__(self, memo: dict[int, Any]) -> Any:
        """Return an empty instance.

        Parameters
        ----------
        memo : dict
            Copy memo (unused).

        Returns
        -------
        Any
            Empty instance of the same class.
        """
        del memo
        return type(self)()

    def __reduce_ex__(self, protocol: Any) -> tuple[Any, ...]:
        """Pickle as an empty instance.

        Parameters
        ----------
        protocol : Any
            Pickle protocol (unused).

        Returns
        -------
        tuple
            Constructor and its empty arguments.
        """
        del protocol
        return (type(self), ())


class MatrixCache(_Scratch):
    """The last assembled result and the parameters it came from."""

    def __init__(self) -> None:
        """Start empty."""
        self.clear()

    def clear(self) -> None:
        """Forget the result."""
        self._stamp: ParameterStamp | None = None
        self._options: tuple[object, ...] = ()
        self._result: Any = None

    def get(self, parameters: Iterable[Tensor], options: tuple = ()) -> Any:
        """Return the stored result if it is still valid.

        Parameters
        ----------
        parameters : iterable of Tensor
            Current parameters.
        options : tuple, optional
            Other settings the result depends on.

        Returns
        -------
        Any
            Tensor or tuple of tensors, or ``None`` when it must be rebuilt.
            Results built without a graph are not returned while gradients are
            enabled: that would cut the parameters off from the loss.
        """
        if self._stamp is None or options != self._options:
            return None
        first = self._result if isinstance(self._result, Tensor) else self._result[0]
        if torch.is_grad_enabled() and not first.requires_grad:
            return None
        return self._result if self._stamp.matches(parameters) else None

    def put(
        self, result: Any, parameters: Iterable[Tensor], options: tuple = ()
    ) -> Any:
        """Store a result and return it.

        Parameters
        ----------
        result : Tensor or tuple of Tensor
            Assembled matrices.
        parameters : iterable of Tensor
            Parameters it was built from.
        options : tuple, optional
            Other settings it depends on.

        Returns
        -------
        Tensor or tuple of Tensor
            ``result``.
        """
        self._stamp = ParameterStamp(parameters)
        self._options = options
        self._result = result
        return result


class BoundedCache(_Scratch, list):
    """List that keeps its most recent entries."""

    limit = 32

    def append(self, entry: Any) -> None:
        """Add an entry, dropping the oldest beyond ``limit``.

        Parameters
        ----------
        entry : Any
            Cache entry.
        """
        if len(self) >= self.limit:
            del self[0]
        super().append(entry)
