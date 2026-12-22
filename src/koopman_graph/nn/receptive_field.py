"""Comparison of how far the encoder and the operator look along the graph."""

from __future__ import annotations

import warnings
from dataclasses import dataclass

from torch import nn

__all__ = [
    "ReceptiveFieldMismatchWarning",
    "ReceptiveFieldReport",
    "check_encoder_operator_receptive_field",
]


class ReceptiveFieldMismatchWarning(UserWarning):
    """The encoder looks further along the graph than the operator.

    This does not hurt forecasts. It matters if you read the neighbor matrix of a graph
    operator as the physical coupling, because the encoder then already contains part of
    it. For that purpose, use an encoder with as many layers as
    ``koopman_filter_degree`` (one by default).
    """


@dataclass(frozen=True)
class ReceptiveFieldReport:
    """Hops of the encoder and the operator.

    Attributes
    ----------
    encoder_hops : int or None
        Hops of the encoder, or ``None`` if unknown.
    operator_hops : int or None
        Hops of the operator, or ``None`` if it is not a discrete graph operator.
    warned : bool
        Whether a :class:`~koopman_graph.nn.ReceptiveFieldMismatchWarning` was raised.
    """

    encoder_hops: int | None
    operator_hops: int | None
    warned: bool


def _as_hop_count(value: object) -> int | None:
    """Return a number of hops, or ``None`` if the value is not one.

    Parameters
    ----------
    value : object
        Value to check.

    Returns
    -------
    int or None
        The value if it is a non-negative integer.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    if value < 0:
        return None
    return value


def _encoder_hops(encoder: nn.Module) -> int | None:
    """Return the number of hops of an encoder, looking inside delay wrappers.

    Parameters
    ----------
    encoder : nn.Module
        Encoder of a model.

    Returns
    -------
    int or None
        Number of hops, or ``None`` if the encoder does not report it.
    """
    current: nn.Module = encoder
    for _ in range(8):
        getter = getattr(current, "receptive_field_hops", None)
        if callable(getter):
            try:
                hops = _as_hop_count(getter())
            except (TypeError, AttributeError, ValueError):
                hops = None
            if hops is not None:
                return hops
        diffusion = _as_hop_count(getattr(current, "diffusion_steps", None))
        layers = _as_hop_count(getattr(current, "num_layers", None))
        if diffusion is not None and layers is not None:
            return layers * diffusion
        if layers is not None:
            return layers
        base = getattr(current, "base_encoder", None)
        if isinstance(base, nn.Module):
            current = base
            continue
        return None
    return None


def _operator_hops(operator: nn.Module) -> int | None:
    """Return the number of hops of an operator, if it has one.

    Parameters
    ----------
    operator : nn.Module
        Operator of a model.

    Returns
    -------
    int or None
        Number of hops, or ``None``.
    """
    getter = getattr(operator, "receptive_field_hops", None)
    if not callable(getter):
        return None
    try:
        return _as_hop_count(getter())
    except (TypeError, AttributeError, ValueError):
        return None


def check_encoder_operator_receptive_field(
    encoder: nn.Module,
    operator: nn.Module,
    *,
    stacklevel: int = 2,
) -> ReceptiveFieldReport:
    """Warn when the encoder looks further along the graph than the operator.

    Each graph layer counts as one hop, and each diffusion layer as ``diffusion_steps``
    hops. Operators other than the discrete graph operator are not checked. The decoder
    is ignored.

    Parameters
    ----------
    encoder : nn.Module
        Encoder of the model.
    operator : nn.Module
        Operator of the model.
    stacklevel : int, optional
        Stack level for the warning. Default is ``2``, which points at the caller.

    Returns
    -------
    ReceptiveFieldReport
        The two numbers of hops, and whether the warning was raised.

    Warnings
    --------
    ReceptiveFieldMismatchWarning
        If the encoder has more hops.
    """
    encoder_hops = _encoder_hops(encoder)
    operator_hops = _operator_hops(operator)
    if encoder_hops is None or operator_hops is None:
        return ReceptiveFieldReport(
            encoder_hops=encoder_hops,
            operator_hops=operator_hops,
            warned=False,
        )
    if encoder_hops <= operator_hops:
        return ReceptiveFieldReport(
            encoder_hops=encoder_hops,
            operator_hops=operator_hops,
            warned=False,
        )
    level = 2 if stacklevel < 1 else int(stacklevel)
    msg = (
        f"Encoder receptive field is {encoder_hops} hop(s) "
        f"({type(encoder).__name__}) but the graph operator mixes "
        f"{operator_hops} hop(s) ({type(operator).__name__}). "
        "Encoder neighborhood mixing does not compensate for a "
        "one-hop Koopman factor; raise koopman_filter_degree or "
        "reduce encoder depth."
    )
    warnings.warn(msg, ReceptiveFieldMismatchWarning, stacklevel=level)
    return ReceptiveFieldReport(
        encoder_hops=encoder_hops,
        operator_hops=operator_hops,
        warned=True,
    )
