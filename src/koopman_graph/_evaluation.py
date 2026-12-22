"""Temporary switch to evaluation mode."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

from torch import nn


@contextmanager
def evaluation_mode(model: nn.Module) -> Iterator[None]:
    """Turn dropout off for a block of code, then restore the mode of every module.

    Parameters
    ----------
    model : nn.Module
        Model that the block evaluates.

    Yields
    ------
    None
        The block runs with ``model.eval()``.
    """
    modes = [(module, module.training) for module in model.modules()]
    model.eval()
    try:
        yield
    finally:
        for module, training in modes:
            module.training = training
