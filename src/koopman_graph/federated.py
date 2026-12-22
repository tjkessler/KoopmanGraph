"""Averaging of models that were trained on separate data.

Only the parameters are exchanged. They can still reveal information about the data;
this module adds no privacy protection.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch
from torch import Tensor


def federated_average(state_dicts: Sequence[Mapping[str, Tensor]]) -> dict[str, Tensor]:
    """Average the parameters of several models, each with the same weight.

    Parameters
    ----------
    state_dicts : sequence of mappings
        One ``state_dict`` per model, with the same keys.

    Returns
    -------
    dict of str to Tensor
        The averaged parameters, for ``load_state_dict``.

    Raises
    ------
    ValueError
        If the list is empty or the keys differ.
    """
    if not state_dicts:
        raise ValueError("state_dicts must be non-empty")
    keys = list(state_dicts[0].keys())
    for client in state_dicts[1:]:
        if list(client.keys()) != keys:
            raise ValueError("client state_dicts must share identical keys")
    averaged: dict[str, Tensor] = {}
    for key in keys:
        dtype = state_dicts[0][key].dtype
        # Average in float64 for float64 parameters, and in at least float32 otherwise.
        working = torch.promote_types(dtype, torch.float32)
        stacked = torch.stack(
            [client[key].detach().to(working) for client in state_dicts]
        )
        averaged[key] = stacked.mean(dim=0).to(dtype=dtype)
    return averaged
