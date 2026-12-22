"""Missing-reading masks and causal imputation for sensor time series.

Traffic archives code a missing loop-detector reading as ``0``. Filling those
readings and forgetting that they were filled turns an outage into a perfectly
predictable constant signal, so every helper here returns or consumes an
explicit boolean mask (``True`` = measured) that
:class:`~koopman_graph.data.GraphSnapshotSequence` carries as
``observation_masks``.
"""

from __future__ import annotations

import torch
from torch import Tensor


def missing_value_mask(
    values: Tensor,
    *,
    null_value: float = 0.0,
    atol: float = 1e-4,
) -> Tensor:
    """Return which readings are present in a series that marks gaps with a value.

    Parameters
    ----------
    values : Tensor
        Raw readings with shape ``(num_timesteps, num_nodes, channels)`` or
        ``(num_timesteps, num_nodes)``.
    null_value : float, optional
        Sentinel that encodes a missing reading. Default is ``0.0``.
    atol : float, optional
        Absolute tolerance around ``null_value``. Default is ``1e-4``.

    Returns
    -------
    Tensor
        Boolean mask ``(num_timesteps, num_nodes)``; ``True`` where every
        channel is finite and differs from ``null_value``.

    Raises
    ------
    ValueError
        If ``values`` is not two- or three-dimensional.

    Examples
    --------
    Traffic archives write a missing reading as zero. Two time steps of two sensors:

    >>> import torch
    >>> from koopman_graph.data import missing_value_mask
    >>> readings = torch.tensor([[61.0, 0.0], [60.5, 58.0]])
    >>> missing_value_mask(readings)
    tensor([[ True, False],
            [ True,  True]])
    """
    if values.ndim not in (2, 3):
        msg = f"values must have shape (T, N) or (T, N, C), got {tuple(values.shape)}"
        raise ValueError(msg)
    observed = torch.isfinite(values) & ((values - null_value).abs() > atol)
    return observed if values.ndim == 2 else observed.all(dim=-1)


def detect_network_outage(values: Tensor, *, min_run: int = 3) -> Tensor:
    """Find time steps at which every node repeats its previous reading.

    A forward-filled network outage leaves *all* sensors exactly constant.
    Real sensor networks do not do that for several consecutive samples, so
    the pattern recovers an outage from a cache whose original missing-value
    codes were discarded. Do not apply it to data with genuine network-wide
    constant periods (for example contact counts overnight).

    Parameters
    ----------
    values : Tensor
        Series with shape ``(num_timesteps, num_nodes, channels)`` or
        ``(num_timesteps, num_nodes)``.
    min_run : int, optional
        Minimum number of consecutive repeated timesteps. Default is ``3``.

    Returns
    -------
    Tensor
        Boolean vector ``(num_timesteps,)``, ``True`` on the repeated
        timesteps. The last genuine reading before the run is not flagged.

    Raises
    ------
    ValueError
        If ``min_run < 1`` or ``values`` has an unsupported rank.
    """
    if min_run < 1:
        msg = f"min_run must be >= 1, got {min_run}"
        raise ValueError(msg)
    if values.ndim not in (2, 3):
        msg = f"values must have shape (T, N) or (T, N, C), got {tuple(values.shape)}"
        raise ValueError(msg)
    num_timesteps = values.shape[0]
    flagged = torch.zeros(num_timesteps, dtype=torch.bool)
    if num_timesteps < 2:
        return flagged
    flat = values.reshape(num_timesteps, -1)
    repeated = (flat[1:] == flat[:-1]).all(dim=1).tolist()
    start: int | None = None
    for index, is_repeat in enumerate([*repeated, False]):
        if is_repeat and start is None:
            start = index
        elif not is_repeat and start is not None:
            if index - start >= min_run:
                flagged[start + 1 : index + 1] = True
            start = None
    return flagged


def forward_fill(values: Tensor, mask: Tensor) -> Tensor:
    """Replace missing readings with the last observed value of the same node.

    The fill is causal: entry ``t`` depends only on entries ``<= t``. Leading
    gaps have no past value and keep their input entry.

    Parameters
    ----------
    values : Tensor
        Series with shape ``(num_timesteps, num_nodes, channels)``.
    mask : Tensor
        Boolean observation mask ``(num_timesteps, num_nodes)``.

    Returns
    -------
    Tensor
        Filled copy with the shape of ``values``.

    Raises
    ------
    ValueError
        If ``mask`` does not match the leading dimensions of ``values``.
    """
    if values.ndim != 3 or mask.shape != values.shape[:2]:
        msg = (
            "expected values (T, N, C) and mask (T, N), got "
            f"{tuple(values.shape)} and {tuple(mask.shape)}"
        )
        raise ValueError(msg)
    steps = torch.arange(values.shape[0], device=values.device).unsqueeze(1)
    observed = mask.to(device=values.device, dtype=torch.bool)
    last = torch.where(observed, steps, torch.full_like(steps, -1))
    last = last.cummax(dim=0).values
    index = torch.where(last < 0, steps, last)
    return torch.gather(values, 0, index.unsqueeze(-1).expand_as(values))


__all__ = ["detect_network_outage", "forward_fill", "missing_value_mask"]
