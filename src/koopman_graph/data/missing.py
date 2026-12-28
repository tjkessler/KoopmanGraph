"""Missing-reading masks and causal imputation for sensor time series.

Traffic archives code a missing loop-detector reading as ``0``. Filling those
readings and forgetting that they were filled turns an outage into a perfectly
predictable constant signal, so every helper here returns or consumes an
explicit boolean mask (``True`` = measured) that
:class:`~koopman_graph.data.GraphSnapshotSequence` carries as
``observation_masks``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import Tensor

if TYPE_CHECKING:
    from koopman_graph.data.containers import GraphSnapshotSequence

# Hops over which nodes without readings get the values of those around them.
_HOPS_TO_FILL = 4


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


def steps_to_nearest_reading(mask: Tensor) -> Tensor:
    """Return how far each entry of a series is from a reading of the same node.

    Parameters
    ----------
    mask : Tensor
        Boolean observation mask ``(num_timesteps, num_nodes)``.

    Returns
    -------
    Tensor
        Number of time steps, ``0`` at a reading, with the shape of ``mask``. For a node
        without any reading it is at least ``num_timesteps``.
    """
    count = mask.shape[0]
    observed = mask.to(dtype=torch.bool)
    steps = torch.arange(count, device=mask.device).unsqueeze(1).expand(mask.shape)
    before = torch.where(observed, steps, -2 * count).cummax(dim=0).values
    after = torch.where(observed, steps, 3 * count).flip(0).cummin(dim=0).values.flip(0)
    return torch.minimum(steps - before, after - steps)


def all_edges(sequence: GraphSnapshotSequence) -> Tensor:
    """Return the edges of all snapshots of a sequence.

    Parameters
    ----------
    sequence : GraphSnapshotSequence
        The sequence.

    Returns
    -------
    Tensor
        Edges with shape ``(2, E)`` on the CPU, without repeats if the graph changes.
    """
    if not sequence.is_dynamic_topology:
        return sequence.edge_index.detach().cpu()
    distinct = {id(graph.edge_index): graph.edge_index for graph in sequence}
    edges = [index.detach().cpu() for index in distinct.values()]
    return torch.cat(edges, dim=1).unique(dim=1)


def known_so_far(values: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
    """Return what the readings up to each time say about every node.

    Parameters
    ----------
    values : Tensor
        Series with shape ``(num_timesteps, num_nodes, channels)``.
    mask : Tensor
        Boolean observation mask ``(num_timesteps, num_nodes)``.

    Returns
    -------
    tuple of Tensor
        The last reading of each node, or before its first one the mean of the others,
        and which nodes have had a reading by then. Entries of ``values`` that are not
        readings have no effect.
    """
    started = mask.long().cummax(dim=0).values.bool()
    known = forward_fill(values, mask)
    others = started[..., None].to(values)
    mean = (others * known).sum(dim=1, keepdim=True)
    mean = mean / others.sum(dim=1, keepdim=True).clamp_min(1.0)
    return torch.where(started[..., None], known, mean), started


def fill_silent_nodes(values: Tensor, recorded: Tensor, edge_index: Tensor) -> Tensor:
    """Guess the values of nodes without any reading from the nodes around them.

    A silent node next to recorded ones gets their mean, the next ones the mean of
    those, and so on for a few hops. All others get the mean of the recorded nodes.

    Parameters
    ----------
    values : Tensor
        Series with shape ``(num_timesteps, num_nodes, channels)``. Those of recorded
        nodes must be known or filled at all times.
    recorded : Tensor
        Which nodes have readings, with shape ``(num_nodes,)``.
    edge_index : Tensor
        Edges with shape ``(2, num_edges)``. Their direction does not matter.

    Returns
    -------
    Tensor
        ``values`` itself if there is nothing to fill or nothing to fill it with,
        otherwise a filled copy.
    """
    recorded = recorded.bool().cpu()
    if bool(recorded.all()) or not bool(recorded.any()):
        return values
    place, kind = values.device, values.dtype
    result = values.detach().cpu().double()
    result[:, ~recorded] = result[:, recorded].mean(dim=1, keepdim=True)
    edges = edge_index.detach().cpu()
    edges = torch.cat([edges, edges.flip(0)], dim=1).unique(dim=1)
    known = recorded.clone()
    for _ in range(_HOPS_TO_FILL):
        node, read = edges[:, ~known[edges[0]] & known[edges[1]]]
        if not len(node):
            break
        nodes, row = node.unique(return_inverse=True)
        sources, column = read.unique(return_inverse=True)
        average = torch.sparse_coo_tensor(
            torch.stack([row, column]),
            1.0 / torch.bincount(row)[row].double(),
            (len(nodes), len(sources)),
            check_invariants=False,
        )
        steps, _, channels = result.shape
        read_values = result[:, sources].transpose(0, 1).flatten(1)
        filled = torch.sparse.mm(average, read_values)
        result[:, nodes] = filled.reshape(-1, steps, channels).transpose(0, 1)
        known[nodes] = True
    return result.to(device=place, dtype=kind)


def interpolate_missing(
    values: Tensor, mask: Tensor, times: Tensor | None = None
) -> Tensor:
    """Bridge missing readings by a straight line between their neighbors in time.

    A gap at the start or the end takes the nearest reading. A node without any reading
    keeps its input entries. The fill uses later readings, so apply it to training data
    only; to start a forecast use :func:`~koopman_graph.data.forward_fill`.

    Parameters
    ----------
    values : Tensor
        Series with shape ``(num_timesteps, num_nodes, channels)``.
    mask : Tensor
        Boolean observation mask ``(num_timesteps, num_nodes)``.
    times : Tensor or None, optional
        Increasing times with shape ``(num_timesteps,)``. ``None`` (default) takes all
        steps as equal.

    Returns
    -------
    Tensor
        Filled copy with the shape of ``values``.

    Raises
    ------
    ValueError
        If ``mask`` does not match the leading dimensions of ``values``, or there is not
        one time per step.

    Examples
    --------
    >>> import torch
    >>> from koopman_graph.data import interpolate_missing
    >>> readings = torch.tensor([[1.0], [0.0], [0.0], [4.0], [0.0]])
    >>> measured = torch.tensor([[True], [False], [False], [True], [False]])
    >>> interpolate_missing(readings[..., None], measured).flatten()
    tensor([1., 2., 3., 4., 4.])
    """
    if values.ndim != 3 or mask.shape != values.shape[:2]:
        msg = (
            "expected values (T, N, C) and mask (T, N), got "
            f"{tuple(values.shape)} and {tuple(mask.shape)}"
        )
        raise ValueError(msg)
    count = values.shape[0]
    observed = mask.to(device=values.device, dtype=torch.bool)
    steps = torch.arange(count, device=values.device).unsqueeze(1).expand(mask.shape)
    before = torch.where(observed, steps, -1).cummax(dim=0).values
    after = torch.where(observed, steps, count).flip(0).cummin(dim=0).values.flip(0)
    never = ~observed.any(dim=0)
    left = torch.where(before < 0, after, before)
    right = torch.where(after == count, before, after)
    left = torch.where(never, steps, left)
    right = torch.where(never, steps, right)
    # Apple GPUs have no double precision.
    dtype = torch.float32 if values.device.type == "mps" else torch.float64
    place = steps.to(dtype)
    if times is not None:
        if times.shape != (count,):
            msg = f"times must have shape ({count},), got {tuple(times.shape)}"
            raise ValueError(msg)
        # Large times, such as seconds since 1970, need the difference first.
        since = times.detach().cpu().double()
        since = (since - since[:1]).to(dtype)
        place = since.to(steps.device)[:, None].expand(mask.shape)
    first = torch.gather(place, 0, left)
    span = torch.gather(place, 0, right) - first
    span = torch.where(span > 0, span, torch.ones_like(span))
    kind = values.dtype if values.is_floating_point() else torch.float32
    share = ((place - first) / span).to(kind).unsqueeze(-1)
    start = torch.gather(values, 0, left.unsqueeze(-1).expand_as(values))
    end = torch.gather(values, 0, right.unsqueeze(-1).expand_as(values))
    filled = start + share * (end - start)
    return torch.where((observed | never).unsqueeze(-1), values, filled)


__all__ = [
    "detect_network_outage",
    "forward_fill",
    "interpolate_missing",
    "missing_value_mask",
]
