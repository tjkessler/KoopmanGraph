"""Cut the recorded part out of a network without hiding what surrounds it.

A node at the edge of the recorded part has neighbors that nobody measured. If they are
simply left out, it seems to have fewer neighbors than it has, and a fit gets the
coupling wrong. Here they stay in the graph as nodes without readings. A least-squares
fit then leaves out the nodes that depend on them, and is right about the others.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from torch import Tensor
from torch_geometric.data import Data

from koopman_graph.data._frames import _shown
from koopman_graph.data.missing import all_edges, fill_silent_nodes, known_so_far
from koopman_graph.data.scaling import stack_loss_masks

if TYPE_CHECKING:
    from koopman_graph.data.containers import GraphSnapshotSequence


def recorded_part(
    sequence: GraphSnapshotSequence, nodes: Iterable[Any] | None
) -> GraphSnapshotSequence:
    """Keep some nodes with their readings, and their neighbors without.

    Parameters
    ----------
    sequence : GraphSnapshotSequence
        The whole network.
    nodes : iterable or None
        As in :meth:`~koopman_graph.data.GraphSnapshotSequence.part`.

    Returns
    -------
    GraphSnapshotSequence
        The part. The chosen nodes come first, in the given order.

    Raises
    ------
    ValueError
        If the sequence has hyperedges.
    """
    from koopman_graph.data.containers import GraphSnapshotSequence

    if sequence.has_hyperedges:
        msg = "part() does not support hyperedges"
        raise ValueError(msg)
    size = sequence.num_nodes
    mask = stack_loss_masks(sequence)
    measured = (
        torch.ones(len(sequence), size, dtype=torch.bool)
        if mask is None
        else mask.cpu().bool()
    )
    chosen = _positions(sequence, nodes, measured.any(dim=0))
    inside = torch.zeros(size, dtype=torch.bool)
    inside[chosen] = True
    edges = all_edges(sequence)
    touching = edges[:, inside[edges].any(dim=0)].flatten()
    around = touching[~inside[touching]].unique()
    kept = torch.cat([chosen, around])
    place = torch.full((size,), -1)
    place[kept] = torch.arange(len(kept))

    known, _ = known_so_far(
        torch.stack([graph.x.detach().cpu()[chosen] for graph in sequence]),
        measured[:, chosen],
    )
    blank = known.new_zeros(len(known), len(around), known.shape[2])
    own = torch.arange(len(kept)) < len(chosen)
    links = place[edges]
    guesses = fill_silent_nodes(
        torch.cat([known, blank], dim=1), own, links[:, (links >= 0).all(dim=0)]
    )[:, len(chosen) :]
    cutter = _Cutter(kept, place)
    snapshots = []
    for graph, guess in zip(sequence, guesses, strict=True):
        part = cutter.cut(graph)
        part.x[len(chosen) :] = guess.to(part.x)
        snapshots.append(part)

    masks = sequence.observation_masks
    if len(around):
        if masks is None:
            masks = torch.ones(len(sequence), size, dtype=torch.bool)
        masks = masks[:, kept.to(masks.device)].clone()
        masks[:, len(chosen) :] = False
    elif masks is not None:
        masks = masks[:, kept.to(masks.device)]
    controls, present = sequence.control_inputs, sequence.presence_masks
    if controls is not None and controls.ndim == 3:
        controls = controls[:, kept.to(controls.device)]
    names = sequence.entity_ids or range(size)
    return GraphSnapshotSequence(
        snapshots,
        allow_dynamic_topology=sequence.allow_dynamic_topology,
        control_inputs=controls,
        timestamps=sequence.timestamps,
        parameter_trajectory=sequence.parameter_trajectory,
        observation_masks=masks,
        presence_masks=(
            None if present is None else present[:, kept.to(present.device)]
        ),
        entity_ids=[names[index] for index in kept.tolist()],
        allow_node_churn=sequence.allow_node_churn,
    )


def _positions(
    sequence: GraphSnapshotSequence, nodes: Iterable[Any] | None, measured: Tensor
) -> Tensor:
    """Return the rows of the chosen nodes.

    Parameters
    ----------
    sequence : GraphSnapshotSequence
        The whole network.
    nodes : iterable or None
        Names, or positions if the nodes have no names. ``None`` for all with a reading.
    measured : Tensor
        Which nodes have a reading.

    Returns
    -------
    Tensor
        Positions in the given order.

    Raises
    ------
    TypeError
        If ``nodes`` is a single node or a mask.
    ValueError
        If there are no nodes, or some do not exist or occur twice.
    """
    if nodes is None:
        found = torch.nonzero(measured)[:, 0]
        if not len(found):
            msg = "no node has a reading"
            raise ValueError(msg)
        return found
    listed = nodes.tolist() if hasattr(nodes, "tolist") else nodes
    if isinstance(listed, (str, bytes)) or not isinstance(listed, Iterable):
        msg = f"nodes must be a list of nodes, got {nodes!r}"
        raise TypeError(msg)
    wanted = [
        name.item() if isinstance(name, np.generic | Tensor) else name
        for name in listed
    ]
    if any(isinstance(name, bool) for name in wanted):
        msg = "nodes must be names or positions, not a mask; use mask.nonzero()"
        raise TypeError(msg)
    if not wanted:
        msg = "nodes is empty"
        raise ValueError(msg)
    names = sequence.entity_ids
    known = range(sequence.num_nodes) if names is None else names
    rows = {name: row for row, name in enumerate(known)}
    if unknown := [name for name in wanted if name not in rows]:
        kind = "positions" if names is None else "names in entity_ids"
        msg = f"nodes must be {kind} of the sequence; not found: {_shown(unknown)}"
        raise ValueError(msg)
    if len(set(wanted)) < len(wanted):
        twice = [name for name, count in Counter(wanted).items() if count > 1]
        msg = f"nodes must not repeat: {_shown(twice)}"
        raise ValueError(msg)
    return torch.tensor([rows[name] for name in wanted])


class _Cutter:
    """Cut the same nodes out of many snapshots.

    Tensors that snapshots share, such as the edges of a fixed graph, are cut once and
    stay shared.

    Parameters
    ----------
    kept : Tensor
        Nodes to keep, in their new order.
    place : Tensor
        New position of every node, ``-1`` for those that are left out.
    """

    def __init__(self, kept: Tensor, place: Tensor) -> None:
        """Store the nodes.

        Parameters
        ----------
        kept, place
            See the class docstring.
        """
        self._kept, self._place = kept, place
        self._done: dict[tuple[int, int], tuple[Any, Any]] = {}

    def _once(self, value: Tensor, edges: Tensor, rows: Tensor, dim: int) -> Tensor:
        """Select rows of a tensor, or return the result for the same tensor.

        Parameters
        ----------
        value : Tensor
            Tensor to cut.
        edges : Tensor
            Edges of its snapshot, on which the result can depend.
        rows : Tensor
            Rows to keep.
        dim : int
            Dimension of the rows.

        Returns
        -------
        Tensor
            The rows.
        """
        key = (id(value), id(edges))
        if key not in self._done:
            # Holding the tensor keeps its id from being used again.
            result = value.index_select(dim, rows.to(value.device))
            self._done[key] = (value, result)
        return self._done[key][1]

    def cut(self, graph: Data) -> Data:
        """Return a snapshot with only the kept nodes and the edges among them.

        Parameters
        ----------
        graph : Data
            Snapshot of the whole network.

        Returns
        -------
        Data
            The part. Its features are a copy.
        """
        edges = graph.edge_index
        key = (id(edges), 0)
        if key not in self._done:
            links = self._place[edges.cpu()]
            among = torch.nonzero((links >= 0).all(dim=0))[:, 0]
            self._done[key] = (edges, (links[:, among].to(edges.device), among))
        links, among = self._done[key][1]
        fields: dict[str, Any] = {}
        for name, value in graph.to_dict().items():
            if name in ("x", "edge_index", "num_nodes"):
                continue
            if graph.is_node_attr(name):
                rows = self._kept
            elif graph.is_edge_attr(name):
                rows = among
            else:
                fields[name] = value
                continue
            if isinstance(value, Tensor):
                dim = int(graph.__cat_dim__(name, value))
                fields[name] = self._once(value, edges, rows, dim)
            else:
                # Names and the like come as a list with one entry per node or edge.
                fields[name] = [value[row] for row in rows.tolist()]
        features = graph.x.index_select(0, self._kept.to(graph.x.device))
        return Data(x=features, edge_index=links, **fields)
