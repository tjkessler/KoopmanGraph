"""Networks that predict the edges of the next snapshot from the latent state.

:class:`~koopman_graph.model.GraphKoopmanModel` creates them when ``graph_dynamics`` is
set. :class:`~koopman_graph.nn.SparseCandidateTopologyHead` scores a few candidate edges
per node and suits most graphs. :class:`~koopman_graph.nn.PredictedTopologyHead` scores
all pairs, for up to 64 nodes. :class:`~koopman_graph.nn.AdaptiveAdjacency` instead
learns one graph that does not change over time.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Literal

import torch
from torch import Tensor, nn
from torch_geometric.data import Data

from koopman_graph.graph_utils.propagation import hold_last_topology_at

DENSE_TOPOLOGY_MAX_NODES = 64
DEFAULT_TOPOLOGY_HIDDEN_DIM = 32
DEFAULT_CANDIDATE_K = 8
TopologyPolicy = Literal["auto", "recursive", "hold_last"]
TOPOLOGY_POLICIES: frozenset[str] = frozenset({"auto", "recursive", "hold_last"})

__all__ = [
    "DEFAULT_CANDIDATE_K",
    "DEFAULT_TOPOLOGY_HIDDEN_DIM",
    "DENSE_TOPOLOGY_MAX_NODES",
    "TOPOLOGY_POLICIES",
    "PresenceHead",
    "PredictedTopologyHead",
    "SparseCandidateTopologyHead",
    "TopologyPolicy",
    "build_candidate_index",
    "build_supervision_index",
    "candidate_edge_labels",
    "decode_weighted_topology",
    "make_recursive_topology_at",
    "recursive_training_enabled",
    "resolve_rollout_topology_at",
    "resolve_topology_policy",
]


def _pair_mlp(latent_dim: int, hidden_dim: int) -> nn.Sequential:
    """Create the network that scores a pair of nodes.

    Parameters
    ----------
    latent_dim : int
        Number of latent coordinates per node.
    hidden_dim : int
        Hidden width.

    Returns
    -------
    nn.Sequential
        Two-layer network from ``2 * latent_dim`` inputs to one score.
    """
    return nn.Sequential(
        nn.Linear(2 * latent_dim, hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, 1),
    )


def build_candidate_index(
    num_nodes: int,
    candidate_k: int,
    edge_index: Tensor | None = None,
    *,
    generator: torch.Generator | None = None,
    device: torch.device | str | None = None,
) -> Tensor:
    """Choose at most ``candidate_k`` possible targets for the edges of each node.

    Targets of existing edges come first, up to ``candidate_k``. The rest is filled with
    random nodes.

    Parameters
    ----------
    num_nodes : int
        Number of nodes, at least 2.
    candidate_k : int
        Number of targets per node.
    edge_index : Tensor or None, optional
        Current edges ``(2, E)``.
    generator : torch.Generator or None, optional
        Generator for the random targets. ``None`` (default) draws the same ones in
        every call, so forecasts repeat.
    device : torch.device or str or None, optional
        Device of the result. Defaults to that of ``edge_index``.

    Returns
    -------
    Tensor
        Candidate edges with shape ``(2, E)``, at most ``candidate_k`` per node.

    Raises
    ------
    ValueError
        If ``num_nodes < 2``, ``candidate_k < 1``, or ``edge_index`` does not have shape
        ``(2, E)``.
    """
    if int(num_nodes) < 2:
        msg = f"num_nodes must be at least 2, got {num_nodes}"
        raise ValueError(msg)
    if int(candidate_k) < 1:
        msg = f"candidate_k must be positive, got {candidate_k}"
        raise ValueError(msg)
    resolved_device: torch.device
    if device is not None:
        resolved_device = torch.device(device)
    elif edge_index is not None:
        resolved_device = edge_index.device
    else:
        resolved_device = torch.device("cpu")
    if generator is None:
        generator = torch.Generator().manual_seed(0)
    cap = min(int(candidate_k), int(num_nodes) - 1)
    src_parts: list[Tensor] = []
    dst_parts: list[Tensor] = []
    existing: dict[int, list[int]] = {index: [] for index in range(int(num_nodes))}
    if edge_index is not None:
        if edge_index.ndim != 2 or int(edge_index.shape[0]) != 2:
            msg = f"edge_index must have shape (2, E), got {tuple(edge_index.shape)}"
            raise ValueError(msg)
        for source, dest in zip(
            edge_index[0].tolist(), edge_index[1].tolist(), strict=True
        ):
            src_i = int(source)
            dst_i = int(dest)
            if src_i == dst_i:
                continue
            if 0 <= src_i < int(num_nodes) and 0 <= dst_i < int(num_nodes):
                bucket = existing[src_i]
                if dst_i not in bucket and len(bucket) < cap:
                    bucket.append(dst_i)
    for source in range(int(num_nodes)):
        chosen = list(existing[source])
        need = cap - len(chosen)
        if need > 0:
            banned = sorted({source, *chosen})
            free = int(num_nodes) - len(banned)
            order = torch.randperm(free, device=generator.device, generator=generator)
            for offset in order[:need].tolist():
                # Turn a position among the free nodes into a node index.
                node = int(offset)
                for other in banned:
                    node += node >= other
                chosen.append(node)
        if not chosen:
            continue
        src_parts.append(
            torch.full((len(chosen),), source, dtype=torch.long, device=resolved_device)
        )
        dst_parts.append(torch.tensor(chosen, dtype=torch.long, device=resolved_device))
    if not src_parts:
        msg = "build_candidate_index produced no candidate edges"
        raise ValueError(msg)
    return torch.stack([torch.cat(src_parts), torch.cat(dst_parts)], dim=0)


class PredictedTopologyHead(nn.Module):
    """Score every pair of nodes as a possible edge.

    Cost grows with the square of the number of nodes, so ``max_nodes`` limits it.
    Prefer :class:`~koopman_graph.nn.SparseCandidateTopologyHead` for larger graphs.

    Parameters
    ----------
    latent_dim : int
        Number of latent coordinates per node.
    hidden_dim : int, optional
        Hidden width of the scoring network. Default is ``32``.
    max_nodes : int, optional
        Largest number of nodes allowed. Default is
        :data:`~koopman_graph.nn.DENSE_TOPOLOGY_MAX_NODES` (64).
    """

    def __init__(
        self,
        latent_dim: int,
        hidden_dim: int = DEFAULT_TOPOLOGY_HIDDEN_DIM,
        *,
        max_nodes: int = DENSE_TOPOLOGY_MAX_NODES,
    ) -> None:
        """Create the scoring network.

        Parameters
        ----------
        latent_dim : int
            Number of latent coordinates per node.
        hidden_dim : int, optional
            Hidden width.
        max_nodes : int, optional
            Largest number of nodes allowed.

        Raises
        ------
        ValueError
            If ``latent_dim`` or ``hidden_dim`` is below 1, or ``max_nodes`` is below 2.
        """
        super().__init__()
        if latent_dim < 1:
            raise ValueError(f"latent_dim must be positive, got {latent_dim}")
        if hidden_dim < 1:
            raise ValueError(f"hidden_dim must be positive, got {hidden_dim}")
        if max_nodes < 2:
            raise ValueError(f"max_nodes must be at least 2, got {max_nodes}")
        self.latent_dim = int(latent_dim)
        self.max_nodes = int(max_nodes)
        self.mlp = _pair_mlp(int(latent_dim), int(hidden_dim))

    def pairwise_logits(self, z: Tensor) -> Tensor:
        """Return a score for every pair of nodes.

        Parameters
        ----------
        z : Tensor
            Latent coordinates ``(N, d)``.

        Returns
        -------
        Tensor
            Scores ``(N, N)``. The sigmoid of entry ``(i, j)`` is the probability of an
            edge from ``i`` to ``j``. The diagonal holds a very negative number, so
            self-loops have probability zero.

        Raises
        ------
        ValueError
            If ``z`` is not a matrix or has more than ``max_nodes`` rows.
        """
        if z.ndim != 2:
            raise ValueError(f"z must have shape (N, d), got {tuple(z.shape)}")
        num_nodes = z.shape[0]
        if int(num_nodes) > self.max_nodes:
            msg = (
                "PredictedTopologyHead dense path refuses N="
                f"{int(num_nodes)} > max_nodes={self.max_nodes}. "
                "Use SparseCandidateTopologyHead / topology_head="
                "'sparse_candidate'."
            )
            raise ValueError(msg)
        left = z.unsqueeze(1).expand(num_nodes, num_nodes, self.latent_dim)
        right = z.unsqueeze(0).expand(num_nodes, num_nodes, self.latent_dim)
        pairs = torch.cat([left, right], dim=-1)
        logits = self.mlp(pairs).squeeze(-1)
        logits = logits.clone()
        logits.fill_diagonal_(torch.finfo(logits.dtype).min)
        return logits

    def edge_index(
        self,
        z: Tensor,
        *,
        threshold: float = 0.0,
        top_k: int | None = None,
    ) -> Tensor:
        """Return the edges with the highest scores.

        Parameters
        ----------
        z : Tensor
            Latent coordinates ``(N, d)``.
        threshold : float, optional
            Edges with a score above this are kept, if ``top_k`` is ``None``. Default is
            ``0.0``, a probability of one half.
        top_k : int or None, optional
            Number of outgoing edges to keep per node. ``None`` (default) uses
            ``threshold`` instead.

        Returns
        -------
        Tensor
            Edges with shape ``(2, E)``. If no score passes the threshold, a ring over
            all nodes, so that the graph is not empty.
        """
        logits = self.pairwise_logits(z)
        num_nodes = logits.shape[0]
        if top_k is not None:
            k = min(int(top_k), max(num_nodes - 1, 1))
            _, indices = torch.topk(logits, k=k, dim=-1)
            src = (
                torch.arange(num_nodes, device=z.device).unsqueeze(1).expand_as(indices)
            )
            return torch.stack([src.reshape(-1), indices.reshape(-1)], dim=0)
        src, dst = (logits > threshold).nonzero(as_tuple=True)
        if src.numel() == 0:
            eye = torch.arange(num_nodes, device=z.device)
            return torch.stack([eye, (eye + 1) % num_nodes], dim=0)
        return torch.stack([src, dst], dim=0)

    def forward(self, z: Tensor) -> Tensor:
        """Return a score for every pair of nodes, the same as :meth:`pairwise_logits`.

        Parameters
        ----------
        z : Tensor
            Latent coordinates ``(N, d)``.

        Returns
        -------
        Tensor
            Scores ``(N, N)``.
        """
        return self.pairwise_logits(z)


class SparseCandidateTopologyHead(nn.Module):
    """Score a few candidate edges per node.

    The candidates are the current edges and some random ones, so the cost of the scores
    grows linearly with the number of nodes.

    Parameters
    ----------
    latent_dim : int
        Number of latent coordinates per node.
    hidden_dim : int, optional
        Hidden width of the scoring network. Default is ``32``.
    candidate_k : int, optional
        Number of candidates per node. Default is ``8``. A node with more outgoing edges
        than this loses the others when edges are predicted.
    """

    def __init__(
        self,
        latent_dim: int,
        hidden_dim: int = DEFAULT_TOPOLOGY_HIDDEN_DIM,
        *,
        candidate_k: int = DEFAULT_CANDIDATE_K,
    ) -> None:
        """Create the scoring network.

        Parameters
        ----------
        latent_dim : int
            Number of latent coordinates per node.
        hidden_dim : int, optional
            Hidden width.
        candidate_k : int, optional
            Number of candidates per node.

        Raises
        ------
        ValueError
            If ``latent_dim``, ``hidden_dim``, or ``candidate_k`` is below 1.
        """
        super().__init__()
        if latent_dim < 1:
            raise ValueError(f"latent_dim must be positive, got {latent_dim}")
        if hidden_dim < 1:
            raise ValueError(f"hidden_dim must be positive, got {hidden_dim}")
        if candidate_k < 1:
            raise ValueError(f"candidate_k must be positive, got {candidate_k}")
        self.latent_dim = int(latent_dim)
        self.candidate_k = int(candidate_k)
        self.mlp = _pair_mlp(int(latent_dim), int(hidden_dim))

    def pair_logits(self, z: Tensor, candidate_index: Tensor) -> Tensor:
        """Return a score for each candidate edge.

        Parameters
        ----------
        z : Tensor
            Latent coordinates ``(N, d)``.
        candidate_index : Tensor
            Candidate edges ``(2, E)``.

        Returns
        -------
        Tensor
            Scores ``(E,)``. The sigmoid of a score is the probability of an edge.

        Raises
        ------
        ValueError
            If a shape is wrong, there are more than ``N (N-1)`` candidates, or a node
            index is out of range.
        """
        if z.ndim != 2:
            raise ValueError(f"z must have shape (N, d), got {tuple(z.shape)}")
        if candidate_index.ndim != 2 or int(candidate_index.shape[0]) != 2:
            msg = (
                "candidate_index must have shape (2, E), "
                f"got {tuple(candidate_index.shape)}"
            )
            raise ValueError(msg)
        num_nodes = int(z.shape[0])
        num_edges = int(candidate_index.shape[1])
        max_edges = num_nodes * max(num_nodes - 1, 0)
        if num_edges > max_edges:
            msg = f"candidate_index has E={num_edges} > N*(N-1)={max_edges}"
            raise ValueError(msg)
        src = candidate_index[0]
        dst = candidate_index[1]
        if src.numel() and (
            int(src.min()) < 0
            or int(dst.min()) < 0
            or int(src.max()) >= num_nodes
            or int(dst.max()) >= num_nodes
        ):
            msg = "candidate_index contains node ids outside [0, N)"
            raise ValueError(msg)
        pairs = torch.cat([z[src], z[dst]], dim=-1)
        return self.mlp(pairs).squeeze(-1)

    def edge_index(
        self,
        z: Tensor,
        candidate_index: Tensor,
        *,
        threshold: float = 0.0,
    ) -> Tensor:
        """Return the candidate edges with a score above a threshold.

        Parameters
        ----------
        z : Tensor
            Latent coordinates ``(N, d)``.
        candidate_index : Tensor
            Candidate edges ``(2, E)``.
        threshold : float, optional
            Edges with a score above this are kept. Default is ``0.0``, a probability of
            one half.

        Returns
        -------
        Tensor
            Edges with shape ``(2, E_keep)``. If no candidate passes, a ring over all
            nodes, so that the graph is never empty.
        """
        logits = self.pair_logits(z, candidate_index)
        keep = logits > threshold
        if int(keep.sum()) == 0:
            num_nodes = int(z.shape[0])
            eye = torch.arange(num_nodes, device=z.device)
            return torch.stack([eye, (eye + 1) % num_nodes], dim=0)
        return candidate_index[:, keep]

    def forward(self, z: Tensor, candidate_index: Tensor) -> Tensor:
        """Return a score for each candidate edge.

        Parameters
        ----------
        z : Tensor
            Latent coordinates ``(N, d)``.
        candidate_index : Tensor
            Candidate edges ``(2, E)``.

        Returns
        -------
        Tensor
            Scores ``(E,)``.
        """
        return self.pair_logits(z, candidate_index)


class PresenceHead(nn.Module):
    """Predict which nodes are present in the next snapshot.

    Trained only if the sequence has presence masks.

    Parameters
    ----------
    latent_dim : int
        Number of latent coordinates per node.
    """

    def __init__(self, latent_dim: int) -> None:
        """Create the linear scoring layer.

        Parameters
        ----------
        latent_dim : int
            Number of latent coordinates per node.

        Raises
        ------
        ValueError
            If ``latent_dim`` is below 1.
        """
        super().__init__()
        if latent_dim < 1:
            raise ValueError(f"latent_dim must be positive, got {latent_dim}")
        self.latent_dim = int(latent_dim)
        self.linear = nn.Linear(int(latent_dim), 1)

    def forward(self, z: Tensor) -> Tensor:
        """Return a score for each node.

        Parameters
        ----------
        z : Tensor
            Latent coordinates ``(N, d)``.

        Returns
        -------
        Tensor
            Scores ``(N,)``. The sigmoid of a score is the probability that the node is
            present.

        Raises
        ------
        ValueError
            If ``z`` does not have shape ``(N, latent_dim)``.
        """
        if z.ndim != 2:
            raise ValueError(f"z must have shape (N, d), got {tuple(z.shape)}")
        if int(z.shape[1]) != self.latent_dim:
            msg = f"z latent width must be {self.latent_dim}, got {int(z.shape[1])}"
            raise ValueError(msg)
        return self.linear(z).squeeze(-1)


def _destination_buckets(
    num_nodes: int,
    edge_index: Tensor | None,
) -> dict[int, list[int]]:
    """List the targets of the edges of each node.

    Parameters
    ----------
    num_nodes : int
        Number of nodes.
    edge_index : Tensor or None
        Edges ``(2, E)``.

    Returns
    -------
    dict of int to list of int
        Targets per node, without duplicates and self-loops.

    Raises
    ------
    ValueError
        If ``edge_index`` does not have shape ``(2, E)``.
    """
    buckets: dict[int, list[int]] = {index: [] for index in range(int(num_nodes))}
    if edge_index is None:
        return buckets
    if edge_index.ndim != 2 or int(edge_index.shape[0]) != 2:
        msg = f"edge_index must have shape (2, E), got {tuple(edge_index.shape)}"
        raise ValueError(msg)
    for source, dest in zip(
        edge_index[0].tolist(), edge_index[1].tolist(), strict=True
    ):
        src_i = int(source)
        dst_i = int(dest)
        if src_i == dst_i:
            continue
        if 0 <= src_i < int(num_nodes) and 0 <= dst_i < int(num_nodes):
            bucket = buckets[src_i]
            if dst_i not in bucket:
                bucket.append(dst_i)
    return buckets


def _coo_from_buckets(
    buckets: dict[int, list[int]],
    *,
    device: torch.device,
) -> Tensor:
    """Turn lists of targets into an edge tensor.

    Parameters
    ----------
    buckets : dict of int to list of int
        Targets per node.
    device : torch.device
        Device of the result.

    Returns
    -------
    Tensor
        Edges ``(2, E)``.

    Raises
    ------
    ValueError
        If there are no edges.
    """
    src_parts: list[Tensor] = []
    dst_parts: list[Tensor] = []
    for source, chosen in buckets.items():
        if not chosen:
            continue
        src_parts.append(
            torch.full((len(chosen),), source, dtype=torch.long, device=device)
        )
        dst_parts.append(torch.tensor(chosen, dtype=torch.long, device=device))
    if not src_parts:
        msg = "candidate construction produced no edges"
        raise ValueError(msg)
    return torch.stack([torch.cat(src_parts), torch.cat(dst_parts)], dim=0)


def build_supervision_index(
    num_nodes: int,
    candidate_k: int,
    current_edge_index: Tensor | None,
    next_edge_index: Tensor,
    *,
    generator: torch.Generator | None = None,
    device: torch.device | str | None = None,
) -> Tensor:
    """Choose the node pairs on which edge prediction is trained.

    All current edges and all edges of the next snapshot are included. Random pairs are
    added until each node has ``candidate_k`` of them. Unlike in
    :func:`~koopman_graph.nn.build_candidate_index`, existing edges are never dropped,
    so a node can have more.

    Parameters
    ----------
    num_nodes : int
        Number of nodes, at least 2.
    candidate_k : int
        Number of pairs per node to reach.
    current_edge_index : Tensor or None
        Edges ``(2, E)`` of the current snapshot.
    next_edge_index : Tensor
        Edges ``(2, E')`` of the next snapshot.
    generator : torch.Generator or None, optional
        Generator for the random pairs. ``None`` uses the global one.
    device : torch.device or str or None, optional
        Device of the result. Defaults to that of ``next_edge_index``.

    Returns
    -------
    Tensor
        Node pairs with shape ``(2, E)``.

    Raises
    ------
    ValueError
        If ``num_nodes < 2`` or ``candidate_k < 1``.
    """
    if int(num_nodes) < 2:
        msg = f"num_nodes must be at least 2, got {num_nodes}"
        raise ValueError(msg)
    if int(candidate_k) < 1:
        msg = f"candidate_k must be positive, got {candidate_k}"
        raise ValueError(msg)
    resolved_device: torch.device
    if device is not None:
        resolved_device = torch.device(device)
    else:
        resolved_device = next_edge_index.device
    cap = min(int(candidate_k), int(num_nodes) - 1)
    buckets = _destination_buckets(int(num_nodes), current_edge_index)
    next_buckets = _destination_buckets(int(num_nodes), next_edge_index)
    for source, extras in next_buckets.items():
        bucket = buckets[source]
        for dest in extras:
            if dest not in bucket:
                bucket.append(dest)
    for source in range(int(num_nodes)):
        chosen = buckets[source]
        if len(chosen) >= cap:
            continue
        banned = {source, *chosen}
        pool = [node for node in range(int(num_nodes)) if node not in banned]
        need = cap - len(chosen)
        if not pool:
            continue
        order = torch.randperm(len(pool), device=resolved_device, generator=generator)
        for offset in order.tolist()[:need]:
            chosen.append(pool[int(offset)])
    return _coo_from_buckets(buckets, device=resolved_device)


def candidate_edge_labels(
    candidate_index: Tensor,
    true_next_index: Tensor,
    num_nodes: int,
) -> Tensor:
    """Mark which candidate edges exist in the next snapshot.

    Parameters
    ----------
    candidate_index : Tensor
        Candidate edges ``(2, E)``.
    true_next_index : Tensor
        Edges ``(2, E')`` of the next snapshot.
    num_nodes : int
        Number of nodes.

    Returns
    -------
    Tensor
        One value per candidate: 1 if it exists and 0 if not.

    Raises
    ------
    ValueError
        If ``candidate_index`` or ``true_next_index`` does not have shape ``(2, E)``.
    """
    if candidate_index.ndim != 2 or int(candidate_index.shape[0]) != 2:
        msg = (
            "candidate_index must have shape (2, E), "
            f"got {tuple(candidate_index.shape)}"
        )
        raise ValueError(msg)
    if true_next_index.ndim != 2 or int(true_next_index.shape[0]) != 2:
        msg = (
            "true_next_index must have shape (2, E), "
            f"got {tuple(true_next_index.shape)}"
        )
        raise ValueError(msg)
    num_edges = int(candidate_index.shape[1])
    if num_edges == 0:
        return torch.zeros(0, device=candidate_index.device, dtype=torch.float32)
    width = int(num_nodes)
    cand_hash = candidate_index[0] * width + candidate_index[1]
    if int(true_next_index.shape[1]) == 0:
        return torch.zeros(
            num_edges,
            device=candidate_index.device,
            dtype=torch.float32,
        )
    true_hash = true_next_index[0] * width + true_next_index[1]
    return torch.isin(cand_hash, true_hash).to(dtype=torch.float32)


def dense_offdiag_index(num_nodes: int, *, device: torch.device) -> Tensor:
    """Return all ordered pairs of different nodes.

    Parameters
    ----------
    num_nodes : int
        Number of nodes, at least 2.
    device : torch.device
        Device of the result.

    Returns
    -------
    Tensor
        Pairs with shape ``(2, N(N-1))``.
    """
    n_nodes = int(num_nodes)
    mask = ~torch.eye(n_nodes, dtype=torch.bool, device=device)
    src, dst = mask.nonzero(as_tuple=True)
    return torch.stack([src, dst], dim=0)


def decode_weighted_topology(
    head: PredictedTopologyHead | SparseCandidateTopologyHead,
    z: Tensor,
    current_edge_index: Tensor | None,
) -> tuple[Tensor, Tensor]:
    """Predict edges and their weights from the latent state.

    The weight of an edge is its predicted probability. No edge is dropped, so the graph
    cannot become empty.

    Parameters
    ----------
    head : PredictedTopologyHead or SparseCandidateTopologyHead
        The edge-prediction network.
    z : Tensor
        Latent coordinates ``(N, d)``.
    current_edge_index : Tensor or None
        Current edges, used to choose candidates.

    Returns
    -------
    edge_index : Tensor
        Edges ``(2, E)``.
    edge_weight : Tensor
        Weights ``(E,)``, between 0 and 1.

    Raises
    ------
    TypeError
        If ``head`` is neither a ``PredictedTopologyHead`` nor a
        ``SparseCandidateTopologyHead``.
    """
    if isinstance(head, SparseCandidateTopologyHead):
        candidates = build_candidate_index(
            int(z.shape[0]),
            head.candidate_k,
            current_edge_index,
            device=z.device,
        )
        logits = head.pair_logits(z, candidates)
        return candidates, torch.sigmoid(logits)
    if isinstance(head, PredictedTopologyHead):
        logits = head.pairwise_logits(z)
        index = dense_offdiag_index(int(z.shape[0]), device=z.device)
        weights = torch.sigmoid(logits[index[0], index[1]])
        return index, weights
    msg = (
        "decode_weighted_topology expects PredictedTopologyHead or "
        f"SparseCandidateTopologyHead, got {type(head).__name__}"
    )
    raise TypeError(msg)


def make_recursive_topology_at(
    head: PredictedTopologyHead | SparseCandidateTopologyHead,
    origin_index: Tensor,
) -> Callable[[int, Tensor], tuple[Tensor, Tensor | None]]:
    """Return a function that predicts the edges of each forecast step.

    Candidates are chosen from the edges of the previous step.

    Parameters
    ----------
    head : PredictedTopologyHead or SparseCandidateTopologyHead
        The edge-prediction network.
    origin_index : Tensor
        Edges ``(2, E)`` at the start of the forecast.

    Returns
    -------
    callable
        ``topology_at(step, latent) -> (edge_index, edge_weight)``.
    """
    current_index = origin_index

    def topology_at(step: int, latent: Tensor) -> tuple[Tensor, Tensor | None]:
        """Predict the edges of one forecast step.

        Parameters
        ----------
        step : int
            Step, counted from zero. Not used.
        latent : Tensor
            Current latent coordinates.

        Returns
        -------
        tuple of Tensor
            Edges and weights.
        """
        nonlocal current_index
        del step
        predicted_index, predicted_weight = decode_weighted_topology(
            head,
            latent,
            current_index,
        )
        current_index = predicted_index
        return predicted_index, predicted_weight

    return topology_at


def recursive_training_enabled(model: object) -> bool:
    """Return whether predicted edges are used in the linear step.

    Parameters
    ----------
    model : object
        Model with ``graph_dynamics`` and ``predicted_topology``.

    Returns
    -------
    bool
        ``True`` if the model predicts edges and has ``recursive_training=True``.
    """
    config = getattr(model, "graph_dynamics", None)
    head = getattr(model, "predicted_topology", None)
    return config is not None and head is not None and bool(config.recursive_training)


def resolve_topology_policy(
    model: object,
    topology_policy: TopologyPolicy | str = "auto",
) -> Literal["recursive", "hold_last"]:
    """Decide where the edges of future steps come from.

    Parameters
    ----------
    model : object
        Model with ``graph_dynamics`` and ``predicted_topology``.
    topology_policy : {"auto", "recursive", "hold_last"}, optional
        Requested source. ``"auto"`` (default) means predicted edges if
        :func:`recursive_training_enabled`, and otherwise the last known ones.

    Returns
    -------
    {"recursive", "hold_last"}
        Source to use.

    Raises
    ------
    ValueError
        If the value is unknown, or if ``"recursive"`` is requested from a model that
        does not predict edges.
    """
    if topology_policy not in TOPOLOGY_POLICIES:
        allowed = ", ".join(sorted(TOPOLOGY_POLICIES))
        msg = f"topology_policy must be one of {{{allowed}}}; got {topology_policy!r}"
        raise ValueError(msg)
    if topology_policy == "hold_last":
        return "hold_last"
    head = getattr(model, "predicted_topology", None)
    if topology_policy == "recursive":
        if head is None:
            msg = "topology_policy='recursive' requires a predicted topology head"
            raise ValueError(msg)
        return "recursive"
    if recursive_training_enabled(model):
        return "recursive"
    return "hold_last"


def resolve_rollout_topology_at(
    model: object,
    origin_index: Tensor,
    origin_weight: Tensor | None,
    future_topologies: Sequence[Data] | None = None,
    topology_policy: TopologyPolicy | str = "auto",
) -> Callable[..., tuple[Tensor, Tensor | None]]:
    """Return a function that gives the edges of each forecast step.

    Known future edges are used if given. Otherwise ``topology_policy`` decides.

    Parameters
    ----------
    model : object
        Model with ``graph_dynamics`` and ``predicted_topology``.
    origin_index : Tensor
        Edges at the start of the forecast.
    origin_weight : Tensor or None
        Their weights. Not used with predicted edges.
    future_topologies : sequence of Data or None, optional
        Known future edges, one graph per step. The last one is held.
    topology_policy : {"auto", "recursive", "hold_last"}, optional
        Requested source. Default is ``"auto"``.

    Returns
    -------
    callable
        ``topology_at(step, latent) -> (edge_index, edge_weight)``.

    Raises
    ------
    ValueError
        If predicted edges are requested and the model has no ``predicted_topology``.
    TypeError
        If ``predicted_topology`` of the model is not a supported type.
    """
    if future_topologies is not None:
        return hold_last_topology_at(origin_index, origin_weight, future_topologies)
    policy = resolve_topology_policy(model, topology_policy)
    if policy == "hold_last":
        return hold_last_topology_at(origin_index, origin_weight, None)
    head = getattr(model, "predicted_topology", None)
    if head is None:
        msg = "recursive topology requires a predicted topology head"
        raise ValueError(msg)
    if not isinstance(head, (PredictedTopologyHead, SparseCandidateTopologyHead)):
        msg = (
            "predicted_topology must be PredictedTopologyHead or "
            f"SparseCandidateTopologyHead, got {type(head).__name__}"
        )
        raise TypeError(msg)
    return make_recursive_topology_at(head, origin_index)
