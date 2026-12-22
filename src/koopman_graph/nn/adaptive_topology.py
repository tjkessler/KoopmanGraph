"""A graph learned from data instead of given.

The weights come from two learned vectors per node, as in Graph WaveNet (Wu et al.,
IJCAI 2019; ``Wu2019WaveNet``).
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

DEFAULT_TOPOLOGY_EMBEDDING_DIM = 8


class AdaptiveAdjacency(nn.Module):
    """Learned weights between all pairs of nodes.

    The adjacency matrix is ``softmax(ReLU(E_1 E_2ᵀ))`` with learned ``E_1`` and ``E_2``
    of shape ``(N, k)``. Each row sums to one. The weights are chosen to make forecasts
    accurate, so a large weight does not show that one node causes changes in another.
    The matrix also depends on the random start, even when forecasts are equally good.
    :class:`~koopman_graph.model.GraphKoopmanModel` uses this class with
    ``learn_topology="self_adaptive"``.

    Attributes
    ----------
    embedding_dim : int
        Number of entries ``k`` of each node vector.
    num_nodes : int or None
        Number of nodes, or ``None`` until it is known. It cannot change afterwards.
    """

    def __init__(
        self,
        embedding_dim: int = DEFAULT_TOPOLOGY_EMBEDDING_DIM,
        num_nodes: int | None = None,
    ) -> None:
        """Create the module.

        Parameters
        ----------
        embedding_dim : int, optional
            Number of entries of each node vector. Default is ``8``.
        num_nodes : int or None, optional
            Number of nodes. If ``None``, call :meth:`set_num_nodes` before using the
            module.

        Raises
        ------
        ValueError
            If a size is not positive.
        """
        super().__init__()
        if embedding_dim < 1:
            msg = f"embedding_dim must be positive, got {embedding_dim}"
            raise ValueError(msg)
        self.embedding_dim = embedding_dim
        self.num_nodes: int | None = None
        self.register_parameter("source_embedding", None)
        self.register_parameter("target_embedding", None)
        if num_nodes is not None:
            self.set_num_nodes(num_nodes)

    def set_num_nodes(
        self,
        num_nodes: int,
        *,
        device: torch.device | str | None = None,
    ) -> None:
        """Set the number of nodes and create the node vectors.

        Parameters
        ----------
        num_nodes : int
            Number of nodes.
        device : torch.device, str, or None, optional
            Device of the vectors. Defaults to the current one, or the CPU.

        Raises
        ------
        ValueError
            If ``num_nodes`` is not positive or differs from an earlier call.
        """
        if num_nodes < 1:
            msg = f"num_nodes must be positive, got {num_nodes}"
            raise ValueError(msg)
        if self.num_nodes == num_nodes and self.source_embedding is not None:
            return
        if self.num_nodes is not None and self.num_nodes != num_nodes:
            msg = (
                "AdaptiveAdjacency is static per fit: num_nodes was "
                f"{self.num_nodes}, got {num_nodes}. Rebuild the model for a "
                "different graph size"
            )
            raise ValueError(msg)

        if device is None:
            device = (
                self.source_embedding.device
                if self.source_embedding is not None
                else torch.device("cpu")
            )
        self.num_nodes = num_nodes
        self.source_embedding = nn.Parameter(
            torch.randn(num_nodes, self.embedding_dim, device=device) * 0.1
        )
        self.target_embedding = nn.Parameter(
            torch.randn(num_nodes, self.embedding_dim, device=device) * 0.1
        )

    def dense_adjacency(self) -> Tensor:
        """Return the adjacency matrix.

        Returns
        -------
        Tensor
            Matrix ``softmax(ReLU(E_1 E_2ᵀ), dim=1)`` with shape ``(N, N)``.

        Raises
        ------
        RuntimeError
            If the number of nodes is not set.
        """
        if self.source_embedding is None or self.target_embedding is None:
            msg = "AdaptiveAdjacency requires set_num_nodes before dense_adjacency"
            raise RuntimeError(msg)
        product = self.source_embedding @ self.target_embedding.transpose(0, 1)
        return torch.softmax(torch.relu(product), dim=1)

    def materialize(self) -> tuple[Tensor, Tensor]:
        """Return the adjacency matrix as edges and weights.

        All ``N²`` entries are included, self-loops too.

        Returns
        -------
        edge_index : Tensor
            Edges with shape ``(2, N²)``. The edge from node ``i`` to node ``j`` has the
            weight in row ``i`` and column ``j`` of the matrix.
        edge_weight : Tensor
            Weights with shape ``(N²,)``, row by row.

        Raises
        ------
        RuntimeError
            If the number of nodes is not set.
        """
        adjacency = self.dense_adjacency()
        num_nodes = adjacency.shape[0]
        rows = torch.arange(num_nodes, device=adjacency.device).repeat_interleave(
            num_nodes
        )
        cols = torch.arange(num_nodes, device=adjacency.device).repeat(num_nodes)
        edge_index = torch.stack([rows, cols], dim=0)
        edge_weight = adjacency.reshape(-1)
        return edge_index, edge_weight

    def forward(self) -> tuple[Tensor, Tensor]:
        """Return the learned edges and weights.

        Returns
        -------
        tuple of Tensor
            ``edge_index`` ``(2, N**2)`` and ``edge_weight`` ``(N**2,)``, self-loops
            included.

        Raises
        ------
        RuntimeError
            If the number of nodes is not set.
        """
        return self.materialize()
