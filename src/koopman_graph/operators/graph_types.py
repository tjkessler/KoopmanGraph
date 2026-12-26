"""Option names of the graph operators."""

from __future__ import annotations

from typing import Literal

GraphSparsity = Literal["dense", "block_diagonal", "distributed"]
GraphAdjacency = Literal["symmetric", "random_walk", "dual_random_walk", "laplacian"]
GRAPH_ADJACENCY_MODES: frozenset[str] = frozenset(
    {"symmetric", "random_walk", "dual_random_walk"}
)

# The Laplacian has no bound that is independent of the graph, so only the discrete and
# the continuous graph operator, and with them the least-squares models, accept it.
DISCRETE_GRAPH_ADJACENCY_MODES: frozenset[str] = GRAPH_ADJACENCY_MODES | {"laplacian"}

__all__ = [
    "DISCRETE_GRAPH_ADJACENCY_MODES",
    "GRAPH_ADJACENCY_MODES",
    "GraphAdjacency",
    "GraphSparsity",
]
