"""Linear step of a network whose nodes and edges come in known kinds.

Nodes of one kind share a rule, but different kinds follow different ones, such as
generators and loads. Edges of different kinds, such as lines and transformers, act with
matrices of their own. For a node ``i`` of kind ``g``,

.. math::

    z_i' = K_{self}^{(g)} z_i + \\sum_{e} K_{nbr}^{(g, e)}
    \\sum_{j} \\hat A^{(e)}_{ij} z_j + B^{(g)} u_i ,

where :math:`\\hat A^{(e)}` contains the edges of kind ``e`` only, normalized with the
degrees over all edges. The number of coefficients depends on the number of kinds and
not on the size of the network.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn
from torch_geometric.data import Data

from koopman_graph.graph_utils._kinds import whole_numbers
from koopman_graph.operators.graph_types import GraphAdjacency

if TYPE_CHECKING:
    from koopman_graph.data import GraphSnapshotSequence

__all__ = ["BoundKindOperator", "KindGraphOperator", "graph_changes", "read_kinds"]


def graph_changes(sequence: GraphSnapshotSequence, *, edge_kinds: bool) -> bool:
    """Return whether the snapshots of a recording have different graphs.

    Parameters
    ----------
    sequence : GraphSnapshotSequence
        The recording.
    edge_kinds : bool
        Whether a change of ``edge_type`` counts, as for a line that is switched.

    Returns
    -------
    bool
        ``True`` if one snapshot cannot stand for all.
    """
    if sequence.is_dynamic_topology:
        return True
    if not edge_kinds:
        return False
    first = getattr(sequence[0], "edge_type", None)
    for snapshot in sequence:
        other = getattr(snapshot, "edge_type", None)
        if other is first:
            continue
        if first is None or other is None:
            return True
        if not torch.equal(torch.as_tensor(other), torch.as_tensor(first)):
            return True
    return False


def read_kinds(graph: Data, name: str, count: int) -> Tensor:
    """Read the kinds of the nodes or edges of a graph.

    Parameters
    ----------
    graph : Data
        The graph.
    name : {"node_type", "edge_type"}
        Attribute with the kinds.
    count : int
        Number of nodes or edges.

    Returns
    -------
    Tensor
        One whole number per node or edge.

    Raises
    ------
    ValueError
        If the attribute is missing or does not have this form.
    """
    values = getattr(graph, name, None)
    what = "node" if name == "node_type" else "edge"
    if values is None:
        msg = (
            f"the model distinguishes {what} kinds, but the graph has no {name}. Set "
            f"{name} to one whole number per {what}, for example with "
            f"GraphSnapshotSequence.from_arrays(..., {name}=...)"
        )
        raise ValueError(msg)
    return whole_numbers(values, name, count)


class KindGraphOperator(nn.Module):
    """Matrices of a linear step for every kind of node and edge.

    Parameters
    ----------
    latent_dim : int
        Number of observables per node.
    adjacency : {"symmetric", "random_walk", "dual_random_walk", "laplacian"}
        How a node sees its neighbors. Averages and degrees count the edges of all
        kinds.
    filter_degree : int
        Number of hops. At most 1 with edge kinds.
    control_dim : int, optional
        Number of control inputs. Default is ``0``.
    node_kinds : sequence of int or None, optional
        Numbers of the node kinds. ``None`` (default) treats all nodes alike.
    edge_kinds : sequence of int or None, optional
        Numbers of the edge kinds. ``None`` (default) treats all edges alike.
    """

    def __init__(
        self,
        latent_dim: int,
        *,
        adjacency: GraphAdjacency,
        filter_degree: int,
        control_dim: int = 0,
        node_kinds: Sequence[int] | None = None,
        edge_kinds: Sequence[int] | None = None,
    ) -> None:
        """Create matrices of zeros.

        Parameters
        ----------
        latent_dim, adjacency, filter_degree, control_dim, node_kinds, edge_kinds
            See the class docstring.

        Raises
        ------
        ValueError
            If several hops are asked for with edge kinds.
        """
        super().__init__()
        if edge_kinds is not None and filter_degree > 1:
            msg = (
                "edge kinds need filter_degree <= 1: over several hops a path can mix "
                f"kinds. Got {filter_degree}"
            )
            raise ValueError(msg)
        self.latent_dim = latent_dim
        self.adjacency: GraphAdjacency = adjacency
        self.filter_degree = filter_degree
        self.control_dim = control_dim
        self.node_kinds = None if node_kinds is None else tuple(node_kinds)
        self.edge_kinds = None if edge_kinds is None else tuple(edge_kinds)
        directions = 2 if adjacency == "dual_random_walk" else 1
        kinds = 1 if self.edge_kinds is None else len(self.edge_kinds)
        #: Number of small matrices per node kind.
        self.terms = 1 + kinds * directions * filter_degree
        rows = 1 if self.node_kinds is None else len(self.node_kinds)
        self.factors = nn.Parameter(
            torch.zeros(
                rows,
                latent_dim,
                self.terms * latent_dim + control_dim,
                dtype=torch.float64,
            ),
            requires_grad=False,
        )

    @property
    def K_self(self) -> Tensor:  # noqa: N802
        """Return the matrix of every node kind that acts on the node itself.

        Returns
        -------
        Tensor
            Matrices with shape ``(G, d, d)``.
        """
        return self.factors[:, :, : self.latent_dim]

    def rows_of(self, graph: Data, num_nodes: int) -> Tensor:
        """Return which matrices each node uses.

        Parameters
        ----------
        graph : Data
            Graph with ``node_type`` if the operator has node kinds.
        num_nodes : int
            Number of nodes.

        Returns
        -------
        Tensor
            Position of the kind of each node, with shape ``(N,)``.
        """
        if self.node_kinds is None:
            return torch.zeros(num_nodes, dtype=torch.long)
        kinds = read_kinds(graph, "node_type", num_nodes)
        return _positions(kinds, self.node_kinds, "node")

    def edge_groups(self, graph: Data) -> list[Tensor] | None:
        """Return the edges of every kind.

        Parameters
        ----------
        graph : Data
            Graph with ``edge_type`` if the operator has edge kinds.

        Returns
        -------
        list of Tensor or None
            One boolean mask per kind with shape ``(E,)``, ``None`` without kinds.
        """
        if self.edge_kinds is None:
            return None
        if self.filter_degree == 0:
            return []
        kinds = read_kinds(graph, "edge_type", graph.edge_index.shape[1])
        place = _positions(kinds, self.edge_kinds, "edge")
        return [place == index for index in range(len(self.edge_kinds))]

    def bind(self, graph: Data) -> BoundKindOperator:
        """Return the step on one graph.

        Parameters
        ----------
        graph : Data
            Graph with the kinds of its nodes and edges.

        Returns
        -------
        BoundKindOperator
            The step.
        """
        nodes = int(graph.num_nodes)
        return BoundKindOperator(
            self, self.rows_of(graph, nodes), self.edge_groups(graph)
        )


class BoundKindOperator:
    """A :class:`KindGraphOperator` that knows the kinds of the nodes and edges.

    It is called like a graph operator without kinds.

    Parameters
    ----------
    operator : KindGraphOperator
        The matrices.
    rows : Tensor
        Position of the kind of each node.
    groups : list of Tensor or None
        Edges of each kind.
    """

    def __init__(
        self, operator: KindGraphOperator, rows: Tensor, groups: list[Tensor] | None
    ) -> None:
        """Store the operator and the kinds.

        Parameters
        ----------
        operator : KindGraphOperator
            The matrices.
        rows : Tensor
            Position of the kind of each node.
        groups : list of Tensor or None
            Edges of each kind.
        """
        self.operator = operator
        self.rows = rows
        self.groups = groups
        self.latent_dim = operator.latent_dim
        self.control_dim = operator.control_dim
        self.filter_degree = operator.filter_degree
        self.adjacency = operator.adjacency
        self.K_self = operator.K_self

    def __call__(
        self,
        state: Tensor,
        edge_index: Tensor,
        edge_weight: Tensor | None = None,
        *,
        control: Tensor | None = None,
    ) -> Tensor:
        """Advance states by one step.

        Parameters
        ----------
        state : Tensor
            States with shape ``(N, d)`` or ``(K, N, d)``.
        edge_index : Tensor
            Edges, in the order in which their kinds were given.
        edge_weight : Tensor or None, optional
            Edge weights.
        control : Tensor or None, optional
            Inputs with shape ``(N, m)`` or ``(K, N, m)``. ``None`` means zero.

        Returns
        -------
        Tensor
            Next states.
        """
        from koopman_graph.identification.graph_operator import _regressors

        single = state.ndim == 2
        states = state[None] if single else state
        terms = _regressors(
            self.operator, states, edge_index, edge_weight, groups=self.groups
        )
        used = terms.shape[-1]
        factors = self.operator.factors.to(states)[self.rows]
        result = torch.einsum("ndp,knp->knd", factors[:, :, :used], terms)
        if control is not None and self.control_dim:
            inputs = control.to(states)
            inputs = inputs[None] if inputs.ndim == 2 else inputs
            result = result + torch.einsum(
                "ndm,knm->knd", factors[:, :, used:], inputs.expand(len(states), -1, -1)
            )
        return result[0] if single else result

    def effective_matrix(
        self, edge_index: Tensor, num_nodes: int, *, edge_weight: Tensor | None = None
    ) -> Tensor:
        """Assemble the matrix of the whole network.

        Parameters
        ----------
        edge_index : Tensor
            Edges.
        num_nodes : int
            Number of nodes.
        edge_weight : Tensor or None, optional
            Edge weights.

        Returns
        -------
        Tensor
            Matrix with shape ``(N d, N d)`` that acts on the flattened state.
        """
        size = num_nodes * self.latent_dim
        eye = torch.eye(size, dtype=torch.float64)
        columns = [
            self(
                part.reshape(-1, num_nodes, self.latent_dim), edge_index, edge_weight
            ).reshape(-1, size)
            for part in eye.split(max(1, 2**22 // max(size, 1)))
        ]
        return torch.cat(columns).T


def _positions(kinds: Tensor, known: Sequence[int], what: str) -> Tensor:
    """Return the position of every kind among the known ones.

    Parameters
    ----------
    kinds : Tensor
        Numbers of the kinds.
    known : sequence of int
        Known numbers in ascending order.
    what : str
        ``"node"`` or ``"edge"``, for the message.

    Returns
    -------
    Tensor
        Positions.

    Raises
    ------
    ValueError
        If a kind is unknown.
    """
    labels = torch.tensor(known, dtype=torch.long)
    if not len(kinds):
        return kinds
    place = torch.searchsorted(labels, kinds).clamp_max(len(labels) - 1)
    strange = kinds[labels[place] != kinds].unique().tolist()
    if strange:
        msg = (
            f"{what} kind(s) {strange} did not occur in the training data, which had "
            f"{list(known)}. The model has no rule for them"
        )
        raise ValueError(msg)
    return place
